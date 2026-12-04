# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The contrast gate: the distillation reads only the tokens whose target the note moved, and the update is the
mean over those tokens of every micro-batch and rank, not over the tokens the gate dropped."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

import verl.utils.grad_split as grad_split
import verl.workers.engine.fsdp.transformer_impl as impl
from verl.trainer.ppo.core_algos import (
    SDPO_KEPT_TOKENS_KEY,
    compute_self_distillation_loss,
    finalize_ratio_metrics,
)
from verl.utils import tensordict_utils as tu
from verl.utils.fsdp_utils import scale_grads_
from verl.workers.config import ActorConfig, OptimizerConfig, PolicyLossConfig, SelfDistillationConfig

ROWS, TOKENS, TOPK = 3, 8, 5
GATE = 0.03
# over eight tokens of the vocabulary, the first TOPK of them the student's top-k
ANCHOR = torch.tensor([0.40, 0.20, 0.15, 0.10, 0.05, 0.04, 0.03, 0.03])
OTHER_NOTES = torch.tensor([0.25, 0.25, 0.20, 0.10, 0.10, 0.04, 0.03, 0.03])
# what the note multiplies the first token's probability by, position after position: the target then moves
# 0, 0.327, 0.023 and 0.044 of the probability mass off the no-note teacher
NOTE = torch.tensor([1.0, 4.0, 1.1, 1.2] * (TOKENS // 4))


def _config(gate):
    return SimpleNamespace(
        full_logit_distillation=True, distillation_topk=TOPK, distillation_add_tail=True, alpha=0.5, is_clip=None,
        contrast_gate=gate,
    )


def _teacher():
    """The note's, the other notes' and the no-note teacher's top-k rows, and the positions past the gate."""
    hint = OTHER_NOTES.repeat(ROWS, TOKENS, 1)
    hint[..., 0] *= NOTE
    hint = hint / hint.sum(-1, keepdim=True)
    contrast, anchor = OTHER_NOTES.expand(ROWS, TOKENS, -1), ANCHOR.expand(ROWS, TOKENS, -1)
    moved = (NOTE > 1.15).float().expand(ROWS, TOKENS)
    return hint.log()[..., :TOPK], contrast.log()[..., :TOPK], anchor.log()[..., :TOPK], moved


def _loss(student_topk, teacher, mask, gate, num_tokens=None, own_mask=None):
    hint, contrast, anchor, _ = teacher
    return compute_self_distillation_loss(
        student_log_probs=student_topk[..., 0],
        teacher_log_probs=hint[..., 0],
        response_mask=mask,
        self_distillation_config=_config(gate),
        student_topk_log_probs=student_topk,
        teacher_topk_log_probs=hint,
        self_distillation_mask=own_mask,
        loss_agg_mode="token-mean",
        global_batch_info=None if num_tokens is None else {"dp_size": 1, "batch_num_tokens": num_tokens},
        contrast_topk_log_probs=contrast,
        anchor_topk_log_probs=anchor,
    )


def _student(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(ROWS, TOKENS, TOPK + 3, generator=g) * 2, -1)[..., :TOPK]


def test_the_gate_keeps_the_tokens_the_note_moved():
    teacher, student = _teacher(), _student()
    mask = torch.ones(ROWS, TOKENS)
    mask[0, :3] = 0.0
    moved = teacher[3]
    kept = float((mask * moved).sum())
    assert 0 < kept < float(mask.sum())

    loss, metrics = _loss(student, teacher, mask, GATE, num_tokens=float(mask.sum()))
    assert metrics[SDPO_KEPT_TOKENS_KEY] == kept
    # the same tokens through the mask, the divisor still every supervised token: the engine rescales it
    by_mask, _ = _loss(student, teacher, mask, None, num_tokens=float(mask.sum()), own_mask=moved)
    assert torch.allclose(loss, by_mask, atol=0, rtol=1e-6)

    ratios = finalize_ratio_metrics(metrics)
    assert ratios["self_distillation/gate_kept_fraction"] == pytest.approx(kept / float(mask.sum()))
    mean_over_kept, _ = _loss(student, teacher, mask, None, num_tokens=kept, own_mask=moved)
    assert ratios["self_distillation/gate_loss"] == pytest.approx(float(mean_over_kept), rel=1e-5)


def test_no_gate_reads_every_token_and_reports_no_count():
    teacher, student = _teacher(), _student()
    mask = torch.ones(ROWS, TOKENS)
    loss, metrics = _loss(student, teacher, mask, None)
    gated, _ = _loss(student, teacher, mask, GATE)
    assert SDPO_KEPT_TOKENS_KEY not in metrics and "self_distillation/gate_tokens__sum" not in metrics
    assert metrics["self_distillation/supervised_tokens__sum"] == ROWS * TOKENS
    assert not torch.allclose(loss, gated)


def test_the_gate_needs_the_anchored_target():
    hint, contrast, _, _ = _teacher()
    student = _student()
    kwargs = dict(
        student_log_probs=student[..., 0], teacher_log_probs=hint[..., 0], self_distillation_config=_config(GATE),
        student_topk_log_probs=student, teacher_topk_log_probs=hint, contrast_topk_log_probs=contrast,
    )
    with pytest.raises(ValueError, match="contrast_gate reads the anchored contrast target"):
        compute_self_distillation_loss(response_mask=torch.ones(ROWS, TOKENS), **kwargs)
    # a micro-batch with nothing to distil has no teacher rows either
    loss, metrics = compute_self_distillation_loss(response_mask=torch.zeros(ROWS, TOKENS), **kwargs)
    assert float(loss) == 0.0 and metrics[SDPO_KEPT_TOKENS_KEY] == 0.0


def test_the_rescaled_update_is_the_mean_over_the_kept_tokens():
    """Two micro-batches of unequal kept counts: their gradients add up under the supervised-token divisor, and one
    scale by supervised / kept makes them the gradient of the mean over the kept tokens of both."""
    torch.manual_seed(0)
    head = torch.nn.Linear(6, TOPK + 3)
    micro = []
    for seed, supervised in ((0, ROWS * TOKENS), (5, 7)):
        mask = torch.zeros(ROWS * TOKENS)
        mask[:supervised] = 1.0
        features = torch.randn(ROWS, TOKENS, 6, generator=torch.Generator().manual_seed(seed + 9))
        micro.append((features, _teacher(), mask.reshape(ROWS, TOKENS)))
    num_tokens = sum(float(mask.sum()) for _, _, mask in micro)

    def student(features):
        return torch.log_softmax(head(features), -1)[..., :TOPK]

    kept = 0.0
    for features, teacher, mask in micro:
        loss, metrics = _loss(student(features), teacher, mask, GATE, num_tokens=num_tokens)
        loss.backward()
        kept += metrics[SDPO_KEPT_TOKENS_KEY]
    assert 0 < kept < num_tokens
    scale_grads_(head.parameters(), num_tokens / kept)
    rescaled = [p.grad.clone() for p in head.parameters()]

    head.zero_grad()
    for features, teacher, mask in micro:
        loss, _ = _loss(student(features), teacher, mask, None, num_tokens=kept, own_mask=teacher[3])
        loss.backward()
    for got, want in zip(rescaled, (p.grad for p in head.parameters()), strict=True):
        assert torch.allclose(got, want, atol=1e-7, rtol=1e-5)


def _actor(**kwargs):
    gate = {"contrast_gate": GATE, "teacher": {"_target_": "verl.trainer.ppo.sdpo.RepromptTeacher"}}
    sd = SelfDistillationConfig(**{**gate, **kwargs.pop("self_distillation", {})})
    return ActorConfig(
        strategy="fsdp2", use_dynamic_bsz=True, optim=OptimizerConfig(lr=1e-6), ppo_micro_batch_size_per_gpu=1,
        rollout_n=1, self_distillation=sd, policy_loss=PolicyLossConfig(loss_mode="sdpo"), **kwargs,
    )


def test_the_gate_is_refused_next_to_another_loss_term():
    _actor(loss_agg_mode="token-mean").validate(n_gpus=1, train_batch_size=8)
    for bad in (
        dict(loss_agg_mode="seq-mean-token-mean"),
        dict(loss_agg_mode="token-mean", use_kl_loss=True),
        dict(loss_agg_mode="token-mean", entropy_coeff=0.01),
    ):
        with pytest.raises(ValueError, match="contrast_gate needs"):
            _actor(**bad).validate(n_gpus=1, train_batch_size=8)
    with pytest.raises(ValueError, match=r"contrast_gate must be in \[0,1\)"):
        _actor(self_distillation={"contrast_gate": 1.5})


@pytest.fixture
def gloo(monkeypatch, tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(grad_split, "get_device_id", lambda: "cpu")
    yield
    dist.destroy_process_group()


@pytest.mark.parametrize("gated", [True, False])
def test_the_engine_divides_a_gated_update_by_its_kept_tokens(gloo, gated):
    """Six micro-batches of one supervised token each, on FSDP2's sharded gradients: the loss keeps four of them
    and divides by all six, and the pass leaves the gradient of the mean over the four."""
    torch.manual_seed(0)
    reference = torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
    model = copy.deepcopy(reference)
    fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
    rows = 6
    keep = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0]).reshape(rows, 1)
    data = TensorDict(
        {"x": torch.randn(rows, 6), "y": torch.randn(rows, 1), "keep": keep, "loss_mask": torch.ones(rows, 1),
         "input_ids": torch.zeros(rows, 2, dtype=torch.long), "attention_mask": torch.ones(rows, 2, dtype=torch.long)},
        batch_size=[rows],
    )
    tu.assign_non_tensor(data, use_dynamic_bsz=False, micro_batch_size_per_gpu=1)

    def error(net, batch):
        return (batch["keep"] * (net(batch["x"]) - batch["y"]) ** 2).sum()

    def forward_step(micro_batch, loss_function, forward_only):
        metrics = {SDPO_KEPT_TOKENS_KEY: float(micro_batch["keep"].sum())} if gated else {}
        return error(model, micro_batch) / micro_batch["batch_num_tokens"], {"metrics": metrics}

    engine = SimpleNamespace(
        ulysses_sequence_parallel_size=1, module=model, get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1, forward_step=forward_step,
    )
    output = impl.FSDPEngine.forward_backward_batch(engine, data, loss_function=None, forward_only=False)

    assert SDPO_KEPT_TOKENS_KEY not in output["metrics"]
    (error(reference, data) / (float(keep.sum()) if gated else rows)).backward()
    for got, want in zip(model.parameters(), reference.parameters(), strict=True):
        assert torch.allclose(got.grad.full_tensor(), want.grad, atol=1e-7, rtol=1e-5)
