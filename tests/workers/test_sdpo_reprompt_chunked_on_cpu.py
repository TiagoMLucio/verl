# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""The reprompt teacher's rows on the memory-bounded passes (``model.use_chunked_lm_head``).

Such rows carry no spliced meta: the student keeps the tokens its distillation reads, and the teacher reads each
supervised row's own sequence (its prompt, then the whole response) from its first token, in pieces through a cache
once it is long, scoring it on the chunked head. Every case is held against the legacy full-logits passes on the same
weights, through the real ``update_actor`` and ``_compute_sdpo_teacher_logps_for_loss``; turn-hint batches must reach
none of it. Only FSDP wrapping, Ray and TransferQueue are stubbed."""

# ruff: noqa: F811  (the imported fixtures are named again as test arguments)

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from transformers import Qwen3Config, Qwen3ForCausalLM

import verl.utils.experimental.chunked_topk as chunked_topk
import verl.workers.engine_workers as engine_workers
import verl.workers.utils.sdpo as sdpo_utils
from tests.trainer.ppo.test_sdpo_teachers_on_cpu import ToyTokenizer
from tests.trainer.ppo.test_sdpo_teachers_on_cpu import ids as char_ids
from tests.workers.test_sdpo_turn_mode_update_path_cpu import (  # noqa: F401  (fixtures)
    ToyChunkedLM,
    ToyFusedLM,
    ToyLM,
    _ActorConfig,
    cpu_ops,
    make_batch,
    make_engine,
    njt,
    single_process_group,
    with_advantages,
    with_reference,
)
from verl.models.transformers.monkey_patch import patch_forward_with_backends
from verl.trainer.ppo.sdpo import RepromptTeacher, TeacherInputs
from verl.trainer.ppo.sdpo.reprompt import inserted_tokens
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.utils.losses import _sdpo_logits_processor, sdpo_ppo_loss
from verl.workers.utils.sdpo import attach_distilled_keep_positions, distilled_positions

VOCAB, TOPK, CHUNK = 96, 6, 5

# used, prompt tokens, response tokens, tokens inserted in the teacher's prompt, observation stretches of the response
ROWS = (
    (True, 11, 37, 7, ((5, 12), (20, 22))),
    (False, 9, 23, 0, ((5, 12),)),
    (True, 8, 14, 3, ((0, 2), (10, 14))),
)


def reprompt_batch(
    rows=ROWS,
    remove_padding=False,
    temperature=1.0,
    mask_layout="column",
    loss_agg_mode="token-mean",
    outcome=False,
    micro_batch_size=1,
):
    """The update batch of the reprompt teacher as the trainer ships it: a used row's teacher sequence is its prompt
    with tokens inserted inside it, then its whole response; an unused row's is its own prompt and response, mask 0.
    ``mask_layout`` is how the one-value-per-row mask arrives: (batch,), (batch, 1) or nested. ``outcome`` makes the
    unused rows successful ones the outcome term reads."""
    g = torch.Generator().manual_seed(3)

    def tokens(n):
        return torch.randint(1, VOCAB, (n,), generator=g)

    built = []
    for used, n_prompt, n_response, n_inserted, observations in rows:
        prompt, response = tokens(n_prompt), tokens(n_response)
        teacher_prompt = torch.cat([prompt[: n_prompt - 4], tokens(n_inserted), prompt[n_prompt - 4 :]])
        mask = torch.ones(n_response, dtype=torch.long)
        for lo, hi in observations:
            mask[lo:hi] = 0
        old_log_probs = torch.randn(n_response, generator=g) * 0.1
        built.append(
            SimpleNamespace(
                used=used,
                prompt=prompt,
                response=response,
                mask=mask,
                old=old_log_probs,
                teacher=torch.cat([teacher_prompt, response]),
            )
        )
    used = [float(row.used) for row in built]
    sd_mask = {
        "row": torch.tensor(used),
        "column": torch.tensor(used).unsqueeze(-1),
        "nested": njt([torch.tensor([value]) for value in used]),
    }[mask_layout]
    tensor_dict = {
        "input_ids": njt([torch.cat([row.prompt, row.response]) for row in built]),
        "position_ids": njt([torch.arange(row.prompt.shape[0] + row.response.shape[0]) for row in built]),
        "prompts": njt([row.prompt for row in built]),
        "responses": njt([row.response for row in built]),
        "response_mask": njt([row.mask for row in built]),
        "loss_mask": njt([row.mask * int(row.used) for row in built]),
        "old_log_probs": njt([row.old for row in built]),
        "rollout_is_weights": njt([torch.ones(row.response.shape[0]) for row in built]),
        "teacher_input_ids": njt([row.teacher for row in built]),
        "self_distillation_mask": sd_mask,
        "trace_weight": torch.tensor(used).unsqueeze(-1),
        "traj_id": torch.arange(len(built)).unsqueeze(-1),
        "row_id": torch.arange(len(built)).unsqueeze(-1),
    }
    non_tensor_dict = {
        "use_remove_padding": remove_padding,
        "use_fused_kernels": False,
        "use_dynamic_bsz": False,
        "micro_batch_size_per_gpu": micro_batch_size,
        "calculate_entropy": False,
        "distillation_use_topk": True,
        "temperature": temperature,
        "pad_token_id": 0,
        "global_batch_size": max(int(sum(used)), 1) if loss_agg_mode == "traj-mean-token-mean" else len(built),
    }
    if outcome:
        solved = [1.0 - value for value in used]
        tensor_dict["outcome_weight"] = torch.tensor(solved).unsqueeze(-1)
        tensor_dict["outcome_mask"] = njt([row.mask.float() * w for row, w in zip(built, solved, strict=True)])
        non_tensor_dict["outcome_trajectories"] = int(sum(solved))
    return tu.get_tensordict(tensor_dict=tensor_dict, non_tensor_dict=non_tensor_dict)


def scored_positions(data):
    """The (batch, response) positions the distillation reads: the generated tokens of the used rows."""
    padded = data.select("response_mask").to_padded_tensor()["response_mask"]
    used = data["self_distillation_mask"]
    used = used.to_padded_tensor(0.0) if used.is_nested else used
    return (padded * used.reshape(-1, 1)).bool()


def tiny_qwen3(seed, vocab=VOCAB, attention="eager"):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
        attn_implementation=attention,
    )
    model = Qwen3ForCausalLM(config).to(torch.float32)
    with torch.no_grad():
        # peaked distributions, so a top-k is not a near tie
        model.lm_head.weight.mul_(40.0)
    return model


@contextmanager
def patched_forward(model):
    """The forward that holds the chunked head, as either model flag installs it; on the class, so put back."""
    original = type(model).forward
    patch_forward_with_backends(model, fused_kernels_backend="torch", use_chunked_lm_head=True)
    try:
        yield model
    finally:
        type(model).forward = original


@pytest.fixture
def patched_head():
    with patched_forward(tiny_qwen3(0)):
        yield


@pytest.fixture
def cpu_worker(monkeypatch, cpu_ops):
    monkeypatch.setattr(engine_workers, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(sdpo_utils, "get_device_name", lambda: "cpu")


def read_in_pieces_of(monkeypatch, tokens):
    """Rows longer than two ``tokens`` are read in pieces, whichever attention the model runs."""
    monkeypatch.setattr(sdpo_utils, "LOWER_RIGHT_PIECE", tokens)
    monkeypatch.setattr(sdpo_utils, "CONTINUATION_PIECE", tokens)


def engine_of(module, patched=False, flag=False, trains=False, inference_module=None):
    """An engine around ``module``; ``patched`` says its forward is the patched one (as ``use_fused_kernels`` does in
    every agentic run) and ``flag`` is ``use_chunked_lm_head``. The head works on ``CHUNK`` positions at a time."""
    engine = make_engine(module, inference_module=inference_module)
    values = {"use_chunked_lm_head": flag, "chunked_lm_head_size": CHUNK}
    engine.model_config = SimpleNamespace(
        use_fused_kernels=patched, get=lambda key, default=None: values.get(key, default)
    )
    engine.engine_config.forward_only = not trains
    return engine


def logged(engine):
    """Record every ``infer_batch`` of ``engine``: its tokens, positions, kept positions and the cache it continues."""
    calls, infer = [], engine.infer_batch

    def infer_batch(data, loss_function=None):
        cache, keep = getattr(engine, "_cache", None), data.get("logits_keep_positions", None)
        calls.append(
            dict(
                ids=data["input_ids"].values().tolist(),
                positions=data["position_ids"].values().tolist(),
                keep=keep if keep is None else keep.values().tolist(),
                cache=None if cache is None else cache.get_seq_length(),
                scored=loss_function is not None,
                rank_local=tu.get_non_tensor_data(data, "rank_local", default=None),
            )
        )
        return infer(data, loss_function=loss_function)

    engine.infer_batch = infer_batch
    return calls


def teacher_targets(engine, flag, data, topk, return_all_logps=False):
    """The worker's teacher call, with ``model.use_chunked_lm_head`` as the ref's model block states it."""
    worker = SimpleNamespace(
        ref=SimpleNamespace(
            engine=engine,
            model_config={"use_chunked_lm_head": flag},
            engine_config=SimpleNamespace(use_fused_kernels=False),
        )
    )
    tu.assign_non_tensor(data, dp_size=1)
    return ActorRolloutRefWorker._compute_sdpo_teacher_logps_for_loss(
        worker, data=data, student_topk_indices=topk, return_all_logps=return_all_logps
    )


def student_ids(data, seed=5):
    """Stand-ins for the student's top-k ids on the (batch, response) grid."""
    lens = data["responses"].offsets().diff()
    return torch.randint(0, VOCAB, (len(lens), int(lens.max()), TOPK), generator=torch.Generator().manual_seed(seed))


class Actor:
    """The actor's TrainingWorker as ``update_actor`` uses it: its engine, its model block, one update of the batch."""

    def __init__(self, engine, loss_fn):
        self.engine, self.model_config, self.loss_fn = engine, engine.model_config, loss_fn
        self.outputs = None

    def train_mini_batch(self, data):
        self.outputs = self.engine.forward_backward_batch(data, self.loss_fn, forward_only=False)
        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": {}})


def worker_of(
    student_engine,
    teacher_engine,
    alpha=1.0,
    loss_agg_mode="token-mean",
    success_nll_coef=0.0,
    pg_coef=0.0,
    kl_loss_coef=None,
    topk=TOPK,
):
    """An ActorRolloutRefWorker as ``update_actor`` and the teacher call read it, minus Ray, FSDP and TransferQueue."""
    actor_config = _ActorConfig(
        global_batch_info={},
        loss_scale_factor=None,
        loss_agg_mode=loss_agg_mode,
        entropy_coeff=0.0,
        use_kl_loss=kl_loss_coef is not None,
        kl_loss_coef=kl_loss_coef or 0.0,
        kl_loss_type="low_var_kl",
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=10.0,
    )
    sdpo_config = SimpleNamespace(
        full_logit_distillation=True,
        distillation_topk=topk,
        distillation_add_tail=True,
        alpha=alpha,
        is_clip=2.0,
        success_nll_coef=success_nll_coef,
        pg_coef=pg_coef,
    )
    worker = SimpleNamespace(
        profiler=None,
        enable_routing_replay=False,
        sdpo_enabled=True,
        sdpo_config=sdpo_config,
        config=SimpleNamespace(actor=actor_config),
        ref=SimpleNamespace(
            engine=teacher_engine,
            model_config=teacher_engine.model_config,
            engine_config=SimpleNamespace(use_fused_kernels=False),
        ),
        _update_teacher_ema=lambda: None,
    )
    worker._chunked_distill_topk = partial(ActorRolloutRefWorker._chunked_distill_topk, worker)
    teacher_fn = partial(ActorRolloutRefWorker._compute_sdpo_teacher_logps_for_loss, worker)
    loss_fn = partial(sdpo_ppo_loss, config=actor_config, sdpo_config=sdpo_config, teacher_logprob_fn=teacher_fn)
    worker.actor = Actor(student_engine, loss_fn)
    return worker


def update(data, student_flag, teacher_flag=None, vocab=VOCAB, **config):
    """One real ``update_actor`` over ``data`` on fresh copies of the same student and teacher weights, each side
    reading ``model.use_chunked_lm_head`` as given (the teacher's defaults to the student's). Returns the summed
    loss, the student's gradient and the worker."""
    teacher_flag = student_flag if teacher_flag is None else teacher_flag
    student, teacher = tiny_qwen3(0, vocab), tiny_qwen3(1, vocab).eval()
    worker = worker_of(
        engine_of(student, patched=True, flag=student_flag, trains=True),
        engine_of(teacher, patched=True, flag=teacher_flag),
        **config,
    )
    worker.teacher_calls, worker.data = logged(worker.ref.engine), data
    ActorRolloutRefWorker.update_actor(worker, data)
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in student.parameters()]
    return sum(worker.actor.outputs["loss"]), torch.cat([g.flatten() for g in grads]), worker


def assert_same_update(got, want):
    """Same loss and same gradient, the gradient's difference measured against its own size."""
    (loss, grads, _), (want_loss, want_grads, _) = got, want
    assert loss == pytest.approx(want_loss, rel=1e-6, abs=1e-9)
    assert (grads - want_grads).norm() <= 1e-4 * want_grads.norm()


def raising(name):
    def refuse(*args, **kwargs):
        raise AssertionError(f"{name} was reached")

    return refuse


# ---- kept positions ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mask_layout", ["row", "column", "nested"])
def test_distilled_positions_are_the_generated_tokens_of_the_used_rows(mask_layout):
    data = reprompt_batch(mask_layout=mask_layout)
    positions = distilled_positions(data)
    masks = data["response_mask"].unbind()
    assert torch.equal(positions[0], torch.nonzero(masks[0]).flatten()) and positions[0].numel() == 37 - 7 - 2
    assert positions[1].numel() == 0, "a row its teacher was not built for"
    assert positions[2].tolist() == list(range(2, 10))


def test_keep_positions_of_rows_without_meta():
    data = reprompt_batch()
    attach_distilled_keep_positions(data)
    keep, positions = data["logits_keep_positions"].unbind(), distilled_positions(data)
    # the position before a response token predicts it: prompt length + response position - 1
    assert torch.equal(keep[0], 11 + positions[0] - 1)
    assert keep[1].tolist() == [9 - 1], "nothing to keep: the one position that keeps the loss on the graph"
    assert keep[2].tolist() == list(range(8 + 2 - 1, 8 + 10 - 1))


def test_the_outcome_terms_positions_are_kept_too():
    data = reprompt_batch(outcome=True)
    # on the last row too: two of its distilled tokens, and two the distillation does not read
    rows = list(data["outcome_mask"].unbind())
    rows[2] = torch.zeros(14).index_fill_(0, torch.tensor([12, 3, 1, 2]), 1.0)
    data["outcome_mask"] = njt(rows)
    attach_distilled_keep_positions(data)
    keep = data["logits_keep_positions"].unbind()
    assert torch.equal(keep[1], 9 + torch.nonzero(data["response_mask"].unbind()[1]).flatten() - 1)
    assert keep[2].tolist() == [8 + j - 1 for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12)], "sorted, each once"


def test_a_batch_with_spliced_meta_gets_no_distilled_keep_positions():
    data = make_batch()
    attach_distilled_keep_positions(data)
    assert "logits_keep_positions" not in data.keys()


# ---- teacher ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("remove_padding", [False, True], ids=["padded", "rmpad"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("piece", [None, 4], ids=["whole rows", "pieces of 4"])
def test_the_row_scorer_gives_the_legacy_targets(
    single_process_group, cpu_worker, monkeypatch, remove_padding, temperature, attention, piece
):
    """Same teacher weights, same shipped sequences, same student ids: the rows read whole or in pieces give the
    label and top-k log-probs the legacy batch reads off full logits, at every distilled position, and zeros
    elsewhere. Under SDPA the pieces attend to the cache through the lower-right path."""
    if piece is not None:
        read_in_pieces_of(monkeypatch, piece)
    teacher = tiny_qwen3(1, attention=attention).eval()
    with patched_forward(teacher):
        data = reprompt_batch(remove_padding=remove_padding, temperature=temperature)
        topk = student_ids(data)
        legacy_engine, rows_engine = engine_of(teacher, patched=True), engine_of(teacher, patched=True)
        legacy_calls, rows_calls = logged(legacy_engine), logged(rows_engine)
        legacy = teacher_targets(legacy_engine, False, data, topk)
        rows = teacher_targets(rows_engine, True, data, topk)

    assert [len(call["ids"]) for call in legacy_calls] == [11 + 7 + 37 + 9 + 23 + 8 + 3 + 14], "the batch at once"
    read = [len(call["ids"]) for call in rows_calls]
    if piece is None:
        assert read == [11 + 7 + 37, 8 + 3 + 14], "each used row on its own"
    else:
        assert sum(read) == 11 + 7 + 37 + 8 + 3 + 14 and max(read) < 2 * piece
    scored = scored_positions(data)
    assert set(rows) == set(legacy) == {"teacher_log_probs", "teacher_topk_log_probs"}
    for key in rows:
        assert rows[key].shape == legacy[key].shape and rows[key].dtype == legacy[key].dtype
        torch.testing.assert_close(rows[key][scored], legacy[key][scored], atol=2e-5, rtol=2e-5)
        assert rows[key][~scored].abs().sum() == 0
        assert rows[key][scored].abs().min() > 0


def test_a_non_unit_temperature_moves_the_row_scorers_targets(single_process_group, cpu_worker, patched_head):
    teacher = tiny_qwen3(1).eval()
    results = []
    for temperature in (1.0, 0.7):
        data = reprompt_batch(temperature=temperature)
        results.append(teacher_targets(engine_of(teacher, patched=True), True, data, student_ids(data)))
    assert not torch.allclose(results[0]["teacher_topk_log_probs"], results[1]["teacher_topk_log_probs"], atol=1e-3)


def test_one_forward_per_used_row_from_its_first_token(single_process_group, cpu_worker, patched_head):
    """The teacher reads the sequence the trainer shipped, token for token, from position 0 and through no
    cache; the kept positions are the ones before the row's distilled tokens."""
    data = reprompt_batch()
    engine = engine_of(tiny_qwen3(1).eval(), patched=True)
    calls = logged(engine)
    teacher_targets(engine, True, data, student_ids(data))

    seqs, positions = data["teacher_input_ids"].unbind(), distilled_positions(data)
    assert calls == [
        dict(
            ids=seqs[i].tolist(),
            positions=list(range(seqs[i].shape[0])),
            keep=(offset + positions[i] - 1).tolist(),
            cache=None,
            scored=True,
            rank_local=False,
        )
        for i, offset in ((0, 11 + 7), (2, 8 + 3))
    ]
    assert calls[0]["keep"][0] == 11 + 7 - 1, "the teacher prompt's last token predicts the first response token"
    assert calls[0]["keep"][-1] == len(calls[0]["ids"]) - 2, "the last response token is only ever a label"


def test_a_long_row_is_read_in_pieces_through_one_cache(single_process_group, cpu_worker, patched_head, monkeypatch):
    """Past two pieces a row is read as a spliced row's base is: from its first token into a fresh cache, then each
    piece continuing it at its own positions. A piece scores the kept positions inside it, its last one included,
    whose label is the next piece's first token; a piece with none only extends the cache."""
    read_in_pieces_of(monkeypatch, 8)
    data = reprompt_batch()
    engine = engine_of(tiny_qwen3(1).eval(), patched=True)
    calls = logged(engine)
    teacher_targets(engine, True, data, student_ids(data))

    seqs, positions = data["teacher_input_ids"].unbind(), distilled_positions(data)
    assert len(calls) == 6 + 3, "55 and 25 tokens, in pieces of 8 to 15"
    row_calls = {0: calls[:6], 2: calls[6:]}
    pieces_ending_kept = 0
    for i, offset in ((0, 11 + 7), (2, 8 + 3)):
        keep = (offset + positions[i] - 1).tolist()
        assert sum((call["ids"] for call in row_calls[i]), []) == seqs[i].tolist(), "the shipped row, once, in order"
        start = 0
        for call in row_calls[i]:
            stop = start + len(call["ids"])
            assert call["positions"] == list(range(start, stop)) and call["cache"] == start
            inside = [k - start for k in keep if start <= k < stop]
            if inside:
                assert (call["keep"], call["scored"]) == (inside, True)
                pieces_ending_kept += inside[-1] == stop - start - 1
            else:
                assert (call["keep"], call["scored"]) == ([0], False)
            start = stop
        assert start == seqs[i].shape[0]
    assert pieces_ending_kept > 0, "a label taken from the next piece"
    assert any(not call["scored"] for call in calls), "a piece of observations only"


def test_a_teacher_row_that_does_not_end_with_its_response_is_refused(single_process_group, cpu_worker):
    for change in ("another token", "a cut end", "no prompt"):
        data = reprompt_batch()
        seqs = list(data["teacher_input_ids"].unbind())
        if change == "another token":
            seqs[2] = seqs[2].clone()
            seqs[2][-3] = (seqs[2][-3] + 1) % VOCAB
        elif change == "a cut end":
            seqs[2] = seqs[2][:-1]
        else:
            seqs[2] = data["responses"].unbind()[2]
        data["teacher_input_ids"] = njt(seqs)
        engine = engine_of(tiny_qwen3(1).eval())
        calls = logged(engine)
        with pytest.raises(
            ValueError, match=r"teacher row 2 \(\d+ tokens\) does not end with its response \(14 tokens\)"
        ):
            teacher_targets(engine, True, data, student_ids(data))
        assert calls == [], change


@pytest.fixture
def counted_collectives(monkeypatch):
    """Count the row scorer's two collectives: the all-reduce of its forward and refusal counts, and the parameter
    gather's entry; ``raise_count_by`` and ``refused_elsewhere`` play another rank."""
    counts = SimpleNamespace(all_reduce=[], gathered=0, raise_count_by=0, refused_elsewhere=0, gathers=False)
    real = dist.all_reduce

    def all_reduce(tensor, op=None, group=None):
        real(tensor, op=op, group=group)
        if tensor.shape == (2,) and tensor.dtype == torch.int64:
            counts.all_reduce.append(tensor.tolist())
            tensor[0] += counts.raise_count_by
            tensor[1] += counts.refused_elsewhere

    @contextmanager
    def fsdp2_gathered(module):
        counts.gathered += 1
        yield counts.gathers

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(sdpo_utils, "fsdp2_gathered", fsdp2_gathered)
    return counts


def test_a_micro_batch_without_used_rows_returns_zeros(single_process_group, cpu_worker, counted_collectives):
    """A rank whose micro-batch holds no supervised row still runs both collectives, and no forward."""
    data = reprompt_batch(rows=ROWS[1:2])
    engine = engine_of(tiny_qwen3(1).eval())
    calls = logged(engine)
    result = teacher_targets(engine, True, data, student_ids(data))
    assert calls == []
    assert (counted_collectives.all_reduce, counted_collectives.gathered) == ([[0, 0]], 1)
    assert result["teacher_log_probs"].shape == (1, 23) and result["teacher_topk_log_probs"].shape == (1, 23, TOPK)
    assert all(value.dtype == torch.float32 and value.abs().sum() == 0 for value in result.values())


def test_a_rank_with_fewer_rows_forwards_stubs(
    single_process_group, cpu_worker, patched_head, monkeypatch, counted_collectives
):
    """Over sharded parameters every forward runs collectives, so a rank makes as many as the rank with the most,
    every piece counted: 2-token forwards that score nothing. With the parameters gathered the forwards are
    rank-local and none is added."""
    counted_collectives.raise_count_by = 2
    data = reprompt_batch()
    engine = engine_of(tiny_qwen3(1).eval(), patched=True)
    calls = logged(engine)
    result = teacher_targets(engine, True, data, student_ids(data))
    assert counted_collectives.all_reduce == [[2, 0]] and counted_collectives.gathered == 1
    stub = data["teacher_input_ids"].unbind()[0][:2].tolist()
    assert [len(call["ids"]) for call in calls] == [11 + 7 + 37, 8 + 3 + 14, 2, 2]
    for call in calls[2:]:
        assert (call["ids"], call["keep"], call["scored"], call["rank_local"]) == (stub, [0], False, False)
    scored = scored_positions(data)
    assert result["teacher_log_probs"][~scored].abs().sum() == 0

    counted_collectives.all_reduce.clear()
    read_in_pieces_of(monkeypatch, 8)
    calls.clear()
    teacher_targets(engine, True, reprompt_batch(), student_ids(data))
    assert counted_collectives.all_reduce == [[6 + 3, 0]] and len(calls) == 6 + 3 + 2

    counted_collectives.gathers = True
    data = reprompt_batch()
    engine = engine_of(tiny_qwen3(1).eval(), patched=True)
    calls = logged(engine)
    gathered = teacher_targets(engine, True, data, student_ids(data))
    assert len(calls) == 6 + 3
    assert all(call["rank_local"] is True for call in calls)
    monkeypatch.undo()
    for key in result:
        torch.testing.assert_close(gathered[key], result[key], atol=2e-5, rtol=2e-5)


def test_a_refused_row_stops_every_rank_at_the_count(single_process_group, cpu_worker, counted_collectives):
    """A rank that refuses a row still joins the count, and a rank whose rows are fine raises there too, before any
    forward or gather."""
    data = reprompt_batch()
    seqs = list(data["teacher_input_ids"].unbind())
    seqs[2] = seqs[2][:-1]
    data["teacher_input_ids"] = njt(seqs)
    engine = engine_of(tiny_qwen3(1).eval())
    calls = logged(engine)
    with pytest.raises(ValueError, match=r"teacher row 2 \(\d+ tokens\) does not end with its response"):
        teacher_targets(engine, True, data, student_ids(data))
    assert counted_collectives.all_reduce == [[1, 1]] and (calls, counted_collectives.gathered) == ([], 0)

    counted_collectives.all_reduce.clear()
    counted_collectives.refused_elsewhere = 1
    with pytest.raises(ValueError, match="a teacher row on another rank does not end with its response"):
        teacher_targets(engine, True, reprompt_batch(), student_ids(data))
    assert counted_collectives.all_reduce == [[2, 0]] and (calls, counted_collectives.gathered) == ([], 0)


# ---- dispatch ---------------------------------------------------------------------------------------------------


class Taken(Exception):
    pass


@pytest.mark.parametrize(
    ("case", "taken"),
    [
        ("spliced meta, flag on", "score_teacher_branches"),
        ("spliced meta, flag off", "score_teacher_branches"),
        ("no meta, flag off", "reconstruct_padded_teacher_from_nested"),
        ("no meta, flag on, all-vocabulary targets", "reconstruct_padded_teacher_from_nested"),
        ("no meta, flag on, trust-region teacher", "reconstruct_padded_teacher_from_nested"),
        ("no meta, flag on", "score_teacher_rows"),
    ],
)
def test_which_rows_take_which_teacher_pass(monkeypatch, case, taken):
    """Spliced meta decides first; without it the rows take the row scorer only under the flag, with top-k
    targets and a plain teacher, and the legacy batch otherwise."""

    def take(name):
        def raise_taken(*args, **kwargs):
            raise Taken(name)

        return raise_taken

    for name in ("score_teacher_branches", "score_teacher_rows", "reconstruct_padded_teacher_from_nested"):
        monkeypatch.setattr(engine_workers, name, take(name))
    data = make_batch() if case.startswith("spliced") else reprompt_batch()
    all_vocab = "all-vocabulary" in case
    engine = engine_of(ToyLM(seed=1), inference_module=ToyLM(seed=2) if "trust-region" in case else None)
    with pytest.raises(Taken) as raised:
        teacher_targets(
            engine, "flag on" in case, data, None if all_vocab else student_ids(data), return_all_logps=all_vocab
        )
    assert str(raised.value) == taken


# ---- student head -----------------------------------------------------------------------------------------------


def student_outputs(data, chunked):
    """The student's forward over ``data`` at the positions its distillation keeps, through the chunked head or
    through logits at those positions."""
    attach_distilled_keep_positions(data)
    if chunked:
        tu.assign_non_tensor(data, chunked_distill_topk=TOPK)
    sdpo_config = SimpleNamespace(distillation_topk=TOPK)

    def processor(student_logits=None, **kwargs):
        if student_logits is not None:
            return _sdpo_logits_processor(student_logits=student_logits, sdpo_config=sdpo_config)
        return torch.tensor(0.0), {}

    engine = engine_of(tiny_qwen3(0).eval(), patched=True, flag=chunked)
    return engine.infer_batch(data, loss_function=processor)["model_output"]


def assert_same_student_outputs(chunked, logits, data):
    keep = data["logits_keep_positions"].unbind()
    for key in ("log_probs", "topk_logps", "topk_indices"):
        for row, (got, want) in enumerate(zip(chunked[key].unbind(), logits[key].unbind(), strict=True)):
            if key == "topk_indices":
                assert torch.equal(got[keep[row]], want[keep[row]])
            else:
                torch.testing.assert_close(got[keep[row]], want[keep[row]], atol=2e-5, rtol=2e-5)
            off = torch.ones(got.shape[0], dtype=torch.bool).index_fill_(0, keep[row], False)
            assert got[off].abs().sum() == 0
    assert chunked["topk_logps"].unbind()[0][keep[0]].abs().min() > 0


def reprompt_batch_with_keep(**kwargs):
    data = reprompt_batch(**kwargs)
    attach_distilled_keep_positions(data)
    return data


def test_the_chunked_student_head_on_one_padded_row(single_process_group, cpu_worker, patched_head):
    """What was refused: the padded layout with keep positions. One row per micro-batch, its scattered kept
    positions in ascending order, gives the reductions the logits at those positions give."""
    outputs = [student_outputs(reprompt_batch(), chunked) for chunked in (True, False)]
    assert_same_student_outputs(*outputs, reprompt_batch_with_keep())


@pytest.mark.parametrize(
    "layout",
    [dict(remove_padding=False), dict(remove_padding=True), dict(remove_padding=True, micro_batch_size=3)],
    ids=["padded", "rmpad", "rmpad, three rows packed"],
)
def test_the_chunked_student_head_honours_the_temperature(single_process_group, cpu_worker, patched_head, layout):
    cold = [student_outputs(reprompt_batch(temperature=0.7, **layout), chunked) for chunked in (True, False)]
    assert_same_student_outputs(*cold, reprompt_batch_with_keep(**layout))
    unit = student_outputs(reprompt_batch(**layout), True)
    assert not torch.allclose(unit["topk_logps"].values(), cold[0]["topk_logps"].values(), atol=1e-3)


def test_the_chunked_student_head_refuses_several_padded_rows(single_process_group, cpu_worker, patched_head):
    data = reprompt_batch(rows=(ROWS[0], ROWS[2], ROWS[0], ROWS[2]), micro_batch_size=2)
    with pytest.raises(NotImplementedError, match="one row per micro-batch"):
        student_outputs(data, True)


def test_the_chunked_student_head_refuses_a_per_sample_temperature(single_process_group, cpu_worker, patched_head):
    data = reprompt_batch(remove_padding=True, micro_batch_size=3)
    data["temperature"] = torch.tensor([1.0, 0.7, 1.0])
    with pytest.raises(AssertionError, match="per sample temperature"):
        student_outputs(data, True)


def test_entropy_and_every_position_log_probs_stay_refused_with_the_chunked_head(
    single_process_group, cpu_worker, patched_head
):
    data = reprompt_batch()
    tu.assign_non_tensor(data, calculate_entropy=True)
    with pytest.raises(NotImplementedError, match="returns reductions, not logits"):
        student_outputs(data, True)
    data = reprompt_batch()
    tu.assign_non_tensor(data, all_label_log_probs=True)
    with pytest.raises(NotImplementedError, match="all_label_log_probs"):
        student_outputs(data, True)


# ---- update -----------------------------------------------------------------------------------------------------


LAYOUTS = {
    "padded": dict(remove_padding=False),
    "rmpad": dict(remove_padding=True),
    "rmpad, three rows a micro-batch": dict(remove_padding=True, micro_batch_size=3),
}


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean", "traj-mean-token-mean"])
def test_the_chunked_update_is_the_legacy_update(
    single_process_group, cpu_worker, patched_head, layout, alpha, loss_agg_mode
):
    """Through the real update_actor, the loss and the backward: the flag changes neither the loss nor any
    parameter's gradient, with both sides on the new passes or only one."""

    def run(student_flag, teacher_flag):
        data = reprompt_batch(loss_agg_mode=loss_agg_mode, **LAYOUTS[layout])
        return update(data, student_flag, teacher_flag, alpha=alpha, loss_agg_mode=loss_agg_mode)

    rows = [11 + 7 + 37, 9 + 23, 8 + 3 + 14]
    legacy_calls = [sum(rows)] if LAYOUTS[layout].get("micro_batch_size") == 3 else rows
    legacy = run(False, False)
    assert legacy[1].norm() > 1e-3
    assert [len(call["ids"]) for call in legacy[2].teacher_calls] == legacy_calls
    assert not {"logits_keep_positions", "chunked_distill_topk"} & set(legacy[2].data.keys()), "every position"
    for student_flag, teacher_flag in ((True, True), (True, False), (False, True)):
        got = run(student_flag, teacher_flag)
        assert_same_update(got, legacy)
        calls = [rows[0], rows[2]] if teacher_flag else legacy_calls
        assert sorted(len(call["ids"]) for call in got[2].teacher_calls) == sorted(calls)
        assert ("logits_keep_positions" in got[2].data.keys()) == student_flag
        assert tu.get_non_tensor_data(got[2].data, "chunked_distill_topk", None) == (TOPK if student_flag else None)


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_the_chunked_update_with_the_teacher_in_pieces_is_the_legacy_update(
    single_process_group, cpu_worker, patched_head, monkeypatch, layout, alpha
):
    def run(flag):
        data = reprompt_batch(loss_agg_mode="seq-mean-token-mean", **LAYOUTS[layout])
        return update(data, flag, alpha=alpha, loss_agg_mode="seq-mean-token-mean")

    legacy = run(False)
    read_in_pieces_of(monkeypatch, 4)
    got = run(True)
    assert_same_update(got, legacy)
    assert len(got[2].teacher_calls) == 55 // 4 + 25 // 4


def test_the_chunked_passes_project_a_chunk_of_positions_at_a_time(
    single_process_group, cpu_worker, patched_head, monkeypatch
):
    """What bounds the memory: under the flag neither model's output head runs over a sequence, and every
    projection onto the vocabulary is at most ``chunked_lm_head_size`` positions, forward and backward."""
    projected, real = [], chunked_topk._chunk_logits

    def chunk_logits(hidden, weight, temperature):
        projected.append(hidden.shape[0])
        return real(hidden, weight, temperature)

    monkeypatch.setattr(chunked_topk, "_chunk_logits", chunk_logits)
    head_calls = []
    hook = torch.nn.modules.module.register_module_forward_hook(
        lambda module, args, output: (
            head_calls.append(tuple(output.shape)) if torch.is_tensor(output) and output.shape[-1] == VOCAB else None
        )
    )
    try:
        update(reprompt_batch(), True)
        assert head_calls == [] and max(projected) == CHUNK
        distilled = sum(int(row.numel()) for row in distilled_positions(reprompt_batch()))
        # the student's forward and backward and the teacher's forward, each over the distilled tokens; plus the
        # one position the unused row keeps, forward and backward
        assert sum(projected) == 3 * distilled + 2
        projected.clear()
        update(reprompt_batch(), False)
        assert projected == [] and (1, 11 + 37, VOCAB) in head_calls and (1, 11 + 7 + 37, VOCAB) in head_calls
    finally:
        hook.remove()


def test_an_all_unused_micro_batch_is_a_finite_zero_loss(single_process_group, cpu_worker, patched_head):
    for remove_padding in (False, True):
        loss, grads, worker = update(reprompt_batch(rows=ROWS[1:2], remove_padding=remove_padding), True)
        assert loss == 0.0 and torch.isfinite(grads).all() and grads.abs().sum() == 0
        assert worker.teacher_calls == []


def test_the_outcome_term_reads_its_positions_on_rows_without_meta(single_process_group, cpu_worker, patched_head):
    """The solved, unused row's generated tokens are kept for the outcome term: its NLL and gradient are the
    legacy pass's, and it is not a no-op."""

    def run(flag, coef):
        data = reprompt_batch(loss_agg_mode="traj-mean-token-mean", outcome=True)
        return update(data, flag, loss_agg_mode="traj-mean-token-mean", success_nll_coef=coef)

    legacy, chunked, without = run(False, 0.3), run(True, 0.3), run(True, 0.0)
    assert_same_update(chunked, legacy)
    assert (chunked[1] - without[1]).norm() > 1e-3
    metrics = {k: v.aggregate() for k, v in chunked[2].actor.outputs["metrics"].items() if hasattr(v, "aggregate")}
    assert metrics["outcome/tokens__sum"] == 23 - 7 and metrics["outcome/rows__sum"] == 1


# ---- from the trainer's build to the loss -----------------------------------------------------------------------

CHAR_VOCAB = 128
TASKS = ["fix the adder", "sort it"]
RESPONSES = ["abc</><user>obs</><assistant>def<tool_call>x</>", "look<tool_call>y</><user>out</><assistant>done"]


def built_batch(source):
    """Two failed attempts and a solved one through ``RepromptTeacher.build`` on the character tokenizer, as the
    update reads them: the students' prompts, and the teacher fields the build shipped."""
    tok = ToyTokenizer()
    raw_prompts = [[{"role": "system", "content": "sys"}, {"role": "user", "content": task}] for task in TASKS]
    raw_prompts.append(raw_prompts[0])
    responses = [char_ids(RESPONSES[0]), char_ids(RESPONSES[1]), char_ids("ghi")]
    masks = [torch.ones(response.shape[0], dtype=torch.int64) for response in responses]
    for mask, text in zip(masks, RESPONSES, strict=False):
        mask[text.index("<user>") : text.index("<assistant>") + len("<assistant>")] = 0
    hints = {"writer_hint": [[[0, "check the carry"]], [[1, "use sorted()"]], []]}.get(source, [[], [], []])
    inputs = TeacherInputs(
        prompts=[char_ids(tok.render(messages, add_generation_prompt=True)) for messages in raw_prompts],
        responses=responses,
        response_mask=masks,
        raw_prompts=raw_prompts,
        uids=["a", "b", "a"],
        seq_scores=[0.0, 0.0, float(source == "sibling solution")],
        feedback=["1 test failed", "wrong order", None] if source == "reward feedback" else [None] * 3,
        extra_fields=[{"turn_hints": row} for row in hints],
        traj_of_row=["t0", "t1", "t2"],
    )
    teacher = RepromptTeacher(
        tok,
        success_reward_threshold=1.0,
        feedback_source="writer_hint" if source == "writer_hint" else "reward",
        remove_thinking_from_demonstration=False,
    )
    built = teacher.build(inputs)
    return teacher, inputs, built


def update_batch(inputs, built):
    rows = range(len(inputs))
    tensor_dict = {
        "input_ids": njt([torch.cat([inputs.prompts[i], inputs.responses[i]]) for i in rows]),
        "position_ids": njt([torch.arange(inputs.prompts[i].shape[0] + inputs.responses[i].shape[0]) for i in rows]),
        "prompts": njt(inputs.prompts),
        "responses": njt(inputs.responses),
        "response_mask": njt(inputs.response_mask),
        "old_log_probs": njt([torch.zeros(response.shape[0]) for response in inputs.responses]),
        "rollout_is_weights": njt([torch.ones(response.shape[0]) for response in inputs.responses]),
        **built.fields,
    }
    non_tensor_dict = {
        "use_remove_padding": False,
        "use_fused_kernels": False,
        "use_dynamic_bsz": False,
        "micro_batch_size_per_gpu": 1,
        "calculate_entropy": False,
        "distillation_use_topk": True,
        "temperature": 1.0,
        "pad_token_id": 0,
        "global_batch_size": len(inputs),
    }
    return tu.get_tensordict(tensor_dict=tensor_dict, non_tensor_dict=non_tensor_dict)


@pytest.mark.parametrize("source", ["reward feedback", "sibling solution", "writer_hint"])
def test_from_the_reprompt_build_to_the_loss(single_process_group, cpu_worker, patched_head, source):
    """Whatever text the teacher is given, the row it ships is the chat template's rendering of the task with
    that text inside the last user message, then the response; the row scorer reads exactly that, and the update
    is the legacy one."""
    teacher, inputs, built = built_batch(source)
    text = {
        "reward feedback": [
            teacher.feedback_template.format(feedback_raw=fb) for fb in ("1 test failed", "wrong order")
        ],
        "sibling solution": [teacher.solution_template.format(successful_previous_attempt="ghi"), None],
        "writer_hint": [teacher.feedback_template.format(feedback_raw=h) for h in ("check the carry", "use sorted()")],
    }[source]
    used = [section is not None for section in text] + [False]
    assert built.fields["self_distillation_mask"].tolist() == [float(u) for u in used]
    for i, section in enumerate(text):
        if section is None:
            continue
        solution, feedback = (section, "") if source == "sibling solution" else ("", section)
        content = teacher.reprompt_template.format(prompt=TASKS[i], solution=solution, feedback=feedback)
        rendered = ToyTokenizer.render(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": content}], add_generation_prompt=True
        )
        shipped = built.fields["teacher_input_ids"][i]
        assert torch.equal(shipped, torch.cat([char_ids(rendered), inputs.responses[i]]))
        reprompt = shipped[: shipped.shape[0] - inputs.responses[i].shape[0]]
        at = len("<system>sys</><user>" + TASKS[i])
        assert inserted_tokens(inputs.prompts[i], reprompt) == (at, len(content) - len(TASKS[i]))
        assert torch.equal(built.fields["loss_mask"][i], inputs.response_mask[i])
    assert built.metrics["self_distillation/reprompt_not_insertion_rows"] == 0.0

    legacy = update(update_batch(inputs, built), False, vocab=CHAR_VOCAB)
    chunked = update(update_batch(inputs, built), True, vocab=CHAR_VOCAB)
    assert legacy[1].norm() > 1e-3
    assert_same_update(chunked, legacy)
    shipped = [
        row.tolist() for row, row_used in zip(built.fields["teacher_input_ids"].unbind(), used, strict=True) if row_used
    ]
    assert [call["ids"] for call in chunked[2].teacher_calls] == shipped


# ---- hybrid model -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("piece", [None, 8], ids=["whole rows", "pieces of 8"])
def test_the_row_scorer_on_a_tiny_gated_delta_net_model(single_process_group, cpu_worker, monkeypatch, piece):
    """The model family of record mixes recurrent (gated delta net) and attention layers: each row read whole or in
    pieces through a cache, which hands the recurrent state on, gives on the chunked head what the model's own full
    logits give for that row alone, on both layouts, and what the legacy batch gives on the padded one. The packed
    legacy batch is left out: on this family it carries the recurrent state from one packed row into the next."""
    if piece is not None:
        read_in_pieces_of(monkeypatch, piece)
    qwen3_5 = pytest.importorskip("transformers.models.qwen3_5")
    config = qwen3_5.Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention"] * 2,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    torch.manual_seed(1)
    teacher = qwen3_5.Qwen3_5ForCausalLM(config).to(torch.float32).eval()
    with torch.no_grad():
        teacher.lm_head.weight.mul_(20.0)

    data = reprompt_batch()
    topk, scored = student_ids(data), scored_positions(data)
    alone = {"teacher_log_probs": torch.zeros(3, 37), "teacher_topk_log_probs": torch.zeros(3, 37, TOPK)}
    with torch.no_grad():
        rows = zip(data["teacher_input_ids"].unbind(), data["responses"].unbind(), strict=True)
        for i, (seq, response) in enumerate(rows):
            n = response.shape[0]
            log_probs = torch.log_softmax(teacher(seq.unsqueeze(0)).logits[0].float(), -1)[-n - 1 : -1]
            alone["teacher_log_probs"][i, :n] = log_probs.gather(-1, response.unsqueeze(-1)).squeeze(-1)
            alone["teacher_topk_log_probs"][i, :n] = log_probs.gather(-1, topk[i, :n])

    with patched_forward(teacher):
        for remove_padding in (False, True):
            data = reprompt_batch(remove_padding=remove_padding)
            engine = engine_of(teacher, patched=True)
            calls = logged(engine)
            got = teacher_targets(engine, True, data, topk)
            assert len(calls) == (2 if piece is None else 6 + 3)
            for key, want in alone.items():
                torch.testing.assert_close(got[key][scored], want[scored], atol=2e-5, rtol=2e-5)
                assert got[key][~scored].abs().sum() == 0
        legacy = teacher_targets(engine_of(teacher, patched=True), False, reprompt_batch(), topk)
        for key, want in alone.items():
            torch.testing.assert_close(legacy[key][scored], want[scored], atol=2e-5, rtol=2e-5)


# ---- turn-hint batches ------------------------------------------------------------------------------------------


def turn_hint_worker(data, flag=False, chunked_teacher=False, fused_student=False, **config):
    """The turn-mode update of ``test_sdpo_turn_mode_update_path_cpu`` through the real ``update_actor``."""
    student = ToyFusedLM(seed=0) if fused_student else ToyLM(seed=0)
    student_engine = make_engine(student, patched_head=fused_student, chunked_flag=flag)
    student_engine.engine_config.forward_only = False
    teacher_engine = make_engine(
        ToyChunkedLM(seed=1) if chunked_teacher else ToyLM(seed=1), patched_head=chunked_teacher
    )
    worker = worker_of(student_engine, teacher_engine, topk=5, **config)
    ActorRolloutRefWorker.update_actor(worker, data)
    return worker, [p.grad for p in student.parameters()]


def padded(data):
    tu.assign_non_tensor(data, use_remove_padding=False)
    return data


TURN_HINT_UPDATES = {
    "hint": lambda: (make_batch(), {}),
    "hint, padded": lambda: (padded(make_batch()), {}),
    "hint, chunked teacher head": lambda: (make_batch(), dict(chunked_teacher=True)),
    "contrast": lambda: (make_batch(contrast="other"), {}),
    "contrast and anchor": lambda: (make_batch(contrast="other", anchor=True), dict(chunked_teacher=True)),
    "un-hinted rows only": lambda: (make_batch(include_hinted=False), {}),
    "outcome": lambda: (
        make_batch(loss_agg_mode="traj-mean-token-mean", outcome=True),
        dict(loss_agg_mode="traj-mean-token-mean", success_nll_coef=0.3),
    ),
    "policy gradient": lambda: (
        with_advantages(make_batch(loss_agg_mode="seq-mean-token-mean"), (-0.5, 1.0), 2.0),
        dict(loss_agg_mode="seq-mean-token-mean", pg_coef=0.5, fused_student=True),
    ),
    "kl": lambda: (
        with_reference(make_batch(loss_agg_mode="traj-mean-token-mean"), -0.5),
        dict(loss_agg_mode="traj-mean-token-mean", kl_loss_coef=0.5, fused_student=True),
    ),
    "policy gradient and kl": lambda: (
        with_reference(with_advantages(make_batch(loss_agg_mode="seq-mean-token-mean"), (-0.5, 1.0), 2.0), -1.0, None),
        dict(loss_agg_mode="seq-mean-token-mean", pg_coef=0.5, kl_loss_coef=0.5, fused_student=True),
    ),
}


@pytest.mark.parametrize("variant", list(TURN_HINT_UPDATES))
def test_turn_hint_batches_never_reach_the_rows_without_meta_code(
    single_process_group, cpu_worker, monkeypatch, variant
):
    """With the flag off, as in every run so far, none of the three new functions is called by a turn-hint
    update, whatever terms it carries."""
    monkeypatch.setattr(engine_workers, "attach_distilled_keep_positions", raising("attach_distilled_keep_positions"))
    monkeypatch.setattr(engine_workers, "score_teacher_rows", raising("score_teacher_rows"))
    monkeypatch.setattr(sdpo_utils, "distilled_positions", raising("distilled_positions"))
    torch.manual_seed(0)
    data, config = TURN_HINT_UPDATES[variant]()
    worker, grads = turn_hint_worker(data, **config)
    assert all(torch.isfinite(g).all() for g in grads)
    assert (sum(g.abs().sum() for g in grads) > 0) == (variant != "un-hinted rows only")
    assert "chunked_distill_topk" not in data.keys()


def test_a_turn_hint_batch_under_the_flag_keeps_its_student_head(
    single_process_group, cpu_worker, patched_head, monkeypatch
):
    """With the flag on a turn-hint batch still takes its own keep positions and the branch scorer, and its student
    head what it gets without rows lacking meta: the padded span-only layout refused, no temperature passed. Rows
    without meta get both. Packed, at unit temperature, the turn-hint update is the logits path's."""
    temperatures, patched = [], Qwen3ForCausalLM.forward

    def recording(self, *args, **kwargs):
        if "distill_topk" in kwargs:
            temperatures.append(kwargs.get("temperature"))
        return patched(self, *args, **kwargs)

    def run(flag, remove_padding=True, temperature=1.0):
        torch.manual_seed(0)
        data = make_batch(loss_agg_mode="traj-mean-token-mean")
        tu.assign_non_tensor(data, use_remove_padding=remove_padding, temperature=temperature)
        return update(data, flag, alpha=0.5, loss_agg_mode="traj-mean-token-mean")

    # undone before the patched head is
    with monkeypatch.context() as recorded:
        recorded.setattr(Qwen3ForCausalLM, "forward", recording)
        with monkeypatch.context() as turn_hint_only:
            turn_hint_only.setattr(engine_workers, "score_teacher_rows", raising("score_teacher_rows"))
            turn_hint_only.setattr(sdpo_utils, "distilled_positions", raising("distilled_positions"))
            logits, chunked = run(False), run(True)
            assert logits[1].norm() > 1e-4
            assert_same_update(chunked, logits)
            assert chunked[2].teacher_calls == logits[2].teacher_calls
            with pytest.raises(NotImplementedError, match="leave use_chunked_lm_head off when logits_keep_positions"):
                run(True, remove_padding=False)
            temperatures.clear()
            run(True, temperature=0.7)
            assert temperatures and all(temperature is None for temperature in temperatures)

        temperatures.clear()
        update(reprompt_batch(remove_padding=True, temperature=0.7), True)
        assert temperatures and all(temperature == pytest.approx(0.7) for temperature in temperatures)


@pytest.mark.parametrize("flag", [False, True], ids=["flag off", "flag on"])
def test_the_teacher_forwards_of_a_turn_hint_batch(single_process_group, cpu_worker, flag):
    """The forwards the branch scorer makes for the hinted and the un-hinted row of the turn-mode batch, written
    out: the base read to the split, the branch off its cache, the stub from scratch. The flag changes none."""
    data = make_batch()
    engine = engine_of(tiny_qwen3(1).eval())
    calls = logged(engine)
    teacher_targets(engine, flag, data, torch.zeros(2, 12, TOPK, dtype=torch.long))
    assert calls == [
        dict(ids=[1, 2, 3, 4, 5], positions=[0, 1, 2, 3, 4], keep=[0], cache=0, scored=False, rank_local=False),
        dict(
            ids=[6, 50, 51, 52, 7, 8, 9, 10, 11],
            positions=[5, 6, 7, 8, 9, 10, 11, 12, 13],
            keep=[3, 4, 5, 6, 7],
            cache=5,
            scored=True,
            rank_local=False,
        ),
        dict(ids=[3, 20], positions=[0, 1], keep=[0], cache=None, scored=True, rank_local=False),
    ]
