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
"""traj-mean-token-mean under condensation: the update batch the trainer hands the worker,
through ``_balance_batch`` -> ``_drop_unsupervised_rows`` -> ``_update_actor`` over an in-memory
TransferQueue, at the production shape (batch 128, mini 128, n 1, dp 4). The drop runs before
the old log-prob pass, so every pass after it sees the kept rows only."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer import main_ppo_sync
from verl.trainer.ppo import padding_utils
from verl.trainer.ppo.sdpo.teacher_meta import DEGENERATE_META

DP, MINI = 4, 128


@dataclass
class KVBatchMeta:
    keys: list
    tags: list
    partition_id: str
    fields: object = None
    extra_info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.keys)

    def reorder(self, indices):
        self.keys = [self.keys[i] for i in indices]
        self.tags = [self.tags[i] for i in indices]


class KV:
    """Per-key sample dicts; get stacks tensor fields (jagged when lengths differ)."""

    def __init__(self):
        self.store = {}

    def kv_batch_get(self, keys, partition_id, select_fields=None):
        rows = [self.store[k] for k in keys]
        out = {}
        for f in select_fields or list(rows[0].keys()):
            vals = [r[f] for r in rows]
            if isinstance(vals[0], torch.Tensor):
                try:
                    out[f] = torch.stack(vals)
                except RuntimeError:
                    out[f] = torch.nested.nested_tensor(vals, layout=torch.jagged)
            else:
                out[f] = vals
        return TensorDict(out, batch_size=len(keys))

    def kv_batch_put(self, keys, partition_id, fields, tags=None):
        for i, k in enumerate(keys):
            self.store.setdefault(k, {})
            for f in fields.keys():
                v = fields[f]
                self.store[k][f] = v[i] if isinstance(v, torch.Tensor | list) else v

    def kv_clear(self, keys, partition_id):
        for k in keys:
            self.store.pop(k, None)


def _row(weight, traj, seq_len, outcome=None):
    outcome_fields = {}
    if outcome is not None:
        outcome_fields = dict(
            outcome_weight=torch.tensor([outcome]), outcome_mask=torch.full((seq_len - 2,), outcome)
        )
    return dict(
        **outcome_fields,
        prompts=torch.tensor([1, 2]),
        responses=torch.arange(3, 3 + seq_len - 2),
        input_ids=torch.arange(1, 1 + seq_len),
        attention_mask=torch.ones(seq_len, dtype=torch.int64),
        position_ids=torch.arange(seq_len),
        response_mask=torch.ones(seq_len - 2, dtype=torch.int64),
        loss_mask=torch.ones(seq_len - 2, dtype=torch.int64),
        rm_scores=torch.zeros(seq_len - 2),
        rollout_log_probs=torch.zeros(seq_len - 2),
        num_turns=1,
        trace_weight=torch.tensor([weight]),
        traj_id=torch.tensor([traj]),
        teacher_input_ids=torch.tensor([1, 2]),
        teacher_seq_meta=torch.tensor(DEGENERATE_META),
        self_distillation_mask=torch.full((seq_len - 2,), weight),
        uid=f"u{traj}",
    )


def _trainer(
    monkeypatch,
    n_tasks,
    n_rows,
    supervised_rows,
    micro=None,
    outcome_rows=None,
    success_nll_coef=0.0,
    use_kl_loss=False,
    loss_agg_mode="traj-mean-token-mean",
    num_mini_batches=None,
):
    """``n_rows - n_tasks`` tasks condensed into two segments; the first ``supervised_rows``
    rows carry weight, and with ``outcome_rows`` every row carries the outcome fields, the next
    ``outcome_rows`` with weight. Returns the trainer, the balanced batch, the captured update calls and the KV."""
    monkeypatch.setattr(main_ppo_sync, "KVBatchMeta", KVBatchMeta)
    monkeypatch.setattr(padding_utils, "KVBatchMeta", KVBatchMeta)
    kv = KV()
    monkeypatch.setattr(main_ppo_sync, "tq", kv)
    monkeypatch.setattr(padding_utils, "tq", kv)

    keys, tags, traj = [], [], []
    condensed = n_rows - n_tasks
    for t in range(n_tasks):
        for s in range(2 if t < condensed else 1):
            keys.append(f"u{t}_0_{s}")
            tags.append({"seq_len": 8 + (t % 5)})
            traj.append(t)
    for i, k in enumerate(keys):
        outcome = None
        if outcome_rows is not None:
            outcome = 1.0 if supervised_rows <= i < supervised_rows + outcome_rows else 0.0
        kv.store[k] = _row(1.0 if i < supervised_rows else 0.0, traj[i], tags[i]["seq_len"], outcome)

    trainer = object.__new__(main_ppo_sync.PPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": MINI,
                    "ppo_num_mini_batches": num_mini_batches,
                    "ppo_micro_batch_size_per_gpu": micro,
                    "ppo_epochs": 1,
                    "drop_unsupervised_rows": True,
                    "loss_agg_mode": loss_agg_mode,
                    "use_kl_loss": use_kl_loss,
                    "policy_loss": {"loss_mode": "sdpo"},
                    "self_distillation": {"full_logit_distillation": False, "success_nll_coef": success_nll_coef},
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "data_loader_seed": 1,
                    "shuffle": True,
                },
                "rollout": {"n": 1, "temperature": 1.0, "log_prob_micro_batch_size_per_gpu": micro},
            },
            "trainer": {"critic_warmup": 0},
        }
    )
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer._refill = None
    trainer.tokenizer = SimpleNamespace(eos_token_id=0)
    trainer._get_dp_size = lambda wg, role: DP
    removed = []
    trainer.replay_buffer = SimpleNamespace(removed=removed, remove=lambda partition_id, keys: removed.extend(keys))
    sent = []
    trainer.actor_rollout_wg = SimpleNamespace(update_actor=lambda b: sent.append(b) or {"metrics": {"mfu": 0.0}})
    batch = trainer._balance_batch(KVBatchMeta(keys=keys, tags=tags, partition_id="train"), metrics={})
    return trainer, batch, sent, kv


def _update(trainer, batch, metrics):
    """step()'s order around the update: drop, (the log-prob and advantage passes), update, clear."""
    update_batch = trainer._select_update_rows(batch, metrics)
    assert trainer._update_actor(update_batch, metrics) is update_batch
    trainer._clear_update_padding(batch, update_batch.keys)
    return update_batch


CASES = [
    # (tasks, rows, supervised rows) -> (rows after balance, mini-batch rows sent, supervised trajectories);
    # one mini-batch per step, so the padding only rounds each up to a multiple of dp
    pytest.param(128, 128, 90, 128, 92, 90, id="no condensation, 90 hinted"),
    pytest.param(128, 150, 100, 152, 100, 78, id="22 condensed, 100 hinted rows"),
    pytest.param(128, 150, 130, 152, 132, 108, id="22 condensed, 130 hinted rows"),
    pytest.param(128, 129, 129, 132, 132, 128, id="1 condensed, all 129 hinted"),
]


@pytest.mark.parametrize("n_tasks, n_rows, supervised_rows, balanced, mini_rows, trajectories", CASES)
def test_traj_mean_update_batch_is_one_mini_batch(
    monkeypatch, n_tasks, n_rows, supervised_rows, balanced, mini_rows, trajectories
):
    trainer, batch, sent, kv = _trainer(monkeypatch, n_tasks, n_rows, supervised_rows)
    assert len(batch) == balanced
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    assert sent == [update_batch]
    assert len(update_batch) == mini_rows
    assert update_batch.extra_info["mini_batch_size"] == mini_rows, "one mini-batch per rank"
    assert update_batch.extra_info["mini_batch_size"] % DP == 0
    assert update_batch.extra_info["global_batch_size"] == trajectories
    # real rows only: the balance's own padding is not a dropped row
    assert metrics["self_distillation/dropped_unsupervised_rows"] == n_rows - supervised_rows
    assert "actor/skipped_update" not in metrics
    # the drop's re-pad rows exist only in the update batch, and fit clears only the batch's keys
    stray = [k for k in update_batch.keys if k not in set(batch.keys)]
    assert len(stray) == mini_rows - supervised_rows
    assert not any(k in kv.store for k in stray)
    assert trainer.replay_buffer.removed == stray


@pytest.mark.parametrize(
    "n_tasks, n_rows",
    [
        pytest.param(128, 128, id="no condensation, nothing hinted"),
        pytest.param(128, 150, id="22 condensed, nothing hinted"),
    ],
)
def test_traj_mean_skips_the_update_without_supervision(monkeypatch, n_tasks, n_rows):
    trainer, batch, sent, _ = _trainer(monkeypatch, n_tasks, n_rows, supervised_rows=0)
    metrics = {}
    assert _update(trainer, batch, metrics) is batch, "nothing to keep: the batch goes through whole"
    assert sent == []
    assert metrics["actor/skipped_update"] == 1.0


@pytest.mark.parametrize("coef, kept", [(0.0, 90), (0.3, 110)])
def test_the_drop_keeps_the_outcome_rows_only_under_the_outcome_term(monkeypatch, coef, kept):
    """90 hinted rows and 20 rows of solved trajectories: the drop keeps the latter only when the outcome
    term reads them, and the distillation rows' trajectory count is the same either way."""
    trainer, batch, sent, _ = _trainer(monkeypatch, 128, 128, 90, outcome_rows=20, success_nll_coef=coef)
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    real = [t for t in update_batch.tags if not t.get("is_padding", False)]
    assert len(real) == kept and len(update_batch) == -(-kept // DP) * DP
    assert metrics["self_distillation/dropped_unsupervised_rows"] == 128 - kept
    assert update_batch.extra_info["global_batch_size"] == 90
    assert update_batch.extra_info.get("outcome_trajectories") == (20 if coef else None)


@pytest.mark.parametrize("coef, trajectories", [(0.0, 90), (0.3, 110)])
def test_the_kl_term_averages_over_every_trajectory_the_update_reads(monkeypatch, coef, trajectories):
    """90 hinted rows and 20 solved: the KL term reads the outcome rows too when the outcome term keeps them."""
    trainer, batch, _, _ = _trainer(monkeypatch, 128, 128, 90, outcome_rows=20, success_nll_coef=coef, use_kl_loss=True)
    update_batch = _update(trainer, batch, {})
    assert update_batch.extra_info["kl_trajectories"] == trajectories
    assert update_batch.extra_info["global_batch_size"] == 90


@pytest.mark.parametrize(
    "supervised_rows, padded",
    [
        pytest.param(90, 96, id="90 hinted"),
        pytest.param(100, 112, id="100 hinted"),
        pytest.param(128, 128, id="all 128 hinted"),
    ],
)
def test_a_fixed_mini_batch_count_splits_whatever_the_drop_keeps(monkeypatch, supervised_rows, padded):
    """seq-mean with four optimizer steps per batch: the kept rows are padded to dp x 4, the worker gets the
    count instead of a size, and each step's seq-mean divides by the rows it holds."""
    trainer, batch, sent, _ = _trainer(
        monkeypatch, 128, 128, supervised_rows, loss_agg_mode="seq-mean-token-mean", num_mini_batches=4
    )
    update_batch = _update(trainer, batch, {})
    assert sent == [update_batch]
    assert len(update_batch) == padded and (len(update_batch) // DP) % 4 == 0
    assert "mini_batch_size" not in update_batch.extra_info
    assert update_batch.extra_info["num_mini_batch"] == 4
    assert update_batch.extra_info["global_batch_size"] == padded // 4


@pytest.mark.parametrize(
    "n_rows, supervised_rows, outcome_rows, padded, distillation_rows, outcome_trajectories",
    [
        pytest.param(128, 90, 20, 112, 23.0, 5.0, id="no condensation, 90 hinted, 20 solved"),
        pytest.param(150, 30, 14, 48, 8.5, 1.75, id="condensed, 30 hinted rows, 14 solved rows of 7 trajectories"),
    ],
)
def test_under_seq_mean_each_term_divides_by_a_step_share_of_its_own(
    monkeypatch, n_rows, supervised_rows, outcome_rows, padded, distillation_rows, outcome_trajectories
):
    """Four optimizer steps per batch with the outcome term: the solved rows join the batch but not the rows the
    distillation term divides by, and the outcome term divides by a quarter of its trajectories."""
    trainer, batch, sent, _ = _trainer(
        monkeypatch,
        128,
        n_rows,
        supervised_rows,
        outcome_rows=outcome_rows,
        success_nll_coef=0.3,
        loss_agg_mode="seq-mean-token-mean",
        num_mini_batches=4,
    )
    update_batch = _update(trainer, batch, {})
    assert sent == [update_batch] and len(update_batch) == padded
    assert update_batch.extra_info["num_mini_batch"] == 4
    assert update_batch.extra_info["global_batch_size"] == pytest.approx(distillation_rows)
    assert update_batch.extra_info["outcome_trajectories"] == pytest.approx(outcome_trajectories)


def test_under_seq_mean_no_outcome_count_ships_without_the_outcome_term(monkeypatch):
    trainer, batch, _, _ = _trainer(
        monkeypatch, 128, 128, 90, outcome_rows=20, loss_agg_mode="seq-mean-token-mean", num_mini_batches=4
    )
    update_batch = _update(trainer, batch, {})
    assert len(update_batch) == 96 and update_batch.extra_info["global_batch_size"] == 24
    assert "outcome_trajectories" not in update_batch.extra_info


def test_no_kl_count_ships_without_the_kl_term(monkeypatch):
    trainer, batch, _, _ = _trainer(monkeypatch, 128, 128, 90)
    assert "kl_trajectories" not in _update(trainer, batch, {}).extra_info


def test_an_outcome_only_batch_steps_under_the_outcome_term(monkeypatch):
    trainer, batch, sent, _ = _trainer(monkeypatch, 128, 128, 0, outcome_rows=20, success_nll_coef=0.3)
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    assert sent == [update_batch] and "actor/skipped_update" not in metrics
    assert update_batch.extra_info["global_batch_size"] == 1
    assert update_batch.extra_info["outcome_trajectories"] == 20


def test_a_padding_row_carries_no_outcome_weight():
    source = _row(0.0, 3, 10, outcome=1.0)
    template, tag = padding_utils.construct_minimal_padding_template(source, {"seq_len": 10}, eos_token_id=0)
    assert template["outcome_weight"].tolist() == [0.0] and template["trace_weight"].tolist() == [0.0]
    assert template["outcome_mask"].tolist() == [0.0] and tag["is_padding"]


def test_dropped_batch_is_length_balanced_across_dp(monkeypatch):
    """After the drop the padding rows are spread by _balance_batch, not stacked on the last rank."""
    trainer, batch, sent, _ = _trainer(monkeypatch, 128, 150, 97)
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    per_rank = len(update_batch) // DP
    padding_per_rank = [
        sum(bool(t.get("is_padding", False)) for t in update_batch.tags[r * per_rank : (r + 1) * per_rank])
        for r in range(DP)
    ]
    assert sum(padding_per_rank) == 3
    assert max(padding_per_rank) == 1
    assert metrics["update_seqlen/balanced_max"] - metrics["update_seqlen/balanced_min"] <= 4


def test_the_multiple_follows_the_micro_batch_size(monkeypatch):
    """Each rank's share has to split into whole micro-batches: dp x micro rows, not the mini-batch."""
    trainer, batch, sent, _ = _trainer(monkeypatch, 128, 150, 100, micro=2)
    assert len(batch) == 152
    update_batch = _update(trainer, batch, {})
    assert len(update_batch) == 104
    assert (len(update_batch) // DP) % 2 == 0


def test_the_passes_after_the_drop_see_the_kept_rows_and_fit_gets_every_row(monkeypatch):
    trainer, balanced, sent, kv = _trainer(monkeypatch, 128, 150, 97)
    real = [(k, t) for k, t in zip(balanced.keys, balanced.tags, strict=True) if not t.get("is_padding")]
    sampled = KVBatchMeta(keys=[k for k, _ in real], tags=[t for _, t in real], partition_id="train")
    monkeypatch.setattr(
        main_ppo_sync, "tu", SimpleNamespace(get_tensordict=lambda d: d, assign_non_tensor_data=lambda *a: None)
    )
    trainer.config.algorithm = {"adv_estimator": "grpo"}
    trainer.use_reference_policy = False
    trainer.async_rollout_manager = SimpleNamespace(generate_sequences=lambda b: None)
    trainer.replay_buffer.sample = lambda partition_id, global_steps: sampled
    trainer.checkpoint_manager = SimpleNamespace(sleep_replicas=lambda: None)
    trainer._abort_if_all_rollouts_failed = lambda b: None
    trainer._maybe_build_self_distillation_batch = lambda b, metrics: None
    passes = []
    trainer._compute_old_log_prob = lambda b, metrics: passes.append(("old_log_prob", len(b))) or b
    trainer._compute_advantage = lambda b, metrics: passes.append(("adv", len(b))) or b

    metrics = {}
    batch = trainer.step({"raw_prompt": [None] * 128}, metrics, timing_raw={})
    (update_batch,) = sent
    assert passes == [("old_log_prob", 100), ("adv", 100)]
    assert len(update_batch) == 100 and trainer._update_keys == set(update_batch.keys)
    # fit computes metrics over the full balanced batch, and the drop's own padding is already gone
    assert len(batch) == 152 and sum(not t.get("is_padding") for t in batch.tags) == 150
    stray = [k for k in update_batch.keys if k not in set(batch.keys)]
    assert len(stray) == 3 and not any(k in kv.store for k in stray)
    assert all(k in kv.store for k in batch.keys)


class ReadyKV(KV):
    """TransferQueue's readiness rule: a field on some of the requested keys but not all is an error."""

    def kv_batch_get(self, keys, partition_id, select_fields=None):
        present = [f for f in select_fields if any(f in self.store[k] for k in keys)]
        if any(not all(f in self.store[k] for k in keys) for f in present):
            raise ValueError("Some fields are not ready in all the requested keys!")
        rows = [self.store[k] for k in keys]
        stack = lambda vals: torch.stack(vals) if vals[0].dim() == 0 else torch.nested.nested_tensor(  # noqa: E731
            vals, layout=torch.jagged
        )
        return TensorDict({f: stack([r[f] for r in rows]) for f in present}, batch_size=len(keys))


def test_metrics_keep_every_row_and_read_advantages_off_the_kept_ones(monkeypatch):
    kv = ReadyKV()
    monkeypatch.setattr(main_ppo_sync, "tq", kv)
    keys = [f"u{i}_0_0" for i in range(4)]
    for i, k in enumerate(keys):
        n = 3 + i
        kv.store[k] = dict(
            prompts=torch.tensor([1, 2]),
            responses=torch.arange(n),
            response_mask=torch.ones(n, dtype=torch.int64),
            rm_scores=torch.tensor([0.0] * (n - 1) + [float(i % 2)]),
            num_turns=torch.tensor(1),
        )
    for k, adv in ((keys[0], 2.0), (keys[1], 4.0)):  # the two rows the drop kept
        n = kv.store[k]["responses"].shape[0]
        kv.store[k].update(advantages=torch.full((n,), adv), returns=torch.full((n,), adv))

    trainer = object.__new__(main_ppo_sync.PPOTrainer)
    trainer.config = OmegaConf.create(
        {"actor_rollout_ref": {"model": {}, "rollout": {"prompt_length": 8, "response_length": 16}}}
    )
    trainer.use_critic = False
    trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: DP)
    trainer._update_keys = set(keys[:2])
    batch = KVBatchMeta(keys=keys, tags=[{} for _ in keys], partition_id="train")
    metrics = {}
    trainer._compute_metrics(batch, metrics, timing_raw={"step": 1.0}, global_steps=1, epoch=0)
    assert metrics["critic/advantages/mean"] == pytest.approx((3 * 2.0 + 4 * 4.0) / 7)
    assert metrics["critic/advantages/min"] == 2.0
    assert metrics["response_length/mean"] == pytest.approx(4.5), "lengths are over every row"
    assert metrics["critic/score/mean"] == pytest.approx(0.5), "scores are over every row"


def _grpo_trainer(monkeypatch, outcome, condensed_every=5, adv_estimator="grpo"):
    """64 tasks x 4 sessions; ``outcome(task, session)`` is the session's final score. Every
    ``condensed_every``-th task's session 1 has an earlier segment scored 0, which must not count."""
    monkeypatch.setattr(main_ppo_sync, "KVBatchMeta", KVBatchMeta)
    monkeypatch.setattr(padding_utils, "KVBatchMeta", KVBatchMeta)
    kv = KV()
    monkeypatch.setattr(main_ppo_sync, "tq", kv)
    monkeypatch.setattr(padding_utils, "tq", kv)

    keys, tags = [], []
    for t in range(64):
        for s in range(4):
            segments = 2 if (t % condensed_every == 0 and s == 1) else 1
            for seg in range(segments):
                key, seq_len = f"u{t}_{s}_{seg}", 8 + (t % 5)
                row = _row(0.0, t, seq_len)
                row["rm_scores"][-1] = float(outcome(t, s)) if seg == segments - 1 else 0.0
                kv.store[key] = row
                keys.append(key)
                tags.append({"seq_len": seq_len})

    trainer = object.__new__(main_ppo_sync.PPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 128,
                    "ppo_micro_batch_size_per_gpu": 1,
                    "ppo_epochs": 1,
                    "drop_unsupervised_rows": True,
                    "loss_agg_mode": "token-mean",
                    "policy_loss": {"loss_mode": "vanilla"},
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "data_loader_seed": 1,
                    "shuffle": True,
                },
                "rollout": {"n": 4, "temperature": 1.0, "log_prob_micro_batch_size_per_gpu": 1},
            },
            "algorithm": {"adv_estimator": adv_estimator},
            "trainer": {"critic_warmup": 0},
        }
    )
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer._refill = None
    trainer.tokenizer = SimpleNamespace(eos_token_id=0)
    trainer._get_dp_size = lambda wg, role: DP
    trainer.replay_buffer = SimpleNamespace(remove=lambda partition_id, keys: None)
    sent = []
    trainer.actor_rollout_wg = SimpleNamespace(update_actor=lambda b: sent.append(b) or {"metrics": {"mfu": 0.0}})
    batch = trainer._balance_batch(KVBatchMeta(keys=keys, tags=tags, partition_id="train"), metrics={})
    return trainer, batch, sent


def _mixed_every_third(t, s):
    # t % 3 == 0: all pass, 1: all fail, 2: only session 0 passes
    return 1 if t % 3 == 0 else 0 if t % 3 == 1 else int(s == 0)


def test_grpo_drop_keeps_only_groups_with_differing_scores(monkeypatch):
    trainer, batch, sent = _grpo_trainer(monkeypatch, _mixed_every_third)
    real = [k for k, t in zip(batch.keys, batch.tags, strict=True) if not t.get("is_padding")]
    assert len(batch) == 512 and len(real) == 256 + 13
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    kept = {k for k, t in zip(update_batch.keys, update_batch.tags, strict=True) if not t.get("is_padding")}
    mixed = {k for k in real if int(k.split("_")[0][1:]) % 3 == 2}
    # every segment of every session of the mixed tasks, and nothing else
    assert kept == mixed and len(mixed) == 21 * 4 + 4
    assert metrics["training/dropped_zero_advantage_rows"] == len(real) - len(mixed)
    # still one optimizer step: the re-balance pads back to the 512-row mini-batch
    assert sent == [update_batch] and len(update_batch) == 512
    assert update_batch.extra_info["mini_batch_size"] == 512


def test_grpo_drop_counts_only_each_session_final_segment(monkeypatch):
    """An all-pass group whose condensed session has an earlier segment scored 0 has zero advantage."""
    trainer, batch, _ = _grpo_trainer(monkeypatch, lambda t, s: 1, condensed_every=1)
    metrics = {}
    assert _update(trainer, batch, metrics) is batch, "nothing varies: the batch goes through whole"
    assert metrics["training/dropped_zero_advantage_rows"] == 256 + 64


def _sd_pg_trainer(monkeypatch, pg_coef, pg_failures=True):
    """The GRPO groups of ``_mixed_every_third`` under the sdpo loss: every failed session carries a hinted turn
    (trace_weight 1), and with ``pg_coef`` the policy-gradient term reads the groups whose scores differ."""
    trainer, _, sent = _grpo_trainer(monkeypatch, _mixed_every_third, condensed_every=10**6)
    kv = main_ppo_sync.tq
    keys = [k for k in kv.store if k.startswith("u")]
    for key in keys:
        row = kv.store[key]
        t, s = (int(x) for x in key[1:].split("_")[:2])
        if not _mixed_every_third(t, s):
            hinted = _row(1.0, row["traj_id"].item(), row["input_ids"].shape[0])
            hinted["rm_scores"] = row["rm_scores"]
            kv.store[key] = hinted
    actor = trainer.config.actor_rollout_ref.actor
    actor.policy_loss.loss_mode = "sdpo"
    actor.loss_agg_mode = "seq-mean-token-mean"
    actor.ppo_num_mini_batches = 4
    actor.self_distillation = {
        "full_logit_distillation": False, "success_nll_coef": 0.0, "pg_coef": pg_coef, "pg_failures": pg_failures
    }
    tags = [{"seq_len": kv.store[k]["input_ids"].shape[0]} for k in keys]
    batch = trainer._balance_batch(KVBatchMeta(keys=keys, tags=tags, partition_id="train"), metrics={})
    return trainer, batch, sent


@pytest.mark.parametrize(
    "pg_coef, pg_failures, kept, padded, distillation_rows, pg_rows",
    [
        pytest.param(0.0, True, 147, 160, 40, None, id="pure SDPO: the hinted failures"),
        pytest.param(
            1.0, True, 168, 176, 38.75, 21.0, id="with the pg term: mixed groups whole + all-fail hinted rows"
        ),
        pytest.param(1.0, False, 168, 176, 38.75, 5.25, id="pg on the passes only: groups still whole, 21 passes"),
    ],
)
def test_the_pg_term_keeps_its_groups_whole_and_counts_its_own_rows(
    monkeypatch, pg_coef, pg_failures, kept, padded, distillation_rows, pg_rows
):
    """21 mixed tasks (one pass, three hinted failures each), 21 all-fail tasks (four hinted failures) and 22
    all-pass tasks: the pg term keeps every session of the mixed tasks, so its advantages see whole groups, and
    divides by a quarter of those 84 rows; the passing sessions it keeps stay out of the distillation's count."""
    trainer, batch, sent = _sd_pg_trainer(monkeypatch, pg_coef, pg_failures)
    metrics = {}
    update_batch = _update(trainer, batch, metrics)
    real = [k for k, t in zip(update_batch.keys, update_batch.tags, strict=True) if not t.get("is_padding")]
    assert len(real) == kept and len(update_batch) == padded
    if pg_coef:
        mixed = {k for k in real if int(k.split("_")[0][1:]) % 3 == 2}
        assert len(mixed) == 84, "every session of every mixed task, the passing one included"
    assert sent == [update_batch] and update_batch.extra_info["num_mini_batch"] == 4
    assert update_batch.extra_info["global_batch_size"] == pytest.approx(distillation_rows)
    assert update_batch.extra_info.get("pg_rows") == (pytest.approx(pg_rows) if pg_rows else None)


@pytest.mark.parametrize(
    "pg_coef, pg_failures, routed",
    [
        pytest.param(1.0, False, True, id="pg on the passes only: failures lose their negative advantage"),
        pytest.param(1.0, True, False, id="pg on every row of a varied group"),
        pytest.param(0.0, True, False, id="pure SDPO"),
    ],
)
def test_advantages_below_the_group_mean_leave_the_pg_term_only_when_routed(monkeypatch, pg_coef, pg_failures, routed):
    trainer, _, _ = _sd_pg_trainer(monkeypatch, pg_coef, pg_failures)
    advantages = torch.tensor([[1.2, 1.2, 0.0], [-0.4, -0.4, -0.4], [0.0, 0.0, 0.0]])
    out = trainer._route_advantages(advantages)
    expected = advantages.clamp(min=0.0) if routed else advantages
    assert torch.equal(out, expected)


def test_sdpo_kl_under_seq_mean_needs_the_pg_term():
    def config(pg_coef):
        return OmegaConf.create({
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {
                "actor": {"use_kl_loss": True, "loss_agg_mode": "seq-mean-token-mean",
                          "self_distillation": {"pg_coef": pg_coef, "teacher_regularization": "ema"}},
                "model": {"use_fused_kernels": True},
            },
        })

    main_ppo_sync.check_sdpo_kl(config(1.0))
    with pytest.raises(ValueError, match="pg_coef"):
        main_ppo_sync.check_sdpo_kl(config(0.0))


def test_grpo_drop_needs_the_grpo_estimator(monkeypatch):
    trainer, batch, _ = _grpo_trainer(monkeypatch, _mixed_every_third, adv_estimator="gae")
    with pytest.raises(ValueError, match="adv_estimator=grpo"):
        trainer._select_update_rows(batch, {})
