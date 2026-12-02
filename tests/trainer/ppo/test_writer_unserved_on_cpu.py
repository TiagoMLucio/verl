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
"""A training step whose hint writer could not serve more than 10% of the failures it reflected stops the run before
the update; a step the writer was never asked about (writer off, past its last step) never stops."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer import main_ppo_sync
from verl.trainer.main_ppo_sync import _raise_if_writer_unserved


def _rows(*outcomes):
    """One trajectory row per outcome: 1 the writer failed, 0 it served, None it was not asked."""
    return [{"timings": {"loop_wall": 1.0}} if o is None else {"timings": {"reflect_failed": float(o)}}
            for o in outcomes]


def test_more_than_a_tenth_unserved_stops_the_step():
    with pytest.raises(RuntimeError, match=r"3 of the 5 failed trajectories it reflected at global_steps=4, more than 10"):
        _raise_if_writer_unserved(_rows(1, 1, 1, 0, 0, None, None), 4)


@pytest.mark.parametrize("failed, served", [(1, 8), (2, 17), (7, 62), (1, 1)])
def test_just_above_a_tenth_unserved_stops_the_step(failed, served):
    with pytest.raises(RuntimeError, match=rf"{failed} of the {failed + served} failed trajectories"):
        _raise_if_writer_unserved(_rows(*[1] * failed, *[0] * served, None), 4)


@pytest.mark.parametrize("failed, served", [(1, 9), (2, 18), (7, 63), (0, 3)])
def test_a_tenth_or_fewer_unserved_keeps_the_step(failed, served):
    _raise_if_writer_unserved(_rows(*[1] * failed, *[0] * served, None), 4)


def test_a_step_the_writer_was_not_asked_about_never_stops():
    _raise_if_writer_unserved(_rows(None, None), 4)
    _raise_if_writer_unserved([{}, {"timings": None}], 4)
    _raise_if_writer_unserved([], 4)


def test_a_condensed_trajectory_counts_once():
    # counted per segment, 3 of 12 failed would stop the step
    rows = [{"segment_index": 0, "timings": {"reflect_failed": 1.0}},
            {"segment_index": 1, "timings": {"reflect_failed": 1.0}},
            {"segment_index": 2, "timings": {"reflect_failed": 1.0}}]
    rows += [{"segment_index": 0, "timings": {"reflect_failed": 0.0}}] * 9
    _raise_if_writer_unserved(rows, 4)


class Built(Exception):
    pass


class Teacher:
    needs_prompts = False

    def __init__(self, phase_outcome=None):
        self.phase_outcome = phase_outcome

    def prepare(self, extra_fields):
        if self.phase_outcome is None:
            return {}
        for ef in extra_fields:
            ef.setdefault("timings", {})["reflect_failed"] = self.phase_outcome
        return {"reflection/requests": float(len(extra_fields))}

    def build(self, inputs):
        raise Built


class TQ:
    def __init__(self, extra_fields):
        response = torch.ones(3, dtype=torch.int64)
        n = len(extra_fields)
        self.data = {
            "responses": torch.nested.nested_tensor([response] * n, layout=torch.jagged),
            "response_mask": torch.nested.nested_tensor([response] * n, layout=torch.jagged),
            "rm_scores": torch.nested.nested_tensor([torch.zeros(3)] * n, layout=torch.jagged),
            "uid": [f"u{i}" for i in range(n)],
            "raw_prompt": [[{"role": "user", "content": "task"}]] * n,
            "extra_fields": extra_fields,
        }
        self.puts = 0

    def kv_batch_get(self, keys, partition_id, select_fields):
        return {k: self.data[k] for k in select_fields}

    def kv_batch_put(self, keys, partition_id, fields):
        self.puts += 1


def _build(monkeypatch, kv, teacher):
    monkeypatch.setattr(main_ppo_sync, "tq", kv)
    trainer = object.__new__(main_ppo_sync.PPOTrainer)
    trainer.global_steps = 12
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"actor": {
        "policy_loss": {"loss_mode": "sdpo"}, "self_distillation": {"include_environment_feedback": False}}}})
    trainer.sdpo_teacher = teacher
    keys = [f"u{i}_0_0" for i in range(len(kv.data["uid"]))]
    trainer._maybe_build_self_distillation_batch(SimpleNamespace(keys=keys, partition_id="train"), {})


def test_the_teacher_build_stops_on_an_unserved_in_loop_writer_before_writing_anything(monkeypatch):
    kv = TQ(_rows(1, 1, 0))
    with pytest.raises(RuntimeError, match="2 of the 3 failed trajectories it reflected at global_steps=12"):
        _build(monkeypatch, kv, Teacher())
    assert kv.puts == 0


def test_the_teacher_build_reads_the_outcomes_the_reflection_phase_wrote(monkeypatch):
    with pytest.raises(RuntimeError, match="2 of the 2 failed trajectories"):
        _build(monkeypatch, TQ(_rows(None, None)), Teacher(phase_outcome=1.0))
    with pytest.raises(Built):
        _build(monkeypatch, TQ(_rows(None, None)), Teacher(phase_outcome=0.0))


def test_a_step_with_the_writer_off_goes_on_to_the_teacher_build(monkeypatch):
    with pytest.raises(Built):
        _build(monkeypatch, TQ(_rows(None, None, None)), Teacher())
