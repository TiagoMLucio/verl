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

import types

import pytest
import torch

import tests.workers.test_sdpo_turn_mode_update_path_cpu as update_path
from tests.workers.test_sdpo_turn_mode_update_path_cpu import (  # noqa: F401  (fixtures)
    _grads,
    cpu_ops,
    make_batch,
    run_update,
    single_process_group,
)
from verl.utils import tensordict_utils as tu
from verl.workers.config.actor import SelfDistillationConfig, sd_decay_weight


def test_the_factor_holds_through_the_start_and_falls_linearly_to_zero_at_the_end():
    factors = {step: sd_decay_weight([10, 20], step) for step in (1, 10, 11, 15, 19, 20, 30)}
    assert factors == pytest.approx({1: 1.0, 10: 1.0, 11: 0.9, 15: 0.5, 19: 0.1, 20: 0.0, 30: 0.0})
    assert sd_decay_weight(None, 50) == 1.0


@pytest.mark.parametrize("decay", [[10], [10, 20, 30], [20, 10], [10, 10], [-1, 5], [1.5, 4], [True, 4]])
def test_a_decay_that_is_not_two_increasing_steps_is_refused(decay):
    with pytest.raises(ValueError, match="sd_decay"):
        SelfDistillationConfig(sd_decay=decay)


def test_a_negative_distillation_weight_is_refused():
    with pytest.raises(ValueError, match="sd_coef"):
        SelfDistillationConfig(sd_coef=-0.5)
    assert SelfDistillationConfig().sd_coef == 1.0


def _update(monkeypatch=None, sd_coef=None, factor=None):
    torch.manual_seed(0)
    data = make_batch()
    if factor is not None:
        tu.assign_non_tensor(data, sd_decay_factor=factor)
    if sd_coef is not None:
        monkeypatch.setattr(update_path, "SimpleNamespace", lambda **kw: types.SimpleNamespace(sd_coef=sd_coef, **kw))
    engine, outputs = run_update(data)
    if sd_coef is not None:
        monkeypatch.setattr(update_path, "SimpleNamespace", types.SimpleNamespace)
    metrics = {k: v.aggregate() for k, v in outputs["metrics"].items() if hasattr(v, "aggregate")}
    return _grads(engine), metrics


def _assert_scaled(grads, base, scale):
    for g, b in zip(grads, base, strict=True):
        torch.testing.assert_close(g, scale * b, atol=1e-7, rtol=1e-5)


def test_the_distillation_gradient_scales_with_the_coefficient_times_the_decay(
    single_process_group, cpu_ops, monkeypatch
):
    base, base_metrics = _update()
    assert sum(g.abs().sum() for g in base) > 1e-4
    assert base_metrics["self_distillation/sd_weight"] == 1.0

    half_decay, metrics = _update(factor=0.5)
    _assert_scaled(half_decay, base, 0.5)
    assert metrics["self_distillation/sd_weight"] == 0.5

    half_coef, metrics = _update(monkeypatch, sd_coef=0.5)
    _assert_scaled(half_coef, base, 0.5)
    assert metrics["self_distillation/sd_weight"] == 0.5

    both, metrics = _update(monkeypatch, sd_coef=0.5, factor=0.4)
    _assert_scaled(both, base, 0.2)
    assert metrics["self_distillation/sd_weight"] == pytest.approx(0.2)

    zero, _ = _update(factor=0.0)
    for z in zero:
        assert z.abs().max() == 0
