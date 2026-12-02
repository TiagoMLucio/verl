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

from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.workers.utils.losses import compute_sdpo_policy_gradient


class _Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def _config():
    return _Config(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, clip_ratio_c=10.0,
                   loss_agg_mode="seq-mean-token-mean", global_batch_info={})


def _batch(advantage_rows):
    torch.manual_seed(0)
    rows, length = len(advantage_rows), 7
    old = -torch.rand(rows, length) * 2
    new = (old + 0.3 * torch.randn(rows, length)).requires_grad_(True)
    adv = torch.tensor(advantage_rows, dtype=torch.float32)[:, None].expand(rows, length).contiguous()
    mask = torch.ones(rows, length)
    mask[1, 5:] = 0
    return old, new, adv, mask


def _vanilla(old, new, adv, mask, rows):
    config = _config()
    config.global_batch_info["global_batch_size"] = rows
    loss, _ = get_policy_loss_fn("vanilla")(old_log_prob=old, log_prob=new, advantages=adv, response_mask=mask.bool(),
                                            loss_agg_mode=config.loss_agg_mode, config=config)
    return loss


def _sd_path(old, new, adv, mask, pg_rows):
    loss, _, _ = compute_sdpo_policy_gradient(log_probs=new, old_log_probs=old, advantages=adv, response_mask=mask,
                                              rollout_is_weights=None, config=_config(), pg_rows=pg_rows)
    return loss


def test_with_every_row_carrying_signal_the_sd_path_is_grpo():
    old, new, adv, mask = _batch([1.2, -0.8, 0.5, -1.1])
    sd, vanilla = _sd_path(old, new, adv, mask, 4), _vanilla(old, new, adv, mask, 4)
    torch.testing.assert_close(sd, vanilla)
    (g_sd,) = torch.autograd.grad(sd, new)
    (g_vanilla,) = torch.autograd.grad(vanilla, new)
    torch.testing.assert_close(g_sd, g_vanilla)


def test_rows_without_signal_change_only_the_denominator():
    old, new, adv, mask = _batch([1.2, -0.8, 0.0, 0.0])
    sd = _sd_path(old, new, adv, mask, 2)
    over_all_rows = _vanilla(old, new, adv, mask, 4)
    assert sd.item() == pytest.approx(2 * over_all_rows.item(), rel=1e-5)
