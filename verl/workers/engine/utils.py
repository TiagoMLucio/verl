# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import os
import random

import numpy as np
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.device import is_npu_available
from verl.utils.device import manual_seed as device_manual_seed
from verl.utils.device import manual_seed_all as device_manual_seed_all
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import calculate_workload, rearrange_micro_batches, restore_dynamic_batch


def enable_full_determinism(seed: int):
    """
    Helper function for reproducibility in distributed training.
    See https://pytorch.org/docs/stable/notes/randomness.html for details.
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    if is_npu_available:
        # The environment variable required to enable deterministic mode on Ascend NPUs.
        os.environ["HCCL_DETERMINISTIC"] = "true"
        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_manual_seed(seed)
    device_manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # Enable CUDNN deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


def prepare_micro_batches(
    data: TensorDict,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    use_dynamic_bsz_balance=True,
    stagger=None,
    host_token_budget=None,
):
    """
    Prepare micro batches from data.

    ``stagger`` is ``(this dp rank, dp ranks)`` when the ranks' static micro-batches hold a resource in common (the
    host memory of offloaded activations). With ``host_token_budget`` the ranks keep their heaviest-first order and
    move only the micro-batches that would put more tokens than that into one step; without it each rank starts its
    order a turn further in.
    """
    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    sp_size = tu.get_non_tensor_data(data=data, key="sp_size", default=1)

    force_group_size = tu.get_non_tensor_data(data=data, key="force_group_size", default=1)

    if use_dynamic_bsz:
        assert "max_token_len_per_gpu" in data.keys(), "max_token_len_per_gpu must be set when use_dynamic_bsz is True"
        max_token_len_per_gpu = data["max_token_len_per_gpu"]
        max_token_len = max_token_len_per_gpu * sp_size
        micro_batches, batch_idx_list = rearrange_micro_batches(
            data,
            max_token_len=max_token_len,
            dp_group=dp_group,
            num_batches_divided_by=num_batches_divided_by,
            same_micro_num_in_dp=same_micro_num_in_dp,
            min_num_micro_batch=min_num_micro_batch,
            use_dynamic_bsz_balance=use_dynamic_bsz_balance,
            force_group_size=force_group_size,
        )
    else:
        total_data_size = len(data)
        micro_batch_size_per_gpu = data["micro_batch_size_per_gpu"]
        assert total_data_size % (force_group_size * micro_batch_size_per_gpu) == 0, (
            "data size must be divisible by force_group_size * micro_batch_size_per_gpu"
        )
        num_micro_batches = total_data_size // (micro_batch_size_per_gpu * force_group_size)
        if force_group_size == 1 and num_micro_batches > 1:
            # dp ranks run their micro-batches in lockstep, so each runs its rows heaviest first and a step's
            # ranks hold rows of similar cost, as the dynamic path's sort does
            order = calculate_workload(_seq_lens(data).long()).argsort(descending=True, stable=True).tolist()
            batch_idx_list = [
                order[k : k + micro_batch_size_per_gpu] for k in range(0, total_data_size, micro_batch_size_per_gpu)
            ]
            if stagger is not None:
                # aligned, a step holds every rank's heaviest rows at once and their sum is the peak
                rank, ranks = stagger
                slots = None
                if host_token_budget:
                    seq_lens = _seq_lens(data).long()
                    mine = [int(seq_lens[idx].sum()) for idx in batch_idx_list]
                    every = _gather_over_ranks(mine, ranks, dp_group)
                    if len({len(tokens) for tokens in every}) == 1:
                        slots = budgeted_slots(every, host_token_budget)[rank]
                if slots is None:
                    turn = rank * num_micro_batches // ranks
                    slots = [*range(turn, num_micro_batches), *range(turn)]
                batch_idx_list = [batch_idx_list[i] for i in slots]
            micro_batches = [tu.index_select_tensor_dict(data, idx) for idx in batch_idx_list]
        else:
            micro_batches = tu.chunk_tensordict(data, num_micro_batches)
            batch_idx_list = None
    return micro_batches, batch_idx_list


def _gather_over_ranks(mine: list, ranks: int, dp_group) -> list:
    """Every dp rank's list, in rank order."""
    if ranks == 1:
        return [mine]
    every = [None] * ranks
    torch.distributed.all_gather_object(every, mine, group=dp_group)
    return every


def budgeted_slots(tokens: list[list[int]], budget: int) -> list[list[int]]:
    """Which of its micro-batches each rank runs at each step: ``tokens[r][i]`` is rank r's i-th micro-batch, heaviest
    first, and the result's ``[r][k]`` the one it runs at step k. Every rank heaviest first is the fastest lockstep
    order, since a step lasts as long as its longest micro-batch; from there, a step whose sum over the ranks exceeds
    ``budget`` trades one micro-batch with a lighter step of the same rank, the trade that adds the least to the steps'
    longest micro-batches, until it fits or no trade helps."""
    ranks, steps = len(tokens), len(tokens[0])
    slots = [list(range(steps)) for _ in range(ranks)]

    def held(r, k):
        return tokens[r][slots[r][k]]

    sums = [sum(held(r, k) for r in range(ranks)) for k in range(steps)]

    def longest(k, r=None, value=None):
        return max(value if q == r else held(q, k) for q in range(ranks))

    for k in range(steps):
        while sums[k] > budget:
            best = None
            for r in range(ranks):
                x = held(r, k)
                for j in range(steps):
                    y = held(r, j)
                    if j == k or y >= x or sums[j] - y + x > budget:
                        continue
                    cost = longest(k, r, y) + longest(j, r, x) - longest(k) - longest(j)
                    trade = (sums[k] - x + y > budget, cost, sums[k] - x + y, r, j)
                    if best is None or trade < best:
                        best = trade
            if best is None:
                break
            _, _, _, r, j = best
            x, y = held(r, k), held(r, j)
            slots[r][k], slots[r][j] = slots[r][j], slots[r][k]
            sums[k] += y - x
            sums[j] += x - y
    return slots


def _seq_lens(data: TensorDict) -> torch.Tensor:
    input_ids = data["input_ids"]
    if input_ids.is_nested:
        return input_ids.offsets().diff()
    return data["attention_mask"].sum(dim=1)


def postprocess_batch_func(output_lst, indices, data: TensorDict):
    """postprocess the output of a forward_backward_batch.
    output_lst is a list of dict containing outputs for each micro-batch
    reorder entropy and outputs. Return None for other pp ranks
    only on last rank. It should be on every tp rank

    each losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    """

    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    assert pad_mode == DatasetPadMode.NO_PADDING, "postprocess_batch_func only support NO_PADDING pad_mode"

    # losses_reduced is a list of dict containing outputs for each micro-batch
    # reorder entropy and outputs. Return None for other pp ranks
    # only on last rank. It should be on every tp rank

    # losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    # We perform reverse

    model_output = {}
    losses = []
    aggregated_metrics = {}

    # model output
    for o in output_lst:
        if "model_output" in o:
            for key, val in o["model_output"].items():
                if key not in model_output:
                    model_output[key] = []
                model_output[key].append(val)

    # concat results from micro batches
    for key, val in model_output.items():
        if pad_mode == DatasetPadMode.NO_PADDING:
            tensors = [tensor for nt in model_output[key] for tensor in nt.unbind()]
            model_output[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
        else:
            raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        # back to the batch's order, which the micro-batches left (dynamic bsz, or static ones run by workload)
        if indices is not None:
            model_output[key] = restore_dynamic_batch(model_output[key], indices)

    # loss
    for o in output_lst:
        if "loss" in o:
            losses.append(o["loss"])

    # metrics
    for o in output_lst:
        if "metrics" in o:
            metrics = o["metrics"]
            append_to_dict(aggregated_metrics, metrics)

    output = {
        "model_output": model_output,
        "loss": losses,
        "metrics": aggregated_metrics,
    }

    return output
