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

"""Static micro-batches (use_dynamic_bsz=False) run heaviest first, and the outputs come back in batch order."""

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.engine.utils import budgeted_slots, postprocess_batch_func, prepare_micro_batches


def _batch(seq_lens: list[int], micro_batch_size: int, force_group_size: int = 1) -> TensorDict:
    rows = [torch.full((n,), i + 1) for i, n in enumerate(seq_lens)]
    batch = TensorDict(
        {"input_ids": torch.nested.nested_tensor(rows, layout=torch.jagged)}, batch_size=[len(seq_lens)]
    )
    tu.assign_non_tensor_data(batch, "use_dynamic_bsz", False)
    tu.assign_non_tensor_data(batch, "micro_batch_size_per_gpu", micro_batch_size)
    tu.assign_non_tensor_data(batch, "force_group_size", force_group_size)
    return batch


def _row_ids(micro_batches) -> list[list[int]]:
    return [[int(row[0]) - 1 for row in mb["input_ids"].unbind()] for mb in micro_batches]


def test_rows_run_heaviest_first():
    micro_batches, idx = prepare_micro_batches(_batch([5, 30, 10, 20], micro_batch_size=1))
    assert idx == [[1], [3], [2], [0]]
    assert _row_ids(micro_batches) == idx


def test_equal_lengths_keep_batch_order():
    _, idx = prepare_micro_batches(_batch([7, 7, 7], micro_batch_size=1))
    assert idx == [[0], [1], [2]]


def test_larger_micro_batches_group_similar_rows():
    micro_batches, idx = prepare_micro_batches(_batch([5, 30, 10, 20], micro_batch_size=2))
    assert idx == [[1, 3], [2, 0]]
    assert _row_ids(micro_batches) == idx


def test_grouped_rows_keep_their_chunks():
    micro_batches, idx = prepare_micro_batches(_batch([5, 30, 10, 20], micro_batch_size=1, force_group_size=2))
    assert idx is None
    assert _row_ids(micro_batches) == [[0, 1], [2, 3]]


def test_outputs_return_in_batch_order():
    data = _batch([5, 30, 10, 20], micro_batch_size=1)
    micro_batches, idx = prepare_micro_batches(data)
    outputs = [
        {"model_output": {"lens": torch.nested.nested_tensor([mb["input_ids"].values().float()], layout=torch.jagged)}}
        for mb in micro_batches
    ]
    restored = postprocess_batch_func(outputs, idx, data)["model_output"]["lens"]
    assert [int(row[0]) for row in restored.unbind()] == [1, 2, 3, 4]
    assert [row.shape[0] for row in restored.unbind()] == [5, 30, 10, 20]


def test_staggered_ranks_start_a_turn_apart():
    """Aligned, the ranks' heaviest rows meet in one step; a turn apart, every step holds one row of each weight."""
    lens = [10, 40, 20, 30, 15, 35, 25, 5]
    aligned = [prepare_micro_batches(_batch(lens, micro_batch_size=1))[1] for _ in range(4)]
    staggered = [prepare_micro_batches(_batch(lens, micro_batch_size=1), stagger=(rank, 4))[1] for rank in range(4)]
    assert staggered[0] == aligned[0] == [[1], [5], [3], [6], [2], [4], [0], [7]]
    assert staggered[1] == aligned[0][2:] + aligned[0][:2]
    assert staggered[3] == aligned[0][6:] + aligned[0][:6]

    def step_sums(orders):
        return [sum(lens[i] for order in orders for i in order[step]) for step in range(len(lens))]

    assert max(step_sums(aligned)) == 160
    assert max(step_sums(staggered)) == 100
    assert sum(step_sums(staggered)) == sum(step_sums(aligned))


def test_staggered_larger_micro_batches_turn_whole():
    micro_batches, idx = prepare_micro_batches(_batch([5, 30, 10, 20, 25, 15], micro_batch_size=2), stagger=(1, 3))
    assert idx == [[3, 5], [2, 0], [1, 4]]
    assert _row_ids(micro_batches) == idx


def test_staggered_outputs_return_in_batch_order():
    data = _batch([5, 30, 10, 20], micro_batch_size=1)
    micro_batches, idx = prepare_micro_batches(data, stagger=(3, 4))
    assert idx == [[0], [1], [3], [2]]
    outputs = [
        {"model_output": {"lens": torch.nested.nested_tensor([mb["input_ids"].values().float()], layout=torch.jagged)}}
        for mb in micro_batches
    ]
    restored = postprocess_batch_func(outputs, idx, data)["model_output"]["lens"]
    assert [int(row[0]) for row in restored.unbind()] == [1, 2, 3, 4]


def _step_tokens(tokens, slots):
    return [[tokens[r][slots[r][k]] for r in range(len(tokens))] for k in range(len(tokens[0]))]


def test_a_budget_the_aligned_order_meets_moves_nothing():
    tokens = [[90, 40, 10], [80, 30, 20], [70, 50, 5], [60, 20, 15]]
    assert budgeted_slots(tokens, 300) == [[0, 1, 2]] * 4


def test_a_budget_moves_only_the_steps_above_it():
    """The measured shape: every rank's longest rows meet in the first steps and the rest is far below the budget."""
    tokens = [[152, 124, 97, 83, 50, 43, 20, 8], [138, 117, 112, 109, 52, 42, 30, 14],
              [130, 125, 106, 104, 50, 37, 25, 11], [145, 116, 96, 96, 55, 33, 29, 15]]
    aligned = [sum(col) for col in zip(*tokens)]
    assert aligned[0] == 565 and aligned[1] == 482
    slots = budgeted_slots(tokens, 450)
    steps = _step_tokens(tokens, slots)
    assert max(sum(step) for step in steps) <= 450
    assert all(sorted(rank) == list(range(8)) for rank in slots)
    # the steps the budget did not touch keep every rank's own order
    moved = sum(slots[r][k] != k for r in range(4) for k in range(8))
    assert 0 < moved <= 8
    # a step lasts as long as its longest micro-batch: far below a quarter turn's cost
    cost = sum(max(step) for step in steps)
    turned = sum(max(tokens[r][(k + 2 * r) % 8] for r in range(4)) for k in range(8))
    assert sum(max(col) for col in zip(*tokens)) <= cost < turned


def test_a_budget_no_order_meets_is_approached_and_ends():
    tokens = [[100, 100], [100, 100]]
    assert budgeted_slots(tokens, 150) == [[0, 1], [0, 1]]


def test_one_rank_keeps_its_order_under_a_budget():
    micro_batches, idx = prepare_micro_batches(_batch([5, 30, 10, 20], micro_batch_size=1), stagger=(0, 1), host_token_budget=12)
    assert idx == [[1], [3], [2], [0]]
    assert _row_ids(micro_batches) == idx

