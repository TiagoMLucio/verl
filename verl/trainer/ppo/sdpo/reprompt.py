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
"""The paper's reprompt teacher context: a sibling solution and the environment's feedback
folded into a fresh single-turn prompt. Pure functions over :class:`RepromptContext`; the
``options`` they take is the object carrying the reprompt options (the
:class:`~verl.trainer.ppo.sdpo.reprompt_teacher.RepromptTeacher`), which owns the batch
plumbing."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

__all__ = [
    "RepromptContext",
    "build_reprompt_messages",
    "collect_feedback",
    "extract_prompt_text",
    "feedback_of_trajectories",
    "generated_runs",
    "generated_text",
    "inserted_tokens",
    "insertion_metrics",
    "prompt_feedback_used",
    "remove_thinking_trace",
    "segment_prompt_of",
    "select_solution_row",
    "success_rows_by_uid",
    "supervision_source_metrics",
    "tokenize_reprompt_batch",
    "writer_hint_of_rows",
]


def extract_prompt_text(raw_prompt: list[dict]) -> str:
    """The single-turn user prompt text the reprompt template rebuilds around."""
    if len(raw_prompt) == 0:
        return ""
    content = raw_prompt[-1].get("content", "")
    if not isinstance(content, str):
        raise ValueError("SDPO currently only supports textual single-turn prompts.")
    return content


@dataclass
class RepromptContext:
    """One sample's side of the reprompt: its prompt, the feedback its reward produced and, for
    a condensation segment past the first, the condensed history it was generated from."""

    raw_prompt: list[dict]
    feedback: Optional[str] = None
    segment_prompt: Optional[list[dict]] = None

    @property
    def prompt_text(self) -> str:
        return extract_prompt_text(self.raw_prompt)


def segment_prompt_of(extra_fields: dict) -> Optional[list[dict]]:
    """The condensed history a segment past the first was generated from; None for segment 0."""
    return extra_fields.get("segment_prompt") if extra_fields.get("segment_index", 0) else None


def writer_hint_of_rows(extra_fields: list[dict], traj_of_row: list) -> list[Optional[str]]:
    """The note writer's first hint of each row's trajectory, from whichever of its segments shipped
    ``turn_hints`` (a later segment ships none); None where the trajectory has no hint."""
    hint_of_traj: dict[Any, str] = {}
    for traj, ef in zip(traj_of_row, extra_fields, strict=True):
        hints = sorted(h for h in ef.get("turn_hints") or [] if isinstance(h[1], str) and h[1].strip())
        if hints and traj not in hint_of_traj:
            hint_of_traj[traj] = hints[0][1]
    return [hint_of_traj.get(traj) for traj in traj_of_row]


def feedback_of_trajectories(feedback: list[Optional[str]], traj_of_row: list) -> list[Optional[str]]:
    """Each row's feedback as its trajectory's: the reward reports on a condensed trajectory's last segment."""
    of_traj: dict[Any, str] = {}
    for traj, text in zip(traj_of_row, feedback, strict=True):
        if text is not None:
            of_traj.setdefault(traj, text)
    return [of_traj.get(traj) for traj in traj_of_row]


def collect_feedback(feedback: Any, batch_size: int) -> list[Any]:
    """The reward's per-row environment feedback, kept only where it is non-empty text."""
    feedback_list: list[Any] = [None] * batch_size
    if isinstance(feedback, np.ndarray):
        feedback = feedback.tolist()
    for i in range(min(len(feedback), batch_size)):
        if isinstance(feedback[i], str) and feedback[i].strip():
            feedback_list[i] = feedback[i]
    return feedback_list


def success_rows_by_uid(
    uids: list[Any], seq_scores: list[float], success_reward_threshold: float
) -> dict[Any, list[int]]:
    """Row indices of the successful samples of each UID group, by sequence-level reward."""
    success_by_uid: dict[Any, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        if seq_scores[idx] >= success_reward_threshold:
            success_by_uid[uid].append(idx)
    return success_by_uid


def remove_thinking_trace(text: str) -> str:
    """Remove <think>...</think> sections from a demonstration."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)


def generated_runs(tokenizer, response: torch.Tensor, mask: torch.Tensor, remove_thinking: bool) -> list[str]:
    """A row's generated text: each run of generated tokens (``mask``) decoded without special tokens, so a
    multi-turn response leaves out what the environment returned between its turns. With
    ``remove_thinking`` a run also loses its thinking: its ``<think>`` sections, the text up to a close with no
    opening (the generation prompt holds that tag) and, in a row with such a close, a run that never closes its
    thinking; a run left empty is dropped. A single-turn response is one run."""
    kept = torch.nonzero(mask).flatten()
    breaks = (torch.nonzero(kept[1:] != kept[:-1] + 1).flatten() + 1).tolist()
    texts = [tokenizer.decode(response[run], skip_special_tokens=True) for run in torch.tensor_split(kept, breaks)]
    if not remove_thinking:
        return texts
    texts = [remove_thinking_trace(text) for text in texts]
    opens_inside = any("</think>" in text for text in texts)
    texts = [
        re.sub(r"\A.*?</think>\s*", "", text, count=1, flags=re.DOTALL) if "</think>" in text else text
        for text in texts
        if "</think>" in text or not opens_inside
    ]
    return [text for text in texts if text.strip()]


def generated_text(tokenizer, response: torch.Tensor, mask: torch.Tensor, remove_thinking: bool) -> str:
    """A row's :func:`generated_runs`, joined by newlines."""
    return "\n".join(generated_runs(tokenizer, response, mask, remove_thinking))


def select_solution_row(
    idx: int,
    success_by_uid: dict[Any, list[int]],
    uids: list[Any],
    dont_reprompt_on_self_success: bool = False,
) -> Optional[int]:
    """Row index of the successful demonstration for one sample from its UID group, or None."""
    solution_idxs = success_by_uid[uids[idx]]
    if dont_reprompt_on_self_success:
        solution_idxs = [j for j in solution_idxs if j != idx]
    return solution_idxs[0] if solution_idxs else None


def prompt_feedback_used(
    feedback: Optional[str], has_solution: bool, environment_feedback_only_without_solution: bool = False
) -> bool:
    """Whether this sample's feedback enters the teacher prompt (mirrors the mask)."""
    return feedback is not None and (not environment_feedback_only_without_solution or not has_solution)


def supervision_source_metrics(
    uids: list[Any],
    seq_scores: list[float],
    feedback: list[Optional[str]],
    has_solution: list[bool],
    extra_fields: list[dict],
    traj_of_row: list,
    options,
) -> dict:
    """How many trajectories had a sibling solution (``has_solution``, per row) or feedback to learn
    from. Counted on the first-segment rows so a condensed trajectory counts once."""
    first_seg = [i for i, ef in enumerate(extra_fields) if int(ef.get("segment_index", 0) or 0) == 0]
    n_traces = len(set(traj_of_row))
    success_by_uid = success_rows_by_uid(uids, seq_scores, options.success_reward_threshold)
    unique_uids = set(uids)
    return {
        "self_distillation/success_group_fraction": (
            len([uid for uid in unique_uids if len(success_by_uid[uid]) > 0]) / len(unique_uids)
        ),
        "self_distillation/success_sample_fraction": sum(1 for i in first_seg if has_solution[i]) / n_traces,
        "self_distillation/feedback_available_fraction": (
            sum(1 for i in first_seg if feedback[i] is not None) / n_traces
        ),
        "self_distillation/feedback_used_fraction": (
            sum(
                1
                for i in first_seg
                if prompt_feedback_used(
                    feedback[i], has_solution[i], options.environment_feedback_only_without_solution
                )
            )
            / n_traces
        ),
    }


def build_reprompt_messages(ctx: RepromptContext, solution: Optional[str], options) -> list[dict]:
    """Assemble the teacher's reprompt messages for one sample."""
    has_solution = solution is not None
    use_feedback = prompt_feedback_used(ctx.feedback, has_solution, options.environment_feedback_only_without_solution)

    solution_section = ""
    if has_solution:
        solution_section = options.solution_template.format(successful_previous_attempt=solution)

    feedback_section = ""
    if use_feedback:
        feedback_section = options.feedback_template.format(feedback_raw=ctx.feedback)

    # Per-segment teacher context: a condensation segment (segment_index > 0) was generated
    # from a *condensed history*, not the original task. Build its teacher from that history
    # + an appended augmentation turn, so teacher and student share the same context
    # (differing only by feedback/solution). Segment 0 (and the no-condensation case) keeps
    # the original single-turn reconstruction below.
    if ctx.segment_prompt:
        if not (use_feedback or has_solution):
            return list(ctx.segment_prompt)
        aug_text = options.reprompt_template.format(prompt="", solution=solution_section, feedback=feedback_section)
        return list(ctx.segment_prompt) + [{"role": "user", "content": aug_text}]

    system_messages = ctx.raw_prompt[:-1]
    if use_feedback or has_solution:
        reprompt_text = options.reprompt_template.format(
            prompt=ctx.prompt_text, solution=solution_section, feedback=feedback_section
        )
    else:
        reprompt_text = ctx.prompt_text

    return system_messages + [{"role": "user", "content": reprompt_text}]


def inserted_tokens(prompt: torch.Tensor, reprompt: torch.Tensor) -> Optional[tuple[int, int]]:
    """Where ``reprompt`` is ``prompt`` with tokens inserted at one place, as (position, count); None when it
    is not."""
    p, q = prompt.shape[0], reprompt.shape[0]
    if q < p:
        return None
    same = prompt == reprompt[:p]
    at = p if bool(same.all()) else int(torch.nonzero(~same)[0])
    return (at, q - p) if torch.equal(prompt[at:], reprompt[q - (p - at) :]) else None


def insertion_metrics(
    prompts: list[torch.Tensor], reprompts: list[torch.Tensor], used: list[bool], max_reprompt_len: int
) -> dict:
    """Over the supervised rows: how many reprompts are not the student's prompt with tokens inserted at one
    place (another prompt, a junction the tokenizer merged, a cut rendering), the mean number of tokens inserted
    in the others, and how many reached ``max_reprompt_len``."""
    found = [inserted_tokens(p, q) for p, q, row_used in zip(prompts, reprompts, used, strict=True) if row_used]
    counts = [insertion[1] for insertion in found if insertion is not None]
    capped = [q.shape[0] >= max_reprompt_len for q, row_used in zip(reprompts, used, strict=True) if row_used]
    return {
        "self_distillation/reprompt_not_insertion_rows": float(len(found) - len(counts)),
        "self_distillation/reprompt_inserted_tokens": sum(counts) / max(len(counts), 1),
        "self_distillation/reprompt_capped_rows": float(sum(capped)),
    }


def tokenize_reprompt_batch(
    tokenizer, messages: list[list[dict]], options, apply_chat_template_kwargs=None, tools=None
) -> list[torch.Tensor]:
    """Tokenize the reprompts as left-padded batches capped at ``options.max_reprompt_len``
    (truncated on ``options.reprompt_truncation``) and return each row without its padding.
    ``tools`` holds each row's tool declarations (None: none), rendered as the student's prompt was."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i in range(len(messages)):
        row_tools = tools[i] if tools else None
        groups[json.dumps(row_tools, sort_keys=True) if row_tools else ""].append(i)
    rows: list[Optional[torch.Tensor]] = [None] * len(messages)
    for key, members in groups.items():
        tokenized = _tokenize_group(
            tokenizer,
            [messages[i] for i in members],
            options,
            apply_chat_template_kwargs,
            tools[members[0]] if key else None,
        )
        for i, ids in zip(members, tokenized, strict=True):
            rows[i] = ids
    return rows


def _tokenize_group(tokenizer, messages, options, apply_chat_template_kwargs, tools) -> list[torch.Tensor]:
    if not messages:
        return []
    apply_kwargs = dict(
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
        max_length=options.max_reprompt_len,
        padding=True,
        truncation=True,
        **dict(apply_chat_template_kwargs or {}),
    )
    if tools:
        apply_kwargs["tools"] = tools
    sides = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = options.reprompt_truncation
    try:
        try:
            teacher_prompt = tokenizer.apply_chat_template(messages, continue_final_message=False, **apply_kwargs)
        except TypeError:
            teacher_prompt = tokenizer.apply_chat_template(messages, **apply_kwargs)
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = sides

    if isinstance(teacher_prompt, torch.Tensor):
        input_ids = teacher_prompt
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        attention_mask = (input_ids != pad_token_id).to(dtype=torch.long)
    else:
        input_ids = teacher_prompt["input_ids"]
        attention_mask = teacher_prompt.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return [ids[mask.bool()] for ids, mask in zip(input_ids, attention_mask, strict=True)]
