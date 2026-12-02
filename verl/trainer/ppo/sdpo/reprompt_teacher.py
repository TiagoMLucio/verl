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
"""The paper's reprompt teacher: a fresh prompt carrying the sibling solution and the
environment feedback, followed by the student's own response."""

from collections import defaultdict
from typing import Optional

import torch

from verl.trainer.ppo.sdpo.batch import TeacherBatch, TeacherInputs
from verl.trainer.ppo.sdpo.reprompt import (
    RepromptContext,
    build_reprompt_messages,
    feedback_of_trajectories,
    generated_text,
    insertion_metrics,
    prompt_feedback_used,
    remove_thinking_trace,
    segment_prompt_of,
    success_rows_by_uid,
    supervision_source_metrics,
    tokenize_reprompt_batch,
    writer_hint_of_rows,
)
from verl.trainer.ppo.sdpo.teacher import SDPOTeacher


class RepromptTeacher(SDPOTeacher):
    """Every row is supervised whose group holds a successful sibling or whose reward produced
    feedback: its teacher sequence is the reprompt (left padding stripped) followed by the
    response, and its mask is the whole response. A solution is a successful sibling trajectory's
    generated text, every segment of it; only the trajectories that can be one are decoded.

    The keyword options are ``trainer/config/sdpo_teacher/reprompt.yaml``; their defaults here
    are that file's.
    """

    # only to count the reprompts that are not the student's prompt with tokens inserted
    needs_prompts = True

    def __init__(
        self,
        tokenizer,
        *,
        max_prefix_len: Optional[int] = None,
        apply_chat_template_kwargs=None,
        success_reward_threshold: float,
        max_reprompt_len: int = 10240,
        reprompt_truncation: str = "right",
        dont_reprompt_on_self_success: bool = True,
        remove_thinking_from_demonstration: bool = True,
        reprompt_template: str = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n",
        solution_template: str = "\nCorrect solution:\n\n{successful_previous_attempt}\n\n",
        feedback_template: str = (
            "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}\n\n"
        ),
        environment_feedback_only_without_solution: bool = True,
        feedback_source: str = "reward",
        solution_choice: str = "first",
        reprompt_successes: bool = True,
        chat_template_kwargs: Optional[dict] = None,
    ):
        super().__init__(
            tokenizer,
            max_prefix_len=max_prefix_len,
            apply_chat_template_kwargs=apply_chat_template_kwargs,
            success_reward_threshold=success_reward_threshold,
        )
        if reprompt_truncation not in ("right", "left"):
            raise ValueError(f"reprompt_truncation must be right|left, got {reprompt_truncation!r}")
        if feedback_source not in ("reward", "writer_hint"):
            raise ValueError(f"feedback_source must be reward|writer_hint, got {feedback_source!r}")
        if solution_choice not in ("first", "shortest"):
            raise ValueError(f"solution_choice must be first|shortest, got {solution_choice!r}")
        # empty falls back to the dataset's kwargs, which is what the paper repro renders with
        self.template_kwargs = dict(chat_template_kwargs) if chat_template_kwargs else self.apply_chat_template_kwargs
        self.max_reprompt_len = max_reprompt_len
        self.reprompt_truncation = reprompt_truncation
        self.dont_reprompt_on_self_success = dont_reprompt_on_self_success
        self.remove_thinking_from_demonstration = remove_thinking_from_demonstration
        self.reprompt_template = reprompt_template
        self.solution_template = solution_template
        self.feedback_template = feedback_template
        self.environment_feedback_only_without_solution = environment_feedback_only_without_solution
        self.feedback_source = feedback_source
        self.solution_choice = solution_choice
        self.reprompt_successes = reprompt_successes

    def feedback_of(self, inputs: TeacherInputs) -> list[Optional[str]]:
        if self.feedback_source == "writer_hint":
            return writer_hint_of_rows(inputs.extra_fields, inputs.traj_of_row)
        return feedback_of_trajectories(inputs.feedback, inputs.traj_of_row)

    def solution_text(self, response_ids: torch.Tensor) -> str:
        text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        return remove_thinking_trace(text) if self.remove_thinking_from_demonstration else text

    def trajectory_text(self, segments: list[tuple[torch.Tensor, torch.Tensor]]) -> str:
        """A solution's text from its segments' responses and masks, in order; a project teacher may show its turns
        its own way."""
        return "\n".join(
            generated_text(self.tokenizer, response, mask, self.remove_thinking_from_demonstration)
            for response, mask in segments
        )

    def reprompted(self, inputs: TeacherInputs) -> list[bool]:
        """Whether each row may be reprompted: with ``reprompt_successes`` off, only a failed trajectory's."""
        if self.reprompt_successes:
            return [True] * len(inputs)
        best: dict = defaultdict(lambda: float("-inf"))
        for traj, score in zip(inputs.traj_of_row, inputs.seq_scores, strict=True):
            best[traj] = max(best[traj], score)
        return [best[traj] < self.success_reward_threshold for traj in inputs.traj_of_row]

    def solutions(self, inputs: TeacherInputs, reprompted: list[bool]) -> list[Optional[str]]:
        """Each row's solution: the generated text of a successful trajectory of its group, the first in row
        order or the shortest in tokens as ``solution_choice`` says; None without one."""
        if self.feedback_source == "writer_hint":
            return [None] * len(inputs)
        success_by_uid = success_rows_by_uid(inputs.uids, inputs.seq_scores, self.success_reward_threshold)
        rows_of_traj: dict = defaultdict(list)
        for i, traj in enumerate(inputs.traj_of_row):
            rows_of_traj[traj].append(i)
        texts: dict = {}
        lengths: dict = {}

        def segment(i: int) -> int:
            return int(inputs.extra_fields[i].get("segment_index", 0) or 0)

        def text_of(traj) -> str:
            if traj not in texts:
                texts[traj] = self.trajectory_text(
                    [(inputs.responses[i], inputs.response_mask[i]) for i in sorted(rows_of_traj[traj], key=segment)]
                )
            return texts[traj]

        def length_of(traj) -> int:
            if traj not in lengths:
                lengths[traj] = len(self.tokenizer(text_of(traj), add_special_tokens=False)["input_ids"])
            return lengths[traj]

        solutions: list[Optional[str]] = []
        for i, own in enumerate(inputs.traj_of_row):
            candidates = list(dict.fromkeys(inputs.traj_of_row[j] for j in success_by_uid[inputs.uids[i]]))
            if self.dont_reprompt_on_self_success:
                candidates = [traj for traj in candidates if traj != own]
            if not reprompted[i]:
                solutions.append(None)
                continue
            # a success whose tokens are all masked has no text to show
            shown = (traj for traj in candidates if text_of(traj).strip())
            if self.solution_choice == "shortest":
                chosen = min(shown, key=length_of, default=None)
            else:
                chosen = next(shown, None)
            solutions.append(None if chosen is None else text_of(chosen))
        return solutions

    def build(self, inputs: TeacherInputs) -> TeacherBatch:
        reprompted = self.reprompted(inputs)
        solutions = self.solutions(inputs, reprompted)
        contexts = [
            RepromptContext(
                raw_prompt=raw_prompt,
                feedback=feedback if row_reprompted else None,
                segment_prompt=segment_prompt_of(extra_fields),
            )
            for raw_prompt, feedback, extra_fields, row_reprompted in zip(
                inputs.raw_prompts, self.feedback_of(inputs), inputs.extra_fields, reprompted, strict=True
            )
        ]
        tools = [ef.get("tools_schemas") for ef in inputs.extra_fields]

        def tokenized(rows: list[int]) -> list[torch.Tensor]:
            messages = [build_reprompt_messages(contexts[i], solutions[i], self) for i in rows]
            return tokenize_reprompt_batch(
                self.tokenizer, messages, self, self.template_kwargs, [tools[i] for i in rows]
            )

        prompts = tokenized(list(range(len(inputs))))
        too_long: list[int] = []
        if self.solution_choice == "shortest":
            # a cut reprompt would lose its end: such a row is built as one without a solution
            too_long = [
                i
                for i, prompt in enumerate(prompts)
                if solutions[i] is not None and prompt.shape[0] >= self.max_reprompt_len
            ]
            for i in too_long:
                solutions[i] = None
            for i, prompt in zip(too_long, tokenized(too_long), strict=True):
                prompts[i] = prompt
        reprompt_mask = [
            solution is not None
            or prompt_feedback_used(ctx.feedback, solution is not None, self.environment_feedback_only_without_solution)
            for ctx, solution in zip(contexts, solutions, strict=True)
        ]
        fields = {
            "teacher_input_ids": torch.nested.nested_tensor(
                [torch.cat([prompt, response]) for prompt, response in zip(prompts, inputs.responses, strict=True)],
                layout=torch.jagged,
            ),
            "self_distillation_mask": torch.tensor(reprompt_mask, dtype=torch.float32),
            "loss_mask": torch.nested.nested_tensor(
                [mask * int(used) for mask, used in zip(inputs.response_mask, reprompt_mask, strict=True)],
                layout=torch.jagged,
            ),
        }
        metrics = supervision_source_metrics(
            inputs.uids,
            inputs.seq_scores,
            [ctx.feedback for ctx in contexts],
            [solution is not None for solution in solutions],
            inputs.extra_fields,
            inputs.traj_of_row,
            self,
        )
        metrics["self_distillation/solution_too_long_rows"] = float(len(too_long))
        if inputs.prompts is not None:
            metrics.update(insertion_metrics(inputs.prompts, prompts, reprompt_mask, self.max_reprompt_len))
        return TeacherBatch(fields=fields, metrics=metrics)
