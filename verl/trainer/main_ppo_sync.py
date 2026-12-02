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
"""
Synchronous PPO trainer with colocated actor and rollout.

Differs from original PPO trainer in main_ppo.py:
1. Use TransferQueue to zero-padding and zero-copy data transfer.
2. Use ReplayBuffer to sample data from TransferQueue.
3. Support different `n` sampling for each prompt.
4. Support multiple outputs for each agent loop.
"""

import asyncio
import itertools
import json
import logging
import math
import os
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pprint import pprint
from typing import Any, Optional

import hydra
import numpy as np
import psutil
import ray
import torch

try:
    import transfer_queue as tq
    from transfer_queue import KVBatchMeta
except ImportError:
    print("Please install TQ by calling `pip install TransferQueue==0.1.6` and try again.")
    from verl.utils.transferqueue_utils import KVBatchMeta, tq

from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import NonTensorData, NonTensorStack, TensorDict
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl.checkpoint_engine import CheckpointEngineManager
from verl.experimental.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
    get_trajectory_info,
)
from verl.experimental.reward_loop import RewardLoopManager
from verl.experimental.teacher_loop import MultiTeacherModelManager
from verl.protocol import DataProto, DataProtoFuture
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    ResourcePoolManager,
    create_colocated_worker_cls,
)
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler, run_ppo
from verl.trainer.ppo import core_algos
from verl.trainer.ppo import sdpo_health_metrics as health
from verl.trainer.ppo.core_algos import agg_loss, finalize_ratio_metrics
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.padding_utils import upsample_batch_to_divisible_size
from verl.trainer.ppo.ray_trainer import apply_kl_penalty, compute_advantage, compute_spec_decode_metrics
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.sdpo import TeacherInputs, make_teacher
from verl.trainer.ppo.sdpo.batch import outcome_fields, trace_weights
from verl.trainer.ppo.sdpo.reprompt import collect_feedback
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_teacher_policy
from verl.utils import hf_processor, hf_tokenizer
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.debug import marked_timer
from verl.utils.debug.metrics import calculate_debug_metrics
from verl.utils.device import auto_set_device
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.ray_utils import auto_await
from verl.utils.rollout_trace import RolloutTraceConfig
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.tensordict_utils import list_of_dict_to_tensordict
from verl.utils.tracking import Tracking, ValidationGenerationsLogger
from verl.workers.config import CriticConfig, DistillationConfig
from verl.workers.config.actor import sd_decay_weight
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, TrainingWorkerConfig
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.utils.losses import value_loss
from verl.workers.utils.padding import response_from_nested, response_to_nested


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


# ======================================= USER SECTION BEGIN =======================================


def compute_advantage_for_multi_trajectories(
    data: DataProto,
    batch_keys: list[str],
    adv_estimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Any = None,
) -> DataProto:
    """Compute GRPO advantages from each session's final output. For non-GRPO
    estimators, such as GAE, are delegated to the original compute_advantage() unchanged.

    For GRPO, only the final output in each ``{uid}_{session_id}`` group participates
    in advantage computation, and the result is broadcast to the other outputs in
    the same session. Sessions whose AgentLoop returns ``None`` simply do not appear
    in ``batch_keys``. Non-GRPO estimators, such as GAE, are delegated to the
    original ``compute_advantage()`` unchanged.
    """
    if adv_estimator != core_algos.AdvantageEstimator.GRPO:
        return compute_advantage(
            data,
            adv_estimator=adv_estimator,
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )

    # final session of each agent loop: {uid}_{session_id} => (index, row_index)
    final_sessions: dict[str, tuple[int, int]] = {}
    row_session_keys = []
    for i, key in enumerate(batch_keys):
        session_key, index = _session_key(key), _parse_key(key)[2]
        row_session_keys.append(session_key)
        if session_key not in final_sessions or final_sessions[session_key][0] < index:
            final_sessions[session_key] = (index, i)

    # final session indices in batch data
    final_indices = []
    session_key_to_local_index = {}
    for session_key, (_, row_index) in final_sessions.items():
        final_indices.append(row_index)
        session_key_to_local_index[session_key] = len(final_indices) - 1
    row_to_local_index = [session_key_to_local_index[session_key] for session_key in row_session_keys]

    # select final sessions from batch data for group relative advantage computation
    final_data = compute_advantage(
        data.select_idxs(final_indices),
        adv_estimator=adv_estimator,
        gamma=gamma,
        lam=lam,
        num_repeat=num_repeat,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        config=config,
    )
    first_nnz_indices = final_data.batch["response_mask"].argmax(dim=1)
    final_scores = final_data.batch["advantages"][torch.arange(len(final_data)), first_nnz_indices]

    # scatter final scores to all rows in batch data
    scores = final_scores[row_to_local_index]
    scores = scores.unsqueeze(-1) * data.batch["response_mask"]

    data.batch["advantages"] = scores
    data.batch["returns"] = scores
    return data


def _parse_key(key: str) -> tuple[str, int, int]:
    """``(uid, session_id, index)`` of a TransferQueue row key ``{uid}_{session_id}_{index}``."""
    uid, session_id, index = key.rsplit("_", 2)
    return uid, int(session_id), int(index)


def _session_key(key: str) -> str:
    """``{uid}_{session_id}``: the trajectory (agent loop session) a row key belongs to."""
    return key.rsplit("_", 1)[0]


def _final_segment_local_indices(keys: list[str]) -> list[int]:
    """Row index of each session's final segment."""
    best: dict[str, tuple[int, int]] = {}
    for row, key in enumerate(keys):
        session_key, index = _session_key(key), _parse_key(key)[2]
        if session_key not in best or best[session_key][0] < index:
            best[session_key] = (index, row)
    return [row for _, row in best.values()]


def _session_scores(keys: list[str], partition_id: str) -> dict[str, float]:
    """Each session's score, its final segment's summed ``rm_scores``, keyed ``{uid}_{session_id}``."""
    final_keys = [keys[i] for i in _final_segment_local_indices(keys)]
    if not final_keys:
        return {}
    scores = tq.kv_batch_get(keys=final_keys, partition_id=partition_id, select_fields=["rm_scores"])["rm_scores"]
    scores = (scores.to_padded_tensor(0.0) if scores.is_nested else scores).reshape(len(final_keys), -1).sum(-1)
    return {_session_key(key): score for key, score in zip(final_keys, scores.tolist(), strict=True)}


def _session_scores_by_uid(keys: list[str], partition_id: str) -> dict[str, list[float]]:
    """Each prompt uid's session scores, a session scoring its final segment's summed ``rm_scores``."""
    by_uid = defaultdict(list)
    for session, score in _session_scores(keys, partition_id).items():
        by_uid[session.rsplit("_", 1)[0]].append(score)
    return by_uid


def _keep_items(items: list[dict]) -> list[dict]:
    """Collate for the refill dataloader: prompts are collated once a dispatch knows how many it takes."""
    return items


#: Exits where the harness, not the policy, ended the rollout.
INFRA_FAILURE_REASONS = frozenset(
    {
        "agent_loop_failed",
        "setup_timeout",
        "terminal_dead",
        "generation_timeout",
        "episode_timeout",
        "build_failed",
        "unknown_error",
    }
)


def _raise_if_all_rollouts_failed(exit_reasons: list, global_steps: int) -> None:
    """A step whose every rollout ended in an infra failure has nothing to learn from: stop the run."""
    if all(reason in INFRA_FAILURE_REASONS for reason in exit_reasons):
        raise RuntimeError(
            f"All rollouts failed at global_steps={global_steps}: "
            f"{dict(Counter(exit_reasons)) or 'no rollout returned'}"
        )


#: The share of a step's reflected failures, in percent, whose writer calls may be lost before the step stops.
WRITER_UNSERVED_MAX_PERCENT = 10


def _raise_if_writer_unserved(extra_fields: list[dict], global_steps: int) -> None:
    """A step whose hint writer could not serve more than WRITER_UNSERVED_MAX_PERCENT of the failures it was asked
    about would train on a partial batch of hints: stop the run before the update. A trajectory the writer was never
    asked about (writer off, past its last step, a success) reports no outcome, so such a step never stops."""
    outcomes = [
        float((ef.get("timings") or {})["reflect_failed"])
        for ef in extra_fields
        if not int(ef.get("segment_index", 0) or 0) and "reflect_failed" in (ef.get("timings") or {})
    ]
    failed = sum(1 for value in outcomes if value > 0)
    # in integers, so exactly the limit passes
    if failed * 100 > WRITER_UNSERVED_MAX_PERCENT * len(outcomes):
        raise RuntimeError(
            f"The hint writer could not serve {failed} of the {len(outcomes)} failed trajectories it reflected at "
            f"global_steps={global_steps}, more than {WRITER_UNSERVED_MAX_PERCENT}%: stopping before the update"
        )


def _json_encode_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _escape_surrogates(value):
    """TransferQueue 0.1.7 cannot decode the pickle it falls back to when msgspec rejects a lone surrogate."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-8", "backslashreplace").decode("utf-8")
        return value
    if isinstance(value, dict):
        return {k: _escape_surrogates(v) for k, v in value.items()}
    if type(value) in (list, tuple) and any(isinstance(v, (str, dict, list, tuple)) for v in value):
        return type(value)(_escape_surrogates(v) for v in value)
    return value


class ReplayBuffer:
    """Replay buffer periodically polls metadata from transfer queue.

    Args:
        poll_interval (float, optional): Poll interval in seconds. Defaults to 1.0.
    """

    liveness_interval = 30.0
    liveness_timeout = 10.0

    def __init__(self, poll_interval: float = 1.0):
        # partition_id => {key: tags}
        self.partitions: dict[str, dict[str, dict]] = defaultdict(dict)
        # partition_id => {uid: the agent loop worker running that prompt}
        self.owners: dict[str, dict[str, Any]] = defaultdict(dict)

        self.poll_interval = poll_interval
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self.poll_thread = threading.Thread(target=self._poll_from_transfer_queue, daemon=True)
        self.poll_thread.start()

    def _poll_from_transfer_queue(self):
        """Periodically poll metadata from transfer queue."""
        try:
            while not self._stop_event.is_set():
                data = tq.kv_list()
                if data is not None:
                    for partition_id, items in data.items():
                        self.add(partition_id, items)
                self._stop_event.wait(self.poll_interval)
        except Exception as e:
            if not self._stop_event.is_set():
                logger.error(f"Error in _poll_from_transfer_queue: {e}")
                os._exit(1)

    def close(self):
        """Stop the background polling thread."""
        if not self.poll_thread.is_alive():
            return
        self._stop_event.set()
        self.poll_thread.join(timeout=self.poll_interval + 1.0)
        if self.poll_thread.is_alive():
            logger.warning("ReplayBuffer poll thread did not stop within timeout")

    def add(self, partition_id: str, items: dict[str, dict]):
        """Add items to the replay buffer.

        Args:
            partition_id (str): Partition of transfer queue, e.g. "train" or "val".
            items (dict[str, dict]): Items to add, e.g. {"key": {"tag": "value"}}.
        """
        with self.lock:
            partition = self.partitions[partition_id]
            for key, tags in items.items():
                if key not in partition:
                    partition[key] = {}
                partition[key].update(tags)

    def remove(self, partition_id: str, keys: list[str]):
        """Remove items from the replay buffer.

        Args:
            partition_id (str): Partition of transfer queue, e.g. "train" or "val".
            keys (list[str]): Keys to remove.
        """
        with self.lock:
            partition = self.partitions[partition_id]
            for key in keys:
                if key in partition:
                    del partition[key]

    def assign(self, partition_id: str, owners: dict[str, Any]):
        """Record which agent loop worker runs each prompt; a refill adds to the step's earlier dispatches."""
        with self.lock:
            self.owners[partition_id].update(owners)

    def _raise_if_a_worker_died(self, partition_id: str, running: list[str], global_steps: int):
        """A killed worker never reports its prompts, so waiting for them would hang the run."""
        owners = self.owners[partition_id]
        workers = {owners[uid] for uid in running if uid in owners}
        pings = {worker.__ray_ready__.remote(): worker for worker in workers}
        if not pings:
            return
        ready, _ = ray.wait(list(pings), num_returns=len(pings), timeout=self.liveness_timeout)
        for ping in ready:
            try:
                ray.get(ping)
            except ray.exceptions.ActorDiedError as e:
                lost = sum(owners.get(uid) == pings[ping] for uid in running)
                raise RuntimeError(
                    f"An agent loop worker died at global_steps={global_steps} with {lost} prompts unfinished; "
                    f"stopping instead of training on a partial batch. Resume from the last checkpoint. Cause: {e}"
                ) from e

    def sample(self, partition_id: str, global_steps: int = None, batch_size: int = None) -> KVBatchMeta:
        """Sample a batch of data from the replay buffer.

        Args:
            partition_id (str): Partition of transfer queue, e.g. "train" or "val".
            global_steps (int, optional): Global training steps. If not None, wait until all prompts of
                this global steps have finished.
            batch_size (int, optional): Batch size. Defaults to None.

        Returns:
            KVBatchMeta: A batch of data.
        """
        assert (global_steps is not None or batch_size) and (not (global_steps is not None and batch_size)), (
            "Either global_steps or batch_size must be specified, but not both."
        )

        last_liveness_check = time.monotonic()
        while True:
            time.sleep(self.poll_interval)
            with self.lock:
                keys, tags, running, failed = [], [], [], []
                partition = self.partitions[partition_id]
                for key, tag in partition.items():
                    if tag.get("global_steps") == global_steps:
                        if tag["status"] == "running":
                            running.append(key)
                        elif tag["status"] == "success":
                            keys.append(key)
                            tags.append(tag)
                        elif tag["status"] == "failure":
                            failed.append(key)
                        else:
                            logger.debug(f"Unknown status {tag['status']} for key {key}")
            if failed:
                raise RuntimeError(
                    f"{len(failed)} prompts failed in the agent loop at global_steps={global_steps} "
                    f"(first: {failed[0]}); stopping instead of training on a partial batch. "
                    "The cause is the 'Error in _run_prompt' traceback in the log."
                )
            if not running:
                return KVBatchMeta(partition_id=partition_id, keys=keys, tags=tags)
            if time.monotonic() - last_liveness_check >= self.liveness_interval:
                self._raise_if_a_worker_died(partition_id, running, global_steps)
                last_liveness_check = time.monotonic()

    def sample_varied_groups(
        self, partition_id: str, global_steps: int, num_groups: int, refill_fn, max_prompts: int = 0,
        keep_all_fail: bool = False,
    ) -> tuple[KVBatchMeta, KVBatchMeta, dict]:
        """Sample ``num_groups`` prompt groups whose sessions end on different scores, refilling the others.

        A finished group whose sessions all share one score has zero GRPO advantage. It is set aside and
        earns two refill prompts, which ``refill_fn(count)`` dispatches (returning how many it sent) while
        other groups still run, with at most ``num_groups`` prompts in flight. Once enough varied groups
        finished, dispatch stops and the groups still running are awaited. Varied groups are kept in dispatch
        order; set-aside groups fill a shortfall left when ``max_prompts`` (non-positive: no limit) or the
        prompt source runs out. With ``keep_all_fail`` the groups whose sessions all score zero are kept too, for a
        term other than the advantages' (the distillation), and fill no shortfall.

        Returns:
            The kept rows, the rows of every other group of the step, and the refill metrics.
        """
        judged: dict[str, list[float]] = {}
        credit, dispatched, exhausted, draining = 0, None, False, False
        last_liveness_check = time.monotonic()
        while True:
            time.sleep(self.poll_interval)
            with self.lock:
                order, running, finished, failed = [], [], [], []
                rows, row_tags = defaultdict(list), {}
                for key, tag in self.partitions[partition_id].items():
                    if tag.get("global_steps") != global_steps:
                        continue
                    if tag["status"] == "success":
                        rows[_parse_key(key)[0]].append(key)
                        row_tags[key] = tag
                        continue
                    order.append(key)
                    if tag["status"] == "running":
                        running.append(key)
                    elif tag["status"] == "finished":
                        finished.append(key)
                    elif tag["status"] == "failure":
                        failed.append(key)
            if failed:
                raise RuntimeError(
                    f"{len(failed)} prompts failed in the agent loop at global_steps={global_steps} "
                    f"(first: {failed[0]}); stopping instead of training on a partial batch. "
                    "The cause is the 'Error in _run_prompt' traceback in the log."
                )
            if dispatched is None:
                dispatched = len(order)

            new = [uid for uid in finished if uid not in judged]
            if new:
                scores = _session_scores_by_uid([key for uid in new for key in rows[uid]], partition_id)
                for uid in new:
                    judged[uid] = scores.get(uid, [])
                    if not draining and not _varied(judged[uid]):
                        credit += 2
            varied = [uid for uid in order if uid in judged and _varied(judged[uid])]
            if len(varied) >= num_groups:
                draining, credit = True, 0

            if not draining and not exhausted and credit > 0:
                room = num_groups - len(running)
                if max_prompts > 0:
                    room = min(room, max_prompts - dispatched)
                    exhausted = max_prompts <= dispatched
                count = min(credit, room)
                if count > 0:
                    sent = refill_fn(count)
                    credit -= count
                    dispatched += sent
                    exhausted = exhausted or sent < count
                    continue
            if running:
                if time.monotonic() - last_liveness_check >= self.liveness_interval:
                    self._raise_if_a_worker_died(partition_id, running, global_steps)
                    last_liveness_check = time.monotonic()
                continue
            if not draining and not exhausted:
                continue

            keep = varied[:num_groups]
            all_fail = [uid for uid in order if uid in judged and judged[uid] and max(judged[uid]) <= 0]
            if keep_all_fail:
                keep += all_fail
            elif len(keep) < num_groups:
                keep += [uid for uid in order if uid in judged and not _varied(judged[uid])][: num_groups - len(keep)]
            kept = set(keep)
            kept_keys = [key for uid in keep for key in rows[uid]]
            dropped_keys = [key for uid in order if uid not in kept for key in rows[uid]]
            unvaried = [scores for scores in judged.values() if not _varied(scores)]
            session_scores = [score for scores in judged.values() for score in scores]
            metrics = {
                "training/refill/dispatched_prompts": dispatched,
                "training/refill/varied_groups": len(varied),
                "training/refill/all_pass_groups": sum(bool(s) and s[0] > 0 for s in unvaried),
                "training/refill/all_fail_groups": sum(not s or s[0] <= 0 for s in unvaried),
                "training/refill/surplus_varied_groups": max(0, len(varied) - num_groups),
                "training/refill/no_signal_groups_kept": max(0, num_groups - len(varied)) if not keep_all_fail else 0,
                "training/refill/all_fail_groups_kept": len(all_fail) if keep_all_fail else 0,
                "training/refill/score_mean": float(np.mean(session_scores)) if session_scores else 0.0,
            }
            return (
                KVBatchMeta(partition_id=partition_id, keys=kept_keys, tags=[row_tags[k] for k in kept_keys]),
                KVBatchMeta(partition_id=partition_id, keys=dropped_keys, tags=[row_tags[k] for k in dropped_keys]),
                metrics,
            )


def _varied(scores: list[float]) -> bool:
    """Whether a group's sessions end on different scores, i.e. it carries a GRPO advantage."""
    return len(scores) > 1 and max(scores) > min(scores)


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        from verl.utils.debug_breakpoints import should_break
        if should_break("agent_loop"): breakpoint()

        validate = batch["validate"] if "validate" in batch else False
        batch.pop("validate", None)
        untraced = batch["untraced"] if "untraced" in batch else False
        batch.pop("untraced", None)
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        trajectory_info = await get_trajectory_info(batch["global_steps"], batch["index"], validate)

        # Select which samples to trace this step (mirrors AgentLoopWorker.generate_sequences):
        # trace up to max_samples_per_step_per_worker unique samples per worker (None traces all).
        raw_index = batch["index"]
        index = list(raw_index.tolist()) if hasattr(raw_index, "tolist") else list(raw_index)
        max_samples_per_worker = RolloutTraceConfig.get_instance().max_samples_per_step_per_worker
        unique_indices = list(set(index))
        if untraced:
            traced_indices = set()
        elif max_samples_per_worker is not None and max_samples_per_worker < len(unique_indices):
            selected_samples = set(np.random.choice(unique_indices, max_samples_per_worker, replace=False).tolist())
            traced_indices = {i for i in range(len(batch)) if index[i] in selected_samples}
        else:
            traced_indices = set(range(len(batch)))

        # create background tasks for each sample in the batch
        for i in range(len(batch)):
            trace_this_sample = i in traced_indices
            prompt = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    prompt[k] = v[i]
                elif isinstance(v, NonTensorStack):
                    prompt[k] = v[i].data
                elif isinstance(v, NonTensorData):
                    prompt[k] = v.data
                else:
                    logger.exception(f"Unsupported type {type(v)} for key {k}")

            # “fire-and-forget” background tasks
            task = asyncio.create_task(
                self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i], trace=trace_this_sample)
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        """Spawn multiple agent loops in parallel according to rollout.n or rollout.val_kwargs.n."""
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        try:
            # NOTE: user can dynamically adjust n for each sample here, e.g according to task difficulty.
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)

            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)

            tasks = []
            for i in range(n):
                task = asyncio.create_task(
                    self._run_agent_loop(
                        run_sampling_params,
                        trajectory=trajectory,
                        trace=trace,
                        session_id=i,
                        validate=trajectory["validate"],
                        **prompt,
                    )
                )
                tasks.append(task)
            await asyncio.gather(*tasks)
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "finished"})
        except Exception as e:
            logger.exception(f"Error in _run_prompt: {e}")
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})

    async def _agent_loop_postprocess(
        self, output: AgentLoopOutput | list[AgentLoopOutput], validate, **kwargs
    ) -> None:
        """Put agent loop outputs into TransferQueue."""
        from verl.utils.debug_breakpoints import should_break
        if should_break("postprocess"): breakpoint()
        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            logger.warning(f"Empty output for prompt {uid}_{session_id}")
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        # TODO: Support output:list[AgentLoopOutput]
        await self._compute_teacher_logprobs(
            final_output,
            prompt_ids=final_output.prompt_ids,
            response_ids=final_output.response_ids,
            validate=validate,
            sample_kwargs=kwargs,
        )

        if final_output.reward_score is not None:
            final_reward_extra_info = final_output.extra_fields.get("reward_extra_info")
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                if final_reward_extra_info is not None:
                    output.extra_fields["reward_extra_info"] = final_reward_extra_info

        # NOTE: agent loop may has multiple outputs, put each output into TransferQueue.
        # key format: {uid}_{session_id}_{index}
        # - uid: raw prompt uid from dataset
        # - session_id: session id for rollout.n sampling
        # - index: index of agent loop output
        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

            keys.append(f"{uid}_{session_id}_{i}")
            field = output.as_dict()
            field.update(kwargs)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            field = {k: _escape_surrogates(v) for k, v in field.items()}
            # TODO: uniform response_mask and loss_mask
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tags.append(
                {
                    "global_steps": kwargs["global_steps"],
                    "status": "success",
                    "prompt_len": prompt_len,
                    "response_len": response_len,
                    "seq_len": prompt_len + response_len,
                }
            )

        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )


class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, replay_buffer: ReplayBuffer, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ
        super().__init__(*args, **kwargs)
        self.replay_buffer = replay_buffer
        self._next_worker = 0

    @classmethod
    @auto_await
    async def create(
        cls,
        *args,
        replay_buffer: ReplayBuffer = None,
        **kwargs,
    ):
        """Create agent loop manager."""
        instance = cls(
            *args,
            **kwargs,
            replay_buffer=replay_buffer,
        )
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts: TensorDict) -> None:
        """
        Dispatch input batch to agent loop workers without blocking. Workers should put agent loop outputs
        into TransferQueue once an agent loop finished.

        Args:
            prompts (TensorDict): Input batch from train or validation dataset.
        """
        # mark prompts as pending in replay buffer
        global_steps = prompts["global_steps"]
        partition_id = "train" if "validate" not in prompts else "val"
        items = {uid: {"global_steps": global_steps, "status": "running"} for uid in prompts["uid"]}
        self.replay_buffer.add(partition_id, items)

        chunkes = prompts.chunk(len(self.agent_loop_workers))
        # a refill sends a prompt or two: rotate the first worker so they do not all land on one
        start = self._next_worker % len(self.agent_loop_workers)
        workers = self.agent_loop_workers[start:] + self.agent_loop_workers[:start]
        dispatch = list(zip(workers, chunkes, strict=False))
        self._next_worker = start + len(dispatch)
        self.replay_buffer.assign(partition_id, {uid: worker for worker, chunk in dispatch for uid in chunk["uid"]})
        ray.get([worker.generate_sequences.remote(chunk) for worker, chunk in dispatch])


# ======================================= USER SECTION END =======================================


class PPOTrainer:
    """PPO Trainer with TransferQueue and ReplayBuffer.

    Args:
        config: DictConfig from yaml config file.
        role_worker_mapping: dict[Role, WorkerType]
        resource_pool_manager: ResourcePoolManager
    """

    def __init__(
        self,
        config: DictConfig,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
    ):
        self.config = config
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_critic = need_critic(self.config)
        self.use_reference_policy = need_reference_policy(self.config)
        self.use_teacher_policy = need_teacher_policy(self.config)
        self.replay_buffer = ReplayBuffer()
        self._sdpo_span_rows = []
        self._update_keys = None
        self._refill = self._refill_settings()
        self._refill_dropped = None
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self._init_tokenizer()
        self._init_dataloader()
        self._init_dump_executor()

    def _refill_settings(self) -> Optional[dict]:
        """``algorithm.filter_groups``: a step sends ``data.gen_batch_size`` prompts and keeps
        ``data.train_batch_size`` groups, those whose sessions end on different scores first, replacing the others
        while the step generates (DAPO's dynamic sampling) up to ``max_num_gen_batches`` batches of prompts;
        None when it is off."""
        filter_groups = self.config.algorithm.get("filter_groups", None)
        if filter_groups is None or not filter_groups.get("enable", False):
            return None
        if self.config.algorithm.adv_estimator != core_algos.AdvantageEstimator.GRPO:
            raise ValueError("algorithm.filter_groups needs algorithm.adv_estimator=grpo")
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        if loss_mode == "sdpo" and not self._pg_term_on():
            raise ValueError("algorithm.filter_groups under the sdpo loss needs its policy-gradient term (pg_coef > 0)")
        if filter_groups.get("metric", None) != "reward":
            raise ValueError("algorithm.filter_groups.metric must be 'reward': a session's final rm_scores")
        kept = self.config.data.train_batch_size
        sent = self.config.data.get("gen_batch_size", kept)
        if sent < kept:
            raise ValueError(f"data.gen_batch_size={sent} sends fewer prompts than the {kept} groups a step keeps")
        return {"max_num_gen_batches": filter_groups.get("max_num_gen_batches", 0)}

    def _init_tokenizer(self):
        """Initialize tokenizer."""
        # Download the checkpoint from HDFS to the local machine.
        # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
        local_path = copy_to_local(
            self.config.actor_rollout_ref.model.path, use_shm=self.config.actor_rollout_ref.model.get("use_shm", False)
        )
        trust_remote_code = self.config.data.get("trust_remote_code", False)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        self_distillation_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        if loss_mode == "sdpo" and self_distillation_cfg is not None:
            self.sdpo_teacher = make_teacher(
                self_distillation_cfg,
                self.tokenizer,
                max_prefix_len=self.config.data.max_prompt_length,
                apply_chat_template_kwargs=self.config.data.get("apply_chat_template_kwargs", {}),
            )
        # Used for multimodal LLM, could be None
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

    def _init_dataloader(self):
        """Initialize train and validate dataloader."""
        self.train_dataset = create_rl_dataset(
            self.config.data.train_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            is_train=True,
            max_samples=self.config.data.get("train_max_samples", -1),
        )
        self.val_dataset = create_rl_dataset(
            self.config.data.val_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            is_train=False,
            max_samples=self.config.data.get("val_max_samples", -1),
        )

        self._step_prompts = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)
        # refills take single prompts, so the dataloader's saved position counts exactly what was sent
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=1 if self._refill else self._step_prompts,
            num_workers=self.config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=_keep_items if self._refill else collate_fn,
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
        )
        if self._refill:
            self._steps_per_epoch = len(self.train_dataset) // self._step_prompts
        else:
            self._steps_per_epoch = len(self.train_dataloader)
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=self.config.data.val_batch_size or len(self.val_dataset),
            num_workers=self.config.data["dataloader_num_workers"],
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )
        logger.info(
            f"train and validate dataloader initialized, train dataset size: "
            f"{len(self.train_dataset)}, val dataset size: {len(self.val_dataset)}"
        )

        # adjust total_training_steps
        total_training_steps = self._steps_per_epoch * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        logger.info(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            logger.warning(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        from verl.utils.debug_breakpoints import should_break
        if should_break("init_workers"): breakpoint()

        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # 1. define actor and rollout class
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            distillation_config=self.config.get("distillation"),
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls

        # 2. define critic class
        if self.use_critic:
            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)
            critic_cfg.engine.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            critic_cfg.engine.max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            worker_cfg = TrainingWorkerConfig(
                model_type="value_model",
                model_config=critic_cfg.model_config,
                engine_config=critic_cfg.engine,
                optimizer_config=critic_cfg.optim,
                checkpoint_config=critic_cfg.checkpoint,
            )
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=worker_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # 3. create worker group for actor rollout and critic
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.config.trainer.device
        logger.info(f"worker group kwargs: {wg_kwargs}")

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = RayWorkerGroup(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            logger.info(f"create worker group {spawn_wg.keys()}")

        # 5. initialize critic model engine
        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.reset()
            value_loss_ = partial(value_loss, config=critic_cfg)
            self.critic_wg.set_loss_fn(value_loss_)
            logger.info("critic model engine initialized")

        # 6. initialize actor and ref model engine
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()
        logger.info("actor and ref model engine initialized")

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = self.config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = self.config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or self.config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        if self.use_reference_policy:
            self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # 7. initialize reward loop manager
        resource_pool = (
            self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            if self.config.reward.reward_model.enable
            else None
        )
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )
        if self.reward_loop_manager.reward_loop_worker_handles is None:
            raise NotImplementedError(
                "the sync trainer scores rollouts in the reward loop only: a colocated reward model "
                "needs reward.reward_model.enable_resource_pool=true"
            )
        logger.info("reward loop manager initialized")

        # 8. initialize teacher loop manager
        if self.use_teacher_policy:
            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = MultiTeacherModelManager(
                config=self.config,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.teacher_model_manager = None
            self.distillation_config = None

        # 9. initialize agent loop manager
        self.llm_server_manager = LLMServerManager.create(
            config=self.config, worker_group=self.actor_rollout_wg, rollout_resource_pool=actor_rollout_resource_pool
        )

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            agent_loop_manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            agent_loop_manager_cls = AgentLoopManagerTQ
        self.async_rollout_manager = agent_loop_manager_cls.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(),
            teacher_client=self.teacher_model_manager.get_client() if self.use_teacher_policy else None,
            reward_loop_worker_handles=self.reward_loop_manager.reward_loop_workers,
            replay_buffer=self.replay_buffer,
        )
        logger.info("agent loop manager initialized")

        # 10. initialize checkpoint engine manager
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        logger.info("checkpoint engine manager initialized")

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

        logger.info("all initialize finished, ready to fit")

    def _sdpo_enabled(self) -> bool:
        actor_cfg = self.config.actor_rollout_ref.actor
        return (
            actor_cfg.get("self_distillation", None) is not None
            and actor_cfg.policy_loss.get("loss_mode", "vanilla") == "sdpo"
        )

    def _load_checkpoint(self):
        self.global_steps = 0

        # 1. find latest checkpoint folder
        if self.config.trainer.resume_mode == "disable":
            return
        elif self.config.trainer.resume_mode == "auto":
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest
            if global_step_folder is None:
                logger.info("Training from scratch")
                return
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
            assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            logger.exception(f"Unknown resume mode {self.config.trainer.resume_mode}")

        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])
        logger.info(f"Resuming from {global_step_folder}, setting global step to {self.global_steps}")

        # 2. load actor checkpoint
        self.actor_rollout_wg.load_checkpoint(
            local_path=os.path.join(global_step_folder, "actor"),
            del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
        )
        if self._sdpo_enabled():
            self.actor_rollout_wg.load_teacher_checkpoint(
                local_path=os.path.join(global_step_folder, "teacher"),
                del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
            )

        # 3. load critic checkpoint
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                local_path=os.path.join(global_step_folder, str(Role.Critic)),
                del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
            )

        # 4. load dataloader checkpoint
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            logger.warning(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _save_checkpoint(self):
        """Save actor, critic, and dataloader checkpoints to local (and optionally remote) storage."""
        from verl.utils.fs import local_mkdir_safe, thin_checkpoints, write_atomic

        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        logger.info(f"Saving checkpoint to {local_global_step_folder}")

        # resolve max checkpoints to keep
        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            logger.warning(
                "remove_previous_ckpt_in_save is deprecated, "
                "set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        # save actor
        actor_local_path = os.path.join(local_global_step_folder, "actor")
        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )
        if self._sdpo_enabled():
            teacher_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "teacher")
            )
            self.actor_rollout_wg.save_teacher_checkpoint(
                os.path.join(local_global_step_folder, "teacher"),
                teacher_remote_path,
                self.global_steps,
                max_ckpt_to_keep=max_actor_ckpt_to_keep,
            )

        # save critic
        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader state
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        torch.save(self.train_dataloader.state_dict(), dataloader_local_path)

        # write latest checkpointed iteration tracker for atomic resume
        actor_ckpt_cfg = self.config.actor_rollout_ref.actor.get("checkpoint", {})
        if actor_ckpt_cfg.get("async_save", False):
            logger.info("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        write_atomic(local_latest_checkpointed_iteration, str(self.global_steps))
        keep_every = self.config.trainer.get("keep_ckpt_every", None)
        if keep_every:
            removed = thin_checkpoints(self.config.trainer.default_local_dir, self.global_steps, keep_every)
            if removed:
                logger.info(f"Removed checkpoints {removed} (keeping every {keep_every}th step and the latest)")

    def _validate(self) -> dict[str, float]:
        # Lists to collect samples for the table
        sample_uids = []
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_exit_reasons = []
        data_sources = []
        uid_to_band: dict[str, Optional[str]] = {}
        uid_to_band_weight: dict[str, Optional[float]] = {}
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        dump_all_inputs: list[str] = []
        dump_all_outputs: list[str] = []
        dump_all_keys: list[str] = []
        dump_all_indices: list = []
        session_to_sample_idx: dict[str, int] = {}
        missing: list[tuple] = []  # (uid, data_source, ground_truth) per session that never returned
        n_dispatched = 0

        for batch_dict in self.val_dataloader:
            # 1. put batch to agent loop manager
            n_prompts = len(batch_dict["raw_prompt"])
            val_n = self.config.actor_rollout_ref.rollout.val_kwargs.n
            logger.info(f"validation dispatch: {n_prompts} prompts x n={val_n} = {n_prompts * val_n} agent loops")
            n_dispatched += n_prompts * val_n
            prompt_sources = list(batch_dict.get("data_source", ["unknown"] * n_prompts))
            prompt_gts = [
                rm.get("ground_truth") if isinstance(rm, dict) else None
                for rm in batch_dict.get("reward_model", [None] * n_prompts)
            ]
            batch_dict["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object
            )
            for uid, extra_info in zip(batch_dict["uid"], batch_dict.get("extra_info", [None] * n_prompts)):
                uid_to_band[uid] = extra_info.get("val_band") if isinstance(extra_info, dict) else None
                uid_to_band_weight[uid] = extra_info.get("val_band_weight") if isinstance(extra_info, dict) else None
            batch = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            tu.assign_non_tensor_data(batch, "validate", True)
            self.async_rollout_manager.generate_sequences(batch)

            # 2. sample batch from replay buffer
            batch = self.replay_buffer.sample(partition_id="val", global_steps=self.global_steps)
            returned = {_session_key(key) for key in batch.keys}
            missing.extend(
                (uid, prompt_sources[i], prompt_gts[i])
                for i, uid in enumerate(batch_dict["uid"])
                for session_id in range(val_n)
                if f"{uid}_{session_id}" not in returned
            )
            if not batch.keys:
                continue

            # 3. collect necessary data for logging
            # For multi-output agent loops, only use the final output per session for metrics.
            # Keys have format {uid}_{session_id}_{index}; keep only the highest index per session.
            session_max: dict[str, tuple[int, int]] = {}  # session_key -> (max_index, position)
            for pos, key in enumerate(batch.keys):
                session_key, index = _session_key(key), _parse_key(key)[2]
                if session_key not in session_max or index > session_max[session_key][0]:
                    session_max[session_key] = (index, pos)
            sorted_sessions = sorted(session_max.items(), key=lambda x: x[1][1])
            final_indices = [pos for _, (_, pos) in sorted_sessions]
            final_keys = [batch.keys[i] for i in final_indices]
            base_offset = len(sample_scores)
            session_to_sample_idx.update(
                {session_key: base_offset + j for j, (session_key, _) in enumerate(sorted_sessions)}
            )

            text_data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["prompts", "responses"]
            )
            text_data["prompts"] = text_data["prompts"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
            text_data["responses"] = text_data["responses"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
            all_inputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in text_data["prompts"]]
            all_outputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in text_data["responses"]]

            fields = ["uid", "rm_scores", "num_turns", "reward_model", "data_source", "extra_fields"]
            data = tq.kv_batch_get(keys=final_keys, partition_id=batch.partition_id, select_fields=fields)

            sample_uids.extend(data.pop("uid").tolist())
            sample_outputs.extend(all_outputs[i] for i in final_indices)
            sample_inputs.extend(all_inputs[i] for i in final_indices)
            scores = data["rm_scores"].sum(dim=1).tolist()
            sample_scores.extend(scores)
            sample_turns.extend(data.pop("num_turns").tolist())
            reward_extra_infos_dict["reward"].extend(scores)

            extra_fields_list = data.pop("extra_fields", None)
            if extra_fields_list is None:
                sample_exit_reasons.extend([None] * len(scores))
            if extra_fields_list is not None:
                n_prior = len(reward_extra_infos_dict["reward"]) - len(extra_fields_list.tolist())
                for extra_field in extra_fields_list.tolist():
                    # how a val rollout ended lives at the top level of extra_fields, next to
                    # reward_extra_info rather than inside it; without it a dumped val
                    # trajectory cannot say whether it submitted, ran out of turns or got
                    # stuck, which is the whole comparison between experiments. Dump-only: the
                    # value is a string and process_validation_metrics aggregates numerics.
                    sample_exit_reasons.append(
                        extra_field.get("traj_exit_reason") if isinstance(extra_field, dict) else None
                    )
                    reward_extra_info = (
                        extra_field.get("reward_extra_info", {}) if isinstance(extra_field, dict) else {}
                    )
                    for key in reward_extra_infos_dict:
                        if key != "reward" and key not in reward_extra_info:
                            reward_extra_infos_dict[key].append(None)
                    for key, value in reward_extra_info.items():
                        if key not in reward_extra_infos_dict:
                            reward_extra_infos_dict[key] = [None] * n_prior
                        reward_extra_infos_dict[key].append(value)
                    n_prior += 1

            reward_model = data.pop("reward_model", None)
            if reward_model is not None:
                sample_gts.extend([item.get("ground_truth", None) for item in reward_model.tolist()])
            else:
                sample_gts.extend([None] * len(final_indices))

            data_source = data.pop("data_source", None)
            if data_source is not None:
                data_sources.extend(data_source.tolist())
            else:
                data_sources.extend(["unknown"] * len(final_indices))

            dump_all_inputs.extend(all_inputs)
            dump_all_outputs.extend(all_outputs)
            dump_all_keys.extend(batch.keys)
            # read before the queue is cleared below
            batch_indices = self._fetch_sample_indices(batch)
            if batch_indices is None or len(batch_indices) != len(batch.keys):
                batch_indices = [None] * len(batch.keys)
            dump_all_indices.extend(batch_indices)

            # 5. cleanup transfer queue and replay buffer
            tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
            self.replay_buffer.remove(batch.partition_id, batch.keys)

        # a session that never returned is a failed sample, so accuracy stays over every dispatched one
        if missing:
            logger.warning(
                f"validation: {len(missing)} of {n_dispatched} dispatched sessions never returned, "
                f"scored 0 with exit reason 'missing'"
            )
            for key in {"reward", *reward_extra_infos_dict}:
                values = reward_extra_infos_dict[key]
                first = next((v for v in values if v is not None), None)
                numeric = key == "reward" or isinstance(first, int | float | np.number)
                values.extend([0.0 if numeric else None] * len(missing))
            for uid, source, gt in missing:
                sample_uids.append(uid)
                sample_inputs.append("")
                sample_outputs.append("")
                sample_gts.append(gt)
                sample_scores.append(0.0)
                sample_turns.append(0)
                sample_exit_reasons.append("missing")
                data_sources.append(source)

        # logger to wandb
        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump to local dir
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            # Sort according to uid (so that generations in the same rollout are together)
            sorted_indices = sorted(range(len(dump_all_keys)), key=lambda i: _parse_key(dump_all_keys[i]))
            dump_all_inputs = [dump_all_inputs[i] for i in sorted_indices]
            dump_all_outputs = [dump_all_outputs[i] for i in sorted_indices]
            dump_all_keys = [dump_all_keys[i] for i in sorted_indices]
            dump_all_indices = [dump_all_indices[i] for i in sorted_indices]

            # For ground truths, scores and reward extra infos, find the values in the
            # lists for the final samples of each session
            dump_all_sessions = [_session_key(key) for key in dump_all_keys]
            session_final_indices = [session_to_sample_idx[session] for session in dump_all_sessions]
            self._dump_generations(
                inputs=dump_all_inputs,
                outputs=dump_all_outputs,
                gts=[sample_gts[i] for i in session_final_indices],
                scores=[sample_scores[i] for i in session_final_indices],
                reward_extra_infos_dict={
                    k: [v[i] for i in session_final_indices] for k, v in reward_extra_infos_dict.items()
                }
                | {"uid": dump_all_keys}
                | ({"sample_index": dump_all_indices} if any(i is not None for i in dump_all_indices) else {})
                | (
                    {"traj_exit_reason": [sample_exit_reasons[i] for i in session_final_indices]}
                    if any(r is not None for r in sample_exit_reasons)
                    else {}
                ),
                dump_path=val_data_dir,
            )

        val_metrics = health.validation_metrics(
            data_sources,
            sample_uids,
            reward_extra_infos_dict,
            sample_turns,
            sample_bands=[uid_to_band.get(uid) for uid in sample_uids],
            sample_band_weights=[uid_to_band_weight.get(uid) for uid in sample_uids],
            sample_exit_reasons=sample_exit_reasons,
        )
        val_metrics.setdefault("val-aux/exit_missing_fraction", 0.0)
        return val_metrics

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    @staticmethod
    def _write_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps):
        """Write generation samples as JSONL (runs in background thread)."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False, default=_json_encode_default) + "\n")

        print(f"Dumped generations to {filename}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL asynchronously."""
        global_steps = self.global_steps
        future = self._dump_executor.submit(
            self._write_generations,
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            global_steps,
        )
        self._dump_futures.append(future)
        # Clean up completed futures and surface any exceptions early
        still_pending = []
        for f in self._dump_futures:
            if f.done():
                f.result()  # re-raises if the write failed
            else:
                still_pending.append(f)
        self._dump_futures = still_pending

    def _init_dump_executor(self):
        """Create or recreate the dump executor and futures list."""
        self._dump_executor = ThreadPoolExecutor(max_workers=1)
        self._dump_futures = []

    def _shutdown_dump_executor(self):
        """Drain pending dump futures and shut down the executor."""
        for f in self._dump_futures:
            f.result()
        self._dump_futures.clear()
        self._dump_executor.shutdown(wait=True)

    @staticmethod
    def _fetch_sample_indices(batch: KVBatchMeta):
        """Dataset row ids (`extra_info.index`) for a batch, or None if unavailable.

        Kept as its own read so a missing column degrades the dump instead of taking
        the training step down with it.
        """
        try:
            got = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["index"]
            )["index"]
            return got.tolist() if hasattr(got, "tolist") else list(got)
        except Exception as e:  # noqa: BLE001 - dumping is best-effort
            logger.warning(f"sample_index unavailable for this dump: {e}")
            return None

    def _supervised_span_column(self, batch: KVBatchMeta, sorted_indices: list[int], sample_indices) -> Optional[list]:
        """The update's per-span aggregates as one JSON string per row, or None if unavailable.

        What a single span produced is only known inside the update, whose metric channel is
        scalar-only; the rows come back out of it keyed by ``row_id`` and land here, next to the
        text of the span they belong to.
        """
        if not self._sdpo_span_rows:
            return None
        try:
            got = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["row_id"])["row_id"]
        except Exception as e:  # noqa: BLE001 - dumping is best-effort
            logger.warning(f"row_id unavailable, per-span aggregates are not dumped: {e}")
            return None
        row_ids = (got.to_padded_tensor(-1) if got.is_nested else got).reshape(len(batch.keys), -1)[:, 0].tolist()

        spans_by_row = defaultdict(list)
        for span in self._sdpo_span_rows:
            span = dict(span)
            spans_by_row[span.pop("row_id")].append(span)
        column = []
        for i in sorted_indices:
            spans = spans_by_row.get(row_ids[i], [])
            for span in spans:
                span["step"] = self.global_steps
                if sample_indices is not None:
                    span["sample_index"] = sample_indices[i]
            column.append(json.dumps(spans, default=_json_encode_default))
        return column

    def _log_rollout_data(self, batch: KVBatchMeta, timing_raw: dict, rollout_data_dir: str):
        """Fetch rollout data from TransferQueue and dump sorted by uid."""
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            fields = ["uid", "prompts", "responses", "rm_scores", "reward_model", "extra_fields"]
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
            data["prompts"] = data["prompts"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
            data["responses"] = data["responses"].to_padded_tensor(padding=self.tokenizer.pad_token_id)

            uids = data.pop("uid").tolist()
            inputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["prompts"]]
            outputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["responses"]]
            scores = data["rm_scores"].sum(dim=1).tolist()

            reward_model = data.pop("reward_model", None)
            if reward_model is not None:
                gts = [item.get("ground_truth", None) for item in reward_model.tolist()]
            else:
                gts = [None] * len(uids)

            # Sort by uid key ({sample}_{rollout}_{output})
            sorted_indices = sorted(range(len(batch.keys)), key=lambda i: _parse_key(batch.keys[i]))

            inputs = [inputs[i] for i in sorted_indices]
            outputs = [outputs[i] for i in sorted_indices]
            gts = [gts[i] for i in sorted_indices]
            scores = [scores[i] for i in sorted_indices]

            reward_extra_infos_dict = {"uid": [batch.keys[i] for i in sorted_indices]}
            # rollout traces tag every span with sample_index; carrying it here is what
            # lets a dumped trajectory be tied back to its own timings
            sample_indices = self._fetch_sample_indices(batch)
            if sample_indices is not None and len(sample_indices) != len(batch.keys):
                sample_indices = None
            if sample_indices is not None:
                reward_extra_infos_dict["sample_index"] = [sample_indices[i] for i in sorted_indices]
            # the signal each hinted span produced, joined to the hint text dumped below
            span_column = self._supervised_span_column(batch, sorted_indices, sample_indices)
            if span_column is not None:
                reward_extra_infos_dict["supervised_spans"] = span_column
            # downstream hint analysis reads turn_hints/turn_spans from the dump, not trace exports
            extra_fields = data.pop("extra_fields", None)
            if extra_fields is not None:
                ef = extra_fields.tolist()
                for key in ("turn_hints", "turn_spans"):
                    reward_extra_infos_dict[key] = [
                        json.dumps((ef[i] or {}).get(key)) for i in sorted_indices
                    ]
                # how a trajectory ended is otherwise only an aggregate fraction in the
                # metrics: without it a dumped rollout cannot say whether it submitted,
                # ran out of turns or got stuck
                reward_extra_infos_dict["traj_exit_reason"] = [
                    (ef[i] or {}).get("traj_exit_reason") for i in sorted_indices
                ]

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=rollout_data_dir,
            )

    def _start_profiling(self) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        do_profile = (
            not self.prev_step_profile and self.curr_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )

        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        self.next_step_profile = (
            self.global_steps + 1 in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        do_profile = (
            self.curr_step_profile and not self.next_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )
        self.prev_step_profile = self.curr_step_profile
        self.curr_step_profile = self.next_step_profile

        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()

    def _abort_if_all_rollouts_failed(self, batch: KVBatchMeta) -> None:
        exit_reasons = []
        if batch.keys:
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
            exit_reasons = [ef.get("traj_exit_reason") if isinstance(ef, dict) else None for ef in data["extra_fields"]]
        _raise_if_all_rollouts_failed(exit_reasons, self.global_steps)

    def _add_remax_reward_baselines(self, batch: KVBatchMeta) -> KVBatchMeta:
        """Attach one greedy baseline reward to every sampled ReMax trajectory."""
        baseline_prefix = "remax_baseline_"
        sampled_keys, sampled_tags = [], []
        all_baseline_keys = []
        final_baseline_key_by_uid: dict[str, tuple[int, str]] = {}
        for key, tag in zip(batch.keys, batch.tags, strict=True):
            uid, _, output_index = _parse_key(key)
            if uid.startswith(baseline_prefix):
                all_baseline_keys.append(key)
                if uid not in final_baseline_key_by_uid or final_baseline_key_by_uid[uid][0] < output_index:
                    final_baseline_key_by_uid[uid] = (output_index, key)
            else:
                sampled_keys.append(key)
                sampled_tags.append(tag)

        assert final_baseline_key_by_uid, "ReMax requires greedy baseline rollout outputs, but none were found."
        baseline_keys = [key for _, key in final_baseline_key_by_uid.values()]
        baseline_data = tq.kv_batch_get(
            keys=baseline_keys, partition_id=batch.partition_id, select_fields=["uid", "rm_scores"]
        )
        baseline_scores = baseline_data["rm_scores"].sum(dim=-1)
        baseline_by_uid = {
            uid.removeprefix(baseline_prefix): score
            for uid, score in zip(list(baseline_data["uid"]), baseline_scores, strict=True)
        }

        sampled_data = tq.kv_batch_get(keys=sampled_keys, partition_id=batch.partition_id, select_fields=["uid"])
        reward_baselines = torch.stack([baseline_by_uid[uid] for uid in list(sampled_data["uid"])])
        tq.kv_batch_put(
            keys=sampled_keys,
            partition_id=batch.partition_id,
            fields=TensorDict({"reward_baselines": reward_baselines}, batch_size=len(sampled_keys)),
        )
        tq.kv_clear(keys=all_baseline_keys, partition_id=batch.partition_id)
        self.replay_buffer.remove(batch.partition_id, all_baseline_keys)
        return KVBatchMeta(
            keys=sampled_keys,
            tags=sampled_tags,
            partition_id=batch.partition_id,
            fields=batch.fields,
            extra_info=batch.extra_info,
        )

    def _maybe_build_self_distillation_batch(self, batch: KVBatchMeta, metrics: dict) -> None:
        """Build the SDPO teacher fields when loss_mode is set to ``sdpo``.

        The rollout outputs are read from TransferQueue and ``self.sdpo_teacher`` turns them
        into one no-padding teacher sequence per sample (the actor worker re-pads it and
        recomputes the attention mask and position ids, see
        ``reconstruct_padded_teacher_from_nested``), its distillation mask and its loss mask.
        The per-trajectory row weights and the batch health metrics are shared by every
        teacher and computed here, then everything is written back to TransferQueue.
        """
        cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        if cfg is None or loss_mode != "sdpo":
            return
        from verl.utils.debug_breakpoints import should_break
        if should_break("teacher_build"): breakpoint()

        select_fields = ["responses", "rm_scores", "raw_prompt", "uid", "extra_fields", "response_mask"]
        if self.sdpo_teacher.needs_prompts:
            select_fields.append("prompts")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=select_fields)
        if "raw_prompt" not in data:
            raise ValueError("SDPO requires `raw_prompt` in TransferQueue to build teacher prompts.")
        if "uid" not in data:
            raise ValueError("SDPO requires `uid` in TransferQueue.")

        batch_size = len(batch.keys)
        extra_fields = [ef if isinstance(ef, dict) else {} for ef in data["extra_fields"]]
        prepared = self.sdpo_teacher.prepare(extra_fields)
        _raise_if_writer_unserved(extra_fields, self.global_steps)
        if prepared:
            metrics.update(prepared)
            tq.kv_batch_put(
                keys=batch.keys,
                partition_id=batch.partition_id,
                fields=list_of_dict_to_tensordict([{"extra_fields": ef} for ef in extra_fields]),
            )
        seq_scores = data["rm_scores"].to_padded_tensor(padding=0.0).sum(dim=-1).tolist()
        feedback = [None] * batch_size
        if cfg.include_environment_feedback:
            feedback = collect_feedback(
                [ef.get("reward_extra_info", {}).get("feedback") for ef in extra_fields], batch_size
            )
        traj_of_row = [_session_key(key) for key in batch.keys]
        inputs = TeacherInputs(
            prompts=list(data["prompts"].unbind()) if self.sdpo_teacher.needs_prompts else None,
            responses=list(data["responses"].unbind()),
            response_mask=list(data["response_mask"].unbind()),
            raw_prompts=list(data["raw_prompt"]),
            uids=list(data["uid"]),
            seq_scores=seq_scores,
            feedback=feedback,
            extra_fields=extra_fields,
            traj_of_row=traj_of_row,
        )
        teacher = self.sdpo_teacher.build(inputs)
        fields = dict(teacher.fields)

        supervised_per_row = [float(mask.sum()) for mask in fields["loss_mask"].unbind()]
        traj_mean = self.config.actor_rollout_ref.actor.get("loss_agg_mode") == "traj-mean-token-mean"
        weights = trace_weights(supervised_per_row, traj_of_row, rescale=not traj_mean)
        fields["trace_weight"] = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)
        outcome_metrics = {}
        if cfg.get("success_nll_coef", 0.0) > 0:
            outcome_weight, outcome_mask = outcome_fields(
                inputs.response_mask,
                supervised_per_row,
                seq_scores,
                traj_of_row,
                cfg.success_reward_threshold,
            )
            fields["outcome_weight"] = torch.tensor(outcome_weight, dtype=torch.float32).unsqueeze(-1)
            fields["outcome_mask"] = torch.nested.nested_tensor(outcome_mask, layout=torch.jagged)
            outcome_metrics = {
                "self_distillation/outcome_rows": float(sum(w > 0 for w in outcome_weight)),
                "self_distillation/outcome_trajectories": float(
                    len({traj for traj, w in zip(traj_of_row, outcome_weight, strict=True) if w > 0})
                ),
            }
        # Row -> trajectory, as a plain int the update path can carry: mini-batches are cut
        # from shuffled rows, so a condensed trajectory's supervised segments land in
        # different optimizer steps even though their weights are a single trajectory's share.
        traj_ids = {traj: i for i, traj in enumerate(dict.fromkeys(traj_of_row))}
        fields["traj_id"] = torch.tensor([traj_ids[traj] for traj in traj_of_row], dtype=torch.int64).unsqueeze(-1)
        # the update knows a row only by its fields, so the per-span export it returns names this
        fields["row_id"] = torch.arange(batch_size, dtype=torch.int64).unsqueeze(-1)

        supervised_rows = [bool(mask.sum() > 0) for mask in fields["self_distillation_mask"].unbind()]
        metrics.update(
            health.batch_metrics(supervised_per_row, supervised_rows, inputs.response_mask, traj_of_row, extra_fields)
        )
        metrics.update(teacher.metrics)
        metrics.update(outcome_metrics)
        metrics.update(health.condensation_metrics(extra_fields, seq_scores, cfg.success_reward_threshold))
        metrics.update(health.trajectory_timing_metrics(extra_fields))
        metrics.update(health.sampled_entropy_metrics(extra_fields, traj_of_row))
        metrics.update(health.prefix_cache_metrics(extra_fields, traj_of_row))
        metrics.update(self.sdpo_teacher.trajectory_metrics(teacher, inputs, supervised_per_row, weights))

        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict(fields, batch_size=batch_size),
        )

    def _get_required_batch_multiple(self, dp_size: int) -> int:
        """Return the global batch multiple required by downstream train steps(e.g. critics, actors)."""
        required_multiple = dp_size

        # If enabled with critic training, the batch should align with critic PPO mini-batches.
        if self.use_critic:
            critic_global_mini_batch_size = self.config.critic.ppo_mini_batch_size
            critic_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            required_multiple = math.lcm(required_multiple, critic_global_mini_batch_size)

        # If there is an actor update, the batch should align with actor PPO mini-batches too.
        # traj-mean is one mini-batch per step (ActorConfig.validate): each rank only splits into micro-batches
        arr = self.config.actor_rollout_ref
        if arr.actor.get("loss_agg_mode") == "traj-mean-token-mean":
            if not arr.actor.get("use_dynamic_bsz", False):
                micro = (
                    arr.actor.get("ppo_micro_batch_size_per_gpu"),
                    arr.rollout.get("log_prob_micro_batch_size_per_gpu"),
                )
                required_multiple = math.lcm(required_multiple, dp_size * math.lcm(*(m for m in micro if m)))
        elif self.config.trainer.critic_warmup <= self.global_steps:
            num_mini_batches = arr.actor.get("ppo_num_mini_batches")
            if num_mini_batches:
                # each rank's share splits into that many equal mini-batches of whole micro-batches
                micro = arr.actor.get("ppo_micro_batch_size_per_gpu") or 1
                log_prob_micro = arr.rollout.get("log_prob_micro_batch_size_per_gpu") or 1
                required_multiple = math.lcm(required_multiple, dp_size * math.lcm(num_mini_batches * micro, log_prob_micro))
            else:
                actor_global_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                actor_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
                required_multiple = math.lcm(required_multiple, actor_global_mini_batch_size)

        # Notice lcm(a, b, c) == lcm(lcm(a, b), c), so it is optimal.
        return required_multiple

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Data parallel size of ``role`` from the worker group's dispatch info (cached there)."""
        if role not in worker_group._dispatch_info:
            worker_group._dispatch_info[role] = worker_group._query_dispatch_info(role)
        return max(worker_group._dispatch_info[role]) + 1

    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens."""
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Upsampling the batch with padding sequences
        batch_multiple = self._get_required_batch_multiple(dp_size)
        batch = upsample_batch_to_divisible_size(batch, batch_multiple, self.tokenizer.eos_token_id)
        global_seqlen_lst = torch.tensor([tag["seq_len"] for tag in batch.tags], dtype=torch.int64)
        workload_lst = calculate_workload(global_seqlen_lst)

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        batch.reorder([j for partition in global_partition_lst for j in partition])
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)
        return batch

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the old log prob of the batch."""
        # Operating Mode Selection:
        # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
        # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
        #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
            )
            data["old_log_probs"] = data.pop("rollout_log_probs")
            tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data)
            return

        # 1. compute log probs
        batch.extra_info.update(
            {
                "calculate_entropy": True,
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        output: KVBatchMeta = self.actor_rollout_wg.compute_log_prob(batch)
        assert len(output) == len(batch)

        fields = ["entropy", "log_probs", "response_mask"]
        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            fields.extend(["responses", "rollout_log_probs"])
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        # 2. write old_log_probs and entropy back to TransferQueue
        data["old_log_probs"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["entropy"] = response_from_nested(data.pop("entropy"), data["response_mask"])
        batch = tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=data.select("old_log_probs", "entropy")
        )

        data = DataProto(batch=data.to_padded_tensor())

        # 3. calculate actor entroy metrics
        actor_config = self.config.actor_rollout_ref.actor
        entropy_agg = agg_loss(
            loss_mat=data.batch["entropy"],
            loss_mask=data.batch["response_mask"],
            loss_agg_mode=actor_config.loss_agg_mode,
            loss_scale_factor=actor_config.loss_scale_factor,
        )
        old_log_prob_metrics = {
            "actor/entropy": entropy_agg.detach().item(),
            # "perf/mfu/actor_infer": old_log_prob_mfu,
        }
        metrics.update(old_log_prob_metrics)
        try:  # a metric must not take the step down: without turn spans there is nothing to report
            got = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
            extra_fields = got["extra_fields"]
            extra_fields = extra_fields.tolist() if hasattr(extra_fields, "tolist") else list(extra_fields)
            metrics.update(health.turn_entropy_metrics(
                data.batch["entropy"], data.batch["response_mask"], extra_fields,
                [tag.get("is_padding", False) for tag in batch.tags],
            ))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"turn entropy metrics unavailable: {e}")

        # 4. calculate rollout vs actor logprobs diff
        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            metrics.update(calculate_debug_metrics(data))

        return batch

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the reference log prob of the batch."""
        # 1. compute log probs
        metadata = {
            "calculate_entropy": False,
            "compute_loss": False,
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        batch.extra_info.update(metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.compute_log_prob(batch)
        else:
            output = self.ref_policy_wg.compute_ref_log_prob(batch)
        assert len(output) == len(batch)

        # 2. write ref_log_prob and entropy back to TransferQueue
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["log_probs", "response_mask"]
        )
        data["ref_log_prob"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("ref_log_prob"))

        return batch

    def _compute_values(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the values of the batch."""
        # 1. compute value
        output = self.critic_wg.infer_batch(batch)
        # TODO: DataProtoFuture support KVBatchMeta
        ray.get(output.futures)

        # 2. write value back to TransferQueue
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["values", "response_mask"]
        )
        data["values"] = response_from_nested(data.pop("values"), data["response_mask"])
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("values"))

        return batch

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the advantage of the batch."""
        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob", "values"]
        if self.config.algorithm.adv_estimator == core_algos.AdvantageEstimator.REMAX:
            fields.append("reward_baselines")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        response_mask = data["response_mask"]
        data = DataProto(batch=data.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        data.non_tensor_batch["uid"] = np.array(data.batch.pop("uid").tolist(), dtype=object)

        # 1. apply kl penalty to rewards
        if self.config.algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(
                data, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
            )
            metrics.update(kl_metrics)
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        # 2. Compute rollout correction: IS weights, rejection sampling, and metrics
        # Only runs in decoupled mode (computes once per batch using stable π_old)
        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            rollout_corr_config is not None and "rollout_log_probs" in data.batch and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
            metrics.update(is_metrics)

        # 3. compute advantages
        data = compute_advantage_for_multi_trajectories(
            data,
            batch_keys=batch.keys,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            config=self.config.algorithm,
        )

        data.batch["advantages"] = self._route_advantages(data.batch["advantages"])

        # 4. write nested advantages and returns back to TransferQueue
        fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            fields.append("token_level_rewards")
        if rollout_correction:
            fields.append("response_mask")
            if "rollout_is_weights" in data.batch:
                fields.append("rollout_is_weights")

        output = {}
        for field in fields:
            output[field] = response_to_nested(data.batch[field], response_mask)
        output = TensorDict(output, batch_size=len(batch))

        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)

        return batch

    def _route_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        """With ``pg_failures`` off, the rows below their group's mean leave the policy-gradient term."""
        if self._pg_term_on() and not self._pg_failures_on():
            return advantages.clamp(min=0.0)
        return advantages

    def _update_critic(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the critic network."""
        ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        extra_info = {
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.critic.ppo_epochs,
            "seed": self.config.critic.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.critic.shuffle},
        }
        batch.extra_info.update(extra_info)

        output: DataProtoFuture = self.critic_wg.train_mini_batch(batch)
        output: TensorDict = output.get()
        output = rename_dict(output["metrics"], "critic/")
        output["perf/mfu/critic"] = output.pop("critic/mfu")
        critic_metrics = reduce_metrics(output)
        metrics.update(critic_metrics)

        return batch

    def _drop_unsupervised_rows(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Keep only rows the update can learn from, then re-pad and re-balance across dp.

        A row whose trace_weight is zero contributes no gradient: seq-mean-token-mean drops
        fully masked sequences and weights the rest by that number. It still costs the old
        log-prob forward and a full forward and backward in the update. Runs before the old
        log-prob pass, so ``actor/entropy``, ``calculate_debug_metrics``, ``rollout_corr/*`` and the
        advantage stats cover the kept rows only; ``rollout/entropy_est`` covers every rollout.

        The per-trajectory weighting is untouched. A row with no supervision has share
        zero, so neither traj_supervised nor the renormalising scale moves when it goes.

        Without the sdpo loss the rows dropped are those of GRPO groups whose sessions all end on
        the same score: their advantage is zero on every token.
        """
        if self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla") == "sdpo":
            # an outcome row (a successful trajectory's, under success_nll_coef) is learned from too
            weight_fields = ["trace_weight"] + (["outcome_weight"] if self._outcome_term_on() else [])
            fields = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=weight_fields)
            supervised = [False] * len(batch.keys)
            for name in weight_fields:
                weights = fields[name]
                weights = (weights.to_padded_tensor(0.0) if weights.is_nested else weights).reshape(len(batch.keys), -1)
                supervised = [
                    keep or bool(w.abs().sum() > 0) for keep, w in zip(supervised, weights.unbind(), strict=True)
                ]
            if self._pg_term_on():
                # the policy-gradient term's advantages are group-relative: its groups stay whole
                varied = self._rows_in_varied_groups(batch)
                supervised = [keep or v for keep, v in zip(supervised, varied, strict=True)]
            metric = "self_distillation/dropped_unsupervised_rows"
        else:
            supervised = self._rows_in_varied_groups(batch)
            metric = "training/dropped_zero_advantage_rows"
        kept = sum(supervised)
        metrics[metric] = sum(
            not keep and not tag.get("is_padding", False) for keep, tag in zip(supervised, batch.tags, strict=True)
        )
        if kept == 0 or kept == len(supervised):
            return batch

        batch = KVBatchMeta(
            keys=[k for k, keep in zip(batch.keys, supervised, strict=True) if keep],
            tags=[t for t, keep in zip(batch.tags, supervised, strict=True) if keep],
            partition_id=batch.partition_id,
            fields=batch.fields,
            extra_info=batch.extra_info,
        )
        return self._balance_batch(batch, metrics, logging_prefix="update_seqlen")

    def _rows_in_varied_groups(self, batch: KVBatchMeta) -> list[bool]:
        """Per row, whether its GRPO group (prompt uid) has sessions ending on different scores; a
        session's score is its final segment's, as in compute_advantage_for_multi_trajectories."""
        if self.config.algorithm.adv_estimator != core_algos.AdvantageEstimator.GRPO:
            raise ValueError("drop_unsupervised_rows without the sdpo loss needs algorithm.adv_estimator=grpo")
        real = [k for k, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        by_uid = _session_scores_by_uid(real, batch.partition_id)
        varied = {uid for uid, group in by_uid.items() if max(group) > min(group)}
        return [
            not tag.get("is_padding", False) and _parse_key(key)[0] in varied
            for key, tag in zip(batch.keys, batch.tags, strict=True)
        ]

    def _select_update_rows(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """The rows old log-prob, advantage and the update run on; ``batch`` keeps every row for
        ``_compute_metrics``."""
        update_batch = batch
        if self.config.actor_rollout_ref.actor.get("drop_unsupervised_rows", False):
            update_batch = self._drop_unsupervised_rows(batch, metrics)
        self._update_keys = set(update_batch.keys)
        return update_batch

    def _clear_update_padding(self, batch: KVBatchMeta, update_keys: list[str]) -> None:
        """The drop's re-padding put rows only the update batch holds; fit clears ``batch.keys`` alone."""
        own = set(batch.keys)
        stray = [k for k in update_keys if k not in own]
        if stray:
            tq.kv_clear(keys=stray, partition_id=batch.partition_id)
            self.replay_buffer.remove(batch.partition_id, stray)

    def _pg_term_on(self) -> bool:
        cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        return cfg is not None and loss_mode == "sdpo" and cfg.get("pg_coef", 0.0) > 0

    def _pg_failures_on(self) -> bool:
        cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        return cfg is None or cfg.get("pg_failures", True)

    def _pg_rows_of(self, batch: KVBatchMeta) -> list[bool]:
        """Per row, whether the policy-gradient term reads it: every row of a varied group, or with ``pg_failures`` off
        only those whose session scores above its group's mean (a positive advantage)."""
        varied = self._rows_in_varied_groups(batch)
        if self._pg_failures_on():
            return varied
        real = [k for k, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        sessions = _session_scores(real, batch.partition_id)
        by_uid = defaultdict(list)
        for session, score in sessions.items():
            by_uid[session.rsplit("_", 1)[0]].append(score)
        means = {uid: float(np.mean(scores)) for uid, scores in by_uid.items()}
        return [
            v and sessions.get(_session_key(key), float("-inf")) > means.get(_parse_key(key)[0], float("inf"))
            for key, v in zip(batch.keys, varied, strict=True)
        ]

    def _outcome_term_on(self) -> bool:
        cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        return cfg is not None and loss_mode == "sdpo" and cfg.get("success_nll_coef", 0.0) > 0

    def _supervised_trajectory_count(self, batch: KVBatchMeta, weight_field: str = "trace_weight") -> int:
        """Denominator of traj-mean-token-mean: the trajectories with any supervised token in
        the update batch (the padding rows carry traj_id -1 and weight 0); with ``outcome_weight``,
        the trajectories the outcome term reads."""
        return self._weighted_rows_and_trajectories(batch, weight_field)[1]

    def _weighted_rows(self, batch: KVBatchMeta, weight_field: str) -> list[int]:
        """Per row of the update batch, its trajectory id when its ``weight_field`` is positive, else -1."""
        fields = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=[weight_field, "traj_id"]
        )
        weight, traj = fields[weight_field], fields["traj_id"]
        weight = (weight.to_padded_tensor(0.0) if weight.is_nested else weight).reshape(len(batch.keys), -1).sum(-1)
        traj = (traj.to_padded_tensor(-1) if traj.is_nested else traj).reshape(len(batch.keys), -1)[:, 0]
        return [int(t) if w > 0 and t >= 0 else -1 for t, w in zip(traj.tolist(), weight.tolist(), strict=True)]

    def _weighted_rows_and_trajectories(self, batch: KVBatchMeta, weight_field: str) -> tuple[int, int]:
        """The rows of the update batch whose ``weight_field`` is positive, and the trajectories they belong to."""
        rows = [t for t in self._weighted_rows(batch, weight_field) if t >= 0]
        return len(rows), len(set(rows))

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the actor network."""
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        self_distillation_cfg = self.config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        sdpo_enabled = self_distillation_cfg is not None and loss_mode == "sdpo"
        sdpo_needs_logits_processor = sdpo_enabled and self_distillation_cfg.full_logit_distillation
        distillation_use_topk = sdpo_needs_logits_processor or (
            self.distillation_config.distillation_loss.loss_settings.use_topk
            if is_distillation_enabled(self.config.get("distillation"))
            else False
        )
        extra_info = {
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": distillation_use_topk,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.actor_rollout_ref.actor.ppo_epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        self._sdpo_span_rows = []
        if sdpo_enabled and self_distillation_cfg.get("sd_decay") is not None:
            extra_info["sd_decay_factor"] = sd_decay_weight(self_distillation_cfg.sd_decay, self.global_steps)
        if self.config.actor_rollout_ref.actor.get("loss_agg_mode") == "traj-mean-token-mean":
            # one optimizer step over the whole update batch, whatever condensation and the
            # drop left of it (ActorConfig.validate pins mini == train batch and one epoch)
            supervised_trajectories = self._supervised_trajectory_count(batch)
            outcome_trajectories = (
                self._supervised_trajectory_count(batch, "outcome_weight") if self._outcome_term_on() else 0
            )
            if supervised_trajectories == 0 and outcome_trajectories == 0:
                metrics["actor/skipped_update"] = 1.0
                return batch
            # a batch with only outcome rows has an all-zero distillation term, whatever it is divided by
            extra_info["global_batch_size"] = max(supervised_trajectories, 1)
            extra_info["mini_batch_size"] = len(batch.keys)
            if self._outcome_term_on():
                extra_info["outcome_trajectories"] = outcome_trajectories
            if sdpo_enabled and self.config.actor_rollout_ref.actor.get("use_kl_loss", False):
                extra_info["kl_trajectories"] = supervised_trajectories + outcome_trajectories
        elif num_mini_batches := self.config.actor_rollout_ref.actor.get("ppo_num_mini_batches"):
            # the batch is padded to dp x num_mini_batches rows (_get_required_batch_multiple); the seq-mean of
            # each optimizer step divides by the rows that step holds
            del extra_info["mini_batch_size"]
            extra_info["num_mini_batch"] = num_mini_batches
            extra_info["global_batch_size"] = len(batch.keys) // num_mini_batches
            if self._outcome_term_on() or self._pg_term_on():
                # rows kept only for another term stay out of the distillation rows' count; each term divides by a
                # step's share of its own
                other = [False] * len(batch.keys)
                if self._outcome_term_on():
                    outcome = self._weighted_rows(batch, "outcome_weight")
                    other = [o or t >= 0 for o, t in zip(other, outcome, strict=True)]
                    extra_info["outcome_trajectories"] = len({t for t in outcome if t >= 0}) / num_mini_batches
                if self._pg_term_on():
                    varied = self._rows_in_varied_groups(batch)
                    other = [o or v for o, v in zip(other, varied, strict=True)]
                    extra_info["pg_rows"] = max(sum(self._pg_rows_of(batch)), 1) / num_mini_batches
                sd = [t >= 0 for t in self._weighted_rows(batch, "trace_weight")]
                extra_only = sum(o and not s for o, s in zip(other, sd, strict=True))
                extra_info["global_batch_size"] = max(len(batch.keys) - extra_only, 1) / num_mini_batches
        batch.extra_info.update(extra_info)

        output: TensorDict = self.actor_rollout_wg.update_actor(batch)
        output = rename_dict(output["metrics"], "actor/")
        self._sdpo_span_rows = output.pop("actor/" + core_algos.SDPO_SPAN_ROWS_KEY, [])
        output["perf/mfu/actor"] = output.pop("actor/mfu")
        # after reduce_metrics: the summed pairs are plain floats here, Metric objects before it
        actor_metrics = finalize_ratio_metrics(reduce_metrics(output), prefix="actor/")
        metrics.update(actor_metrics)

        return batch

    def _host_rss_metrics(self) -> dict[str, float]:
        """Host RSS after the weight sync, where verl#6468 sees the actor workers grow every step."""
        worker_rss = self.actor_rollout_wg.host_rss_bytes()
        return {
            "perf/trainer_rss_gb": psutil.Process().memory_info().rss / (1024**3),
            "perf/worker_rss_gb_max": max(worker_rss) / (1024**3),
        }

    def _compute_metrics(self, batch: KVBatchMeta, metrics, timing_raw, global_steps, epoch):
        # 1. collect necessary fields from TransferQueue for computing metrics
        non_padding_mask = np.array([not tag.get("is_padding", False) for tag in batch.tags], dtype=bool)
        # One row per trajectory = each session's final segment. Trajectory-level metrics
        # (reward, num_turns) must use these, else they are weighted by segment count.
        mb_keys = [k for k, keep in zip(batch.keys, non_padding_mask, strict=True) if keep]
        final_seg_idx = _final_segment_local_indices(mb_keys)
        multi_segment = 0 < len(final_seg_idx) < len(mb_keys)
        fields = ["prompts", "responses", "response_mask", "rm_scores", "num_turns"]
        update_fields = ["values", "advantages", "returns", "token_level_rewards"]
        # the passes after the unsupervised-row drop wrote their fields on the kept rows only
        trained = np.array([self._update_keys is None or k in self._update_keys for k in batch.keys], dtype=bool)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=fields + (update_fields if trained.all() else []),
        )
        update_data = None
        if not trained.all():
            update_data = tq.kv_batch_get(
                keys=[k for k, keep in zip(batch.keys, trained, strict=True) if keep],
                partition_id=batch.partition_id,
                select_fields=update_fields,
            )
        num_turns = np.array(data.pop("num_turns").tolist())
        prompt_length = data["prompts"].offsets().diff()
        response_length = data["responses"].offsets().diff()
        global_token_num = (prompt_length + response_length).tolist()

        # Only fetch speculative decoding stats when rollout writes them.
        spec_drafts = spec_accepts = spec_verifies = None
        mtp_config = getattr(self.config.actor_rollout_ref.model, "mtp", None)
        if mtp_config is not None and mtp_config.enable and mtp_config.enable_rollout:
            spec_data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            )
            extra_fields = spec_data["extra_fields"].tolist()
            spec_drafts = [extra_field["spec_num_draft_tokens"] for extra_field in extra_fields]
            spec_accepts = [extra_field["spec_num_accepted_tokens"] for extra_field in extra_fields]
            spec_verifies = [extra_field["spec_num_verify_steps"] for extra_field in extra_fields]

        data = data.to_padded_tensor()
        if update_data is not None:
            update_data = update_data.to_padded_tensor()
            rows, grid = torch.from_numpy(trained), data["rm_scores"]
            for key in update_data.keys():
                # a dropped row's reward is its unpenalized score; the critic/ stats below skip it
                full = grid.clone() if key == "token_level_rewards" else torch.zeros_like(grid)
                full[rows, : update_data[key].shape[-1]] = update_data[key].to(full.dtype)
                data[key] = full
        data["token_level_scores"] = data["rm_scores"]
        if "token_level_rewards" not in data:
            data["token_level_rewards"] = data["rm_scores"]
        data["prompt_length"] = prompt_length.float()
        data["response_length"] = response_length.float()
        # the row builder truncates at these, so a clipped row's length equals its cap
        caps = {
            "max_prompt_length": self.config.actor_rollout_ref.rollout.prompt_length,
            "max_response_length": self.config.actor_rollout_ref.rollout.response_length,
        }
        batch = DataProto(batch=data, meta_info={"global_token_num": global_token_num, **caps})
        metrics_batch = batch.select_idxs(non_padding_mask) if non_padding_mask.any() else batch

        # 2. compute metrics
        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        metrics.update(compute_data_metrics(batch=metrics_batch, use_critic=self.use_critic))
        if update_data is not None:
            trained_rows = compute_data_metrics(
                batch=batch.select_idxs(trained & non_padding_mask), use_critic=self.use_critic
            )
            metrics.update(
                {
                    k: v
                    for k, v in trained_rows.items()
                    if k.startswith(("critic/advantages/", "critic/returns/", "critic/values/", "critic/vf_"))
                }
            )
        if multi_segment:
            # score/reward are per-trajectory; recompute their stats over final segments only.
            per_traj = compute_data_metrics(batch=metrics_batch.select_idxs(final_seg_idx), use_critic=self.use_critic)
            metrics.update(
                {k: v for k, v in per_traj.items() if k.startswith(("critic/score/", "critic/rewards/"))}
            )
        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
        n_gpus = self.resource_pool_manager.get_n_gpus()
        metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
        # decode throughput: only assistant spans are generated, so response_length (which counts
        # the observations the agent was fed) overstates it several-fold
        gen_tokens = metrics.get("rollout/generated_tokens")
        gen_s = timing_raw.get("gen")
        if gen_tokens and gen_s:
            metrics["perf/gen_tokens_per_s"] = gen_tokens / gen_s / max(n_gpus, 1)
            metrics["timing_per_token_ms/gen"] = gen_s * 1000 / gen_tokens

        # 3. other auxiliary metrics
        if non_padding_mask.any():
            num_turns = num_turns[non_padding_mask]
        if multi_segment:
            num_turns = num_turns[final_seg_idx]  # per-trajectory (one per session)
        metrics.update(
            {
                "training/num_turns/mean": num_turns.mean(),
                "training/num_turns/max": num_turns.max(),
                "training/num_turns/min": num_turns.min(),
            }
        )

        # 4. per-request speculative-decoding aggregation (same metrics async PPO logs;
        # see compute_spec_decode_metrics in verl/trainer/ppo/ray_trainer.py).
        metrics.update(compute_spec_decode_metrics(spec_drafts, spec_accepts, spec_verifies, non_padding_mask))

    def fit(self):
        from verl.utils.debug_breakpoints import should_break
        if should_break("fit"): breakpoint()

        if self._dump_executor._shutdown:
            self._init_dump_executor()

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights()

        # perform validation before training
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self._shutdown_dump_executor()
                return

        current_epoch = self.global_steps // self._steps_per_epoch
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        last_val_metrics = None
        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self._train_batches():
                is_last_step = self.global_steps >= self.total_training_steps
                metrics, timing_raw = {}, {}

                # 1. perform rollout and actor/critic training
                self._start_profiling()
                with marked_timer("step", timing_raw):
                    batch = self.step(batch_dict, metrics, timing_raw)

                    # 2. save checkpoint
                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, color="green"):
                            self._save_checkpoint()

                    # 3. update weights from trainer to rollout
                    with marked_timer("update_weights", timing_raw, color="red"):
                        self.checkpoint_manager.update_weights()
                self._stop_profiling()
                metrics.update(self._host_rss_metrics())

                # 4. validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                # 5. record metrics
                self._compute_metrics(batch, metrics, timing_raw, global_steps=self.global_steps, epoch=epoch)

                # 6. dump rollout generations if enabled
                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                dropped = self._refill_dropped
                if rollout_data_dir:
                    self._log_rollout_data(batch, timing_raw, rollout_data_dir)
                    if dropped is not None and dropped.keys:
                        self._log_rollout_data(dropped, timing_raw, os.path.join(rollout_data_dir, "dropped"))

                # 7. cleanup transfer queue and replay buffer
                tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
                self.replay_buffer.remove(batch.partition_id, batch.keys)
                if dropped is not None and dropped.keys:
                    tq.kv_clear(keys=dropped.keys, partition_id=dropped.partition_id)
                    self.replay_buffer.remove(dropped.partition_id, dropped.keys)
                self._refill_dropped = None

                self.logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    self._shutdown_dump_executor()
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    self.logger.finish()
                    return

        # Ensure dump executor is shut down when training loop ends without reaching is_last_step
        self._shutdown_dump_executor()
        self.logger.finish()

    def _train_batches(self):
        """One epoch of step batches. With refill the dataloader hands out single prompts, and a step's
        refills draw the next ones from the same pass."""
        if self._refill is None:
            yield from self.train_dataloader
            return
        self._train_prompts = iter(self.train_dataloader)
        while (batch_dict := self._next_train_prompts(self._step_prompts)) is not None:
            yield batch_dict

    def _next_train_prompts(self, count: int) -> Optional[dict]:
        """The epoch's next ``count`` prompts collated into one batch, or None once fewer remain."""
        items = [item for chunk in itertools.islice(self._train_prompts, count) for item in chunk]
        return collate_fn(items) if len(items) == count else None

    def _refill_prompts(self, count: int) -> int:
        """Dispatch ``count`` more prompts for this step; returns how many were sent."""
        batch_dict = self._next_train_prompts(count)
        if batch_dict is None:
            return 0
        batch_dict["uid"] = np.array([str(uuid.uuid4()) for _ in range(count)], dtype=object)
        batch = tu.get_tensordict(batch_dict)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        # the step's trace budget is spent on its first dispatch; each small refill would trace again
        tu.assign_non_tensor_data(batch, "untraced", True)
        self.async_rollout_manager.generate_sequences(batch)
        return count

    def step(self, batch_dict: dict, metrics: dict, timing_raw: dict) -> KVBatchMeta:
        # 1. put batch to agent loop manager
        batch_dict["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object)
        if self.config.algorithm.adv_estimator == core_algos.AdvantageEstimator.REMAX:
            rollout_n = self.config.actor_rollout_ref.rollout.n
            sampled_batch_dict = batch_dict.copy()
            sampled_batch_dict["__do_sample__"] = np.ones(len(batch_dict["raw_prompt"]), dtype=bool)
            sampled_batch_dict["__rollout_n__"] = np.full(len(batch_dict["raw_prompt"]), rollout_n, dtype=np.int64)

            baseline_batch_dict = batch_dict.copy()
            baseline_batch_dict["uid"] = np.array([f"remax_baseline_{uid}" for uid in batch_dict["uid"]], dtype=object)
            baseline_batch_dict["__do_sample__"] = np.zeros(len(batch_dict["raw_prompt"]), dtype=bool)
            baseline_batch_dict["__rollout_n__"] = np.ones(len(batch_dict["raw_prompt"]), dtype=np.int64)

            batch = torch.cat([tu.get_tensordict(sampled_batch_dict), tu.get_tensordict(baseline_batch_dict)], dim=0)
        else:
            batch = tu.get_tensordict(batch_dict)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        self.async_rollout_manager.generate_sequences(batch)

        # 2. sample batch from replay buffer
        with marked_timer("gen", timing_raw, color="red"):
            if self._refill is None:
                batch = self.replay_buffer.sample(partition_id="train", global_steps=self.global_steps)
            else:
                # a step sends data.gen_batch_size prompts and keeps data.train_batch_size groups
                num_groups = self.config.data.train_batch_size
                batch, self._refill_dropped, refill_metrics = self.replay_buffer.sample_varied_groups(
                    partition_id="train",
                    global_steps=self.global_steps,
                    num_groups=num_groups,
                    refill_fn=self._refill_prompts,
                    max_prompts=self._refill["max_num_gen_batches"] * num_groups,
                    keep_all_fail=self._pg_term_on(),
                )
                metrics.update(refill_metrics)
        self._abort_if_all_rollouts_failed(batch)
        batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        self.checkpoint_manager.sleep_replicas()

        if self.config.algorithm.adv_estimator == core_algos.AdvantageEstimator.REMAX:
            batch = self._add_remax_reward_baselines(batch)

        # 3.5 [OPTIONAL] build SDPO teacher reprompts and distillation masks. Runs before balancing
        # so the synthetic padding samples inherit the teacher fields from the template sample.
        self._maybe_build_self_distillation_batch(batch, metrics=metrics)

        # 4. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 4.5 [OPTIONAL] drop the rows the update cannot learn from before any pass runs on them
        update_batch = self._select_update_rows(batch, metrics=metrics)
        update_keys = update_batch.keys

        # 5. compute old_log_prob
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            update_batch = self._compute_old_log_prob(update_batch, metrics=metrics)

        # 6. [OPTIONAL] compute ref_log_prob
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                update_batch = self._compute_ref_log_prob(update_batch, metrics=metrics)

        # 7. [OPTIONAL] compute critic values
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                update_batch = self._compute_values(update_batch, metrics=metrics)

        # 8. compute advantage and return
        with marked_timer("adv", timing_raw, color="brown"):
            update_batch = self._compute_advantage(update_batch, metrics=metrics)

        # 9. [OPTIONAL] update critic
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                update_batch = self._update_critic(update_batch, metrics=metrics)

        # 10. update actor
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                update_batch = self._update_actor(update_batch, metrics=metrics)

        self._clear_update_padding(batch, update_keys)
        return batch


def check_sdpo_kl(config) -> None:
    """Refuse a KL setting an SDPO run cannot honour: the SDPO loss reads no advantages, and its KL reference
    is the ref module, which is also the teacher."""
    if config.algorithm.get("use_kl_in_reward", False):
        raise ValueError(
            "SDPO never reads the advantages a reward-side KL shapes; use actor_rollout_ref.actor.use_kl_loss."
        )
    actor, model = config.actor_rollout_ref.actor, config.actor_rollout_ref.model
    if not actor.get("use_kl_loss", False):
        return
    if actor.self_distillation.get("teacher_regularization", "ema") == "trust_region":
        raise ValueError("SDPO with use_kl_loss: a trust-region teacher mixes the student into the reference.")
    pg_on = actor.self_distillation.get("pg_coef", 0.0) > 0
    seq_mean_pg = actor.get("loss_agg_mode") == "seq-mean-token-mean" and pg_on
    if actor.get("loss_agg_mode") != "traj-mean-token-mean" and not seq_mean_pg:
        raise ValueError(
            "SDPO with use_kl_loss needs loss_agg_mode=traj-mean-token-mean, or seq-mean-token-mean with "
            "self_distillation.pg_coef (the KL then reads the policy-gradient rows, as GRPO's)."
        )
    if not model.get("use_fused_kernels", False) or model.get("use_chunked_lm_head", False):
        raise ValueError(
            "SDPO with use_kl_loss reads every position's log-prob off the fused kernel: "
            "it needs model.use_fused_kernels=true and model.use_chunked_lm_head off."
        )


def check_sdpo_pg(config) -> None:
    """Refuse a policy-gradient term the SDPO update cannot compute: it needs group-relative advantages over several
    attempts per prompt, and every position's log-prob off the fused kernel next to the span-only logits."""
    if config.actor_rollout_ref.actor.self_distillation.get("pg_coef", 0.0) <= 0:
        return
    if config.algorithm.adv_estimator != core_algos.AdvantageEstimator.GRPO:
        raise ValueError(
            f"self_distillation.pg_coef needs algorithm.adv_estimator=grpo, got {config.algorithm.adv_estimator}"
        )
    if config.actor_rollout_ref.rollout.n < 2:
        raise ValueError("self_distillation.pg_coef needs group-relative advantages: actor_rollout_ref.rollout.n > 1")
    model = config.actor_rollout_ref.model
    if not model.get("use_fused_kernels", False) or model.get("use_chunked_lm_head", False):
        raise ValueError(
            "self_distillation.pg_coef reads every position's log-prob off the fused kernel: it needs "
            "model.use_fused_kernels=true and model.use_chunked_lm_head off"
        )


@ray.remote
class TaskRunner:
    def __init__(self) -> None:
        # role => worker class
        self.role_worker_mapping = {}
        # role => resource pool
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """Add actor rollout worker to mapping."""
        # SDPO validation
        self_distillation_cfg = config.actor_rollout_ref.actor.get("self_distillation", None)
        loss_mode = config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        self_distillation_needs_ref = self_distillation_cfg is not None and loss_mode == "sdpo"
        if self_distillation_needs_ref:
            check_sdpo_kl(config)
            check_sdpo_pg(config)
        if self_distillation_needs_ref and config.actor_rollout_ref.actor.strategy not in {"fsdp", "fsdp2"}:
            raise ValueError("SDPO currently supports FSDP/FSDP2 actor strategy only.")

        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        # Ref policy is fused into ActorRolloutRefWorker unless LoRA is used with a dedicated ref model.
        # For SDPO, always use ActorRolloutRef so teacher inference has both ref and actor modules.
        if (need_reference_policy(config) and not ref_in_actor) or self_distillation_needs_ref:
            role = Role.ActorRolloutRef
        else:
            role = Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"

    def add_critic_worker(self, config):
        """Add critic worker to mapping."""
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
            self.mapping[Role.Critic] = "global_pool"

    def init_resource_pool_mgr(self, config):
        """Initialize resource pool manager."""

        # Global resource pool is used for actor, rollout, critic, ref
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        # Add separate resource pool for reward model if enabled
        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node
            self.mapping[Role.RewardModel] = "global_pool"

        distillation_config = config.get("distillation")
        if is_distillation_enabled(distillation_config):
            if distillation_config.n_gpus_per_node <= 0:
                raise ValueError("config.distillation.n_gpus_per_node must be greater than 0")
            if distillation_config.nnodes <= 0:
                raise ValueError("config.distillation.nnodes must be greater than 0")

            teacher_pool = [distillation_config.n_gpus_per_node] * distillation_config.nnodes
            resource_pool_spec["teacher_pool"] = teacher_pool
            self.mapping[Role.TeacherModel] = "teacher_pool"

        self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def run(self, config):
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        from verl.utils.debug_breakpoints import should_break
        if should_break("taskrunner"): breakpoint()

        # initialize transfer queue
        tq.init(config.transfer_queue)
        trainer = None
        try:
            self.add_actor_rollout_worker(config)
            self.add_critic_worker(config)
            self.init_resource_pool_mgr(config)

            trainer = PPOTrainer(
                config=config,
                role_worker_mapping=self.role_worker_mapping,
                resource_pool_manager=self.resource_pool_manager,
            )
            trainer.init_workers()
            trainer.fit()
        finally:
            if trainer:
                trainer.replay_buffer.close()
            tq.close()


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)

    config.transfer_queue.enable = True

    # validate config
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    run_ppo(config, task_runner_class=TaskRunner)


if __name__ == "__main__":
    main()
