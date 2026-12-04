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

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING

from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig, RolloutCorrectionConfig
from verl.utils.profiler.config import ProfilerConfig
from verl.utils.qat import QATConfig

from .checkpoint import McoreCheckpointConfig, MindSpeedCheckpointConfig
from .engine import (
    FSDPEngineConfig,
    McoreEngineConfig,
    MindSpeedEngineConfig,
    TorchtitanEngineConfig,
    VeOmniEngineConfig,
)
from .model import HFModelConfig
from .optimizer import OptimizerConfig

__all__ = [
    "PolicyLossConfig",
    "SelfDistillationConfig",
    "RouterReplayConfig",
    "ActorConfig",
    "FSDPActorConfig",
    "McoreActorConfig",
    "VeOmniActorConfig",
    "QATConfig",
    "TorchTitanActorConfig",
    "MindSpeedActorConfig",
]


def sd_decay_weight(sd_decay, step: int) -> float:
    """The factor ``self_distillation.sd_decay`` puts on sd_coef at training step ``step``."""
    if sd_decay is None:
        return 1.0
    start, end = sd_decay
    return min(1.0, max(0.0, (end - step) / (end - start)))


@dataclass
class SelfDistillationConfig(BaseConfig):
    """Configuration for self-distillation loss.

    Distillation is enabled when policy_loss.loss_mode == "sdpo". ``teacher`` is the block
    that builds the distillation targets: its ``_target_`` names an ``SDPOTeacher`` subclass
    and its other keys are that teacher's own options (the config group
    ``trainer/config/sdpo_teacher/``). The dataclass defaults are the SDPO paper's;
    ``trainer/config/actor/actor.yaml`` is authoritative for every run and differs on several
    of them.

    Args:
        full_logit_distillation (bool): Whether to use full-logit KL distillation.
        alpha (float): KL interpolation coefficient.
            0.0=forward KL, 1.0=reverse KL, in-between=JSD.
        success_reward_threshold (float): Minimum sequence reward to be considered successful.
        teacher_regularization (str): Teacher regularization mode.
            Options: "ema", "trust_region" / "trust-region", "none".
        teacher_update_rate (float): Teacher update/mixing rate in [0,1]: the EMA step
            toward the student ("ema") or the trust-region mixing coefficient.
        distillation_topk (Optional[int]): If set, use top-k logits for distillation.
        distillation_add_tail (bool): Whether to add a tail bucket for top-k distillation.
        is_clip (Optional[float]): Clip value for distillation IS ratio; None disables IS weighting.
        include_environment_feedback (bool): Whether the reward's environment feedback is
            handed to the teacher for wrong attempts.
        success_nll_coef (float): Weight of the outcome term, the token-mean NLL of the student's own
            successful trajectories (reward >= success_reward_threshold, no hinted span) next to the
            distillation loss; 0 turns it off and keeps those rows out of the update.
        pg_coef (float): Weight of a policy-gradient term next to the distillation loss: the policy loss of
            ``policy_loss`` (PPO clip) with the estimator's advantages (GRPO's group-relative ones) over the
            rows of groups whose attempts end on different scores. The loss is pg_coef x PG + SD, so under
            Adam pg_coef = 1 / lambda is GRPO + lambda x SD. 0 is pure SDPO.
        pg_failures (bool): Whether rows scoring below their group's mean (failed attempts) take the
            policy-gradient term; False keeps it on the rows above the mean and leaves the failures their
            distillation alone.
        sd_coef (float): Weight of the distillation term: the loss is pg_coef x PG + sd_coef x SD, so with
            pg_coef 1 it is GRPO + lambda x SD with lambda = sd_coef.
        sd_decay (Optional[list[int]]): ``[start, end]`` training steps: the distillation weight keeps sd_coef
            through step ``start``, falls linearly to 0 at step ``end`` and stays 0 after. None keeps sd_coef.
        contrast_gate (Optional[float]): With the anchored contrast target, distil only the tokens whose target
            moved more than this much probability mass off the no-note teacher's distribution (half the L1 distance
            over the bins); the update is then the mean over those tokens alone, which needs
            loss_agg_mode=token-mean and no other loss term. None distils every supervised token.
        teacher (dict): The teacher block: ``_target_`` plus the teacher's own options.
            ``verl.trainer.ppo.sdpo.RepromptTeacher`` is the paper's (a fresh prompt carrying a
            successful sibling's solution and the environment feedback); a project teacher
            subclasses ``SDPOTeacher`` outside verl. Instantiated by ``make_teacher`` only.
        _recursive_ (bool): Kept False so hydra hands the teacher block over as a dict when it
            instantiates the actor config, instead of building the teacher there.
    """

    full_logit_distillation: bool = True
    alpha: float = 0.0
    success_reward_threshold: float = 1.0
    teacher_regularization: str = "ema"
    teacher_update_rate: float = 0.05
    distillation_topk: Optional[int] = None
    distillation_add_tail: bool = True
    is_clip: Optional[float] = None
    include_environment_feedback: bool = False
    success_nll_coef: float = 0.0
    pg_coef: float = 0.0
    pg_failures: bool = True
    sd_coef: float = 1.0
    sd_decay: Optional[list[int]] = None
    contrast_gate: Optional[float] = None
    teacher: dict[str, Any] = field(default_factory=lambda: {"_target_": "verl.trainer.ppo.sdpo.RepromptTeacher"})
    _recursive_: bool = False

    def __post_init__(self):
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"self_distillation.alpha must be in [0,1], got {self.alpha}")
        canonical_regularization_modes = {
            "ema": "ema",
            "trust_region": "trust_region",
            "trust-region": "trust_region",
            "trustregion": "trust_region",
            "none": "none",
        }
        regularization_mode = canonical_regularization_modes.get(str(self.teacher_regularization).lower())
        if regularization_mode is None:
            raise ValueError(
                "self_distillation.teacher_regularization must be one of "
                f"{sorted(canonical_regularization_modes)}, got {self.teacher_regularization}"
            )
        object.__setattr__(self, "teacher_regularization", regularization_mode)
        if self.teacher_update_rate is None or not 0.0 <= self.teacher_update_rate <= 1.0:
            raise ValueError(f"self_distillation.teacher_update_rate must be in [0,1], got {self.teacher_update_rate}")
        if self.distillation_topk is not None and self.distillation_topk <= 0:
            raise ValueError(
                f"self_distillation.distillation_topk must be a positive integer, got {self.distillation_topk}"
            )
        if self.is_clip is not None and self.is_clip <= 0:
            raise ValueError(f"self_distillation.is_clip must be positive, got {self.is_clip}")
        if self.success_nll_coef is None or self.success_nll_coef < 0:
            raise ValueError(f"self_distillation.success_nll_coef must be >= 0, got {self.success_nll_coef}")
        if self.pg_coef is None or self.pg_coef < 0:
            raise ValueError(f"self_distillation.pg_coef must be >= 0, got {self.pg_coef}")
        if not self.pg_failures and self.pg_coef <= 0:
            raise ValueError("self_distillation.pg_failures=False routes rows of the policy-gradient term: pg_coef > 0")
        if self.sd_coef is None or self.sd_coef < 0:
            raise ValueError(f"self_distillation.sd_coef must be >= 0, got {self.sd_coef}")
        if self.sd_decay is not None:
            decay = list(self.sd_decay)
            if len(decay) != 2 or not all(isinstance(s, int) and not isinstance(s, bool) for s in decay) or not (
                0 <= decay[0] < decay[1]
            ):
                raise ValueError(
                    f"self_distillation.sd_decay must be [start, end] training steps with 0 <= start < end, "
                    f"got {self.sd_decay}"
                )
        if self.contrast_gate is not None and not 0.0 <= self.contrast_gate < 1.0:
            raise ValueError(f"self_distillation.contrast_gate must be in [0,1), got {self.contrast_gate}")
        if not self.teacher or "_target_" not in self.teacher:
            raise ValueError(
                "self_distillation.teacher must carry a _target_ naming the teacher class "
                f"(see trainer/config/sdpo_teacher/), got {self.teacher!r}"
            )


@dataclass
class RouterReplayConfig(BaseConfig):
    """Configuration for router replay in MoE models.

    This configuration controls the routing behavior for Mixture of Experts (MoE) models,
    allowing for deterministic training through route recording and replay.

    Args:
        mode (str): Router replay mode. Options: 'disabled', 'R2', 'R3'.
            - 'disabled': No router replay functionality
            - 'R2': Use Router Replay routing strategy
            - 'R3': Use Rollout Router Replay routing strategy
        record_file (Optional[str]): File path to save recorded routing decisions.
            Required when mode is 'record', 'R2', or 'R3'.
        replay_file (Optional[str]): File path to load recorded routing decisions for replay.
            Required when mode is 'replay'.
    """

    mode: str = "disabled"
    record_file: Optional[str] = None
    replay_file: Optional[str] = None

    def __post_init__(self):
        """Validate router replay configuration."""
        valid_modes = ["disabled", "R2", "R3"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid router_replay mode: {self.mode}. Must be one of {valid_modes}")


@dataclass
class PolicyLossConfig(BaseConfig):
    """Configuration for policy loss computation.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        loss_mode (str): Loss function mode. Options: 'vanilla', 'clip-cov', 'kl-cov', 'gpg', 'sdpo'.
        clip_cov_ratio (float): Ratio of tokens to be clipped for clip-cov loss.
        clip_cov_lb (float): Lower bound for clip-cov loss.
        clip_cov_ub (float): Upper bound for clip-cov loss.
        kl_cov_ratio (float): Ratio of tokens to be applied KL penalty for kl-cov loss.
        ppo_kl_coef (float): KL divergence penalty coefficient.
        rollout_correction (RolloutCorrectionConfig): Configuration for rollout correction.
    """

    loss_mode: str = "vanilla"
    clip_cov_ratio: float = 0.0002
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 0.0002
    ppo_kl_coef: float = 0.1
    rollout_correction: RolloutCorrectionConfig = field(default_factory=RolloutCorrectionConfig)


@dataclass
class ActorConfig(BaseConfig):
    """Configuration for actor model training.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy. Must be specified.
        ppo_mini_batch_size (int): Mini-batch size for PPO training.
        ppo_num_mini_batches (Optional[int]): Optimizer steps per batch: each rank's rows split into this many
            equal mini-batches, however many rows the batch holds; replaces ppo_mini_batch_size when set.
        ppo_micro_batch_size (Optional[int]): Micro-batch size for PPO training.
            If None, uses ppo_micro_batch_size_per_gpu.
        ppo_micro_batch_size_per_gpu (Optional[int]): Micro-batch size per GPU for PPO training.
        use_dynamic_bsz (bool): Whether to use dynamic batch sizing.
        ppo_max_token_len_per_gpu (int): Maximum token length per GPU for PPO training.
        clip_ratio (float): PPO clipping ratio for policy loss.
        clip_ratio_low (float): Lower bound for PPO clipping ratio.
        clip_ratio_high (float): Upper bound for PPO clipping ratio.
        policy_loss (PolicyLossConfig): Configuration for policy loss computation.
        clip_ratio_c (float): Clipping ratio for critic loss.
        loss_agg_mode (str): Loss aggregation mode. Options: 'token-mean', 'seq-mean-token-sum',
            'seq-mean-token-mean', 'seq-mean-token-sum-norm', 'traj-mean-token-mean'.
        loss_scale_factor (Optional[int]): Scale factor for 'seq-mean-token-sum-norm' loss aggregation mode.
            If None, uses response_length. Set to a constant to ensure consistent normalization.
        entropy_coeff (float): Entropy coefficient for regularization.
        tau_pos (float): Positive tau for SAPO smoothing (>= 1.0 keeps rewards stable).
        tau_neg (float): Negative tau for SAPO smoothing (> tau_pos for asymmetry).
        use_kl_loss (bool): Whether to use KL divergence loss.
        use_torch_compile (bool): Whether to use torch.compile for optimization.
        kl_loss_coef (float): KL divergence loss coefficient.
        kl_loss_type (str): Type of KL loss to use.
        ppo_epochs (int): Number of PPO epochs per training step.
        shuffle (bool): Whether to shuffle data during training.
        checkpoint (CheckpointConfig): Configuration for checkpointing.
        optim (OptimizerConfig): Configuration for optimizer.
        use_fused_kernels (bool): Whether to use custom fused kernels (e.g., FlashAttention, fused MLP).
        data_loader_seed (int): Seed for data loader. If None, uses global seed.
        router_replay (RouterReplayConfig): Configuration for router replay in MoE models.
    """

    _mutable_fields = BaseConfig._mutable_fields | {
        "ppo_mini_batch_size",
        "ppo_micro_batch_size",
        "ppo_micro_batch_size_per_gpu",
        "ppo_infer_micro_batch_size_per_gpu",
        "engine",
        "model_config",
    }

    strategy: str = MISSING
    ppo_mini_batch_size: int = 256
    ppo_num_mini_batches: Optional[int] = None
    ppo_micro_batch_size: Optional[int] = None  # deprecate
    ppo_micro_batch_size_per_gpu: Optional[int] = None
    ppo_infer_micro_batch_size_per_gpu: Optional[int] = None
    use_dynamic_bsz: bool = False
    ppo_max_token_len_per_gpu: int = 16384
    ppo_infer_max_token_len_per_gpu: int = 16384
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    policy_loss: PolicyLossConfig = field(default_factory=PolicyLossConfig)
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"
    loss_scale_factor: Optional[int] = None
    entropy_coeff: float = 0
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    calculate_entropy: bool = False
    calculate_sum_pi_squared: bool = False
    use_kl_loss: bool = False
    # Whether to enable PrefixGrouper-based shared-prefix forward
    use_prefix_grouper: bool = False
    use_torch_compile: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    ppo_epochs: int = 1
    shuffle: bool = False
    data_loader_seed: int = 42
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    use_fused_kernels: bool = False

    # Skip rows the update cannot learn from. They carry no supervision, so seq-mean-token-mean
    # already gives them zero weight, but they still cost a forward and a backward. Without the
    # sdpo loss: the rows of GRPO groups whose sessions all end on the same score.
    drop_unsupervised_rows: bool = False
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    engine: BaseConfig = field(default_factory=BaseConfig)
    rollout_n: int = MISSING  # must be override by sampling config
    model_config: HFModelConfig = field(default_factory=BaseConfig)
    self_distillation: SelfDistillationConfig = field(default_factory=SelfDistillationConfig)
    router_replay: RouterReplayConfig = field(default_factory=RouterReplayConfig)

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)
    qat: QATConfig = field(default_factory=QATConfig)

    def __post_init__(self):
        """Validate actor configuration parameters."""
        assert self.strategy != MISSING
        assert self.rollout_n != MISSING
        if not self.use_dynamic_bsz:
            if self.ppo_micro_batch_size is not None and self.ppo_micro_batch_size_per_gpu is not None:
                raise ValueError(
                    "[actor] You have set both 'actor.ppo_micro_batch_size' AND 'actor.ppo_micro_batch_size_per_gpu'. "
                    "Please remove 'actor.ppo_micro_batch_size' because only '*_ppo_micro_batch_size_per_gpu' is "
                    "supported (the former is deprecated)."
                )
            else:
                assert not (self.ppo_micro_batch_size is None and self.ppo_micro_batch_size_per_gpu is None), (
                    "[actor] Please set at least one of 'actor.ppo_micro_batch_size' or "
                    "'actor.ppo_micro_batch_size_per_gpu' if use_dynamic_bsz is not enabled."
                )

        valid_loss_agg_modes = [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
            "traj-mean-token-mean",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid loss_agg_mode: {self.loss_agg_mode}")

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate actor configuration with runtime parameters."""
        if self.ppo_num_mini_batches is not None:
            if self.ppo_num_mini_batches < 1:
                raise ValueError(f"ppo_num_mini_batches must be positive, got {self.ppo_num_mini_batches}")
            if self.loss_agg_mode == "traj-mean-token-mean":
                raise ValueError(
                    "ppo_num_mini_batches splits a batch into several optimizer steps; "
                    "loss_agg_mode=traj-mean-token-mean is one optimizer step over the whole batch"
                )
        if self.loss_agg_mode == "traj-mean-token-mean":
            if self.policy_loss.loss_mode != "sdpo":
                raise ValueError(
                    "loss_agg_mode=traj-mean-token-mean needs policy_loss.loss_mode=sdpo: the per-row shares "
                    "and trajectory ids it divides by come from the self-distillation batch"
                )
            if self.ppo_mini_batch_size != train_batch_size or self.ppo_epochs != 1:
                raise ValueError(
                    "loss_agg_mode=traj-mean-token-mean is one optimizer step over the whole batch: it needs "
                    f"ppo_mini_batch_size == data.train_batch_size (got {self.ppo_mini_batch_size} and "
                    f"{train_batch_size}) and ppo_epochs == 1 (got {self.ppo_epochs})"
                )
        if self.self_distillation.success_nll_coef > 0:
            if self.policy_loss.loss_mode != "sdpo" or self.loss_agg_mode not in (
                "traj-mean-token-mean",
                "seq-mean-token-mean",
            ):
                raise ValueError(
                    "self_distillation.success_nll_coef needs policy_loss.loss_mode=sdpo and loss_agg_mode "
                    "traj-mean-token-mean or seq-mean-token-mean, "
                    f"got {self.policy_loss.loss_mode} and {self.loss_agg_mode}"
                )
            if self.loss_agg_mode == "seq-mean-token-mean" and self.ppo_num_mini_batches is None:
                # the trainer splits each term's count over a known number of optimizer steps
                raise ValueError(
                    "self_distillation.success_nll_coef under loss_agg_mode=seq-mean-token-mean needs "
                    "ppo_num_mini_batches"
                )
        if self.self_distillation.pg_coef > 0 and (
            self.policy_loss.loss_mode != "sdpo"
            or self.loss_agg_mode != "seq-mean-token-mean"
            or self.ppo_num_mini_batches is None
        ):
            # the trainer splits the policy-gradient rows' count over a known number of optimizer steps
            raise ValueError(
                "self_distillation.pg_coef needs policy_loss.loss_mode=sdpo, loss_agg_mode=seq-mean-token-mean and "
                f"ppo_num_mini_batches, got {self.policy_loss.loss_mode}, {self.loss_agg_mode} and "
                f"{self.ppo_num_mini_batches}"
            )
        if self.self_distillation.contrast_gate is not None and (
            self.policy_loss.loss_mode != "sdpo"
            or self.loss_agg_mode != "token-mean"
            or self.self_distillation.pg_coef > 0
            or self.self_distillation.success_nll_coef > 0
            or self.use_kl_loss
            or self.entropy_coeff != 0
        ):
            # the gradients of the whole update are rescaled to the mean over the kept tokens
            raise ValueError(
                "self_distillation.contrast_gate needs policy_loss.loss_mode=sdpo, loss_agg_mode=token-mean and the "
                "distillation as the only loss term (pg_coef 0, success_nll_coef 0, use_kl_loss false, entropy_coeff "
                f"0), got {self.policy_loss.loss_mode}, {self.loss_agg_mode}, {self.self_distillation.pg_coef}, "
                f"{self.self_distillation.success_nll_coef}, {self.use_kl_loss} and {self.entropy_coeff}"
            )
        if not self.use_dynamic_bsz:
            if train_batch_size < self.ppo_mini_batch_size:
                raise ValueError(
                    f"train_batch_size ({train_batch_size}) must be >= "
                    f"actor.ppo_mini_batch_size ({self.ppo_mini_batch_size})"
                )

            sp_size = getattr(self, "ulysses_sequence_parallel_size", 1)
            if self.ppo_micro_batch_size is not None:
                if self.ppo_mini_batch_size % self.ppo_micro_batch_size != 0:
                    raise ValueError(
                        f"ppo_mini_batch_size ({self.ppo_mini_batch_size}) must be divisible by "
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size})"
                    )
                if self.ppo_micro_batch_size * sp_size < n_gpus:
                    raise ValueError(
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size}) * "
                        f"ulysses_sequence_parallel_size ({sp_size}) must be >= n_gpus ({n_gpus})"
                    )

    @staticmethod
    def _check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options."""
        param = "ppo_micro_batch_size"
        param_per_gpu = f"{param}_per_gpu"

        if mbs is None and mbs_per_gpu is None:
            raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

        if mbs is not None and mbs_per_gpu is not None:
            raise ValueError(
                f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
            )


@dataclass
class McoreActorConfig(ActorConfig):
    """Configuration for Megatron actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'megatron' for Megatron parallelism.
        megatron (dict[str, Any]): Configuration for Megatron parallelism settings.
        profile (dict[str, Any]): Configuration for profiling settings.
        checkpoint (McoreCheckpointConfig): Megatron-specific checkpoint config
            that adds ``mbridge_config`` on top of the base checkpoint fields.
    """

    strategy: str = "megatron"
    megatron: McoreEngineConfig = field(default_factory=McoreEngineConfig)
    profile: dict[str, Any] = field(default_factory=dict)
    use_rollout_log_probs: bool = False
    checkpoint: McoreCheckpointConfig = field(default_factory=McoreCheckpointConfig)

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.megatron


@dataclass
class FSDPActorConfig(ActorConfig):
    """Configuration for FSDP actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'fsdp' for Fully Sharded Data Parallel.
        grad_clip (float): Gradient clipping threshold.
        ulysses_sequence_parallel_size (int): [DEPRECATED] Ulysses sequence parallel size for long sequences.
        entropy_from_logits_with_chunking (bool): Whether to compute entropy from logits
            with chunking for memory efficiency.
        entropy_checkpointing (bool): Whether to use gradient checkpointing for entropy computation.
        fsdp_config (dict[str, Any]): Configuration for FSDP settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "fsdp"
    grad_clip: float = 1.0
    ulysses_sequence_parallel_size: int = 1
    entropy_from_logits_with_chunking: bool = False
    entropy_checkpointing: bool = False
    fsdp_config: FSDPEngineConfig = field(default_factory=FSDPEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.fsdp_config
        # Sync strategy to engine config so engine_workers can pick the right FSDP version.
        # EngineConfig.strategy defaults to None, so without this, engine_workers.py always
        # falls back to FSDP1 even when actor.strategy="fsdp2".
        object.__setattr__(self.engine, "strategy", self.strategy)

        # backward compatibility
        if self.ulysses_sequence_parallel_size > 1:
            self.fsdp_config.ulysses_sequence_parallel_size = self.ulysses_sequence_parallel_size

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate FSDP actor configuration with runtime parameters."""
        super().validate(n_gpus, train_batch_size, model_config)
        if (
            self.ulysses_sequence_parallel_size > 1
            and model_config
            and not model_config.get("use_remove_padding", False)
        ):
            raise ValueError(
                "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
            )


@dataclass
class VeOmniActorConfig(ActorConfig):
    """Configuration for VeOmni actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'veomni' for VeOmni parallelism.
        veomni (dict[str, Any]): Configuration for VeOmni settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "veomni"
    veomni: VeOmniEngineConfig = field(default_factory=VeOmniEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate VeOmni actor configuration parameters."""
        super().__post_init__()
        self.engine = self.veomni
        if self.veomni.router_replay.mode != "disabled" and not self.use_remove_padding:
            raise RuntimeError(
                "router_replay requires use_remove_padding=True. In VeOmni engine, "
                "the non-remove-padding path also disables Ulysses SP slicing and "
                "the fused-kernel log_probs path, and is not a tested production "
                "configuration for MoE routing replay. Set "
                "actor.use_remove_padding=True or router_replay.mode='disabled'."
            )


@dataclass
class TorchTitanActorConfig(ActorConfig):
    """Configuration for TorchTitan actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'torchtitan' for TorchTitan parallelism.
        torchtitan (TorchtitanEngineConfig): Configuration for TorchTitan engine settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
        use_rollout_log_probs (bool): Whether to use log probabilities from rollout engine
    """

    strategy: str = "torchtitan"
    torchtitan: TorchtitanEngineConfig = field(default_factory=TorchtitanEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate TorchTitan actor configuration parameters."""
        super().__post_init__()
        self.engine = self.torchtitan


@dataclass
class MindSpeedActorConfig(ActorConfig):
    """Configuration for mindspeed actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'mindspeed' for mindspeed parallelism.
        mindspeed (dict[str, Any]): Configuration for mindspeed parallelism settings.
        profile (dict[str, Any]): Configuration for profiling settings.
        use_rollout_log_probs (bool): Whether to use log probabilities from rollout engine.
        checkpoint (MindSpeedCheckpointConfig): MindSpeed-specific checkpoint config
            (inherits ``mbridge_config`` from :class:`McoreCheckpointConfig`).
    """

    strategy: str = "mindspeed"
    mindspeed: MindSpeedEngineConfig = field(default_factory=MindSpeedEngineConfig)
    profile: dict[str, Any] = field(default_factory=dict)
    use_rollout_log_probs: bool = False
    checkpoint: MindSpeedCheckpointConfig = field(default_factory=MindSpeedCheckpointConfig)

    def __post_init__(self):
        """Validate MindSpeed actor configuration parameters."""
        super().__post_init__()
        self.engine = self.mindspeed
