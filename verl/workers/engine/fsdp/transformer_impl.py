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
The concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP)
"""

import gc
import logging
import os
import random
import time
import warnings
from contextlib import contextmanager, nullcontext
from typing import Callable, ContextManager, Optional

import torch
import torch.distributed
from peft import LoraConfig, TaskType, get_peft_model
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.trainer.config import CheckpointConfig
from verl.trainer.ppo.core_algos import SDPO_KEPT_TOKENS_KEY
from verl.utils import tensordict_utils as tu
from verl.utils import trace_file
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    apply_fsdp2,
    collect_lora_params,
    fsdp2_clip_grad_norm_,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    merged_lora_context,
    normalize_peft_param_name,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    replace_lora_wrapper,
    scale_grads_,
)
from verl.utils.grad_split import grad_split_metrics, snapshot_grads, split_sums
from verl.utils.memory_utils import retry_triton_module_loads, take_peak
from verl.utils.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.py_functional import convert_to_regular_types
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import (
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
    ulysses_pad,
    ulysses_pad_and_slice_inputs,
)
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import enable_full_determinism, postprocess_batch_func, prepare_micro_batches
from .utils import create_device_mesh, get_sharding_strategy

logger = logging.getLogger(__file__)

logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()

_VISION_TOWER_ATTRS = ("visual", "vision_tower", "vision_model")


def _find_vision_tower(module: torch.nn.Module) -> Optional[torch.nn.Module]:
    """First submodule registered under a vision-tower attribute name, or None."""
    for name, submodule in module.named_modules():
        if name.rsplit(".", 1)[-1] in _VISION_TOWER_ATTRS:
            return submodule
    return None


def _freeze_vision_tower(module: torch.nn.Module) -> None:
    tower = _find_vision_tower(module)
    assert tower is not None, "freeze_vision_tower is set but the model has no vision tower"
    tower.requires_grad_(False)


class FSDPEngine(BaseEngine):
    """
    Concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP).

    Supports model sharding, activation/optimizer offloading, LoRA, and sequence parallelism.
    """

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        """
        Initialize the FSDPEngine.

        Sets up distributed device meshes, LoRA, and offload policies based on config.

        Args:
            config: Configuration object with FSDP and model settings.
        """
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        self.mode = None

        self.rank = torch.distributed.get_rank()

        # Apply NPU patches for FSDP backend
        from .utils import apply_npu_fsdp_patches

        apply_npu_fsdp_patches(self.model_config)

        # build device mesh for Ulysses Sequence Parallel

        self.use_remove_padding = self.model_config.use_remove_padding

        if self.engine_config.ulysses_sequence_parallel_size > 1 and not self.use_remove_padding:
            raise ValueError(
                "When using sequence parallelism (ulysses_sequence_parallel_size > 1), "
                "you must enable `use_remove_padding`."
            )

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        # set FSDP offload params
        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = self.model_config.lora_rank > 0
        # Set in _build_fsdp_module when FSDP2 CPUOffloadPolicy is configured (see #5995).
        self._uses_fsdp2_cpu_offload_policy = False

        # Defaults for mixed-precision state. _build_fsdp_module overrides these when it
        # runs; subclasses that bypass _build_fsdp_module (e.g. VeOmniEngine) keep the
        # defaults so forward_step / optimizer_step can still read them safely.
        self._autocast_dtype = torch.bfloat16
        self.scaler = None
        self._inference_module: Optional[torch.nn.Module] = None

        # QAT (Quantization-Aware Training)
        self._qat_config = getattr(self.engine_config, "qat", None)
        self._qat_enabled = self._qat_config is not None and getattr(self._qat_config, "enable", False)
        if self._qat_enabled:
            logger.info(f"QAT enabled: mode={self._qat_config.mode}, group_size={self._qat_config.group_size}")

        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile  #  use torch compile by default
            else entropy_from_logits
        )
        retry_triton_module_loads()

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def set_inference_module(self, module: Optional[torch.nn.Module]) -> None:
        self._inference_module = module

    def is_mp_src_rank_with_outputs(self):
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["sp"].get_local_rank() == 0
        else:
            is_collect = True
        return is_collect

    def initialize(self):
        """
        Build the model, optimizer, and learning rate scheduler under FSDP.

        Applies device, dtype, and precision configurations, including mixed precision.
        Sets up checkpoint manager and FLOPs counter.
        """
        # This is used to import external_lib into the huggingface systems
        self._build_model_optimizer()

        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def _init_device_mesh(self):
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.engine_config.fsdp_size

        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)
        self.ulysses_device_mesh = None
        self.ulysses_parallel_group = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_sequence_parallel_size
        dp_size = self.get_data_parallel_size()
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                device_name, mesh_shape=(dp_size, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"]
            )
            self.ulysses_parallel_group = self.ulysses_device_mesh["sp"].get_group()

        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

    def _build_module(self):
        from verl.utils.model import get_hf_auto_model_class
        from verl.utils.torch_dtypes import PrecisionType

        torch_dtype = self.engine_config.model_dtype

        if torch_dtype is None:
            # if it is training, we force torch_dtype to fp32
            torch_dtype = torch.float32 if not self.engine_config.forward_only else torch.bfloat16

        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        init_context = get_init_weight_context_manager(
            use_meta_tensor=not self.model_config.hf_config.tie_word_embeddings, mesh=self.device_mesh
        )

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if self.model_config.model_type == "language_model":
                auto_class = get_hf_auto_model_class(hf_config=self.model_config.hf_config)

                module = auto_class.from_pretrained(
                    pretrained_model_name_or_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )
            else:
                from verl.utils.model import load_valuehead_model

                assert self.model_config.model_type == "value_model", (
                    f"Unsupported model type: {self.model_config.model_type}"
                )
                self.model_config.hf_config.num_labels = 1
                self.model_config.hf_config.classifier_dropout = 0.0
                self.model_config.hf_config.hidden_dropout = "0"
                self.model_config.hf_config.summary_dropout_prob = 0.0
                module = load_valuehead_model(
                    local_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    model_config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )

            use_liger = self.model_config.use_liger
            # Apply Liger kernel; disable fused_linear_cross_entropy (conflicts with verl's forward patching)
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(
                    model=module,
                    fused_linear_cross_entropy=False,
                    swiglu=True,
                )

            fused_kernel_options = self.model_config.fused_kernel_options
            fused_kernels_backend = (
                fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
            )

            use_fused_kernels = self.model_config.use_fused_kernels
            use_chunked_lm_head = self.model_config.get("use_chunked_lm_head", False)
            apply_monkey_patch(
                model=module,
                use_remove_padding=self.use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend=fused_kernels_backend or ("torch" if use_chunked_lm_head else None),
                use_chunked_lm_head=use_chunked_lm_head,
            )

            # some parameters may not in torch_dtype
            module.to(torch_dtype)

            if self.model_config.enable_gradient_checkpointing:
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            # Must land before FSDP wraps: the wrap policy reads requires_grad.
            if self.model_config.freeze_vision_tower:
                assert not self._is_lora, "freeze_vision_tower and LoRA both freeze; pick one"
                # the tower's non-block parameters share the root unit with the trained ones,
                # which FSDP1 can only flatten under use_orig_params
                assert self.engine_config.strategy == "fsdp2" or self.engine_config.use_orig_params, (
                    "freeze_vision_tower on FSDP1 requires engine.use_orig_params=True"
                )
                _freeze_vision_tower(module)
        return module

    def _build_lora_module(self, module):
        module.enable_input_require_grads()

        lora_adapter_path = getattr(self.model_config, "lora_adapter_path", None)
        if lora_adapter_path is not None:
            from peft import PeftModel

            from verl.utils.fs import copy_to_local

            print(f"Loading pre-trained LoRA adapter to from: {lora_adapter_path}")
            # Copy adapter to local if needed
            local_adapter_path = copy_to_local(lora_adapter_path, use_shm=self.model_config.use_shm)

            module = PeftModel.from_pretrained(module, local_adapter_path, is_trainable=True)
            peft_config = module.peft_config["default"]
            # Ensure task_type is TaskType enum, not string
            if isinstance(peft_config.task_type, str):
                peft_config.task_type = TaskType.CAUSAL_LM
        else:
            # Convert config to regular Python types before creating PEFT model
            lora_config = {
                "task_type": TaskType.CAUSAL_LM,
                "r": self.model_config.lora_rank,
                "lora_alpha": self.model_config.lora_alpha,
                "target_modules": convert_to_regular_types(self.model_config.target_modules),
                "target_parameters": convert_to_regular_types(self.model_config.target_parameters),
                "exclude_modules": convert_to_regular_types(self.model_config.exclude_modules),
                "bias": "none",
            }
            module = get_peft_model(module, LoraConfig(**lora_config))

        return module

    def _build_fsdp_module(self, module):
        # TODO(ziheng): need to improve
        from torch.distributed.fsdp import CPUOffload, MixedPrecision

        from verl.utils.torch_dtypes import PrecisionType

        mixed_precision_config = self.engine_config.mixed_precision
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        self._autocast_dtype = param_dtype
        # fp16 training requires loss scaling to avoid gradient underflow. Mirror the pattern
        # landed in #4036 for the legacy dp_actor path. bf16 / fp32 do not need a scaler.
        if param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=module,
            config=self.engine_config.wrap_policy,
            is_lora=self.model_config.lora_rank > 0,
        )

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh, zero3_enable=self.engine_config.reshard_after_forward)

        # Note: We force turn off CPUOffload because it causes incorrect results when using grad accumulation
        if self.engine_config.strategy == "fsdp":
            # cpu_offload:
            # - actor: None
            # - critic: None
            # - ref: CPUOffload(offload_params=True)

            # We force reference policy to use CPUOffload to save memory.
            # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
            cpu_offload = None
            if self.engine_config.forward_only:
                cpu_offload = CPUOffload(offload_params=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False

            module = FSDP(
                module,
                param_init_fn=init_fn,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=self.engine_config.forward_prefetch,
                use_orig_params=self.engine_config.use_orig_params,
                cpu_offload=cpu_offload,
            )
        elif self.engine_config.strategy == "fsdp2":
            # - actor: offload_policy
            # - critic: offload_policy
            # - ref: CPUOffloadPolicy(pin_memory=True)
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True
            )
            offload_policy = None
            if self.engine_config.offload_policy or self.engine_config.forward_only:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)
                self._uses_fsdp2_cpu_offload_policy = True

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": self.engine_config.reshard_after_forward,
            }
            full_state = module.state_dict()
            # the fused and chunked heads read lm_head.weight outside lm_head's forward, so it must not be its own unit
            lm_head_in_root = bool(self.model_config.use_fused_kernels or self.model_config.get("use_chunked_lm_head", False))
            apply_fsdp2(module, fsdp_kwargs, self.engine_config, lm_head_in_root=lm_head_in_root)
            fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {self.engine_config.strategy}")

        if self.model_config.enable_activation_offload:
            enable_gradient_checkpointing = self.model_config.enable_gradient_checkpointing
            enable_activation_offloading(module, self.engine_config.strategy, enable_gradient_checkpointing)

        if torch.distributed.get_world_size() == 1 and fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        return module

    def _build_optimizer(self, module):
        from verl.workers.config.optimizer import build_optimizer

        parameters = module.parameters()
        if self.model_config.freeze_vision_tower:
            # Adam allocates its state lazily, per parameter that shows up with a gradient,
            # so a frozen parameter left in a param group costs nothing -- but it would still
            # be carried through state_dict and clip. Keep the groups to what is trained.
            parameters = [p for p in parameters if p.requires_grad]
        optimizer = build_optimizer(parameters, self.optimizer_config)

        return optimizer

    def _build_lr_scheduler(self, optimizer):
        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        optim_config = self.optimizer_config

        total_steps = optim_config.total_training_steps
        num_warmup_steps = optim_config.lr_warmup_steps
        lr_scheduler_type = optim_config.lr_scheduler_type
        min_lr_ratio = optim_config.min_lr_ratio
        num_cycles = optim_config.num_cycles
        zero_indexed_step = optim_config.zero_indexed_step
        if num_warmup_steps <= 0:
            num_warmup_steps_ratio = optim_config.lr_warmup_steps_ratio
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        if self.rank == 0:
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        if lr_scheduler_type == "constant":
            lr_scheduler = get_constant_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=num_warmup_steps)
        elif lr_scheduler_type == "cosine":
            lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
                zero_indexed_step=zero_indexed_step,
            )
        else:
            raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")
        return lr_scheduler

    def _apply_qat(self, module):
        """Apply QAT transformations to the model before FSDP wrapping."""
        from verl.utils.qat.core import apply_qat, enable_qat_fuse

        module = apply_qat(
            module,
            {
                "enable": self._qat_config.enable,
                "mode": self._qat_config.mode,
                "group_size": self._qat_config.group_size,
                "ignore_patterns": list(self._qat_config.ignore_patterns),
                "activation_observer": self._qat_config.activation_observer,
            },
        )
        enable_qat_fuse(module)

        if self._qat_config.mode == "w4a4":
            self._restore_w4a4_input_scales(module, self.model_config.local_path)

        return module

    def _restore_w4a4_input_scales(self, model, model_path):
        """Restore input_global_scale and input_amax from checkpoint for W4A4 mode."""
        import glob

        from safetensors import safe_open

        safetensor_files = glob.glob(f"{model_path}/model*.safetensors")
        loaded_count = 0

        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt") as f:
                for key in f.keys():
                    if "input_global_scale" in key:
                        module_path = key.replace(".input_global_scale", "")
                        amax_key = f"{module_path}.input_amax"

                        module = model
                        for part in module_path.split("."):
                            module = module[int(part)] if part.isdigit() else getattr(module, part)

                        scale_val = f.get_tensor(key)
                        val = scale_val.item() if scale_val.numel() == 1 else scale_val.max().item()
                        module.input_global_scale.fill_(val)

                        amax_val = f.get_tensor(amax_key)
                        amax = amax_val.item() if amax_val.numel() == 1 else amax_val.max().item()
                        module.input_amax.fill_(amax)
                        loaded_count += 1

        logger.info(f"[QAT W4A4] Restored {loaded_count} input_global_scale/input_amax from {model_path}")

    def _build_model_optimizer(self):
        from verl.utils.model import print_model_size

        # Load base model with specified configuration and dtype
        module = self._build_module()
        # Apply LoRA adapters if low-rank adaptation is enabled
        if self._is_lora:
            module = self._build_lora_module(module)

        # Apply QAT before FSDP wrapping (training only)
        if self._qat_enabled and not self.engine_config.forward_only:
            module = self._apply_qat(module)

        # Synchronize all distributed processes before proceeding
        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(module)
        log_gpu_memory_usage("After init model from HF AutoModel", logger=logger)

        # Wrap model with FSDP for distributed training (sharding, mixed precision, etc.)
        log_gpu_memory_usage("Before FSDP", logger=None)
        module = self._build_fsdp_module(module)
        log_gpu_memory_usage("After FSDP", logger=None)

        if not self.engine_config.forward_only:
            # Initialize optimizer with model parameters and config settings
            optimizer = self._build_optimizer(module)
            # Create learning rate scheduler with warmup and decay settings
            lr_scheduler = self._build_lr_scheduler(optimizer)
        else:
            optimizer = None
            lr_scheduler = None

        self.module = module
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def train_mode(self, **kwargs):
        """
        Return a context manager that switches to training mode with FSDP-specific handling.

        Includes parameter and optimizer offload entry/exit.
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Return a context manager that switches to evaluation mode with FSDP-specific handling.

        Includes activation offload entry/exit.
        """
        return EngineEvalModeCtx(self, **kwargs)

    @contextmanager
    def continuing(self, cache):
        """Forwards inside continue ``cache`` (a transformers ``Cache``): they attend to the context it
        holds, at the positions their ``position_ids`` give, and append their own to it."""
        self._cache = cache
        try:
            yield
        finally:
            self._cache = None

    def get_data_parallel_rank(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh["dp"].get_local_rank()
        else:
            return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        return torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size

    def get_data_parallel_group(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh.get_group(mesh_dim="dp")
        else:
            return torch.distributed.group.WORLD

    def get_model_parallel_group(self):
        raise NotImplementedError

    def get_context_parallel_group(self):
        raise NotImplementedError

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> list[TensorDict]:
        # note that the global_batch_size should include data on all the dp
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)

        # compute num_tokens in global batch for loss normalization
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        # a rank-local forward (the cached teacher's, over gathered parameters) must run no dp collective
        if not tu.get_non_tensor_data(data=data, key="rank_local", default=False):
            torch.distributed.all_reduce(
                batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        # offloaded activations of every rank sit in one host's memory until their backward
        offloads = getattr(getattr(self, "model_config", None), "enable_activation_offload", False)
        stagger = (self.get_data_parallel_rank(), self.get_data_parallel_size()) if offloads and not forward_only else None
        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True, stagger=stagger,
            host_token_budget=getattr(getattr(self, "model_config", None), "activation_offload_max_tokens", None),
        )

        # the split-half gradient measurement (verl.utils.grad_split): half A is the first half of the micro-batches
        split_at = None
        if not forward_only and isinstance(self.module, FSDPModule) and len(micro_batches) >= 2:
            if indices is not None:
                # the packer puts the heaviest micro-batches first; one permutation on every rank keeps the ranks'
                # k-th micro-batches matched and makes each half a random half of the rows
                self._grad_split_calls = getattr(self, "_grad_split_calls", 0) + 1
                order = random.Random(self._grad_split_calls).sample(range(len(micro_batches)), len(micro_batches))
                micro_batches = [micro_batches[i] for i in order]
                indices = [indices[i] for i in order]
            split_at = len(micro_batches) // 2
        half_a, rows = None, [0, 0]

        output_lst = []

        ctx = torch.no_grad() if forward_only else nullcontext()

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__
        # and _build_fsdp_module, so self.scaler may not be set.
        scaler = getattr(self, "scaler", None)

        traced = trace_file.enabled()
        for micro_idx, micro_batch in enumerate(micro_batches):
            # Peaks, not before/after differences: the transient that ends a run is raised
            # inside backward() (an 11.59 GiB allocation there has ended runs), so a
            # boundary sample straddles it. take_peak() folds the outgoing peak into the
            # run-level maxima before resetting, leaving perf/max_memory_allocated_gb intact.
            mb_start = time.time()
            if traced:
                take_peak()
            fwd_peak = bwd_peak = (0, 0)
            with ctx:
                loss, meta_info = self.forward_step(
                    micro_batch, loss_function=loss_function, forward_only=forward_only
                )
                if traced:
                    fwd_peak = take_peak()

                if not forward_only:
                    bwd_start = time.time()
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if traced:
                        bwd_peak = take_peak()
                        trace_file.emit("update/bwd", bwd_start, time.time(), **_gb_args("peak", bwd_peak))
                    # train_batch drops model_output; kept, every micro-batch's outputs would pile up to the end
                    meta_info.pop("model_output", None)

            if split_at is not None:
                rows[micro_idx >= split_at] += len(micro_batch)
                if micro_idx == split_at - 1:
                    half_a = snapshot_grads(self.module)

            if traced:
                trace_file.emit(
                    "update/micro_batch", mb_start, time.time(),
                    **_micro_batch_args(micro_idx, micro_batch),
                    **_gb_args("fwd_peak", fwd_peak), **_gb_args("bwd_peak", bwd_peak),
                    dev_used_gb=_device_used_gb(),
                )
            output_lst.append(meta_info)

        kept = [o["metrics"].pop(SDPO_KEPT_TOKENS_KEY, None) for o in output_lst]
        kept = None if forward_only or not kept or None in kept else sum(kept)

        # postprocess and return
        output = postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        if half_a is not None:
            sums = split_sums(self.module, half_a, self.get_data_parallel_group())
            counts = torch.tensor(rows, dtype=torch.float64, device=get_device_id())
            torch.distributed.all_reduce(counts, group=self.get_data_parallel_group())
            # listed like a micro-batch metric: the dp gather nests each rank's list, which train_mini_batch flattens
            output["metrics"].update({key: [value] for key, value in grad_split_metrics(*sums, *counts.tolist()).items()})
        if kept is not None:
            # the loss divided by batch_num_tokens: its gate's kept count is known only after every forward
            kept = torch.tensor(kept, dtype=torch.float64, device=get_device_id())
            torch.distributed.all_reduce(kept, group=self.get_data_parallel_group())
            if kept.item() > 0:
                scale_grads_(self.module.parameters(), batch_num_tokens.item() / kept.item())
        return output

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        """
        Zero gradients and enforce FSDP grad-clipping logic.
        """
        self.optimizer.zero_grad()

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        assert self.optimizer_config.clip_grad is not None

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__.
        scaler = getattr(self, "scaler", None)

        # Unscale gradients before clip so the clip threshold is applied to true gradient
        # magnitudes, not scaled ones. scaler.step() will skip the update if any grad is inf/nan.
        if scaler is not None:
            scaler.unscale_(self.optimizer)

        if isinstance(self.module, FSDP):
            grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
        elif isinstance(self.module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.module.parameters(), max_norm=self.optimizer_config.clip_grad)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.module.parameters(), max_norm=self.optimizer_config.clip_grad
            )

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if scaler is not None:
            # scaler handles inf/nan skipping internally via _check_inf_per_device.
            scaler.step(self.optimizer)
            scaler.update()
        else:
            # if grad_norm is not finite, skip the update
            if not torch.isfinite(grad_norm):
                print(f"WARN: grad_norm is not finite: {grad_norm}")
                self.optimizer.zero_grad()
            elif getattr(self, "_optimizer_offload_step", False):
                # Gradients are already clipped and finite; only the update needs Adam states.
                try:
                    self.to(device=get_device_name(), model=False, optimizer=True, grad=False)
                    self.optimizer.step()
                finally:
                    self.to(device="cpu", model=False, optimizer=True, grad=False)
            else:
                self.optimizer.step()

        if self._qat_enabled:
            from verl.utils.qat.core import invalidate_all_scales

            invalidate_all_scales(self.module)

        return grad_norm.item()

    def lr_scheduler_step(self):
        """
        Advance FSDP scheduler and return updated learning rate.
        """
        self.lr_scheduler.step()
        lr = self.lr_scheduler.get_last_lr()[0]  # only return the first group
        return lr

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move FSDP model and/or optimizer to CPU or GPU with offload support.
        Note that this function executes irrespective of offload config. It serves as manual control
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if self.engine_config.forward_only:
            # force cpu_offload
            return

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_fsdp_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_fsdp_optimizer(self.optimizer, device)
            gc.collect()
        elif device == "cpu":
            if model:
                offload_fsdp_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_fsdp_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """
        Save FSDP checkpoint, handling parameter offload as needed.
        """
        origin_module_device = next(self.module.parameters()).device.type
        # FSDP2 CPUOffloadPolicy owns placement; moving the module half-moves it and breaks state_dict() (#5995)
        if not self._uses_fsdp2_cpu_offload_policy and (self._is_offload_param or origin_module_device == "cpu"):
            load_fsdp_model_to_gpu(self.module)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """
        Load FSDP checkpoint, restoring parameters and optimizer state.
        """
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.module)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.optimizer)

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        log_gpu_memory_usage("Before load_fsdp_model_to_gpu", logger=logger)

        # FSDP2 CPUOffloadPolicy owns CPU<->GPU placement; calling model.to(device) here
        # leaves the module half-moved and crashes state_dict() below (#5995). The
        # per-DTensor .to(device).full_tensor() below still produces GPU tensors.
        if not self._uses_fsdp2_cpu_offload_policy:
            load_fsdp_model_to_gpu(self.module)

        log_gpu_memory_usage("After load_fsdp_model_to_gpu", logger=logger)

        peft_config = None
        merge_lora = self.model_config.lora.get("merge", False)

        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if hasattr(peft_model, "peft_config"):  # LoRA
            if not merge_lora:
                peft_config = peft_model.peft_config.get("default", None)
                params = collect_lora_params(
                    module=self.module,
                    layered_summon=layered_summon,
                    base_sync_done=base_sync_done,
                )
                if not base_sync_done:
                    params = {replace_lora_wrapper(k, peft_config): v for k, v in params.items()}
            else:  # merge lora
                with merged_lora_context(self.module, backup_adapters=True):
                    params = self.module.state_dict()
                    params = normalize_peft_param_name(params)
        else:
            params = self.module.state_dict()

        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))

        log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)
        log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

        if peft_config is not None and base_sync_done:
            per_tensor_param = params.items()
        else:
            device = get_device_id()  # used when fsdp2 set cpu_offload_policy
            # TODO: cast fp32 to bf16 to reduce weight sync overhead, need more fine-grained control, e.g MoE gate
            per_tensor_param = (
                (
                    name,
                    param.to(device, non_blocking=True).full_tensor().to(torch.bfloat16, non_blocking=True)
                    if isinstance(param, DTensor)
                    else param,
                )
                for name, param in params.items()
            )

        if self._qat_enabled:
            from verl.utils.qat.quantizer import QATQuantizer
            from verl.utils.torch_dtypes import PrecisionType

            mixed_precision_config = self.engine_config.mixed_precision
            if mixed_precision_config is not None:
                param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            else:
                param_dtype = torch.bfloat16

            quantizer = QATQuantizer(
                mode=self._qat_config.mode,
                group_size=self._qat_config.group_size,
                ignore_patterns=list(self._qat_config.ignore_patterns),
                device=torch.device(get_device_id()),
                param_dtype=param_dtype,
            )
            per_tensor_param = quantizer.quantize_with_fusion(
                per_tensor_param,
                target_device=torch.device("cpu"),
            )

        peft_config_dict = peft_config.to_dict() if peft_config is not None else None
        return per_tensor_param, peft_config_dict

    def disable_adapter(self) -> ContextManager:
        return self.module.disable_adapter()


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.engine.engine_config.fsdp_size > 1:
            if fsdp_version(self.engine.module) == 1:
                self.engine.module._handle.reshard(True)
            elif fsdp_version(self.engine.module) == 2:
                self.engine.module.reshard()

        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def _context_switch(self, device):
        if self.disable_auto_offload:
            return
        if device != "cpu" and getattr(self.engine.engine_config, "optimizer_offload_step", False):
            # Preserve the normal parameter/gradient transfer without preloading optimizer states.
            if self.engine.is_param_offload_enabled:
                self.engine.to(device=device, model=True, optimizer=False, grad=True)
            return
        super()._context_switch(device)

    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        step_offload = getattr(self.engine.engine_config, "optimizer_offload_step", False)
        if step_offload and not self.disable_auto_offload:
            if type(self.engine.optimizer) is not torch.optim.AdamW or getattr(self.engine, "scaler", None) is not None:
                raise ValueError("optimizer_offload_step supports ordinary AdamW without a gradient scaler")
        self.prev_step_offload = getattr(self.engine, "_optimizer_offload_step", False)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.train()
        # TrainingWorker nests a manual context inside the automatic one; keep the outer per-update policy.
        self.engine._optimizer_offload_step = self.prev_step_offload or (step_offload and not self.disable_auto_offload)

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        try:
            set_ulysses_sequence_parallel_group(self.prev_sp_group)
            self.engine.optimizer_zero_grad()
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.engine._optimizer_offload_step = self.prev_step_offload



_MICRO_BATCH_ARGS_WARNED = False


def _scalar(value):
    """First element of a per-row field, which reaches here as a nested or plain tensor,
    or as a list once TensorDict has unwrapped a NonTensorStack."""
    if isinstance(value, torch.Tensor):
        flat = value.values() if value.is_nested else value.reshape(-1)
        return int(flat[0]) if flat.numel() else None
    if isinstance(value, (list, tuple)) and value:
        return _scalar(value[0]) if isinstance(value[0], (list, tuple, torch.Tensor)) else int(value[0])
    return None


def _micro_batch_args(micro_idx, micro_batch) -> dict:
    """Identity of a micro-batch, so a slow or fat step can be traced back to its trajectory.

    Diagnostics must never take a run down, so a field that cannot be read is dropped and
    reported once rather than raised."""
    global _MICRO_BATCH_ARGS_WARNED
    args = {"micro": micro_idx, "rows": int(len(micro_batch))}
    keys = set(micro_batch.keys())
    try:
        if "input_ids" in keys:
            ids = micro_batch.get("input_ids")
            if ids.is_nested:
                args["total_nnz"] = int(ids.offsets()[-1])
        if "traj_id" in keys:
            args["traj_id"] = _scalar(tu.get(micro_batch, "traj_id"))
        if "loss_mask" in keys:
            mask = micro_batch.get("loss_mask")
            args["supervised_tok"] = int(mask.values().sum() if mask.is_nested else mask.sum())
    except Exception as exc:  # noqa: BLE001
        if not _MICRO_BATCH_ARGS_WARNED:
            _MICRO_BATCH_ARGS_WARNED = True
            print(f"trace: micro-batch args partially unavailable: {type(exc).__name__}: {exc}", flush=True)
    return args


def _gb_args(prefix: str, peak: tuple) -> dict:
    allocated, reserved = peak
    return {f"{prefix}_alloc_gb": round(allocated / 2**30, 3), f"{prefix}_resv_gb": round(reserved / 2**30, 3)}


def _device_used_gb() -> float:
    """What the device holds, the memory PyTorch's own counters leave out included."""
    free, total = get_torch_device().mem_get_info()
    return round((total - free) / 2**30, 3)


def _trace_lm_head(logits_rmpad, keep_idx, output_args, input_ids) -> None:
    """Record how wide the lm_head went: span-only keeps hinted positions, a fallback keeps
    the whole packed sequence and pays vocab-width memory on every token."""
    if not trace_file.enabled():
        return
    now = time.time()
    n_rows = int(logits_rmpad.shape[0])
    total_nnz = int(output_args.get("total_nnz") or 0)
    if not total_nnz:
        try:
            total_nnz = int(input_ids.offsets()[-1])
        except (AttributeError, IndexError, RuntimeError):
            total_nnz = n_rows
    trace_file.emit(
        "lm_head",
        now,
        now,
        role="student" if torch.is_grad_enabled() else "teacher",
        span_only=keep_idx is not None,
        n_rows=n_rows,
        total_nnz=total_nnz,
        vocab=int(logits_rmpad.shape[-1]),
        logits_gib=round(logits_rmpad.numel() * logits_rmpad.element_size() / 2**30, 4),
    )


def _is_unit_temperature(temperature) -> bool:
    """Whether dividing the logits by ``temperature`` is a no-op; a host scalar answers without a device sync."""
    if isinstance(temperature, torch.Tensor):
        return bool((temperature == 1).all())
    return float(temperature) == 1.0


@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithLMHead(FSDPEngine):
    def prepare_model_inputs(self, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        temperature = micro_batch["temperature"]
        temperature_item = temperature
        if use_fused_kernels:
            assert not isinstance(temperature, torch.Tensor), (
                "use_fused_kernels does not support per sample temperature yet"
            )
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        multi_modal_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]

        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]

        # args used to get outputs
        output_args = {}

        if use_remove_padding:
            # support per sample temperature
            # temperature (bsz,)
            # input_ids (bsz, j1)
            temperature_rmpad = verl_F.expand_as_nested(temperature, input_ids).values()  # (total_nnz,)
            temperature_rmpad = temperature_rmpad.unsqueeze(0)  # (1, total_nnz)

            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids_rmpad = input_ids.values().unsqueeze(0)  # (1, total_nnz)
                if position_ids.dim() == 3:
                    position_ids_rmpad = position_ids.values().unsqueeze(1)  # (4, 1, total_nnz)
                else:
                    position_ids_rmpad = position_ids.values().unsqueeze(0)  # (1, total_nnz)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.use_ulysses_sp:
                is_vlm_model = hasattr(getattr(self.module, "module", self.module).config, "vision_config")
                if is_vlm_model:
                    # vlm model's inputs will be sliced after embedding
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )
                else:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                        skip_position_ids_rmpad=getattr(self, "_veomni_handles_position_ids", False),
                    )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled,
                    position_ids_rmpad=None,
                    sp_size=self.ulysses_sequence_parallel_size,
                )

                temperature_rmpad, _, _ = ulysses_pad_and_slice_inputs(
                    temperature_rmpad, position_ids_rmpad=None, sp_size=self.ulysses_sequence_parallel_size, pad_value=1
                )

                output_args["pad_size"] = pad_size

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)
            temperature_rmpad = temperature_rmpad.squeeze(0)
            output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
            output_args["temperature_rmpad"] = temperature_rmpad

            # only pass input_ids and position_ids to enable flash_attn_varlen

            model_inputs = {
                "input_ids": input_ids_rmpad,
                "attention_mask": None,
                "position_ids": position_ids_rmpad,
            }

            # Row-relative positions to keep at the lm_head; HF's tensor `logits_to_keep`
            # indexes the packed sequence dim.
            keep_positions = micro_batch.get("logits_keep_positions", None)
            if keep_positions is not None:
                assert not self.use_ulysses_sp, "logits_keep_positions does not support ulysses sp"
                assert not use_fused_kernels, "logits_keep_positions does not support fused kernels"
                offsets = input_ids.offsets()
                keep_idx = keep_positions.values() + offsets[:-1].repeat_interleave(
                    keep_positions.offsets().diff()
                )
                model_inputs["logits_to_keep"] = keep_idx
                output_args["logits_keep_idx"] = keep_idx
                output_args["total_nnz"] = int(offsets[-1])

        else:
            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids = micro_batch["input_ids"]
                position_ids = micro_batch["position_ids"]
                pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
                batch_size = micro_batch.batch_size[0]
                seq_len_effective = input_ids.offsets().diff()
                max_seq_len = int(seq_len_effective.max().item())

                input_ids_rmpad_rolled = torch.roll(input_ids.values(), shifts=-1, dims=0)
                output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
                # we store the per sample temperature
                output_args["temperature"] = temperature
                output_args["temperature_is_one"] = _is_unit_temperature(temperature_item)

                input_ids = torch.nested.to_padded_tensor(
                    input_ids, padding=pad_token_id, output_size=(batch_size, max_seq_len)
                )

                if position_ids.dim() == 3:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, 4, max_seq_len)
                    ).transpose(0, 1)  # (4, batch_size, max_seq_len)
                else:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, max_seq_len)
                    )
                    # Pads continue each row's positions rather than resetting to 0. A
                    # reset reads to transformers as a packed-sequence boundary
                    # (masking_utils.find_packed_sequence_indices), which it only ever
                    # looks for when the 2D mask is None and no cache is live -- exactly
                    # this call, since forward_step passes use_cache=False. It then builds
                    # a document mask and forbids the is_causal skip, so SDPA takes the
                    # math kernel and materialises (bsz x heads x L x L) anyway: 21.20 GiB
                    # on two teacher sub-rows of 18.9k. Dropping the mask and
                    # keeping the positions monotonic are one fix, not two -- either alone
                    # leaves the mask materialised. Only pad slots change value; every real
                    # position keeps its own, so nothing the loss reads moves.
                    ramp = torch.arange(max_seq_len, device=position_ids.device)
                    pad_slots = ramp.unsqueeze(0) >= seq_len_effective.unsqueeze(1)
                    last_real = position_ids.gather(1, (seq_len_effective - 1).unsqueeze(1))
                    position_ids = torch.where(
                        pad_slots,
                        last_real + 1 + (ramp.unsqueeze(0) - seq_len_effective.unsqueeze(1)),
                        position_ids,
                    )

                # No mask at all. `to_padded_tensor` pads every row on the RIGHT, and a
                # causal LM cannot let a trailing pad reach an earlier position, so each
                # real position attends to exactly the keys it would attend to unpadded;
                # only real positions are ever read back out (the keep_idx gather, or the
                # narrow over cu_seqlens below), so what the pad positions compute is
                # discarded. Passing the mask instead disqualifies SDPA's flash backend and
                # the math kernel materialises the whole (bsz x heads x L x L) score matrix:
                # one row of 31.7k over 16 heads cost 29.93 GiB, and two teacher sub-rows
                # padded to 17.1k cost 17.44 GiB -- the padding, not the sequence, is
                # what makes bsz > 1 quadratic here.
                attention_mask = None

                model_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }

                # Span-only lm_head, padded counterpart of the use_remove_padding=True
                # branch above. HF applies a tensor `logits_to_keep` as
                # hidden_states[:, idx, :] -- the SAME sequence positions for every row --
                # so rows with different spans (the SDPO teacher's spliced sub-rows) go in
                # as the union of their positions, and each row's own slice is gathered
                # back out in prepare_model_outputs. Still bounded by the kept spans
                # instead of the full sequence, which is what makes a 248k-vocab lm_head
                # affordable here.
                keep_positions = micro_batch.get("logits_keep_positions", None)
                if keep_positions is not None:
                    assert not use_fused_kernels, "logits_keep_positions does not support fused kernels"
                    nested_ids = micro_batch["input_ids"]
                    nested_offsets = nested_ids.offsets()
                    keep_rows = list(keep_positions.unbind())
                    # sorted+deduped, so searchsorted maps each row's positions into it
                    keep_union = torch.unique(torch.cat(keep_rows))
                    model_inputs["logits_to_keep"] = keep_union
                    # packed indices, row-major -- same layout and meaning as the rmpad branch
                    output_args["logits_keep_idx"] = keep_positions.values() + nested_offsets[
                        :-1
                    ].repeat_interleave(keep_positions.offsets().diff())
                    output_args["keep_union"] = keep_union
                    output_args["keep_rows"] = keep_rows
                    output_args["total_nnz"] = int(nested_offsets[-1])

            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True
            if use_remove_padding:
                # We have already computed `input_ids_rmpad_rolled` from the *full*
                # global sequence and (when SP>1) SP-sliced it. Pass it into the model
                # so the fused forward uses these labels verbatim instead of redoing
                # `torch.roll` on the local SP shard, which would wrap around the
                # shard boundary rather than the global sequence (issue #6068). This
                # mirrors what the veomni engine already does for fused kernels.
                extra_args["shift_labels"] = output_args["input_ids_rmpad_rolled"].unsqueeze(0)

        model_inputs.update(multi_modal_inputs)
        model_inputs.update(extra_args)
        # the patched forward is class-level and defaults to the fused path, so every call
        # must state its mode once either flag has installed it
        if self.model_config.use_fused_kernels or self.model_config.get("use_chunked_lm_head", False):
            model_inputs["use_fused_kernels"] = use_fused_kernels
        distill_topk = tu.get_non_tensor_data(data=micro_batch, key="chunked_distill_topk", default=None)
        if distill_topk is not None:
            if micro_batch.get("teacher_seq_meta", None) is not None:
                if "keep_union" in output_args:
                    raise NotImplementedError(
                        "the chunked head returns reductions instead of logits, and the padded "
                        "span-only branch has no logits to gather each row's span out of; "
                        "span-only already bounds the head on this path, so leave "
                        "use_chunked_lm_head off when logits_keep_positions is set"
                    )
            else:
                keep_rows = output_args.get("keep_rows")
                if keep_rows is not None and not (
                    len(keep_rows) == 1 and torch.equal(keep_rows[0], output_args["keep_union"])
                ):
                    raise NotImplementedError(
                        "the chunked head returns reductions instead of logits, and the padded "
                        "span-only branch has no logits to gather each row's span out of: with "
                        "use_chunked_lm_head it scores one row per micro-batch, its kept positions "
                        "ascending (ppo_micro_batch_size_per_gpu=1, or use_remove_padding)"
                    )
                if not _is_unit_temperature(temperature_item):
                    assert bool((temperature == temperature[0]).all()), (
                        "the chunked head does not support per sample temperature yet"
                    )
                    model_inputs["temperature"] = max(float(temperature[0]), 1e-8)
            model_inputs["distill_topk"] = distill_topk
            model_inputs["distill_chunk_size"] = self.model_config.get("chunked_lm_head_size", 512)
            output_args["chunked_distill"] = True

        # the SDPO teacher scores the student's ids chunk by chunk, so a span's (positions x vocab) logits never exist
        score_ids = micro_batch.get("logits_keep_topk_indices", None)
        if (
            score_ids is not None
            and getattr(self, "_inference_module", None) is None
            and (self.model_config.use_fused_kernels or self.model_config.get("use_chunked_lm_head", False))
        ):
            assert micro_batch.batch_size[0] == 1 and "logits_keep_idx" in output_args, (
                "the chunked teacher head scores the kept positions of one row per call"
            )
            if "keep_union" in output_args:
                assert torch.equal(output_args["keep_rows"][0], output_args["keep_union"]), (
                    "the chunked teacher head reads the kept positions in ascending order"
                )
            model_inputs["distill_indices"] = score_ids.values()
            model_inputs["distill_chunk_size"] = self.model_config.get("chunked_lm_head_size", 512)
            if not _is_unit_temperature(temperature_item):
                model_inputs["temperature"] = max(float(temperature[0]), 1e-8)
            output_args["chunked_distill"] = True

        # the realised token's log-prob at every position, off the fused kernel, next to the kept positions' logits
        if tu.get_non_tensor_data(data=micro_batch, key="all_label_log_probs", default=False):
            if "logits_keep_idx" not in output_args or use_fused_kernels or output_args.get("chunked_distill"):
                raise NotImplementedError(
                    "all_label_log_probs rides the span-only logits pass: it needs logits_keep_positions, "
                    "use_fused_kernels=False on the call and no chunked head"
                )
            if not self.model_config.use_fused_kernels:
                raise ValueError("all_label_log_probs needs the patched forward: set model.use_fused_kernels=True")
            if isinstance(temperature_item, torch.Tensor):
                raise NotImplementedError("all_label_log_probs does not support per sample temperature yet")
            model_inputs["all_label_log_probs"] = True
            model_inputs["temperature"] = temperature_item
            if use_remove_padding:
                model_inputs["shift_labels"] = output_args["input_ids_rmpad_rolled"].unsqueeze(0)

        return model_inputs, output_args

    @staticmethod
    def _chunked_head_outputs(output, output_args, input_ids, model_output, needs_logits) -> torch.Tensor:
        """Put the chunked head's reductions on the packed sequence in ``model_output``; returns the label log-probs."""
        if needs_logits:
            raise NotImplementedError(
                "the chunked head returns reductions, not logits, so entropy and "
                "sum_pi_squared cannot be derived from it"
            )
        keep_idx = output_args.get("logits_keep_idx")
        total_nnz = output_args.get("total_nnz")
        log_probs = output.log_probs.squeeze(0)
        reductions = {"topk_logps": output.topk_logps.squeeze(0)}
        if output.topk_indices is not None:
            reductions["topk_indices"] = output.topk_indices.squeeze(0)
        if keep_idx is not None:
            log_probs = log_probs.new_zeros(total_nnz).index_copy_(0, keep_idx, log_probs)
        cu_seqlens = input_ids.offsets()
        for name, value in reductions.items():
            if keep_idx is not None:
                value = value.new_zeros((total_nnz, *value.shape[1:])).index_copy_(0, keep_idx, value)
            model_output[name] = torch.nested.nested_tensor_from_jagged(value, cu_seqlens)
        return log_probs

    def _span_heads(self, logits, labels, keep_idx, micro_batch, processor, calculate_entropy, use_topk):
        """Label log-probs, entropy and the distillation processor's outputs over (kept positions, vocab) logits.
        Under autograd they run a chunk of positions at a time and each chunk is recomputed in the backward, so a long
        hinted span never holds its float32 (positions x vocab) intermediates at once."""
        names = []

        def heads(logits_piece, labels_piece, keep_piece):
            pieces = [logprobs_from_logits(logits=logits_piece, labels=labels_piece, inplace_backward=False)]
            if calculate_entropy:
                pieces.append(self.compute_entropy_from_logits(logits_piece))
            if use_topk:
                outputs = processor(
                    student_logits=logits_piece.unsqueeze(0), data=micro_batch, logits_keep_idx=keep_piece
                )
                names[:] = list(outputs)
                pieces.extend(outputs[name].squeeze(0) for name in names)
            return tuple(pieces)

        if torch.is_grad_enabled() and logits.requires_grad:
            size = max(1, self.model_config.get("chunked_lm_head_size", 512))
            pieces = [
                torch.utils.checkpoint.checkpoint(
                    heads,
                    logits[start : start + size],
                    labels[start : start + size],
                    keep_idx[start : start + size],
                    use_reentrant=False,
                )
                for start in range(0, logits.shape[0], size)
            ]
            merged = [torch.cat(column) for column in zip(*pieces, strict=True)]
        else:
            merged = list(heads(logits, labels, keep_idx))
        log_probs = merged.pop(0)
        entropy = merged.pop(0) if calculate_entropy else None
        return log_probs, entropy, dict(zip(names, merged, strict=True))

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        calculate_sum_pi_squared = tu.get_non_tensor_data(
            data=micro_batch, key="calculate_sum_pi_squared", default=False
        )
        distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)

        if calculate_sum_pi_squared and use_fused_kernels:
            raise NotImplementedError(
                "calculate_sum_pi_squared=True is not supported with use_fused_kernels=True: "
                "fused kernels do not materialize the full logits tensor needed for Σπ²."
            )

        model_output = {}

        input_ids = micro_batch["input_ids"]

        if use_remove_padding:
            input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
            temperature_rmpad = output_args["temperature_rmpad"]

            if use_fused_kernels:
                # temperature is singleton
                log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                # When the fused kernel also computed top-K distillation
                # (veomni's chunk_topk_distill path), extract the per-token
                # distillation outputs and store them as nested tensors —
                # same model_output keys as the eager logit-processor path.
                if distillation_use_topk:
                    aux_outputs = getattr(output, "fused_linear_aux", None)
                    if aux_outputs is None or aux_outputs.distillation_losses is None:
                        raise ValueError(
                            "Top-k distillation asked for logits from a fused forward that does not "
                            "produce them. Pass use_fused_kernels=False on this call (update_actor "
                            "and the SDPO teacher already do)."
                        )
                    if aux_outputs is not None and aux_outputs.distillation_losses is not None:
                        cu_seqlens = input_ids.offsets()
                        for field_name in ("distillation_losses", "student_mass", "teacher_mass"):
                            v = getattr(aux_outputs, field_name).squeeze(0)
                            if self.use_ulysses_sp:
                                pad_size = output_args["pad_size"]
                                v = gather_outputs_and_unpad(v, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                            model_output[field_name] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)
            elif output_args.get("chunked_distill"):
                log_probs = self._chunked_head_outputs(
                    output, output_args, input_ids, model_output, calculate_entropy or calculate_sum_pi_squared
                )

            else:
                keep_idx = output_args.get("logits_keep_idx")
                labels_rmpad = input_ids_rmpad_rolled
                if keep_idx is not None:
                    assert not calculate_sum_pi_squared, "logits_keep_positions does not support sum_pi_squared"
                    temperature_rmpad = temperature_rmpad[keep_idx]
                    labels_rmpad = labels_rmpad[keep_idx]

                logits_rmpad = output.logits.squeeze(0)  # (total_nnz or n_keep, vocab_size)
                _trace_lm_head(logits_rmpad, keep_idx, output_args, input_ids)
                logits_rmpad.div_(temperature_rmpad.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype))

                # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                inplace_backward = True
                if calculate_entropy:
                    inplace_backward = False
                log_probs = logprobs_from_logits(
                    logits=logits_rmpad,
                    labels=labels_rmpad,
                    inplace_backward=inplace_backward,
                )
                if keep_idx is not None:
                    log_probs = log_probs.new_zeros(output_args["total_nnz"]).index_copy_(0, keep_idx, log_probs)

                # compute entropy
                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                    else:
                        entropy_rmpad = torch.utils.checkpoint.checkpoint(
                            self.compute_entropy_from_logits, logits_rmpad
                        )
                    if keep_idx is not None:
                        entropy_rmpad = entropy_rmpad.new_zeros(output_args["total_nnz"]).index_copy_(
                            0, keep_idx, entropy_rmpad
                        )

                # compute sum_pi_squared (Σπ²) for optimal-baseline advantage estimators
                if calculate_sum_pi_squared:
                    sum_pi_squared_rmpad = verl_F.calculate_sum_pi_squared_from_logits(logits_rmpad)

                # logits_processor_func return tensors with shape (1, total_nnz/sp_size)
                if distillation_use_topk:
                    processor_kwargs = {} if keep_idx is None else {"logits_keep_idx": keep_idx}
                    with trace_file.span("update/topk", rows=int(logits_rmpad.shape[0])):
                        outputs = logits_processor_func(
                            student_logits=logits_rmpad.unsqueeze(0), data=micro_batch, **processor_kwargs
                        )
                    cu_seqlens = input_ids.offsets()
                    for k, v in outputs.items():
                        v = v.squeeze(0)
                        if keep_idx is not None:
                            v = v.new_zeros((output_args["total_nnz"], *v.shape[1:])).index_copy_(0, keep_idx, v)
                        assert v.shape[0] == log_probs.shape[0], (
                            f"log_probs shape: {log_probs.shape}, {k} shape: {v.shape}"
                        )
                        if self.use_ulysses_sp:
                            pad_size = output_args["pad_size"]
                            v = gather_outputs_and_unpad(v, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                        model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

            # gather log_prob if sp > 1
            if self.use_ulysses_sp:
                pad_size = output_args["pad_size"]

                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(
                    log_probs,
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=pad_size,
                )
                if calculate_entropy:
                    entropy_rmpad = gather_outputs_and_unpad(
                        entropy_rmpad,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                if calculate_sum_pi_squared:
                    sum_pi_squared_rmpad = gather_outputs_and_unpad(
                        sum_pi_squared_rmpad,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                if calculate_entropy:
                    entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                if calculate_sum_pi_squared:
                    sum_pi_squared = torch.nested.nested_tensor_from_jagged(sum_pi_squared_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        elif output_args.get("chunked_distill") and output_args.get("logits_keep_idx") is not None:
            assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not implemented"
            log_probs = self._chunked_head_outputs(
                output, output_args, input_ids, model_output, calculate_entropy or calculate_sum_pi_squared
            )
            log_probs = torch.nested.nested_tensor_from_jagged(log_probs, input_ids.offsets())

        elif output_args.get("logits_keep_idx") is not None:
            # Span-only, padded path: the lm_head ran on the union of kept positions, so
            # `output.logits` is (bsz, |union|, vocab) rather than the full sequence.
            # Below mirrors the use_remove_padding=True keep_idx branch verbatim -- gather
            # each row's own positions, work in the packed layout, scatter the reductions
            # back over total_nnz -- so both paths produce identical fields.
            assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not implemented"
            assert not calculate_sum_pi_squared, "logits_keep_positions does not support sum_pi_squared"
            keep_idx = output_args["logits_keep_idx"]
            keep_union = output_args["keep_union"]
            keep_rows = output_args["keep_rows"]
            total_nnz = output_args["total_nnz"]
            cu_seqlens = input_ids.offsets()

            logits_union = output.logits  # (bsz, |union|, vocab)
            if len(keep_rows) == 1 and torch.equal(keep_rows[0], keep_union):
                logits_rmpad = logits_union[0]  # the row is the union: nothing to select, nothing to copy
            else:
                # row-major concat, matching how keep_idx was built from keep_positions.values()
                logits_rmpad = torch.cat(
                    [
                        logits_union[i].index_select(0, torch.searchsorted(keep_union, row))
                        for i, row in enumerate(keep_rows)
                    ],
                    dim=0,
                )  # (n_keep_total, vocab)

            # per-position temperature, restricted to the kept positions
            if not output_args.get("temperature_is_one", False):
                temperature_keep = output_args["temperature"].repeat_interleave(cu_seqlens.diff())[keep_idx]
                logits_rmpad = logits_rmpad / temperature_keep.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype)

            labels_keep = output_args["input_ids_rmpad_rolled"][keep_idx]
            log_probs, entropy_keep, outputs = self._span_heads(
                logits_rmpad,
                labels_keep,
                keep_idx,
                micro_batch,
                logits_processor_func,
                calculate_entropy,
                distillation_use_topk,
            )
            log_probs = log_probs.new_zeros(total_nnz).index_copy_(0, keep_idx, log_probs)

            if calculate_entropy:
                entropy = entropy_keep.new_zeros(total_nnz).index_copy_(0, keep_idx, entropy_keep)

            for k, v in outputs.items():
                v = v.new_zeros((total_nnz, *v.shape[1:])).index_copy_(0, keep_idx, v)
                assert v.shape[0] == log_probs.shape[0], f"log_probs shape: {log_probs.shape}, {k} shape: {v.shape}"
                model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

            log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
            if calculate_entropy:
                entropy = torch.nested.nested_tensor_from_jagged(entropy, cu_seqlens)

        else:  # not using rmpad and no ulysses sp
            response_length = tu.get_non_tensor_data(data=micro_batch, key="max_response_length", default=1024)
            if use_fused_kernels:
                if pad_mode == DatasetPadMode.NO_PADDING:
                    # The fused kernel scored every position of the right-padded rows, so
                    # hand back each row's real prefix as nested over cu_seqlens -- the
                    # same contract the logits branch below produces. The legacy slice
                    # under this fixed-width layout returns a (bsz, response_length)
                    # padded tensor whose rows response_from_nested/no_padding_2_padding
                    # then mis-slice into empty ones: a vanilla PPO update has seen
                    # old_log_probs of width 0 against a 44758-token log_prob. The label
                    # at each row's last real position is the pad token (per-row roll),
                    # matching the packed roll's row-crossing label there: both are
                    # garbage, and every consumer drops that position via its -1 shift.
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    starts = torch.zeros_like(seq_lengths)

                    def _rows_to_nested(padded: torch.Tensor) -> torch.Tensor:
                        rows = torch.nested.narrow(padded, 1, starts, seq_lengths, layout=torch.jagged)
                        return torch.nested.nested_tensor_from_jagged(
                            torch.cat([t for t in rows.unbind()]), cu_seqlens
                        )

                    log_probs = _rows_to_nested(output.log_probs)
                    if calculate_entropy:
                        entropy = _rows_to_nested(output.entropy)
                else:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:
                logits = output.logits  # (bsz, response_length, vocab_size)
                temperature = output_args["temperature"]  # (bsz,)
                temperature = temperature.unsqueeze(-1).unsqueeze(-1)
                scale = temperature.clamp(min=1e-8).to(logits.dtype)
                # SFT runs at temperature 1: dividing would rewrite the whole
                # (tokens x 248k vocab) tensor to no effect
                if not output_args.get("temperature_is_one", False):
                    logits.div_(scale)

                if calculate_sum_pi_squared:
                    sum_pi_squared = verl_F.calculate_sum_pi_squared_from_logits(logits)

                if pad_mode == DatasetPadMode.NO_PADDING:
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    # also consumed by the sum_pi_squared narrow further down
                    starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                    if int(seq_lengths.sum()) == logits.shape[0] * logits.shape[1]:
                        # nothing was padded (always so at micro_batch_size_per_gpu=1):
                        # narrow+cat would copy the whole full-vocab tensor for nothing
                        logits_rmpad = logits.reshape(-1, logits.shape[-1])
                    else:
                        logits = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
                        logits_rmpad = torch.cat([t for t in logits.unbind()])
                    input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
                    log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

                    if calculate_entropy:
                        # same flag-aware entropy as the rmpad path, on the same (tokens, vocab)
                        # layout: the chunked variant splits dim 0, and the raw call materializes
                        # fp32 full-vocab logits (37k tokens x 248k vocab = 37 GiB on Qwen3.5)
                        if not self.engine_config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                    # Mirror the use_remove_padding=True branch (see verl#6293).
                    # No Ulysses SP gather here: this branch is the no-SP path
                    # (log_probs is also not gathered) and pad_size is only
                    # populated in output_args along the use_remove_padding=True
                    # path of prepare_model_inputs.
                    if distillation_use_topk:
                        outputs = logits_processor_func(student_logits=logits_rmpad.unsqueeze(0), data=micro_batch)
                        for k, v in outputs.items():
                            v = v.squeeze(0)
                            assert v.shape[0] == log_probs.shape[0], (
                                f"log_probs shape: {log_probs.shape}, {k} shape: {v.shape}"
                            )
                            model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

                    # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                    log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                    if calculate_entropy:
                        entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = torch.nested.narrow(
                            sum_pi_squared, 1, starts, seq_lengths, layout=torch.jagged
                        )
                        sum_pi_squared_rmpad = torch.cat([t for t in sum_pi_squared.unbind()])
                        sum_pi_squared = torch.nested.nested_tensor_from_jagged(sum_pi_squared_rmpad, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        if tu.get_non_tensor_data(data=micro_batch, key="all_label_log_probs", default=False):
            cu_seqlens = input_ids.offsets()
            if use_remove_padding:
                label_log_probs = output.log_probs.reshape(-1)
            else:
                label_log_probs = torch.cat(
                    [row[:n] for row, n in zip(output.log_probs, cu_seqlens.diff().tolist(), strict=True)]
                )
            model_output["all_label_log_probs"] = torch.nested.nested_tensor_from_jagged(label_log_probs, cu_seqlens)

        model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy
        if calculate_sum_pi_squared:
            model_output["sum_pi_squared"] = sum_pi_squared

        return model_output

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        # factual, not interpreted: old_log_prob and the SDPO teacher are both forward-only,
        # and only the enclosing trainer phase tells them apart
        with trace_file.span("update/fwd", role="inference" if forward_only else "student"):
            return self._forward_step_inner(micro_batch, loss_function, forward_only)

    def _forward_step_inner(self, micro_batch: TensorDict, loss_function, forward_only):
        device_name = get_device_name()
        # actually, we should avoid assigning like this...
        micro_batch = micro_batch.to(get_device_id())
        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)

        # Honor mixed_precision.param_dtype resolved during FSDP setup. When dtype is fp32,
        # autocast is a no-op at best and a footgun at worst, so skip it entirely.
        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__
        # and _build_fsdp_module, so self._autocast_dtype may not be set.
        autocast_dtype = getattr(self, "_autocast_dtype", torch.bfloat16)
        autocast_ctx: ContextManager = (
            nullcontext()
            if autocast_dtype == torch.float32
            else torch.autocast(device_type=device_name, dtype=autocast_dtype)
        )
        with autocast_ctx:
            forward_module = self.module
            if forward_only and self._inference_module is not None:
                forward_module = self._inference_module
            # without a cache to continue, use_cache=False keeps the model from thinking it is generating
            cache = getattr(self, "_cache", None)
            cache_kwargs = {"use_cache": False} if cache is None else {"past_key_values": cache, "use_cache": True}
            raw_output = forward_module(**model_inputs, **cache_kwargs)

            model_output = self.prepare_model_outputs(
                output=raw_output, output_args=output_args, micro_batch=micro_batch, logits_processor_func=loss_function
            )

            if loss_function is not None:
                with trace_file.span("update/loss"):
                    loss, metrics = loss_function(
                        model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                    )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss = torch.tensor(1.0, device=device_name)
                metrics = {}

            # Detach model outputs before they are appended to forward_backward_batch's
            # output_lst: they are only consumed for metrics/postprocessing after backward,
            # and keeping their grad_fn alive retains part of every micro-batch's autograd
            # graph until the whole batch finishes. With PEFT (enable_input_require_grads)
            # this pins the checkpointed embedding output plus its gradient buffer per
            # micro-batch (~2 x [total_nnz, hidden] for long sequences), which accumulates
            # across micro-batches and OOMs the actor update.
            model_output = {
                key: value.detach() if torch.is_tensor(value) and value.grad_fn is not None else value
                for key, value in model_output.items()
            }
            output = {
                "model_output": model_output,
                "loss": loss.detach().item(),
                "metrics": metrics,
            }

            return loss, output


@EngineRegistry.register(model_type="value_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithValueHead(FSDPEngineWithLMHead):
    """
    The only difference between critic and actor is how the raw model output is processed
    """

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)

        input_ids = micro_batch["input_ids"]
        if use_remove_padding:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values_rmpad = output[2].squeeze(0)
            else:
                values_rmpad = output.logits
                values_rmpad = values_rmpad.squeeze(0)  # (total_nnz, 1)
                # critic model arch is like Qwen3ForTokenClassfication and num_labels=1
                # so we squeeze the last dimension here to get the value for each token
                values_rmpad = values_rmpad.squeeze(-1)

            # gather output if sp > 1
            if self.use_ulysses_sp:
                pad_size = output_args["pad_size"]
                values_rmpad = gather_outputs_and_unpad(values_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values = output[2]
            else:
                values = output.logits.squeeze(-1)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                seq_lengths = cu_seqlens.diff()
                starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                values = torch.nested.narrow(values, 1, starts, seq_lengths, layout=torch.jagged)
                values_rmpad = torch.cat([t for t in values.unbind()])
                # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        return {"values": values}
