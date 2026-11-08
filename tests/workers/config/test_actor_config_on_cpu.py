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
import unittest

from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    ActorConfig,
    FSDPActorConfig,
    McoreActorConfig,
    OptimizerConfig,
    PolicyLossConfig,
)
from verl.workers.config.actor import SelfDistillationConfig


class TestActorConfig(unittest.TestCase):
    """Test the ActorConfig dataclass and its variants."""

    def test_config_inheritance(self):
        """Test that the inheritance hierarchy works correctly."""
        megatron_dict = {
            "_target_": "verl.workers.config.McoreActorConfig",
            "strategy": "megatron",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size_per_gpu": 256,
            "clip_ratio": 0.2,
            "optim": {
                "_target_": "verl.workers.config.McoreOptimizerConfig",
                "lr": 0.1,
            },
            "rollout_n": 1,
        }
        fsdp_dict = {
            "_target_": "verl.workers.config.FSDPActorConfig",
            "strategy": "fsdp",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size_per_gpu": 256,
            "clip_ratio": 0.2,
            "optim": {
                "_target_": "verl.workers.config.FSDPOptimizerConfig",
                "lr": 0.1,
            },
            "rollout_n": 1,
        }

        megatron_config = omega_conf_to_dataclass(megatron_dict)
        fsdp_config = omega_conf_to_dataclass(fsdp_dict)

        self.assertIsInstance(megatron_config, ActorConfig)
        self.assertIsInstance(fsdp_config, ActorConfig)

        self.assertEqual(megatron_config.ppo_mini_batch_size, fsdp_config.ppo_mini_batch_size)
        self.assertEqual(megatron_config.clip_ratio, fsdp_config.clip_ratio)

    def test_actor_config_from_yaml(self):
        """Test creating ActorConfig from YAML file."""
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config/actor")):
            cfg = compose(config_name="actor", overrides=["strategy=fsdp", "ppo_micro_batch_size_per_gpu=128"])

        config = omega_conf_to_dataclass(cfg)

        self.assertIsInstance(config, ActorConfig)
        self.assertEqual(config.strategy, "fsdp")

    def test_fsdp_actor_config_from_yaml(self):
        """Test creating FSDPActorConfig from YAML file."""
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config/actor")):
            cfg = compose(config_name="dp_actor", overrides=["strategy=fsdp2", "ppo_micro_batch_size_per_gpu=128"])

        config = omega_conf_to_dataclass(cfg)

        self.assertIsInstance(config, FSDPActorConfig)
        self.assertEqual(config.strategy, "fsdp2")

    def test_megatron_actor_config_from_yaml(self):
        """Test creating McoreActorConfig from YAML file."""
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config/actor")):
            cfg = compose(config_name="megatron_actor", overrides=["ppo_micro_batch_size_per_gpu=128"])

        config = omega_conf_to_dataclass(cfg)

        self.assertIsInstance(config, McoreActorConfig)
        self.assertEqual(config.strategy, "megatron")

    def test_config_get_method(self):
        """Test the get method for backward compatibility."""
        config_dict = {
            "_target_": "verl.workers.config.ActorConfig",
            "strategy": "fsdp",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size_per_gpu": 256,
            "optim": {
                "_target_": "verl.workers.config.OptimizerConfig",
                "lr": 0.1,
            },
            "rollout_n": 1,
        }
        config = omega_conf_to_dataclass(config_dict)

        self.assertEqual(config.get("strategy"), "fsdp")
        self.assertEqual(config.get("ppo_mini_batch_size"), 256)

        self.assertIsNone(config.get("non_existing"))
        self.assertEqual(config.get("non_existing", "default"), "default")

    def test_config_dict_like_access(self):
        """Test dictionary-like access to config fields."""
        config_dict = {
            "_target_": "verl.workers.config.ActorConfig",
            "strategy": "fsdp",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size_per_gpu": 256,
            "optim": {
                "_target_": "verl.workers.config.OptimizerConfig",
                "lr": 0.1,
            },
            "rollout_n": 1,
        }
        config = omega_conf_to_dataclass(config_dict)

        self.assertEqual(config["strategy"], "fsdp")
        self.assertEqual(config["ppo_mini_batch_size"], 256)

        field_names = list(config)
        self.assertIn("strategy", field_names)
        self.assertIn("ppo_mini_batch_size", field_names)

        self.assertGreater(len(config), 0)

    def test_frozen_fields_modification_raises_exception(self):
        """Test that modifying frozen fields raises an exception."""
        config_dict = {
            "_target_": "verl.workers.config.ActorConfig",
            "strategy": "fsdp",
            "ppo_mini_batch_size": 256,
            "ppo_micro_batch_size_per_gpu": 256,
            "optim": {
                "_target_": "verl.workers.config.OptimizerConfig",
                "lr": 0.1,
            },
            "rollout_n": 1,
        }
        config = omega_conf_to_dataclass(config_dict)

        with self.assertRaises(AttributeError):
            config.strategy = "megatron"

        with self.assertRaises(AttributeError):
            config.clip_ratio = 0.5

        config.ppo_mini_batch_size = 512  # This should work since it's not in frozen fields anymore
        self.assertEqual(config.ppo_mini_batch_size, 512)

    def test_actor_config_validation_exceptions(self):
        """Test that ActorConfig.__post_init__ raises appropriate validation exceptions."""
        optim = OptimizerConfig(lr=0.1)
        with self.assertRaises((ValueError, AssertionError)) as cm:
            ActorConfig(
                strategy="fsdp",
                loss_agg_mode="invalid-mode",
                use_dynamic_bsz=True,
                optim=optim,
                ppo_micro_batch_size_per_gpu=4,
                rollout_n=1,
            )
        self.assertIn("Invalid loss_agg_mode", str(cm.exception))

        with self.assertRaises((ValueError, AssertionError)) as cm:
            ActorConfig(
                strategy="fsdp",
                use_dynamic_bsz=False,
                ppo_micro_batch_size=4,
                ppo_micro_batch_size_per_gpu=2,
                optim=optim,
                rollout_n=1,
            )
        self.assertIn("You have set both", str(cm.exception))

        with self.assertRaises((ValueError, AssertionError)) as cm:
            ActorConfig(
                strategy="fsdp",
                use_dynamic_bsz=False,
                ppo_micro_batch_size=None,
                ppo_micro_batch_size_per_gpu=None,
                optim=optim,
                rollout_n=1,
            )
        self.assertIn("Please set at least one", str(cm.exception))

        config = ActorConfig(
            strategy="fsdp",
            use_dynamic_bsz=True,
            ppo_micro_batch_size=None,
            ppo_micro_batch_size_per_gpu=None,
            optim=optim,
            rollout_n=1,
        )
        self.assertIsNotNone(config)  # Should not raise an exception

    def test_fsdp_actor_config_validation_exceptions(self):
        """Test that FSDPActorConfig.validate() raises appropriate validation exceptions."""
        optim = OptimizerConfig(lr=0.1)
        config = FSDPActorConfig(
            strategy="fsdp",
            ulysses_sequence_parallel_size=2,
            use_dynamic_bsz=True,  # Skip batch size validation to focus on FSDP validation
            optim=optim,
            rollout_n=1,
        )

        model_config = {"use_remove_padding": False}
        with self.assertRaises(ValueError) as cm:
            config.validate(n_gpus=8, train_batch_size=256, model_config=model_config)
        self.assertIn("you must enable `use_remove_padding`", str(cm.exception))

    def test_actor_config_validate_method_exceptions(self):
        """Test that ActorConfig.validate() raises appropriate validation exceptions."""
        optim = OptimizerConfig(lr=0.1)
        config = ActorConfig(
            strategy="fsdp",
            use_dynamic_bsz=False,
            ppo_mini_batch_size=256,
            ppo_micro_batch_size=8,
            ppo_micro_batch_size_per_gpu=None,  # Ensure only one batch size setting is used
            optim=optim,
            rollout_n=1,
        )

        with self.assertRaises(ValueError) as cm:
            config.validate(n_gpus=8, train_batch_size=128)
        self.assertIn("train_batch_size", str(cm.exception))

        with self.assertRaises(ValueError) as cm:
            config.validate(n_gpus=16, train_batch_size=512)
        self.assertIn("must be >= n_gpus", str(cm.exception))

    def test_traj_mean_needs_one_mini_batch_one_epoch_and_sdpo(self):
        """traj-mean-token-mean divides by a whole-batch trajectory count, so the config has to
        describe one optimizer step over the whole batch; caught before any rollout."""

        def config(**overrides):
            kwargs = dict(
                strategy="fsdp",
                loss_agg_mode="traj-mean-token-mean",
                policy_loss=PolicyLossConfig(loss_mode="sdpo"),
                ppo_mini_batch_size=128,
                ppo_epochs=1,
                ppo_micro_batch_size_per_gpu=1,
                optim=OptimizerConfig(lr=0.1),
                rollout_n=1,
            )
            kwargs.update(overrides)
            return ActorConfig(**kwargs)

        config().validate(n_gpus=4, train_batch_size=128)

        with self.assertRaises(ValueError) as cm:
            config(ppo_mini_batch_size=64).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("one optimizer step over the whole batch", str(cm.exception))
        self.assertIn("got 64 and 128", str(cm.exception))

        with self.assertRaises(ValueError) as cm:
            config(ppo_epochs=2).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("ppo_epochs == 1 (got 2)", str(cm.exception))

        with self.assertRaises(ValueError) as cm:
            config(policy_loss=PolicyLossConfig(loss_mode="vanilla")).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("needs policy_loss.loss_mode=sdpo", str(cm.exception))

        # the other modes keep the mini-batch free
        config(loss_agg_mode="seq-mean-token-mean", ppo_mini_batch_size=64).validate(n_gpus=4, train_batch_size=128)

        # a fixed count of optimizer steps is several steps, so only the other modes take it
        with self.assertRaises(ValueError) as cm:
            config(ppo_num_mini_batches=4).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("ppo_num_mini_batches splits a batch", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            config(loss_agg_mode="seq-mean-token-mean", ppo_num_mini_batches=0).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("must be positive", str(cm.exception))
        config(loss_agg_mode="seq-mean-token-mean", ppo_num_mini_batches=4).validate(n_gpus=4, train_batch_size=128)

    def test_the_outcome_term_needs_sdpo_and_a_count_of_its_own(self):
        """success_nll_coef divides by the solved trajectories apart from the distillation rows' count: one
        optimizer step under traj-mean-token-mean, or seq-mean-token-mean split into a fixed number of steps;
        a negative coefficient is refused on its own."""

        def config(coef, **overrides):
            kwargs = dict(
                strategy="fsdp",
                loss_agg_mode="traj-mean-token-mean",
                policy_loss=PolicyLossConfig(loss_mode="sdpo"),
                ppo_mini_batch_size=128,
                ppo_epochs=1,
                ppo_micro_batch_size_per_gpu=1,
                optim=OptimizerConfig(lr=0.1),
                rollout_n=1,
                self_distillation=SelfDistillationConfig(success_nll_coef=coef),
            )
            kwargs.update(overrides)
            return ActorConfig(**kwargs)

        config(0.3).validate(n_gpus=4, train_batch_size=128)
        config(0.0, loss_agg_mode="token-mean").validate(n_gpus=4, train_batch_size=128)
        config(0.3, loss_agg_mode="seq-mean-token-mean", ppo_num_mini_batches=4).validate(
            n_gpus=4, train_batch_size=128
        )
        with self.assertRaises(ValueError) as cm:
            config(0.3, loss_agg_mode="seq-mean-token-mean").validate(n_gpus=4, train_batch_size=128)
        self.assertIn("needs ppo_num_mini_batches", str(cm.exception))
        for mode in ("token-mean", "seq-mean-token-sum"):
            with self.assertRaises(ValueError) as cm:
                config(0.3, loss_agg_mode=mode, ppo_num_mini_batches=4).validate(n_gpus=4, train_batch_size=128)
            self.assertIn("success_nll_coef needs", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            config(
                0.3,
                loss_agg_mode="seq-mean-token-mean",
                ppo_num_mini_batches=4,
                policy_loss=PolicyLossConfig(loss_mode="vanilla"),
            ).validate(n_gpus=4, train_batch_size=128)
        self.assertIn("success_nll_coef needs", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(success_nll_coef=-0.1)
        self.assertIn("success_nll_coef must be >= 0", str(cm.exception))

    def test_the_pg_term_needs_sdpo_seq_mean_and_a_step_count(self):
        """pg_coef divides its rows by a known number of optimizer steps under seq-mean-token-mean."""

        def config(**overrides):
            kwargs = dict(
                strategy="fsdp",
                loss_agg_mode="seq-mean-token-mean",
                ppo_num_mini_batches=4,
                policy_loss=PolicyLossConfig(loss_mode="sdpo"),
                ppo_mini_batch_size=128,
                ppo_epochs=1,
                ppo_micro_batch_size_per_gpu=1,
                optim=OptimizerConfig(lr=0.1),
                rollout_n=8,
                self_distillation=SelfDistillationConfig(pg_coef=1.0),
            )
            kwargs.update(overrides)
            return ActorConfig(**kwargs)

        config().validate(n_gpus=4, train_batch_size=128)
        for bad in (dict(ppo_num_mini_batches=None), dict(loss_agg_mode="token-mean"),
                    dict(policy_loss=PolicyLossConfig(loss_mode="vanilla"))):
            with self.assertRaises(ValueError) as cm:
                config(**bad).validate(n_gpus=4, train_batch_size=128)
            self.assertIn("pg_coef needs", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(pg_coef=-1.0)
        self.assertIn("pg_coef must be >= 0", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(pg_failures=False)
        self.assertIn("pg_failures=False routes rows of the policy-gradient term", str(cm.exception))
        self.assertFalse(SelfDistillationConfig(pg_coef=0.7, pg_failures=False).pg_failures)


if __name__ == "__main__":
    unittest.main()
