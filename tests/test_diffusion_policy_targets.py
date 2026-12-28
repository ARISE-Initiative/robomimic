"""Check the Diffusion Policy training loss without a dataset or a full U-Net."""

import unittest
from unittest.mock import patch

import torch
from diffusers import DDIMScheduler, DDPMScheduler

from robomimic.algo.diffusion_policy import DiffusionPolicyUNet
from robomimic.config.diffusion_policy_config import DiffusionPolicyConfig


class TestDiffusionTargets(unittest.TestCase):
    def test_training_loss(self):
        policy = DiffusionPolicyUNet.__new__(DiffusionPolicyUNet)
        policy.algo_config = DiffusionPolicyConfig().algo
        policy.device = torch.device("cpu")
        policy.obs_shapes = {"state": (3,)}
        policy.ac_dim = 2
        actions = torch.linspace(-1, 1, 64).reshape(2, 16, 2)
        batch = {"obs": {"state": torch.zeros(2, 2, 3)}, "goal_obs": None, "actions": actions}
        noise = torch.ones_like(actions)
        timesteps = torch.tensor([10, 90])
        policy.nets = {"policy": {
            "obs_encoder": lambda obs, goal: obs["state"],
            "noise_pred_net": lambda x, t, global_cond: torch.full_like(x, 0.25),
        }}

        for scheduler in (DDPMScheduler, DDIMScheduler):
            for kind in ("epsilon", "sample", "v_prediction"):
                with self.subTest(scheduler=scheduler.__name__, prediction_type=kind):
                    policy.noise_scheduler = scheduler(num_train_timesteps=100, prediction_type=kind)
                    alpha = policy.noise_scheduler.alphas_cumprod[timesteps, None, None]
                    target = {
                        "epsilon": noise,
                        "sample": actions,
                        "v_prediction": alpha.sqrt() * noise - (1 - alpha).sqrt() * actions,
                    }[kind]
                    with patch("torch.randn", return_value=noise), patch("torch.randint", return_value=timesteps):
                        info = policy.train_on_batch(batch, epoch=1, validate=True)
                    torch.testing.assert_close(info["losses"]["l2_loss"], (target - 0.25).square().mean())
