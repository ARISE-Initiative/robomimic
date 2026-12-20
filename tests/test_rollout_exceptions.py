"""Check checkpoint evaluation statistics against the transitions actually recorded."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np

from robomimic.algo import RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.scripts.run_trained_agent import FileUtils, rollout, run_trained_agent


class TestRolloutExceptions(unittest.TestCase):
    def run_episode(self, steps, success=False, render=False):
        policy = Mock(spec=RolloutPolicy, return_value=np.zeros(2))
        env = Mock(spec=EnvBase)
        env.rollout_exceptions = (RuntimeError,)
        env.get_state.return_value = {"states": np.zeros(3)}
        env.reset_to.return_value = {"pos": np.zeros(1)}
        env.step.side_effect = steps
        env.is_success.return_value = {"task": success}
        env.render.side_effect = RuntimeError("rendering stopped")
        return rollout(policy, env, horizon=3, return_obs=True, render=render, camera_names=["front"])

    def test_exception_on_first_step(self):
        stats, traj = self.run_episode([RuntimeError("simulation stopped")])
        self.assertEqual(stats, {"Return": 0.0, "Horizon": 0, "Success_Rate": 0.0})
        self.assertEqual(len(traj["actions"]), 0)
        self.assertEqual(traj["obs"], {})

    def test_exception_after_one_transition(self):
        transition = ({"pos": np.ones(1)}, 2.0, False, {})
        stats, traj = self.run_episode([transition, RuntimeError("simulation stopped")])
        self.assertEqual(stats, {"Return": 2.0, "Horizon": 1, "Success_Rate": 0.0})
        self.assertEqual(len(traj["actions"]), stats["Horizon"])

    def test_success_still_ends_the_rollout(self):
        stats, traj = self.run_episode([({"pos": np.ones(1)}, 1.0, False, {})], success=True)
        self.assertEqual(stats, {"Return": 1.0, "Horizon": 1, "Success_Rate": 1.0})
        self.assertEqual(len(traj["next_obs"]["pos"]), 1)

    def test_interrupted_render_does_not_count_an_unrecorded_transition(self):
        stats, traj = self.run_episode([({}, 1.0, False, {})], success=True, render=True)
        self.assertEqual(stats, {"Return": 0.0, "Horizon": 0, "Success_Rate": 0.0})
        self.assertEqual(len(traj["rewards"]), 0)

    def test_empty_rollout_is_not_exported_as_a_demo(self):
        policy = Mock(spec=RolloutPolicy, return_value=np.zeros(2))
        env = Mock(spec=EnvBase)
        env.rollout_exceptions = (RuntimeError,)
        env.get_state.return_value = {"states": np.zeros(3)}
        env.step.side_effect = [RuntimeError("simulation stopped"), ({}, 1.0, True, {})]
        env.is_success.return_value = {"task": True}
        env.serialize.return_value = {}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollouts.hdf5"
            args = SimpleNamespace(agent="test", n_rollouts=2, horizon=3, env=None, seed=None,
                                   render=False, video_path=None, video_skip=1, camera_names=[],
                                   dataset_path=path, dataset_obs=False)
            with patch.object(FileUtils, "policy_from_checkpoint", return_value=(policy, {})), \
                    patch.object(FileUtils, "env_from_checkpoint", return_value=(env, {})):
                run_trained_agent(args)
            with h5py.File(path, "r") as dataset:
                self.assertEqual(list(dataset["data"]), ["demo_0"])
                self.assertEqual(dataset["data"].attrs["total"], 1)
                self.assertEqual(dataset["data/demo_0/actions"].shape, (1, 2))
