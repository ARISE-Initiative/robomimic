"""Training rollout metrics without a simulator or checkpoint."""
import unittest
from unittest.mock import Mock

from robomimic.algo import RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.utils.train_utils import rollout_with_stats, run_rollout


class TestTrainingRollouts(unittest.TestCase):
    def setUp(self):
        self.policy = Mock(spec=RolloutPolicy)
        self.env = Mock(spec=EnvBase)
        self.env.rollout_exceptions = (RuntimeError,)
        self.env.is_success.return_value = {"task": True, "grasp": True}

    def test_first_step_exception(self):
        self.env.step.side_effect = RuntimeError("step failed")
        result = run_rollout(self.policy, self.env, horizon=3)
        self.assertEqual(result["Horizon"], 0)
        self.assertEqual(result["Return"], 0)
        self.assertEqual(result["Success_Rate"], 0)
        self.assertEqual(result["Exception_Rate"], 1)
        self.env.is_success.assert_not_called()

    def test_exception_after_success(self):
        self.env.step.side_effect = [({}, 2., False, {}), RuntimeError("step failed")]
        result = run_rollout(self.policy, self.env, horizon=3)
        self.assertEqual(result["Horizon"], 1)
        self.assertEqual(result["Return"], 2)
        self.assertEqual(result["Success_Rate"], 1)
        self.assertEqual(result["grasp_Success_Rate"], 1)
        self.assertEqual(result["Exception_Rate"], 1)

    def test_render_exception_keeps_transition(self):
        self.env.step.return_value = ({}, 3., True, {})
        self.env.render.side_effect = RuntimeError("render failed")
        result = run_rollout(self.policy, self.env, horizon=2, render=True)
        self.assertEqual(result["Horizon"], 1)
        self.assertEqual(result["Return"], 3)
        self.assertEqual(result["Success_Rate"], 1)

    def test_attempts_count_in_either_order(self):
        success = ({}, 2., True, {})
        failure = RuntimeError("step failed")
        for order in ([success, failure], [failure, success]):
            self.env.step.side_effect = order
            stats, _ = rollout_with_stats(
                self.policy, {"test": self.env}, horizon=3, num_episodes=2
            )
            row = stats["test"]
            self.assertEqual(row["Return"], 1)
            for metric in ("Horizon", "Success_Rate", "grasp_Success_Rate", "Exception_Rate"):
                self.assertEqual(row[metric], 0.5)

    def test_unexpected_exceptions_propagate(self):
        self.env.step.side_effect = ValueError("unexpected")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            run_rollout(self.policy, self.env, horizon=2)
