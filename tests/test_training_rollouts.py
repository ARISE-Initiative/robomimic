"""Training rollout metrics without a simulator or checkpoint."""
import os
import unittest
from unittest.mock import Mock, patch

from robomimic.algo import RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.utils.train_utils import rollout_with_stats, run_rollout, should_save_from_rollout_logs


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

    def test_empty_batch_does_not_displace_negative_best(self):
        best_return = {"test": -1.}
        best_success = {"test": -1.}

        def evaluate():
            stats, _ = rollout_with_stats(
                self.policy, {"test": self.env}, horizon=2, num_episodes=2
            )
            return should_save_from_rollout_logs(
                stats, best_return, best_success, "epoch", True, True
            )

        self.env.step.side_effect = RuntimeError("first step failed")
        empty = evaluate()
        self.assertFalse(empty["should_save_ckpt"])
        self.assertIsNone(empty["ckpt_reason"])
        self.assertEqual(empty["epoch_ckpt_name"], "epoch")
        self.assertEqual(best_return["test"], -1.)
        self.assertEqual(best_success["test"], -1.)

        partial = [({}, -0.5, False, {}), RuntimeError("second step failed")]
        self.env.step.side_effect = partial * 2
        self.assertTrue(evaluate()["should_save_ckpt"])
        self.assertEqual(best_return["test"], -0.5)
        self.assertEqual(best_success["test"], 1.)

    @patch("robomimic.utils.train_utils.imageio.get_writer")
    def test_only_report_video_when_a_frame_was_written(self, get_writer):
        def evaluate():
            return rollout_with_stats(
                self.policy, {"test": self.env}, horizon=2, num_episodes=2,
                video_dir="videos", epoch=7,
            )

        partial = [({}, 1., False, {}), RuntimeError("second step failed")]
        self.env.step.side_effect = partial * 2
        stats, paths = evaluate()
        self.assertEqual(stats["test"]["Exception_Rate"], 1.)
        self.assertEqual(paths, {"test": os.path.join("videos", "test_epoch_7.mp4")})
        self.assertEqual(get_writer.return_value.append_data.call_count, 2)
        get_writer.return_value.close.assert_called_once()

        get_writer.reset_mock()
        self.env.step.side_effect = RuntimeError("first step failed")
        self.assertEqual(evaluate()[1], {})
        get_writer.assert_not_called()

        self.env.step.side_effect = None
        self.env.step.return_value = ({}, 1., True, {})
        self.env.render.side_effect = RuntimeError("render failed")
        stats, paths = evaluate()
        self.assertEqual(stats["test"]["Horizon"], 1.)
        self.assertEqual(paths, {})
        get_writer.assert_not_called()

    @patch("robomimic.utils.train_utils.imageio.get_writer")
    def test_shared_video_only_lists_contributing_environments(self, get_writer):
        self.env.step.side_effect = [({}, 1., True, {}), RuntimeError("first step failed")]
        _, paths = rollout_with_stats(
            self.policy, {"first": self.env, "second": self.env}, horizon=2,
            num_episodes=1, video_path="shared.mp4",
        )
        self.assertEqual(paths, {"first": "shared.mp4"})
        get_writer.return_value.append_data.assert_called_once()
        get_writer.return_value.close.assert_called_once()
