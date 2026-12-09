"""Tests for configuration lock scopes, without training or simulator dependencies.

Run from the repository root with:
    python -m unittest discover -s tests -p test_config.py -v
"""

import unittest

from robomimic.config import Config


class TestConfigLockScopes(unittest.TestCase):
    def make_config(self, lock_mode):
        config = Config({"train": {"batch_size": 8}})
        if lock_mode == "all":
            config.lock()
        elif lock_mode == "keys":
            config.lock_keys()
        return config

    def assert_lock_state(self, config, lock_mode):
        expected = (lock_mode == "all", lock_mode in ("all", "keys"))
        for node in (config, config.train):
            self.assertEqual((node.is_locked, node.is_key_locked), expected)

    def test_exception_restores_locks_and_propagates(self):
        for scope in ("unlocked", "values_unlocked"):
            for lock_mode in ("all", "keys"):
                for exception_type in (ValueError, KeyboardInterrupt):
                    with self.subTest(
                        scope=scope, lock_mode=lock_mode, exception=exception_type
                    ):
                        config = self.make_config(lock_mode)
                        error = exception_type("configuration update failed")
                        with self.assertRaises(exception_type) as caught:
                            with getattr(config, scope)():
                                config.train.batch_size = 16
                                raise error
                        self.assertIs(caught.exception, error)
                        self.assertEqual(config.train.batch_size, 16)
                        self.assert_lock_state(config, lock_mode)

    def test_normal_exit_restores_locks(self):
        for scope in ("unlocked", "values_unlocked"):
            for lock_mode in ("all", "keys"):
                with self.subTest(scope=scope, lock_mode=lock_mode):
                    config = self.make_config(lock_mode)
                    with getattr(config, scope)():
                        self.assertFalse(config.is_locked)
                        self.assertEqual(
                            config.is_key_locked, scope == "values_unlocked"
                        )
                        config.train.batch_size = 16
                        if scope == "unlocked":
                            config.train.optimizer = "Adam"
                        else:
                            with self.assertRaises(RuntimeError):
                                config.train.optimizer = "Adam"
                    self.assertEqual(config.train.batch_size, 16)
                    self.assert_lock_state(config, lock_mode)

    def test_unlocked_config_remains_unlocked(self):
        for raise_error in (False, True):
            with self.subTest(raise_error=raise_error):
                config = self.make_config("none")
                try:
                    with config.unlocked():
                        config.train.batch_size = 16
                        if raise_error:
                            raise ValueError("configuration update failed")
                except ValueError:
                    pass
                self.assert_lock_state(config, "none")


if __name__ == "__main__":
    unittest.main()
