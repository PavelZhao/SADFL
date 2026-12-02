import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from sqdf.runner import build_original_sqdf_config, main
from sqdf.visual import (FRAME_STACK, PIXEL_TASKS, PixelEncoder,
                         PixelObservationEnv, _compact_indices, _encode_transitions)


def compact():
    # Episode 1 ends at frame 2 and episode 2 ends at frame 5.
    f = np.random.default_rng(7).integers(0, 256, (6, 64, 64, 3), dtype=np.uint8)
    return dict(
        observations=f,
        valids=np.array([1, 1, 0, 1, 1, 0]),
        terminals=np.array([0, 1, 1, 0, 1, 1]),
        actions=np.array([[1.2], [-.4], [0.], [.5], [-1.2], [0.]]),
        rewards=np.array([-1, 0, 0, -1, -1, 0], dtype=np.float32),
        masks=np.array([1, 0, 1, 1, 1, 1], dtype=np.float32),
    )


class TinyPixelEnv:
    def __init__(self, frames):
        self.frames = frames

    def reset(self, *, seed=None):
        self.t = 0
        return self.frames[self.t], {}

    def step(self, action):
        self.t += 1
        done = self.t == 2
        return self.frames[self.t], float(done), done, False, {"success": float(done)}


class PixelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = compact()
        cls.indices, _ = _compact_indices(cls.data)
        cls.encoder = PixelEncoder.fit(cls.data["observations"], cls.indices, seed=0)

    def test_stacks_match_execution_and_resets(self):
        encoded = _encode_transitions(self.data, self.encoder, 1e-5)
        f = self.data["observations"]
        for episode in range(2):
            env = PixelObservationEnv(TinyPixelEnv(f[episode * 3:episode * 3 + 3]), self.encoder)
            obs, _ = env.reset()
            self.assertEqual(obs.shape, env.observation_space.shape)
            self.assertEqual(obs.dtype, np.float32)
            self.assertEqual(FRAME_STACK, 3)
            for offset in range(2):
                i = 2 * episode + offset
                np.testing.assert_allclose(obs, encoded["observations"][i], atol=2e-6)
                obs = env.step(np.zeros(1))[0]
                np.testing.assert_allclose(obs, encoded["next_observations"][i], atol=2e-6)
            np.testing.assert_allclose(env.reset()[0], encoded["observations"][2 * episode], atol=2e-6)
        np.testing.assert_array_equal(encoded["terminals"], [0, 1, 0, 1])
        np.testing.assert_array_equal(encoded["masks"], [1, 0, 1, 1])
        np.testing.assert_array_equal(encoded["rewards"], [-1, 0, -1, -1])
        self.assertLess(float(np.max(np.abs(encoded["actions"]))), 1)

    def test_encoder_checkpoint_and_input_validation(self):
        with tempfile.TemporaryDirectory() as dir_name:
            path = Path(dir_name) / "encoder.npz"
            self.encoder.save(path)
            reloaded = PixelEncoder.load(path)
            arr = self.data["observations"]
            np.testing.assert_array_equal(self.encoder(arr), reloaded(arr))
            with self.assertRaises(ValueError):
                reloaded(arr.astype(np.float32))

    def test_reject_cross_episode_successor(self):
        bad = compact()
        bad["terminals"][1] = 0
        with self.assertRaises(ValueError):
            _encode_transitions(bad, self.encoder, 1e-5)

    def test_cli_visual_presets(self):
        for task in PIXEL_TASKS:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["--benchmark", "ogbench", "--env-name", task, "--dry-run"]), 0)
            import json
            cfg = json.loads(out.getvalue())
            self.assertEqual(cfg["offline_steps"], 500_000)
            self.assertEqual(cfg["epoch_flow_proxy"], 125)
            self.assertEqual(cfg["eval_episodes"], 100)
            self.assertEqual(cfg["eval_interval"], 100_000)

    def test_cli_tiny_training_and_evaluation(self):
        # Exercise the actual SADFL trainer with no benchmark downloads or runs.
        dummy = ModuleType("ogbench")

        def make_env_and_datasets(name, *, compact_dataset=False, env_only=False):
            self.assertEqual(name, PIXEL_TASKS[0])
            env = TinyPixelEnv(self.data["observations"][:3])
            if env_only:
                return env
            self.assertTrue(compact_dataset)
            return env, self.data, compact()

        def tiny_config(**kwargs):
            cfg = build_original_sqdf_config(**kwargs)
            cfg.fac_official_auto_preset = False
            cfg.actor_hidden_dims = cfg.bc_hidden_dims = cfg.value_hidden_dims = (8,)
            cfg.batch_size = 4
            cfg.epoch_flow_proxy = cfg.flow_steps = 1
            return cfg

        dummy.make_env_and_datasets = make_env_and_datasets
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"ogbench": dummy}), \
                patch("sqdf.runner.build_original_sqdf_config", side_effect=tiny_config), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "--benchmark", "ogbench", "--env-name", PIXEL_TASKS[0],
                "--device", "cpu", "--save-root", d, "--offline-steps", "1",
                "--eval-interval", "1", "--eval-episodes", "1",
            ]), 0)
            run, = Path(d).iterdir()
            self.assertTrue((run / "pixel_encoder.npz").is_file())
            self.assertTrue((run / "agent_final.pt").is_file())
            csv, = run.glob("*.csv")
            self.assertRegex(csv.read_text(), r"(?m)^eval,1,")


if __name__ == "__main__":
    unittest.main()
