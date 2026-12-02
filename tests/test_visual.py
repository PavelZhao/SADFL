import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from gymnasium.spaces import Box

from sqdf.runner import build_original_sqdf_config, main
from sqdf.visual import (FRAME_STACK, PIXEL_TASKS, ImpalaSmall, VisualReplay,
                         PixelObservationEnv, _paired_shift)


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
        self.observation_space = Box(0, 255, frames.shape[1:], dtype=np.uint8)

    def reset(self, *, seed=None):
        self.t = 0
        return self.frames[self.t], {}

    def step(self, action):
        self.t += 1
        done = self.t == 2
        return self.frames[self.t], float(done), done, False, {"success": float(done)}


class PixelTests(unittest.TestCase):
    def setUp(self):
        self.data = compact()
        self.replay = VisualReplay(self.data, 1e-5, needs_dqi=True)

    def test_stacks_match_execution_and_resets(self):
        encoded = self.replay.get_subset(0, self.replay.size)
        f = self.data["observations"]
        for episode in range(2):
            env = PixelObservationEnv(TinyPixelEnv(f[episode * 3:episode * 3 + 3]))
            obs, _ = env.reset()
            self.assertEqual(obs.shape, env.observation_space.shape)
            self.assertEqual(obs.dtype, np.uint8)
            self.assertEqual(FRAME_STACK, 3)
            for offset in range(2):
                i = 2 * episode + offset
                np.testing.assert_array_equal(obs, encoded["observations"][i])
                obs = env.step(np.zeros(1))[0]
                np.testing.assert_array_equal(obs, encoded["next_observations"][i])
            np.testing.assert_array_equal(env.reset()[0], encoded["observations"][2 * episode])
        np.testing.assert_array_equal(encoded["terminals"], [0, 1, 0, 1])
        np.testing.assert_array_equal(encoded["masks"], [1, 0, 1, 1])
        np.testing.assert_array_equal(encoded["rewards"], [-1, 0, -1, -1])
        self.assertLess(float(np.max(np.abs(encoded["actions"]))), 1)
        self.assertEqual(self.replay.data["observations"].shape, (4, 8 * 8 * 3))

    def test_crop_matches_edge_padded_fac_pair(self):
        data = self.replay.get_subset(0, 2)
        x, y = data["observations"], data["next_observations"]
        offset = np.array([[0, 6], [4, 2]])
        with patch("sqdf.visual.np.random.randint", return_value=offset):
            sx, sy = _paired_shift(x, y)
        for frames, shifts in ((x, sx), (y, sy)):
            padded = np.pad(frames, [(0, 0), (3, 3), (3, 3), (0, 0)], mode="edge")
            for i, (u, v) in enumerate(offset):
                np.testing.assert_array_equal(shifts[i], padded[i, u:u + 64, v:v + 64])

    def test_reject_cross_episode_successor(self):
        bad = compact()
        bad["terminals"][1] = 0
        with self.assertRaises(ValueError):
            VisualReplay(bad, 1e-5, needs_dqi=True)

    def test_impala_architecture(self):
        model = ImpalaSmall((64, 64, 9))
        self.assertEqual([b.entry.out_channels for b in model.blocks], [16, 32, 32])
        self.assertEqual(model(torch.ones(2, 64, 64, 9, dtype=torch.uint8)).shape, (2, 512))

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
            self.assertEqual(cfg["visual"]["encoder"], "impala_small")
            self.assertEqual(cfg["visual"]["frame_stack"], 3)
            self.assertEqual(cfg["visual"]["augmentation_probability"], 0.5)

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
            self.assertTrue((run / "agent_final.pt").is_file())
            final = torch.load(run / "agent_final.pt", map_location="cpu", weights_only=True)
            pretrain = torch.load(run / "bc_and_quality_flows.pt", map_location="cpu", weights_only=True)
            self.assertEqual(tuple(final["observation_shape"]), (64, 64, 9))
            for model in ("bc_flow", "quality_flow"):
                for key in final[model]:
                    torch.testing.assert_close(final[model][key], pretrain[model][key], rtol=0, atol=0)
            for model in ("actor_onestep", "critic", "target_critic"):
                self.assertIn("encoder.blocks.0.entry.weight", final[model])
            for model in ("actor_onestep", "critic"):
                self.assertTrue(any(not torch.equal(val, pretrain[model][key])
                                    for key, val in final[model].items()
                                    if key.startswith("encoder.")))
            csv, = run.glob("*.csv")
            self.assertRegex(csv.read_text(), r"(?m)^eval,1,")


if __name__ == "__main__":
    unittest.main()
