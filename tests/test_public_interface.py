"""Public runner checks; these tests do not execute benchmark training."""
import json
from pathlib import Path
import unittest
from sqdf.runner import recommended_eval_episodes, build_original_sqdf_config

ROOT = Path(__file__).resolve().parents[1]

class PublicInterfaceTests(unittest.TestCase):
    def test_evaluation_episodes_by_task_family(self):
        self.assertEqual(recommended_eval_episodes("ogbench", "cube-double-play-singletask-task2-v0"), 100)
        self.assertEqual(recommended_eval_episodes("d4rl", "antmaze-umaze-v2"), 100)
        self.assertEqual(recommended_eval_episodes("d4rl", "hopper-medium-v1"), 10)
        self.assertEqual(recommended_eval_episodes("d4rl", "pen-cloned-v1"), 10)

    def test_runner_defaults(self):
        kwargs = dict(benchmark="ogbench", env_name="cube-double-play-singletask-task2-v0",
                      seed=19, device="cpu", save_root="./logs", offline_steps=10,
                      eval_interval=5, eval_episodes=None, log_interval=5, save_interval=5)
        cfg=build_original_sqdf_config(**kwargs)
        self.assertEqual(cfg.eval_episodes, 100)
        self.assertEqual(cfg.dqi_weight_mode, "full")
        self.assertEqual(cfg.dqf_gate_type, "density_ratio_dqi")
        kwargs.update(benchmark="d4rl", env_name="hopper-medium-v1")
        cfg=build_original_sqdf_config(**kwargs)
        self.assertEqual(cfg.eval_episodes, 10)
        self.assertEqual(cfg.d4rl_boundary_mode, "strict_raw")

    def test_notebook_is_clean(self):
        book=json.loads((ROOT/'notebooks/SQDF_Training.ipynb').read_text())
        self.assertEqual(len(book['cells']),2)
        self.assertTrue(all(c['cell_type']=='code' and not c.get('outputs') for c in book['cells']))

    def test_review_package_excludes_historical_records(self):
        self.assertFalse((ROOT/'provenance').exists())
        self.assertFalse((ROOT/'paper').exists())
