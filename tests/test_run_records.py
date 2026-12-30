import contextlib
import io
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest import TestCase

from run_record_fixtures import make_record
from sadfl.experiments import final_score_row, main
from sadfl.run_records import begin_run


CONFIG = dict(env_name="hopper-medium-v2", sadfl_variant="full", seed=0,
              offline_steps=1000000, eval_episodes=10)


class RunRecordTests(TestCase):
    def test_simultaneous_identical_run_names_get_distinct_directories(self):
        with TemporaryDirectory() as root, ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: begin_run(root, "same_stamp", CONFIG), range(32)))
            self.assertEqual(len({r[0] for r in results}), 32)
            self.assertEqual(len({r[2] for r in results}), 32)

    def test_score_row_rejects_cross_run_logs_even_when_settings_match(self):
        with TemporaryDirectory() as root:
            a_cfg, a_log = make_record(root, CONFIG, 35)
            _, b_log = make_record(root, CONFIG, 52)
            with self.assertRaisesRegex(ValueError, "same run directory"):
                final_score_row(a_cfg, b_log)
            shutil.copyfile(b_log, a_log)
            with self.assertRaisesRegex(ValueError, "different training run"):
                final_score_row(a_cfg, a_log)

    def test_mixed_nonfinal_row_fails_in_public_cli(self):
        with TemporaryDirectory() as root:
            cfg, log = make_record(root, CONFIG)
            _, other = make_record(root, CONFIG)
            cmd = ["score-row", "--config", str(cfg), "--csv", str(log)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(cmd), 0)
            self.assertEqual(json.loads(out.getvalue())["score"], 1.0)
            rows = log.read_text().splitlines()
            rows[1] = other.read_text().splitlines()[1]
            log.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "different training run"):
                main(cmd)

    def test_public_score_row_rejects_wrong_benchmark_metrics(self):
        visual = dict(CONFIG, env_name="visual-cube-double-play-singletask-task1-v0",
                      offline_steps=500000, eval_episodes=100)
        cases = (
            (CONFIG, 35, 52),
            (CONFIG, 35, "nan"),
            (visual, 35, .52),
            (visual, 110, 1.1),
            (visual, -10, -.1),
        )
        with TemporaryDirectory() as root:
            for configuration, score, source in cases:
                with self.subTest(task=configuration["env_name"], source=source):
                    cfg, log = make_record(root, configuration, score, source_score=source)
                    with self.assertRaisesRegex(ValueError, "score|success|normalized"):
                        main(["score-row", "--config", str(cfg), "--csv", str(log)])
            self.assertEqual(final_score_row(*make_record(root, visual, 35))["score"], 35)
            tiny = dict(visual, eval_episodes=10)
            self.assertEqual(final_score_row(*make_record(root, tiny, 10))["score"], 10)
            with self.assertRaisesRegex(ValueError, "episode count"):
                final_score_row(*make_record(root, tiny, 3))

            self.assertEqual(final_score_row(*make_record(root, CONFIG, -12.5))["score"], -12.5)
            self.assertEqual(final_score_row(*make_record(root, CONFIG, 140))["score"], 140)

    def test_missing_and_foreign_completion_cannot_pass(self):
        with TemporaryDirectory() as root:
            cfg, log = make_record(root, CONFIG, completed=False)
            with self.assertRaisesRegex(ValueError, "Missing completed"):
                final_score_row(cfg, log)
            foreign, _ = make_record(root, CONFIG)
            shutil.copyfile(foreign.with_name("run_complete.json"),
                            cfg.with_name("run_complete.json"))
            with self.assertRaisesRegex(ValueError, "Completion record does not match"):
                final_score_row(cfg, log)

    def test_legacy_config_cannot_be_claimed_as_bound(self):
        with TemporaryDirectory() as root:
            cfg, log = make_record(root, CONFIG)
            cfg.write_text(json.dumps(CONFIG))
            with self.assertRaisesRegex(ValueError, "Missing or invalid training run ID"):
                final_score_row(cfg, log)

    def test_trainer_writes_binding_only_marks_successful_completion(self):
        from dataclasses import replace
        from pathlib import Path
        from unittest.mock import patch

        import numpy as np
        from sadfl import sadfl
        from sadfl.experiments import configure_run

        class Dataset:
            size = 1
            estimated_logp_min = 0.
            data = dict(observations=np.zeros((1, 2)), actions=np.zeros((1, 1)),
                        masks=np.ones(1), estimated_logp=np.zeros(1))

        class Agent:
            fail_save = False

            def train_ac_step(self, batch, use_cp):
                return {}

            def save(self, path):
                if self.fail_save and path.endswith("agent_final.pt"):
                    raise OSError("synthetic failed save")
                Path(path).touch()

        with TemporaryDirectory() as root:
            cfg = replace(configure_run(CONFIG["env_name"], 0, device="cpu", save_root=root),
                          offline_steps=3, eval_interval=2, epoch_flow_proxy=0,
                          dqi_use_quality_flow=False)
            with (patch.object(sadfl, "apply_fac_official_alignment", side_effect=lambda c, **kw: c),
                  patch.object(sadfl, "make_env_and_datasets_torch",
                               return_value=(None, None, None, None, "d4rl")),
                  patch.object(sadfl, "OfflineDataset", return_value=Dataset()),
                  patch.object(sadfl, "DQFAgent", return_value=Agent()) as test_agent,
                  patch.object(sadfl, "_sample_dataset_for_dqf", return_value={}),
                  patch.object(sadfl, "compute_and_attach_estimated_logp_torch"),
                  patch.object(sadfl, "evaluate_agent", return_value={
                      "record/offline_score": 3.,
                      "evaluation/episode.normalized_return": 3.}),
                  patch.object(sadfl, "tqdm", side_effect=lambda items, **kwargs: items),
                  contextlib.redirect_stdout(io.StringIO())):
                *_, run_dir, csv_path = sadfl.train_dqf(cfg)
                record = final_score_row(Path(run_dir) / "config.json", csv_path)
                self.assertEqual(record["score"], 3.0)
                self.assertEqual(record["final_step"], 3)
                test_agent.return_value.fail_save = True
                with self.assertRaisesRegex(OSError, "synthetic failed save"):
                    sadfl.train_dqf(cfg)
            failed, = set(Path(root).iterdir()) - {Path(run_dir)}
            self.assertFalse((failed / "run_complete.json").exists())
            with self.assertRaisesRegex(ValueError, "Missing completed"):
                final_score_row(failed / "config.json", failed / "metrics.csv")
