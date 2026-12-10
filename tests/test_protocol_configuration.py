"""No training or datasets: check published task mapping and receipt acceptance."""
from dataclasses import asdict
from copy import deepcopy
from tempfile import TemporaryDirectory

from run_record_fixtures import score_record
from unittest import TestCase

from sadfl.experiments import MAIN_TASKS, _episodes, _task_benchmark, _task_steps
from sadfl.experiments import configure_run, make_plan, summarize


class ProtocolConfigurationTest(TestCase):
    def test_full_task_grid_keeps_requested_benchmark_and_budget(self):
        for task in MAIN_TASKS:
            with self.subTest(task=task):
                cfg = configure_run(task, 0)
                self.assertEqual(cfg.benchmark, _task_benchmark(task))
                self.assertEqual(cfg.offline_steps, _task_steps(task))
                self.assertEqual(cfg.eval_episodes, _episodes(task))
        self.assertEqual(sum(t.startswith("antmaze-") and "-singletask-" in t for t in MAIN_TASKS), 10)

    def test_aggregation_checks_saved_actual_config(self):
        task = "cube-single-play-singletask-task1-v0"
        plan = make_plan("table2c", list(range(10)), [task], ["full", "hard_endpoint"],
                         {"defaults": {"hard_endpoint": {"endpoint_threshold": 0.4}}})
        with TemporaryDirectory() as directory:
            rows = []
            for spec in plan:
                cfg = configure_run(spec["task"], spec["seed"], spec["variant"], spec.get("options"),
                                    device="cpu", save_root="elsewhere")
                rows.append(score_record(directory, asdict(cfg), 1.0))
            self.assertEqual(summarize("table2c", plan, rows)["matched_delta_vs_full"]["hard_endpoint"]["ogbench"]["mean"], 0.0)
            altered = deepcopy(rows)
            row = next(r for r in altered if r["variant"] == "hard_endpoint")
            row["configuration"]["sadfl_endpoint_threshold"] = 0.7
            with self.assertRaisesRegex(ValueError, "sadfl_endpoint_threshold"):
                summarize("table2c", plan, altered)
            del altered[0]["configuration"]
            with self.assertRaisesRegex(ValueError, "saved training configuration"):
                summarize("table2c", plan, altered)
            rows[0]["score"] = 90.0
            with self.assertRaisesRegex(ValueError, "has changed"):
                summarize("table2c", plan, rows)
