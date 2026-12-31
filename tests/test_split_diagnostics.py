import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sadfl import experiments as exp


class SplitDiagnosticsTests(unittest.TestCase):
    def test_exact_and_probe_calls_use_the_expected_grids(self):
        seeds = exp._validate_probe_seeds([11, 23], "hutch-rade")
        calls = []

        def score(*args):
            calls.append(args)
            return args

        coarse, fine, probes = exp._split_score_bank(score, 30, "hutch-rade", seeds)
        self.assertEqual(calls, [("exact", 10, None), ("exact", 30, None),
                                 ("hutch-rade", 30, 11), ("hutch-rade", 30, 23)])
        self.assertEqual(coarse, calls[0])
        self.assertEqual(fine, calls[1])
        self.assertEqual(probes, {11: calls[2], 23: calls[3]})

    def test_cli_validates_probe_seeds_and_keeps_them_separate(self):
        argv = ["diagnose", "--task", "hopper-medium-v2", "--seed", "3",
                "--checkpoint", "test.pt", "--sample-seed", "19", "--rows", "9",
                "--fine-steps", "40", "--trace", "hutch-gaus"]
        with patch.object(exp, "diagnose_checkpoint", return_value={}) as diag:
            with patch.object(exp, "_dump_json"):
                self.assertEqual(exp.main(argv + ["--probe-seeds", "11", "23"]), 0)
            self.assertEqual(diag.call_args.kwargs["probe_seeds"], (11, 23))
            self.assertEqual(diag.call_args.kwargs["sample_seed"], 19)
        for seeds, mode in [([1], "hutch-gaus"), ([1, 1], "hutch-rade"),
                            ([1, -1], "hutch-rade"), ([1, 2], "exact")]:
            with self.assertRaises(ValueError):
                exp._validate_probe_seeds(seeds, mode)

    @staticmethod
    def split_run(seed, rows, exact, trace, *, mode="hutch-rade", probes=2, trace_seeds=None):
        trace_seeds = trace_seeds or tuple(range(len(trace)))
        per_seed = [dict(probe_seed=i, log_score_mae=log, gate_mae=gate)
                    for i, (log, gate) in zip(trace_seeds, trace)]
        return dict(task="hopper-medium-v2", seed=seed, sample_seed=19, rows=rows,
                    exact_resolution=dict(coarse_steps=10, fine_steps=40,
                                          log_score_mae=exact[0], gate_mae=exact[1]),
                    fixed_grid_trace=dict(steps=40, mode=mode, probes_per_step=probes,
                                          per_seed=per_seed, mean={
                                              k: sum(r[k] for r in per_seed)/len(per_seed)
                                              for k in ("log_score_mae", "gate_mae")}))

    def test_split_aggregation_uses_two_independent_denominators(self):
        one = self.split_run(0, 10, (.2, .02), [(1., .1), (3., .3)])
        two = self.split_run(1, 30, (.6, .06), [(4., .4), (8., .8)])
        result = exp.summarize_diagnostics([one, two])
        exact = result["exact_resolution"]
        self.assertEqual((exact["rows"], exact["runs"]), (40, 2))
        self.assertAlmostEqual(exact["log_score_mae"], .5)
        self.assertAlmostEqual(exact["gate_mae"], .05)
        group, = result["fixed_grid_trace"]["groups"]
        self.assertEqual((group["rows"], group["runs"], group["probe_repetitions"]), (40, 2, 4))
        self.assertEqual(group["probes_per_step"], 2)
        self.assertAlmostEqual(group["log_score_mae"], 5.)
        self.assertAlmostEqual(group["gate_mae"], .5)
        self.assertEqual([r["probe_seed"] for r in group["per_seed"]], [0, 1])
        self.assertEqual([r["rows"] for r in group["per_seed"]], [40, 40])
        self.assertAlmostEqual(group["per_seed"][0]["log_score_mae"], 3.25)
        self.assertAlmostEqual(group["per_seed"][1]["log_score_mae"], 6.75)
        self.assertTrue(group["matched_probe_seed_roster"])
        self.assertAlmostEqual(group["probe_seed_sd"]["log_score_mae"], 3.5/(2**.5))

    def test_trace_groups_do_not_pool_probe_modes_or_counts(self):
        one = self.split_run(0, 5, (0., 0.), [(1., .1), (3., .3)])
        two = self.split_run(1, 5, (0., 0.), [(5., .5), (7., .7), (9., .9)],
                             trace_seeds=(1, 2, 3))
        three = self.split_run(2, 5, (0., 0.), [(100., .2), (200., .4)], mode="hutch-gaus")
        four = self.split_run(3, 5, (0., 0.), [(10., .2), (20., .4)], probes=4)
        result = exp.summarize_diagnostics([one, two, three, four])
        self.assertEqual(result["exact_resolution"]["rows"], 20)
        self.assertEqual(result["exact_resolution"]["log_score_mae"], 0.)
        groups = {(r["mode"], r["probes_per_step"]): r
                  for r in result["fixed_grid_trace"]["groups"]}
        self.assertEqual(set(groups), {("hutch-rade", 2), ("hutch-gaus", 2), ("hutch-rade", 4)})
        r = groups[("hutch-rade", 2)]
        # Mean over probes first, then over observations; the run with three
        # probes doesn't count its five observations three times.
        self.assertAlmostEqual(r["log_score_mae"], 4.5)
        self.assertEqual((r["rows"], r["probe_repetitions"]), (10, 5))
        self.assertEqual([x["rows"] for x in r["per_seed"]], [5, 10, 5, 5])
        self.assertFalse(r["matched_probe_seed_roster"])
        self.assertIsNone(r["probe_seed_sd"])
        self.assertAlmostEqual(groups[("hutch-gaus", 2)]["log_score_mae"], 150.)
        self.assertAlmostEqual(groups[("hutch-rade", 4)]["log_score_mae"], 15.)

    def test_matching_trace_estimators_share_only_one_exact_bank(self):
        one = self.split_run(0, 10, (.2, .02), [(1., .1), (3., .3)])
        other = self.split_run(0, 10, (.2, .02), [(5., .5), (7., .7)], mode="hutch-gaus")
        result = exp.summarize_diagnostics([one, other])
        self.assertEqual(result["exact_resolution"]["rows"], 10)
        self.assertEqual(result["exact_resolution"]["runs"], 1)
        self.assertEqual(len(result["fixed_grid_trace"]["groups"]), 2)
        with self.assertRaisesRegex(ValueError, "Conflicting exact"):
            exp.summarize_diagnostics([one, dict(other, sample_seed=20)])
        bad = copy.deepcopy(other)
        bad["exact_resolution"]["log_score_mae"] = .3
        with self.assertRaisesRegex(ValueError, "Conflicting exact"):
            exp.summarize_diagnostics([one, bad])

    def test_split_aggregation_rejects_invalid_nesting_and_repeated_seeds(self):
        run = self.split_run(0, 10, (.2, .02), [(1., .1), (3., .3)])
        legacy = dict(task=run["task"], seed=1, sample_seed=19, rows=10,
                      coarse_steps=10, fine_steps=40, trace_mode="exact",
                      log_score_mae=.2, gate_mae=.02)
        with self.assertRaisesRegex(ValueError, "legacy"):
            exp.summarize_diagnostics([run, legacy])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            exp.summarize_diagnostics([run, dict(run, sample_seed=21)])
        two = copy.deepcopy(run)
        two["seed"] = 1
        two["exact_resolution"]["fine_steps"] = 50
        two["fixed_grid_trace"]["steps"] = 50
        with self.assertRaisesRegex(ValueError, "resolutions"):
            exp.summarize_diagnostics([run, two])
        for keys, value in [
            (("exact_resolution", "coarse_steps"), True),
            (("exact_resolution", "gate_mae"), 1.001),
            (("fixed_grid_trace", "steps"), 50),
            (("fixed_grid_trace", "probes_per_step"), 0),
            (("fixed_grid_trace", "mode"), "exact"),
            (("fixed_grid_trace", "mean", "log_score_mae"), 999.),
            (("fixed_grid_trace", "per_seed", 1, "probe_seed"), 0),
            (("fixed_grid_trace", "per_seed", 1, "probe_seed"), -1),
            (("fixed_grid_trace", "per_seed", 0, "log_score_mae"), float("nan")),
            (("fixed_grid_trace", "per_seed", 0, "gate_mae"), True),
            (("fixed_grid_trace", "per_seed"), run["fixed_grid_trace"]["per_seed"][:1]),
            (("sample_seed",), 2**64),
            (("rows",), False),
        ]:
            broken = copy.deepcopy(run)
            at = broken
            for key in keys[:-1]:
                at = at[key]
            at[keys[-1]] = value
            with self.subTest(keys=keys, value=value), self.assertRaises(ValueError):
                exp.summarize_diagnostics([broken])

    def run_aggregate_cli(self, runs):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"diagnostics.json"
            path.write_text(json.dumps(runs), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "sadfl.experiments", "aggregate-diagnostics",
                 "--runs", str(path)], check=True, text=True, capture_output=True,
            )
        return json.loads(completed.stdout)

    def test_cpu_flow_comparison_keeps_endpoints_and_rng_fixed(self):
        import numpy as np
        import torch
        from sadfl.sadfl import DQFAgent

        class Field(torch.nn.Module):
            def __init__(self, matrix):
                super().__init__()
                self.register_buffer("matrix", torch.tensor(matrix))

            def encode(self, obs):
                return obs

            def forward(self, obs, actions, times):
                return actions @ self.matrix.T + 0.02 * obs

        class Agent:
            device = torch.device("cpu")
            action_dim = 2
            _divergence_exact_with_flow = DQFAgent._divergence_exact_with_flow
            _divergence_hutchinson_with_flow = DQFAgent._divergence_hutchinson_with_flow
            compute_flow_actions = DQFAgent.compute_flow_actions
            compute_quality_flow_actions = DQFAgent.compute_quality_flow_actions

            def __init__(self, cfg, diagonal):
                self.cfg = cfg
                off = 0.0 if diagonal else 1.1
                self.bc_flow = Field([[0.9, off], [0.0, 0.6]]).eval()
                self.quality_flow = Field([[0.2, -off], [0.0, 1.3]]).eval()
                self.calls = []

            def logprob_given_actions_with_flow(self, flow, obs, actions, **kw):
                self.calls.append((obs.clone(), actions.clone(), kw["mode"], kw["steps"]))
                return DQFAgent.logprob_given_actions_with_flow(
                    self, flow, obs, actions, **kw)

            def sadfl_gate(self, evidence, risk):
                return torch.sigmoid(evidence-risk)

        class Data:
            size = 80
            observations = np.arange(160, dtype=np.float32).reshape(80, 2)/100

            def get_subset(self, a, b):
                return {"observations": self.observations[a:b]}

        cfg = SimpleNamespace(sadfl_diagnostic_trace="hutch-rade",
                              sadfl_diagnostic_steps=25, sadfl_diagnostic_rows=69,
                              dqf_drdqf_eta=.35, dqi_eta=.35, env_name="hopper-medium-v2",
                              seed=3, flow_steps=10, logp_hutch_probes=2)
        rng = torch.random.get_rng_state().clone()
        agent = Agent(cfg, False)
        r = exp.split_score_resolution_metrics(agent, Data(), cfg, sample_seed=19,
                                             probe_seeds=[11, 23])
        self.assertEqual(r["rows"], 69)
        self.assertGreater(r["exact_resolution"]["log_score_mae"], 0)
        self.assertGreater(r["fixed_grid_trace"]["mean"]["gate_mae"], 0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for offset in (0, 16):
            for i in range(4):
                ob, ac, _, _ = agent.calls[offset+i]
                for j in (4, 8, 12):
                    ob2, ac2, _, steps = agent.calls[offset+i+j]
                    self.assertTrue(torch.equal(ob, ob2))
                    self.assertTrue(torch.equal(ac, ac2))
                    self.assertEqual(steps, 25)
        reverse = exp.split_score_resolution_metrics(Agent(cfg, False), Data(), cfg,
            sample_seed=19, probe_seeds=[23, 11])
        self.assertEqual(r["exact_resolution"], reverse["exact_resolution"])
        self.assertEqual(r["fixed_grid_trace"]["per_seed"],
                         list(reversed(reverse["fixed_grid_trace"]["per_seed"])))
        diagonal = exp.split_score_resolution_metrics(Agent(cfg, True), Data(), cfg,
            sample_seed=19, probe_seeds=[11, 23])
        self.assertGreater(diagonal["exact_resolution"]["log_score_mae"], 0)
        self.assertAlmostEqual(diagonal["fixed_grid_trace"]["mean"]["log_score_mae"], 0)

        # This is the real producer, rather than a mocked diagnose payload.
        # Serialize its native output and execute the released aggregate CLI.
        grouped = self.run_aggregate_cli([r])
        exact = grouped["exact_resolution"]
        self.assertAlmostEqual(exact["log_score_mae"], r["exact_resolution"]["log_score_mae"])
        trace, = grouped["fixed_grid_trace"]["groups"]
        self.assertEqual((trace["rows"], trace["runs"], trace["probe_repetitions"]), (69, 1, 2))
        self.assertAlmostEqual(trace["gate_mae"], r["fixed_grid_trace"]["mean"]["gate_mae"])
        self.assertEqual([x["probe_seed"] for x in trace["per_seed"]], [11, 23])
