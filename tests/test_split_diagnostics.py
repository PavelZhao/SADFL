import unittest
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
                              dqf_drdqf_eta=.35, dqi_eta=.35, env_name="test",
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
