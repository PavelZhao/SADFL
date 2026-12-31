import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from run_record_fixtures import make_record, score_record


try:
    import numpy as np
    import torch
    import tqdm
except ModuleNotFoundError:
    HAVE_TORCH_DEPS = False
else:
    HAVE_TORCH_DEPS = True

from sadfl.experiments import (
    MAIN_TASKS, COMPONENT_TASKS, configure_run, final_score_row, main,
    make_plan, parse_seeds, score_resolution_metrics, summarize,
)
if HAVE_TORCH_DEPS:
    from sadfl.sadfl import DQFAgent

requires_torch = unittest.skipUnless(HAVE_TORCH_DEPS, "requires PyTorch and research dependencies")


SEEDS = tuple(range(10))
D4 = "hopper-medium-v2"
OG = "cube-double-play-singletask-task2-v0"
RGB = "visual-cube-double-play-singletask-task1-v0"


class ExperimentTests(unittest.TestCase):
    def test_paper_grid(self):
        self.assertEqual(len(MAIN_TASKS), 78)
        self.assertEqual(len(COMPONENT_TASKS), 38)
        self.assertEqual(len(make_plan("main", SEEDS)), 780)
        self.assertEqual(len(make_plan("table2b", SEEDS)), 3800)
        with self.assertRaises(ValueError):
            make_plan("table2c", SEEDS)
        with self.assertRaises(ValueError):
            parse_seeds("1,2,3")

    @requires_torch
    def test_paper_training_defaults(self):
        v = configure_run(RGB, 7)
        self.assertEqual((v.offline_steps, v.epoch_flow_proxy, v.eval_episodes),
                         (500000, 125, 100))
        self.assertEqual(configure_run(D4, 7).eval_episodes, 10)
        self.assertEqual(configure_run("antmaze-umaze-v2", 7).eval_episodes, 100)

    @requires_torch
    def test_weight_controls_retain_the_main_gate(self):
        full = configure_run(D4, 0)
        for variant, mode in (("uniform_second_flow","uniform"),("shuffled_dqi","shuffled")):
            cfg = configure_run(D4, 0, variant)
            self.assertEqual(cfg.dqi_weight_mode, mode)
            self.assertEqual(cfg.dqf_gate_type, full.dqf_gate_type)
            self.assertEqual(cfg.sadfl_critic_reference, "support")
        support = configure_run(D4, 0, "support_only")
        self.assertFalse(support.dqi_use_quality_flow)
        self.assertEqual(support.dqi_actor_support_lambda, 0.5 * full.fac_lambda)

    @requires_torch
    def test_unreported_variants_require_explicit_configuration(self):
        for v in ("critic_weighted_flow","dqi_perturbation","hard_endpoint",
                  "critic_selected_endpoint","latent_interpolation"):
            with self.subTest(variant=v), self.assertRaises(ValueError):
                configure_run(OG, 0, v)
        ok = configure_run(OG, 0, "dqi_perturbation",
                           {"dqi_profile": {"dqi_coefficients":[0.6,0.2,0.2,-0.1]}})
        self.assertEqual(ok.dqi_coefficients, (0.6,0.2,0.2,-0.1))

    def tiny_agent(self, variant="full", options=None):
        cf = configure_run(OG, 0, variant, options, device="cpu")
        return DQFAgent(2, 2, replace(cf, actor_hidden_dims=(8,),bc_hidden_dims=(8,),
                                      value_hidden_dims=(8,),flow_steps=2))

    @requires_torch
    def test_gate_controls_and_critic_reference_switch(self):
        evidence = torch.tensor([1.0, -1.0])
        risk = torch.tensor([0.5, 0.25])
        checks = {
            "full": torch.sigmoid(evidence-risk),
            "evidence_only": torch.sigmoid(evidence),
            "disagreement_only": torch.sigmoid(-risk),
            "fixed_half": torch.full_like(evidence, .5),
            "quality_only": torch.ones_like(evidence),
        }
        for variant, expected in checks.items():
            torch.testing.assert_close(self.tiny_agent(variant).sadfl_gate(evidence,risk), expected)
        agent = self.tiny_agent("quality_flow_critic")
        agent.logprob_given_actions = lambda *a, **k: torch.tensor([1.])
        agent.logprob_quality_given_actions = lambda *a, **k: torch.tensor([2.])
        torch.testing.assert_close(agent.critic_reference_logprob(None,None),torch.tensor([2.]))
        agent.cfg.sadfl_critic_reference = "support"
        torch.testing.assert_close(agent.critic_reference_logprob(None,None),torch.tensor([1.]))

    @requires_torch
    def test_shared_trunk_disjoint_heads_and_optimizers(self):
        agent = self.tiny_agent("shared_two_head_flow")
        self.assertIs(agent.bc_flow.mlp.net[0],agent.quality_flow.mlp.net[0])
        self.assertIsNot(agent.bc_flow.mlp.net[-1],agent.quality_flow.mlp.net[-1])
        opt_ids = lambda opt: {id(p) for group in opt.param_groups for p in group["params"]}
        self.assertFalse(opt_ids(agent.bc_optimizer) & opt_ids(agent.quality_optimizer))
        self.assertEqual(opt_ids(agent.bc_optimizer) | opt_ids(agent.quality_optimizer),
                         {id(p) for p in [*agent.bc_flow.parameters(), *agent.quality_flow.parameters()]})

    def test_plan_cli(self):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            rc = main(["plan", "--scope", "main", "--seeds", ",".join(map(str, SEEDS))])
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(capture.getvalue())), 780)

    def test_aggregate_scope_rejects_a_valid_grid_for_a_different_table(self):
        controlled = make_plan("table2b", SEEDS, tasks=(OG,), variants=("fixed_half",))
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            summarize("main", controlled, [])
        main_grid = make_plan("main", SEEDS, tasks=(RGB,))
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            summarize("table2b", main_grid, [])

    @requires_torch
    def test_final_step_and_matched_delta(self):
        plan = make_plan("table2b", SEEDS, tasks=(OG,D4), variants=("full","fixed_half"))
        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as directory:
            rows = [score_record(directory,
                                 asdict(configure_run(r["task"], r["seed"], r["variant"])),
                                 (40. if r["variant"] == "full" else 38.) + r["seed"])
                    for r in plan]
            result = summarize("table2b", plan, rows)
            self.assertEqual(result["variants"]["full"]["cube"]["mean"],44.5)
            self.assertEqual(result["matched_delta_vs_full"]["fixed_half"]["locomotion"]["mean"],-2.0)
            with self.assertRaises(ValueError):
                summarize("table2b",plan,rows[:-1])
            for k,v in (("final_step",100000),("eval_episodes",25)):
                wrong = [dict(rows[0], **{k:v}), *rows[1:]]
                with self.assertRaises(ValueError):
                    summarize("table2b",plan,wrong)

    def test_score_row_rejects_non_normalized_d4rl(self):
        with tempfile.TemporaryDirectory() as path:
            config = dict(env_name=D4, sadfl_variant="full", seed=0,
                          offline_steps=1000000, eval_episodes=10)
            self.assertEqual(final_score_row(*make_record(path, config, 37))["score"], 37.0)
            with self.assertRaisesRegex(ValueError, "normalized return"):
                final_score_row(*make_record(path, config, 37, normalized=False))

    @requires_torch
    def test_paired_numerical_diagnostic_constant_score_error(self):
        class Replay:
            size = 3
            def get_subset(self,start,end):
                return {"observations": np.ones((end-start,2),dtype=np.float32)}
        class Agent:
            action_dim=2
            device=torch.device("cpu")
            bc_flow=object()
            quality_flow=object()
            compute_flow_actions=staticmethod(lambda obs,noises: noises.clamp(-1,1))
            compute_quality_flow_actions=staticmethod(lambda obs,noises: torch.zeros_like(noises))
            logprob_given_actions_with_flow=staticmethod(lambda flow,obs,a,mode,steps:
                                                         torch.full((len(a),),float(steps)))
            sadfl_gate=staticmethod(lambda e,d: torch.sigmoid(e-d))
        c = configure_run(OG,0,"full",{
            "diagnostic_rows":3, "diagnostic_steps":20, "diagnostic_trace":"exact"
        },device="cpu")
        r = score_resolution_metrics(Agent(),Replay(),c)
        self.assertEqual((r["rows"],r["log_score_mae"],r["gate_mae"]),(3,10.0,0.0))

    @requires_torch
    def test_cli_run_config_does_not_execute_by_default(self):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            self.assertEqual(main(["run","--task",OG,"--seed","9",
                                   "--variant","uniform_second_flow","--device","cpu"]),0)
        cfg=json.loads(capture.getvalue())
        self.assertEqual(cfg["sadfl_variant"],"uniform_second_flow")
        self.assertEqual(cfg["dqf_gate_type"],"density_ratio_dqi")


if __name__ == "__main__":
    unittest.main()



def test_default_cli_paper_seeds_and_flow_batch():
    try:
        from sadfl.experiments import configure_run
        from sadfl.runner import build_sadfl_config
    except ImportError:
        return
    x = configure_run(D4, 0)
    assert x.batch_size == x.bc_batch_size == 256
    with contextlib.redirect_stdout(io.StringIO()) as stream:
        assert main(["plan", "--scope", "main"]) == 0
    assert {r["seed"] for r in json.loads(stream.getvalue())} == set(range(10))
