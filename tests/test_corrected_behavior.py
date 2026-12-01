"""Focused regression tests for the research release's algorithm/loader contract.

All tests use tiny synthetic arrays; they do not assert benchmark return scores.
"""
from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from sqdf.d4rl_boundaries import (
    BoundaryAlignmentError,
    get_qlearning_episode_ends,
)
from sqdf.original_sqdf import (
    DQFConfig,
    DQFAgent,
    OfflineDataset,
    _rank01_np,
    _minmax01_np,
    compute_and_attach_dqi,
    configure_support_only,
)


def synthetic_d4rl_arrays():
    obs = np.array([[0., 0.], [1., 0.], [2., 0.],
                    [10., 0.], [11., 0.], [12., 0.],
                    [20., 0.], [21., 0.], [22., 0.]], dtype=np.float32)
    rewards = np.array([1., 2., 3., 4., 5., 6., 7., 8., 9.], dtype=np.float32)
    actions = np.arange(9, dtype=np.float32)[:,None] / 10.
    terms = np.zeros(9, dtype=np.float32)
    terms[4] = 1.
    times = np.zeros(9, dtype=np.float32)
    times[[2,5]] = 1.
    raw = dict(observations=obs, actions=actions, rewards=rewards,
               terminals=terms, timeouts=times)
    idx = np.array([0,1,3,4,6,7])
    q = dict(observations=obs[idx], actions=actions[idx],
             rewards=rewards[idx], next_observations=obs[idx+1],
             terminals=terms[idx])
    return raw, q


class D4RLBoundaryTests(unittest.TestCase):
    def test_timeout_is_segment_end_not_bellman_terminal(self):
        raw, q = synthetic_d4rl_arrays()
        ends, how = get_qlearning_episode_ends(q, raw, mode="strict_raw")
        np.testing.assert_array_equal(ends, [0.,1.,0.,1.,0.,1.])
        self.assertEqual(how, "raw_aligned")
        # The mask on a timeout-preceding retained row stays one.
        mask = 1.0 - q["terminals"]
        self.assertEqual(mask[1], 1.0)
        self.assertEqual(mask[3], 0.0)  # true termination

    def test_alignment_error_is_not_silently_ignored(self):
        raw,q=synthetic_d4rl_arrays()
        q["observations"] = q["observations"].copy()
        q["observations"][0] += 19
        with self.assertRaises(BoundaryAlignmentError):
            get_qlearning_episode_ends(q,raw,mode="strict_raw")
        with self.assertRaises(BoundaryAlignmentError):
            get_qlearning_episode_ends(q,None,mode="strict_raw")

    def test_effective_d4rl_loader_uses_trajectory_boundary_metadata(self):
        import sys
        import types
        from unittest.mock import patch
        from sqdf import original_sqdf
        raw, q = synthetic_d4rl_arrays()
        fake_env = types.SimpleNamespace(get_dataset=lambda: raw)
        with patch.dict(sys.modules, {"d4rl": types.SimpleNamespace(qlearning_dataset=lambda env: q)}):
            dataset = original_sqdf._d4rl_dataset_from_env(
                fake_env, "hopper-medium-v2", boundary_mode="strict_raw")
        np.testing.assert_array_equal(dataset["episode_end"], [0,1,0,1,0,1])
        np.testing.assert_array_equal(dataset["masks"], 1.0-q["terminals"])
        self.assertEqual(int(dataset["boundary_source_code"][0]), 2)

    def test_support_only_loader_does_not_require_episode_metadata(self):
        import sys
        import types
        from unittest.mock import patch
        raw, q = synthetic_d4rl_arrays()
        fake_env = types.SimpleNamespace()
        from sqdf import original_sqdf
        with patch.dict(sys.modules, {"d4rl": types.SimpleNamespace(qlearning_dataset=lambda env: q)}):
            dataset = original_sqdf._d4rl_dataset_from_env(
                fake_env, "hopper-medium-v2", boundary_mode="not_required")
        self.assertEqual(int(dataset["boundary_source_code"][0]), -1)

    def test_missing_timeouts_refused(self):
        raw,q=synthetic_d4rl_arrays()
        del raw["timeouts"]
        with self.assertRaises(BoundaryAlignmentError):
            get_qlearning_episode_ends(q,raw)

    def test_opt_in_heuristic_and_legacy_are_labeled(self):
        raw,q=synthetic_d4rl_arrays()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            inferred,tag=get_qlearning_episode_ends(q,mode="infer")
            legacy, legacy_tag=get_qlearning_episode_ends(q,mode="legacy")
        self.assertEqual(tag,"inferred_approximate")
        self.assertEqual(legacy_tag,"legacy_terminal_only")
        self.assertTrue(w)
        self.assertEqual(inferred[-1],1.)
        self.assertEqual(legacy[-1],1.)

    def test_dqi_uses_raw_episode_end(self):
        raw,q=synthetic_d4rl_arrays()
        ends,_=get_qlearning_episode_ends(q,raw)
        data={k:np.asarray(v) for k,v in q.items()}
        data.update(episode_end=ends, masks=1.0-q["terminals"])
        dataset=OfflineDataset(data)
        cfg=DQFConfig(seed=0,device="cpu",dqi_save_outputs=False)
        summary=compute_and_attach_dqi(dataset,cfg)
        self.assertEqual(int(summary["dqi/trajectory_count"]),3)
        self.assertTrue(np.isfinite(dataset.data["dqi_weight"]).all())
        self.assertTrue(np.all(dataset.data["dqi_weight"]>0))
        np.testing.assert_array_equal(dataset.terminal_locs,[1,3,5])

    def test_rank_and_constant_rule_preserve_historical_code(self):
        np.testing.assert_allclose(_rank01_np(np.ones(3)),[0,0.5,1])
        np.testing.assert_allclose(_minmax01_np(np.ones(3)),[0,0,0])


class ObjectiveTests(unittest.TestCase):
    def make_agent(self):
        cfg=DQFConfig(
            device="cpu",seed=7,actor_hidden_dims=(16,16),
            value_hidden_dims=(16,16),bc_hidden_dims=(16,16),
            fac_alpha=0.0, fac_lambda=0.1,flow_steps=2,
            q_agg="mean",logp_method="exact",logp_chunk_size=32,
            dqf_gate_type="density_ratio_dqi",
            dqf_drdqf_eta=.35, dqi_actor_quality_lambda=.25,
            dqi_quality_flow_lambda=1.0,
        )
        return DQFAgent(3,2,cfg)

    def make_batch(self):
        rng=np.random.default_rng(5)
        batch={
            "observations": rng.normal(size=(4,3)).astype("float32"),
            "next_observations": rng.normal(size=(4,3)).astype("float32"),
            "actions": rng.uniform(-.9,.9,size=(4,2)).astype("float32"),
            "rewards": rng.normal(size=4).astype("float32"),
            "masks": np.ones(4,dtype="float32"),
            "dqi_weight":np.ones(4,dtype="float32"),
            "dqi_quality":np.full(4,.5,dtype="float32")}
        return batch

    def test_pretrain_then_joint_ac_step_with_frozen_flows(self):
        torch.set_num_threads(1)
        agent=self.make_agent()
        batch=self.make_batch()
        agent.train_bc_step(batch)
        support_before=[p.detach().clone() for p in agent.bc_flow.parameters()]
        quality_before=[p.detach().clone() for p in agent.quality_flow.parameters()]
        actor_before=[p.detach().clone() for p in agent.actor_onestep.parameters()]
        critic_before=[p.detach().clone() for p in agent.critic.parameters()]
        stats=agent.train_ac_step(batch,use_cp=False)
        for before,after in zip(support_before,agent.bc_flow.parameters()):
            torch.testing.assert_close(before,after)
        for before,after in zip(quality_before,agent.quality_flow.parameters()):
            torch.testing.assert_close(before,after)
        self.assertTrue(any(not torch.equal(b,p) for b,p in zip(actor_before,agent.actor_onestep.parameters())))
        self.assertTrue(any(not torch.equal(b,p) for b,p in zip(critic_before,agent.critic.parameters())))
        self.assertTrue(np.isfinite(stats["loss/total_loss"]))

    def test_losses_are_parameter_specific(self):
        torch.set_num_threads(1)
        agent=self.make_agent()
        batch=agent.as_torch(self.make_batch())
        closs,_=agent.critic_loss(batch,use_cp=False)
        agent.ac_optimizer.zero_grad(set_to_none=True)
        closs.backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in agent.actor_onestep.parameters()))
        agent.ac_optimizer.zero_grad(set_to_none=True)
        aloss,_=agent.actor_loss(batch)
        aloss.backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in agent.critic.parameters()))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in agent.actor_onestep.parameters()))

    def test_support_only_disables_quality_flow_training(self):
        agent=self.make_agent()
        configure_support_only(agent.cfg)
        old=[p.detach().clone() for p in agent.quality_flow.parameters()]
        stats=agent.train_bc_step(self.make_batch())
        self.assertEqual(stats["dqi/quality_flow_disabled"],1.0)
        for b,p in zip(old,agent.quality_flow.parameters()):
            torch.testing.assert_close(b,p)


if __name__ == "__main__":
    unittest.main()
