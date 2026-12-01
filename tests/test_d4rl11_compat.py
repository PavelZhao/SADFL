"""D4RL v1.1 (qlearning_dataset has terminals, not timeouts) regression tests."""
from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from sqdf.d4rl_boundaries import (
    BoundaryAlignmentError,
    get_d4rl_max_episode_steps,
    get_d4rl_raw_dataset,
    get_qlearning_episode_ends,
)
from sqdf import original_sqdf


def synthetic_v11_no_timeouts():
    """Three 3-step episodes; D4RL skips raw rows 2, 5, and 8."""
    obs = np.arange(10, dtype=np.float32)[:, None]
    obs += (np.arange(10) // 3 * 100).astype(np.float32)[:, None]
    actions = (np.arange(10, dtype=np.float32) / 20)[:, None]
    rewards = np.arange(10, dtype=np.float32)
    terms = np.zeros(10, dtype=np.float32)
    raw = dict(observations=obs, actions=actions, rewards=rewards, terminals=terms)
    kept = np.array([0, 1, 3, 4, 6, 7], dtype=np.int64)
    qlearn = dict(
        observations=obs[kept],
        actions=actions[kept],
        rewards=rewards[kept],
        next_observations=obs[kept+1],
        terminals=terms[kept],
    )
    assert "timeouts" not in qlearn and "timeouts" not in raw
    return raw, qlearn


class D4RL11NoTimeoutTests(unittest.TestCase):
    def test_exact_horizon_alignment_without_timeout_fields(self):
        raw, qlearn = synthetic_v11_no_timeouts()
        boundary, method = get_qlearning_episode_ends(
            qlearn, raw, mode="strict_raw", max_episode_steps=3
        )
        self.assertEqual(method, "horizon_aligned")
        np.testing.assert_array_equal(boundary, [0, 1, 0, 1, 0, 1])
        # As in official qlearning_dataset(), Bellman terminals remain all zero.
        np.testing.assert_array_equal(1.0 - qlearn["terminals"], np.ones(len(boundary)))

    def test_no_timeout_fields_requires_horizon_in_strict_mode(self):
        raw, qlearn = synthetic_v11_no_timeouts()
        with self.assertRaisesRegex(BoundaryAlignmentError, "max_episode_steps"):
            get_qlearning_episode_ends(qlearn, raw, mode="strict_raw")

    def test_wrong_horizon_cannot_silently_align(self):
        raw, qlearn = synthetic_v11_no_timeouts()
        with self.assertRaises(BoundaryAlignmentError):
            get_qlearning_episode_ends(qlearn, raw, mode="strict_raw", max_episode_steps=4)

    def test_raw_data_and_horizon_from_wrapped_environment(self):
        raw, qlearn = synthetic_v11_no_timeouts()
        inner = types.SimpleNamespace(get_dataset=lambda: raw)
        outer = types.SimpleNamespace(env=inner, _max_episode_steps=3)
        self.assertIs(get_d4rl_raw_dataset(outer), raw)
        self.assertEqual(get_d4rl_max_episode_steps(outer), 3)
        # Emulates the *returned* object from D4RL 1.1: terminals but no timeouts.
        with patch.dict(sys.modules, {"d4rl": types.SimpleNamespace(
            qlearning_dataset=lambda env: qlearn
        )}):
            aligned = original_sqdf._d4rl_dataset_from_env(
                outer, "hopper-medium-v1", boundary_mode="strict_raw"
            )
        np.testing.assert_array_equal(aligned["episode_end"], [0,1,0,1,0,1])
        np.testing.assert_array_equal(aligned["masks"], np.ones(6))
        self.assertEqual(int(aligned["boundary_source_code"][0]), 2)
        self.assertEqual(len(aligned["observations"]), len(qlearn["observations"]))

    def test_terminal_only_legacy_is_available_and_is_different(self):
        raw, qlearn = synthetic_v11_no_timeouts()
        with self.assertWarns(RuntimeWarning):
            boundary, tag = get_qlearning_episode_ends(qlearn, mode="legacy")
        np.testing.assert_array_equal(boundary, [0,0,0,0,0,1])
        self.assertEqual(tag, "legacy_terminal_only")

    def test_true_terminal_with_no_timeouts_is_retained(self):
        # No horizon is reached; the true MDP terminal remains its own DQI
        # segment end, independently of dropped timeout boundaries.
        obs = np.arange(7, dtype=np.float32)[:,None]
        actions = obs / 10
        reward = np.ones(7, dtype=np.float32)
        term = np.zeros(7, dtype=np.float32)
        term[2] = 1
        raw = dict(observations=obs, actions=actions, rewards=reward, terminals=term)
        idx = np.arange(6)
        q = dict(observations=obs[idx], actions=actions[idx],
                 rewards=reward[idx], next_observations=obs[idx+1], terminals=term[idx])
        ends, tag = get_qlearning_episode_ends(q, raw, max_episode_steps=100)
        np.testing.assert_array_equal(ends, [0,0,1,0,0,1])
        self.assertEqual(tag, "horizon_aligned")


if __name__ == "__main__":
    unittest.main()
