"""D4RL episode-boundary recovery for trajectory-aware DQI.

This module operates on *qlearning_dataset* transitions without modifying their
observations, actions, rewards, next observations, or Bellman continuation masks.
D4RL 1.1 qlearning_dataset normally returns only a `terminals` flag. This does
not imply that the underlying raw dataset has no `timeouts`. The upstream
qlearning_dataset implementation skips time-limit transitions, using the raw
timeouts array if present, or the Gym environment's episode horizon if absent.

Strict mode reconstructs and verifies the exact retained row indices against
both datasets, supporting BOTH metadata conventions. The resulting
`episode_end` is separate from the Bellman bootstrap mask `1 - terminals`.
Optional `infer` and `legacy` modes remain explicit, labeled alternatives.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping

import numpy as np


class BoundaryAlignmentError(ValueError):
    """Raw D4RL trajectory metadata could not be aligned to Q-learning rows."""


def _validate_qlearning_arrays(qlearning: Mapping[str, Any]) -> int:
    required = ("observations", "actions", "rewards", "next_observations")
    missing = [key for key in required if key not in qlearning]
    if missing:
        raise BoundaryAlignmentError(f"D4RL qlearning data lacks keys: {missing}")
    n = len(qlearning["rewards"])
    if n < 1 or any(len(qlearning[key]) != n for key in required):
        raise BoundaryAlignmentError("Q-learning dataset is empty or has inconsistent array lengths")
    return n


def _mark_raw_boundaries(
    qlearning: Mapping[str, Any],
    raw: Mapping[str, Any],
    *,
    max_episode_steps: int | None = None,
) -> tuple[np.ndarray, str]:
    """Align to upstream D4RL 1.1 qlearning_dataset(terminate_on_end=False).

    Explicit raw timeouts take precedence. When absent, the D4RL 1.1 loop
    falls back to `(episode_step == env._max_episode_steps - 1)`; replicate
    precisely, including the historical increment following a terminal reset.
    No timeout is turned into a Bellman termination.
    """
    n = _validate_qlearning_arrays(qlearning)
    needed = ("observations", "actions", "rewards", "terminals")
    if any(k not in raw for k in needed):
        raise BoundaryAlignmentError(
            "Raw D4RL data must provide observations, actions, rewards and terminals"
        )
    raw_len = len(raw["rewards"])
    if raw_len < 2 or any(len(raw[k]) != raw_len for k in needed):
        raise BoundaryAlignmentError("Raw D4RL arrays have inconsistent lengths")
    raw_terminals = np.asarray(raw["terminals"], dtype=bool).reshape(-1)

    has_timeouts = "timeouts" in raw
    if has_timeouts:
        raw_timeouts = np.asarray(raw["timeouts"], dtype=bool).reshape(-1)
        if len(raw_timeouts) != raw_len:
            raise BoundaryAlignmentError("Raw D4RL timeout length does not match rewards")
        source = "raw_aligned"
    else:
        if max_episode_steps is None or int(max_episode_steps) < 1:
            raise BoundaryAlignmentError(
                "Raw D4RL data has no 'timeouts'; exact alignment needs the "
                "environment's positive _max_episode_steps (D4RL 1.1 fallback). "
                "Provide a Gym episode horizon or choose explicit infer/legacy mode."
            )
        max_episode_steps = int(max_episode_steps)
        source = "horizon_aligned"

    retained_indices = []
    episode_step = 0
    # D4RL qlearning_dataset loops over raw positions 0 .. N-2.
    for i in range(raw_len - 1):
        final_timestep = (
            bool(raw_timeouts[i]) if has_timeouts
            else episode_step == max_episode_steps - 1
        )
        if final_timestep:  # terminate_on_end=False: skip the raw row
            episode_step = 0
            continue
        if raw_terminals[i] or final_timestep:
            episode_step = 0
        retained_indices.append(i)
        episode_step += 1

    retained = np.asarray(retained_indices, dtype=np.int64)
    if len(retained) != n:
        raise BoundaryAlignmentError(
            f"D4RL row count mismatch: qlearning has {n}, exact "
            f"D4RL-1.1 reconstruction predicts {len(retained)} rows "
            f"(boundary source={source})."
        )

    # Verify data identity, not merely lengths. This rejects changed dataset
    # versions and customized qlearning preprocessing. Include terminal flags.
    for key in ("observations", "actions", "rewards", "next_observations", "terminals"):
        if key == "next_observations":
            reference = np.asarray(raw["observations"])[retained + 1]
        else:
            reference = np.asarray(raw[key])[retained]
        target = np.asarray(qlearning[key]) if key in qlearning else None
        if target is None or reference.shape != target.shape or not np.allclose(
            reference, target, rtol=2e-5, atol=2e-5, equal_nan=False
        ):
            raise BoundaryAlignmentError(
                f"D4RL raw->qlearning alignment failed for {key} "
                f"(boundary source={source}). Do not silently use mismatched "
                "dataset versions or transition formats."
            )

    boundary = raw_terminals[retained].copy()
    if n > 1:
        # A skipped timeout row creates an episode boundary after the previous
        # retained row. Compare raw indices rather than qlearning terminals.
        boundary[:-1] |= retained[1:] != retained[:-1] + 1
    boundary[-1] = True
    return boundary.astype(np.float32), source


def infer_boundaries_from_qlearning(qlearning: Mapping[str, Any]) -> np.ndarray:
    """Best-effort only: terminal events and discontinuous adjacent observations."""
    n = _validate_qlearning_arrays(qlearning)
    term = np.asarray(qlearning.get("terminals", np.zeros(n)), dtype=np.float32).reshape(-1)
    timeout = np.asarray(qlearning.get("timeouts", np.zeros(n)), dtype=np.float32).reshape(-1)
    if len(term) != n or len(timeout) != n:
        raise BoundaryAlignmentError("Invalid terminal or timeout length")
    boundary = (term > 0.5) | (timeout > 0.5)
    if n > 1:
        adjacent = np.asarray(qlearning["observations"])[1:]
        expected = np.asarray(qlearning["next_observations"])[:-1]
        mismatch = np.any(~np.isclose(adjacent, expected, rtol=2e-5, atol=2e-5), axis=tuple(range(1, adjacent.ndim)))
        boundary[:-1] |= mismatch
    boundary[-1] = True
    return boundary.astype(np.float32)


def get_qlearning_episode_ends(
    qlearning: Mapping[str, Any],
    raw: Mapping[str, Any] | None = None,
    *,
    mode: str = "strict_raw",
    max_episode_steps: int | None = None,
) -> tuple[np.ndarray, str]:
    """Return a separate *DQI segment end*, never a replacement Bellman mask.

    mode='strict_raw': exact raw row alignment, using explicit timeouts or
        upstream D4RL 1.1's episode-horizon fallback.
    mode='infer': explicitly acknowledges incomplete, heuristic boundaries.
    mode='legacy': old terminal-only behavior for historical compatibility only.
    """
    n = _validate_qlearning_arrays(qlearning)
    if mode == "strict_raw":
        if raw is None:
            raise BoundaryAlignmentError(
                "Strict D4RL DQI boundary recovery requires the raw dataset for "
                "alignment; use mode='infer' only if approximate boundaries are acceptable"
            )
        return _mark_raw_boundaries(
            qlearning, raw, max_episode_steps=max_episode_steps
        )
    if mode == "infer":
        warnings.warn(
            "Inferring D4RL DQI episode boundaries from continuity. These are NOT "
            "guaranteed to recover timeouts and may change trajectory quality scores.",
            RuntimeWarning,
            stacklevel=2,
        )
        return infer_boundaries_from_qlearning(qlearning), "inferred_approximate"
    if mode == "not_required":
        # No trajectory-aware DQI will be computed; a dummy last separator is
        # sufficient for the support-only replay buffer and logs.
        end = np.zeros((n,), dtype=np.float32)
        end[-1] = 1.0
        return end, "not_required"
    if mode == "legacy":
        warnings.warn(
            "Legacy D4RL boundary mode uses terminals only and can merge "
            "timeout-separated trajectories; retained strictly for historical compatibility.",
            RuntimeWarning,
            stacklevel=2,
        )
        term = np.asarray(qlearning.get("terminals", np.zeros(n)), dtype=np.float32).reshape(-1).copy()
        term[-1] = 1.0
        return term, "legacy_terminal_only"
    raise ValueError(f"Unsupported D4RL boundary mode: {mode!r}")


def _env_chain(env: Any):
    """Walk common Gym wrapper layers without assuming any wrapper API."""
    visited: set[int] = set()
    current = env
    for _ in range(16):
        if current is None or id(current) in visited:
            break
        visited.add(id(current))
        yield current
        inner = getattr(current, "env", None)
        if inner is current or inner is None:
            inner = getattr(current, "unwrapped", None)
        current = None if inner is current else inner
    other = getattr(env, "unwrapped", None)
    if other is not None and id(other) not in visited:
        yield other


def get_d4rl_raw_dataset(env: Any) -> Mapping[str, Any]:
    """Find raw D4RL data on the Gym TimeLimit wrapper or underlying env."""
    errors = []
    for current in _env_chain(env):
        getter = getattr(current, "get_dataset", None)
        if getter is not None and callable(getter):
            try:
                return getter()
            except Exception as exc:
                errors.append(f"{type(current).__name__}: {type(exc).__name__}: {exc}")
    raise BoundaryAlignmentError(
        "Exact D4RL DQI alignment requires raw env.get_dataset() (or "
        "env.unwrapped.get_dataset()); no compatible raw dataset was accessible. "
        f"Attempted calls: {errors}"
    )


def get_d4rl_max_episode_steps(env: Any) -> int | None:
    """Read the episode horizon used by D4RL's version-1.1 fallback rule."""
    for current in _env_chain(env):
        candidates = [getattr(current, "_max_episode_steps", None)]
        spec = getattr(current, "spec", None)
        if spec is not None:
            candidates.append(getattr(spec, "max_episode_steps", None))
        for value in candidates:
            if value is not None:
                try:
                    value = int(value)
                except (ValueError, TypeError):
                    continue
                if value > 0:
                    return value
    return None
