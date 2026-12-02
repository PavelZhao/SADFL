"""Frozen RGB features and episode-aware frame stacking for OGBench single tasks."""

from collections import deque
from pathlib import Path

import numpy as np


PIXEL_TASKS = tuple(
    f"visual-{task}-play-singletask-task1-v0"
    for task in ("cube-single", "cube-double", "scene", "puzzle-3x3", "puzzle-4x4")
)
FRAME_STACK = 3
POOL_GRID = 16
EMBED_DIM = 64
FIT_FRAMES = 8192
BATCH_FRAMES = 512


def _descriptor(frames, grid=POOL_GRID):
    x = np.asarray(frames)
    if x.ndim != 4 or x.dtype != np.uint8 or x.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB frames with shape (N, H, W, 3).")
    n, h, w, c = x.shape
    if h < grid or w < grid or h % grid or w % grid:
        raise ValueError(f"Frame height and width must be multiples of {grid}.")
    x = x.reshape(n, grid, h // grid, grid, w // grid, c)
    return x.mean(axis=(2, 4), dtype=np.float32).reshape(n, grid * grid * c) / 255.0


class PixelEncoder:
    """Train-only PCA on spatially pooled RGB observations."""

    def __init__(self, mean, basis):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.basis = np.asarray(basis, dtype=np.float32)
        if self.mean.shape != (POOL_GRID**2 * 3,) or (
            self.basis.ndim != 2 or self.basis.shape[0] != self.mean.size
            or not 0 < self.basis.shape[1] <= EMBED_DIM
        ):
            raise ValueError("Invalid PixelEncoder parameter dimensions.")

    @classmethod
    def fit(cls, frames, indices, seed):
        indices = np.asarray(indices)
        if len(indices) < 2:
            raise ValueError("PixelEncoder requires at least two training frames.")
        rng = np.random.default_rng(seed)
        selected = rng.choice(indices, size=min(len(indices), FIT_FRAMES), replace=False)
        rows = np.concatenate([
            _descriptor(frames[selected[start:start + BATCH_FRAMES]])
            for start in range(0, len(selected), BATCH_FRAMES)
        ], axis=0)
        mean = rows.mean(axis=0)
        rows -= mean
        cov = rows.T @ rows / (len(rows) - 1)
        _, vecs = np.linalg.eigh(cov.astype(np.float64))
        k = min(EMBED_DIM, len(rows) - 1)
        basis = vecs[:, -k:][:, ::-1].copy()
        # Choose a fixed sign convention for each principal axis.
        pivot = np.argmax(np.abs(basis), axis=0)
        basis *= np.where(basis[pivot, np.arange(k)] < 0, -1, 1)
        return cls(mean, basis)

    def __call__(self, frames):
        return (_descriptor(frames) - self.mean) @ self.basis

    def save(self, path):
        np.savez(path, mean=self.mean, basis=self.basis,
                 frame_stack=np.asarray(FRAME_STACK, dtype=np.int32))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["frame_stack"]) != FRAME_STACK:
                raise ValueError("Unexpected pixel frame stack in checkpoint.")
            return cls(data["mean"], data["basis"])


def _compact_indices(data):
    # In the native OGBench compact layout, invalid rows are the final
    # frames; they are valid successors but are never transition starts.
    frames = np.asarray(data["observations"])
    valids = np.asarray(data["valids"])
    terminals = np.asarray(data["terminals"])
    n = len(frames)
    if (n < 2 or valids.shape != (n,) or valids[-1] != 0
            or np.any((valids != 0) & (valids != 1))
            or terminals.shape != (n,)
            or np.any((terminals != 0) & (terminals != 1))):
        raise ValueError("Invalid compact OGBench episode layout.")
    valid = np.flatnonzero(valids == 1)
    if not valid.size or not np.array_equal(terminals[valid] > 0, valids[valid + 1] == 0):
        raise ValueError("Compact OGBench trajectories have inconsistent end flags.")
    initial = np.zeros(n, dtype=np.intp)
    final = np.flatnonzero(valids == 0)
    initial[final[:-1] + 1] = final[:-1] + 1
    return valid, np.maximum.accumulate(initial)


def _encode_transitions(data, encoder, clip_eps):
    frames = np.asarray(data["observations"])
    valid, initial = _compact_indices(data)
    codes = np.empty((len(frames), encoder.basis.shape[1]), dtype=np.float32)
    for start in range(0, len(frames), BATCH_FRAMES):
        stop = min(start + BATCH_FRAMES, len(frames))
        codes[start:stop] = encoder(frames[start:stop])

    n, d = len(valid), codes.shape[1]
    obs = np.empty((n, FRAME_STACK * d), dtype=np.float32)
    nxt = np.empty_like(obs)
    for start in range(0, n, BATCH_FRAMES):
        stop = min(start + BATCH_FRAMES, n)
        rows = valid[start:stop]
        offsets = np.arange(1 - FRAME_STACK, 1)
        here = np.maximum(rows[:, None] + offsets, initial[rows, None])
        there = np.maximum(rows[:, None] + 1 + offsets, initial[rows, None])
        obs[start:stop] = codes[here].reshape(-1, FRAME_STACK * d)
        nxt[start:stop] = codes[there].reshape(-1, FRAME_STACK * d)
    for key in ("actions", "rewards", "masks"):
        if len(data[key]) != len(frames):
            raise ValueError(f"Unexpected compact OGBench length for {key}.")
    return {
        "observations": obs,
        "next_observations": nxt,
        "actions": np.clip(np.asarray(data["actions"][valid], dtype=np.float32),
                           -1 + clip_eps, 1 - clip_eps),
        "rewards": np.asarray(data["rewards"][valid], dtype=np.float32),
        "terminals": np.asarray(data["terminals"][valid], dtype=np.float32),
        "masks": np.asarray(data["masks"][valid], dtype=np.float32),
    }


class PixelObservationEnv:
    """Apply the same frozen features and history at evaluation time."""

    def __init__(self, env, encoder):
        from gymnasium.spaces import Box

        self.env = env
        self.encoder = encoder
        self.history = deque(maxlen=FRAME_STACK)
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(FRAME_STACK * encoder.basis.shape[1],),
            dtype=np.float32,
        )

    def _append(self, frame, *, start=False):
        code = self.encoder(np.asarray(frame)[None])[0]
        if start:
            self.history.clear()
            self.history.extend([code] * FRAME_STACK)
        else:
            self.history.append(code)
        return np.concatenate(self.history)

    def reset(self, *args, **kwargs):
        frame, info = self.env.reset(*args, **kwargs)
        return self._append(frame, start=True), info

    def step(self, action):
        frame, reward, terminated, truncated, info = self.env.step(action)
        return self._append(frame), reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)


def load_visual_run(cfg, run_dir):
    import ogbench

    from .original_sqdf import EpisodeMonitor

    if cfg.env_name not in PIXEL_TASKS:
        raise ValueError(f"Select one of the supported OGBench pixel tasks: {PIXEL_TASKS}")
    env, raw_train, raw_val = ogbench.make_env_and_datasets(
        cfg.env_name, compact_dataset=True,
    )
    valid, _ = _compact_indices(raw_train)
    encoder = PixelEncoder.fit(raw_train["observations"], valid, cfg.seed)
    train = _encode_transitions(raw_train, encoder, cfg.action_clip_eps)
    del raw_train
    val = _encode_transitions(raw_val, encoder, cfg.action_clip_eps) if raw_val is not None else None
    encoder.save(Path(run_dir) / "pixel_encoder.npz")
    evaluation = ogbench.make_env_and_datasets(cfg.env_name, env_only=True)
    def wrap(e):
        return EpisodeMonitor(PixelObservationEnv(e, encoder),
                              filter_regexes=[".*privileged.*", ".*proprio.*"])
    return wrap(env), wrap(evaluation), train, val, "ogbench"
