"""FAC-style visual backbone and replay preprocessing for OGBench.

The IMPALA stack and spatial shift follow the MIT-licensed FAC/FQL sources.
Copyright (c) 2025 FQL Authors
Copyright (c) 2026 FAC Authors
"""

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sadfl import EpisodeMonitor, OfflineDataset


PIXEL_TASKS = tuple(
    f"visual-{task}-play-singletask-task1-v0"
    for task in ("cube-single", "cube-double", "scene", "puzzle-3x3", "puzzle-4x4")
)
FRAME_STACK = 3
AUG_PROB = 0.5
AUG_PADDING = 3
EMBED_DIM = 512

def visual_settings():
    return {
        "encoder": "impala_small",
        "frame_stack": FRAME_STACK,
        "augmentation_probability": AUG_PROB,
        "augmentation_padding": AUG_PADDING,
        "dqi_observation_features": "pooled_rgb_8x8",
    }


class _ImpalaStack(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.entry = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = self.entry(x)
        # Flax SAME max-pool, not symmetric padding for an even input.
        h, w = x.shape[-2:]
        ph, pw = 1 + h % 2, 1 + w % 2
        x = F.max_pool2d(F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2),
                               value=float("-inf")), kernel_size=3, stride=2)
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class ImpalaSmall(nn.Module):
    """FAC impala_small: (16, 32, 32), one residual block per stack."""

    def __init__(self, observation_shape):
        super().__init__()
        h, w, c = observation_shape
        self.blocks = nn.Sequential(_ImpalaStack(c, 16), _ImpalaStack(16, 32), _ImpalaStack(32, 32))
        self.head = nn.Linear(((h + 7) // 8) * ((w + 7) // 8) * 32, EMBED_DIM)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, observations):
        y = observations.to(dtype=self.head.weight.dtype).permute(0, 3, 1, 2) / 255.0
        y = F.relu(self.blocks(y)).permute(0, 2, 3, 1).reshape(y.shape[0], -1)
        return F.gelu(self.head(y), approximate="tanh")


def _compact_indices(data):
    frames = np.asarray(data["observations"])
    valids = np.asarray(data["valids"])
    terminals = np.asarray(data["terminals"])
    n = len(frames)
    if frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[-1] != 3:
        raise ValueError("OGBench visual replay expects uint8 RGB frames.")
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


def _dqi_rgb_descriptor(frames, valid):
    """Fixed pooled RGB for the pretraining-time DQI distance only."""
    h, w = frames.shape[1:3]
    grid = 8
    if h % grid or w % grid:
        raise ValueError("OGBench image height and width must be divisible by 8.")
    result = np.empty((len(valid), grid * grid * 3), dtype=np.float32)
    for start in range(0, len(valid), 512):
        rows = valid[start:start + 512]
        desc = frames[rows].reshape(-1, grid, h // grid, grid, w // grid, 3)
        result[start:start + len(rows)] = (
            desc.mean(axis=(2, 4), dtype=np.float32).reshape(len(rows), -1) / 255.0
        )
    return result


def _paired_shift(images, next_images):
    """FAC's edge-padded random crop with paired offsets per transition."""
    batch, h, w, _ = images.shape
    pad = AUG_PADDING
    shifts = np.random.randint(0, 2 * pad + 1, size=(batch, 2))
    ii = np.arange(batch)[:, None, None]
    yy = (shifts[:, 0, None] + np.arange(h)[None, :] - pad).clip(0, h - 1)[:, :, None]
    xx = (shifts[:, 1, None] + np.arange(w)[None, :] - pad).clip(0, w - 1)[:, None, :]
    return images[ii, yy, xx], next_images[ii, yy, xx]


class VisualReplay(OfflineDataset):
    """Stack frames lazily; independent Bellman and trajectory flags."""

    def __init__(self, data, clip_eps, *, needs_dqi):
        self.frames = np.asarray(data["observations"])
        self.valid, self.initial = _compact_indices(data)
        self.observation_shape = (*self.frames.shape[1:3], 3 * FRAME_STACK)
        keys = ("actions", "terminals", "rewards", "masks")
        for key in keys:
            if len(data[key]) != len(self.frames):
                raise ValueError(f"Unexpected compact OGBench length for {key}.")
        replay = {key: np.asarray(data[key][self.valid], dtype=np.float32) for key in keys}
        replay["actions"] = np.clip(replay["actions"], -1 + clip_eps, 1 - clip_eps)
        # The dense replay field is read only by DQI; sample/get_subset use RGB.
        replay["observations"] = (_dqi_rgb_descriptor(self.frames, self.valid)
                                  if needs_dqi else np.empty((len(self.valid), 0), dtype=np.float32))
        super().__init__(replay)

    def _with_frames(self, batch, rows):
        start = self.initial[rows]
        offsets = np.arange(1 - FRAME_STACK, 1)
        here = np.maximum(rows[:, None] + offsets, start[:, None])
        there = np.maximum(rows[:, None] + 1 + offsets, start[:, None])
        batch["observations"] = np.concatenate([self.frames[here[:, i]] for i in range(FRAME_STACK)], axis=-1)
        batch["next_observations"] = np.concatenate([self.frames[there[:, i]] for i in range(FRAME_STACK)], axis=-1)
        return batch

    def get_subset(self, start, end):
        return self._with_frames(super().get_subset(start, end), self.valid[start:end])

    def sample(self, batch_size, idxs=None):
        if idxs is None:
            idxs = np.random.randint(self.size, size=batch_size)
        batch = self._with_frames(super().sample(batch_size, idxs), self.valid[idxs])
        if np.random.rand() < AUG_PROB:
            batch["observations"], batch["next_observations"] = _paired_shift(
                batch["observations"], batch["next_observations"],
            )
        return batch


class PixelObservationEnv:
    def __init__(self, env):
        from gymnasium.spaces import Box

        self.env = env
        self.history = deque(maxlen=FRAME_STACK)
        h, w, c = env.observation_space.shape
        if c != 3 or env.observation_space.dtype != np.uint8:
            raise ValueError("OGBench visual environment expects uint8 RGB frames.")
        self.observation_space = Box(0, 255, (h, w, c * FRAME_STACK), dtype=np.uint8)

    def reset(self, *args, **kwargs):
        frame, info = self.env.reset(*args, **kwargs)
        self.history.clear()
        self.history.extend([frame] * FRAME_STACK)
        return np.concatenate(self.history, axis=-1), info

    def step(self, action):
        frame, reward, terminated, truncated, info = self.env.step(action)
        self.history.append(frame)
        return np.concatenate(self.history, axis=-1), reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)


def load_visual_run(cfg, *, needs_dqi=None):
    import ogbench

    if cfg.env_name not in PIXEL_TASKS:
        raise ValueError(f"Select an OGBench visual task: {PIXEL_TASKS}")
    env, raw_train, raw_val = ogbench.make_env_and_datasets(cfg.env_name, compact_dataset=True)
    if needs_dqi is None:
        needs_dqi = cfg.dqi_use_quality_flow
    train = VisualReplay(raw_train, cfg.action_clip_eps, needs_dqi=needs_dqi)
    val = (VisualReplay(raw_val, cfg.action_clip_eps, needs_dqi=False)
           if raw_val is not None else None)
    evaluation = ogbench.make_env_and_datasets(cfg.env_name, env_only=True)

    def wrap(e):
        return EpisodeMonitor(PixelObservationEnv(e), filter_regexes=[".*privileged.*", ".*proprio.*"])
    return wrap(env), wrap(evaluation), train, val
