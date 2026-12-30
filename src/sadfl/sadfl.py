"""SADFL models, loss functions, benchmark adapters, and training."""

import os
import re
import csv
import json
import time
import math
import copy
import random
import warnings
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence, Tuple, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset
from tqdm.auto import tqdm

from .run_records import begin_run, complete_run

# Preserve boundary-recovery and numerical warnings in public runs.
# Do not globally silence RuntimeWarning.

# -----------------------------
# Utilities
# -----------------------------

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def now_stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def safe_env_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    items = []
    for k, v in d.items():
        nk = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.extend(flatten_dict(v, nk, sep=sep).items())
        else:
            items.append((nk, v))
    return dict(items)


def ensure_2d_obs(obs):
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


class DynamicCSVLogger:
    """CSV logger that supports new metric keys appearing over time."""
    def __init__(self, path: str, *, run_id: Optional[str] = None):
        self.path = path
        self.run_id = run_id
        self.rows: List[Dict[str, Any]] = []
        self.keys: List[str] = []
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, row: Dict[str, Any]):
        clean = {}
        if self.run_id is not None:
            row = {**row, "run_id": self.run_id}
        for k, v in row.items():
            if isinstance(v, torch.Tensor):
                v = float(v.detach().cpu().item()) if v.numel() == 1 else str(v.detach().cpu().numpy())
            elif isinstance(v, np.generic):
                v = v.item()
            elif isinstance(v, np.ndarray):
                v = float(v.item()) if v.size == 1 else str(v)
            clean[k] = v
            if k not in self.keys:
                self.keys.append(k)
        self.rows.append(clean)
        self.flush()

    def flush(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.keys)
            writer.writeheader()
            for r in self.rows:
                writer.writerow({k: r.get(k, "") for k in self.keys})


# -----------------------------
# Config
# -----------------------------

@dataclass
class SupportCertificateConfig:
    # Env/data
    env_name: str = "cube-double-play-singletask-task2-v0"
    benchmark: str = "auto"  # auto, ogbench, d4rl
    seed: int = 0
    device: str = "cuda:0"
    save_root: str = "./logs"
    algo_name: str = "DQF-SupportOnly-FlowDensitySupportCertificate"

    # Training schedule, official FAC default: offline_steps=1_000_000, epoch_flow_proxy=250
    offline_steps: int = 200_000
    epoch_flow_proxy: int = 250
    batch_size: int = 256
    bc_batch_size: Optional[int] = None
    buffer_size: int = 2_000_000
    log_interval: int = 5_000
    eval_interval: int = 50_000
    eval_episodes: int = 10
    save_interval: int = 0

    # Evaluation-control knobs.
    # IMPORTANT: keep_user_eval_settings=True means official presets will NOT override
    # eval_interval/eval_episodes. This is the default for open-source usability.
    keep_user_eval_settings: bool = True
    official_eval_episodes: bool = False

    # Flow-density support certificate model hyperparameters, official defaults
    actor_hidden_dims: Tuple[int, ...] = (512, 512, 512, 512)
    value_hidden_dims: Tuple[int, ...] = (512, 512, 512, 512)
    bc_hidden_dims: Tuple[int, ...] = (512, 512, 512, 512)
    actor_layer_norm: bool = False
    value_layer_norm: bool = True
    bc_layer_norm: bool = False
    num_critics: int = 2

    # Support-certified critic losses / optimizer
    lr: float = 3e-4
    lr_bc: float = 3e-4
    discount: float = 0.995
    tau: float = 0.005
    flow_steps: int = 10
    normalize_q_loss: bool = True
    distil_loss: bool = True
    fac_alpha: float = 1.0
    fac_lambda: float = 1.0
    fac_threshold: str = "batch_adaptive"  # batch_adaptive, batch_wide_constant, dataset_wide_constant
    q_agg: str = "mean"  # mean or min
    weight_type: str = "linear"  # linear, logarithmic, convex, concave
    logp_method: str = "exact"  # exact, hutch-rade, hutch-gaus
    logp_hutch_probes: int = 8

    # PyTorch practicality knobs
    action_clip_eps: float = 1e-5
    grad_clip_norm: Optional[float] = None  # official FAC has no gradient clipping
    logp_chunk_size: int = 8192
    logp_train_batch_limit: Optional[int] = None  # if set, estimate penalty logp on a subset then broadcast? default None = full batch
    compile_torch: bool = False

    # Evaluation
    max_episode_steps: Optional[int] = None
    # Raw-aligned DQI segmentation: strict_raw (default), infer, legacy.
    d4rl_boundary_mode: str = "strict_raw"

    def make_run_name(self):
        return f"{now_stamp()}_{self.algo_name}_{safe_env_name(self.env_name)}_seed{self.seed}"


# -----------------------------
# Env wrappers and dataset loading
# -----------------------------

class EpisodeMonitor:
    """Minimal Gymnasium-compatible monitor mirroring environment EpisodeMonitor."""
    def __init__(self, env, filter_regexes=None):
        self.env = env
        self.filter_regexes = filter_regexes or []
        self.total_timesteps = 0
        self._reset_stats()

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        out = self.env.step(action)
        if len(out) == 5:
            obs, reward, terminated, truncated, info = out
        else:
            obs, reward, done, info = out
            terminated, truncated = bool(done), False
        info = dict(info)
        for regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(regex, key) is not None:
                    del info[key]
        self.reward_sum += float(reward)
        self.episode_length += 1
        self.total_timesteps += 1
        info.setdefault("total", {})["timesteps"] = self.total_timesteps
        if terminated or truncated:
            info["episode"] = {
                "final_reward": float(reward),
                "return": float(self.reward_sum),
                "length": int(self.episode_length),
                "duration": float(time.time() - self.start_time),
            }
            if hasattr(self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env, "get_normalized_score"):
                try:
                    info["episode"]["normalized_return"] = float((self.env.unwrapped.get_normalized_score(self.reward_sum) * 100.0))
                except Exception:
                    pass
        return obs, reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)


def _standardize_ogbench_dataset(data: Dict[str, Any], action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    """Keep masks as Bellman masks. Do NOT filter masks=0 samples."""
    d = {}
    d["observations"] = np.asarray(data["observations"], dtype=np.float32)
    d["actions"] = np.clip(np.asarray(data["actions"], dtype=np.float32), -1 + action_clip_eps, 1 - action_clip_eps)
    d["next_observations"] = np.asarray(data["next_observations"], dtype=np.float32)
    d["rewards"] = np.asarray(data["rewards"], dtype=np.float32).reshape(-1)
    if "terminals" in data:
        d["terminals"] = np.asarray(data["terminals"], dtype=np.float32).reshape(-1)
    else:
        d["terminals"] = np.zeros_like(d["rewards"], dtype=np.float32)
        d["terminals"][-1] = 1.0
    if "masks" in data:
        d["masks"] = np.asarray(data["masks"], dtype=np.float32).reshape(-1)
    else:
        d["masks"] = 1.0 - d["terminals"]
    n = min(len(d[k]) for k in ["observations", "actions", "next_observations", "rewards", "terminals", "masks"])
    for k in d:
        d[k] = d[k][:n]
    return d


def _d4rl_dataset_from_env(env, env_name: str, action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    import d4rl
    dataset = d4rl.qlearning_dataset(env)
    rewards = dataset["rewards"].copy().astype(np.float32)
    terminals = np.zeros_like(rewards, dtype=np.float32)
    masks = np.zeros_like(rewards, dtype=np.float32)
    obs = dataset["observations"].astype(np.float32)
    next_obs = dataset["next_observations"].astype(np.float32)
    if "antmaze" in env_name:
        for i in range(len(terminals) - 1):
            terminals[i] = float(np.linalg.norm(obs[i + 1] - next_obs[i]) > 1e-6)
            masks[i] = 1.0 - float(dataset["terminals"][i])
        rewards = rewards - 1.0
    else:
        for i in range(len(terminals) - 1):
            if np.linalg.norm(obs[i + 1] - next_obs[i]) > 1e-6 or dataset["terminals"][i] == 1.0:
                terminals[i] = 1.0
            else:
                terminals[i] = 0.0
            masks[i] = 1.0 - float(dataset["terminals"][i])
    masks[-1] = 1.0 - float(dataset["terminals"][-1])
    terminals[-1] = 1.0
    actions = np.clip(dataset["actions"].astype(np.float32), -1 + action_clip_eps, 1 - action_clip_eps)
    return dict(observations=obs, actions=actions, next_observations=next_obs, rewards=rewards, terminals=terminals, masks=masks)


def make_env_and_datasets_torch(cfg: SupportCertificateConfig):
    env_name = cfg.env_name
    bench = cfg.benchmark.lower()
    if bench not in ["auto", "ogbench", "d4rl"]:
        raise ValueError("benchmark must be auto, ogbench, or d4rl")

    # OGBench official logic: if singletask in env_name
    if bench in ["auto", "ogbench"] and "singletask" in env_name:
        try:
            import ogbench
            env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
            env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            eval_env = EpisodeMonitor(eval_env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            train_dataset = _standardize_ogbench_dataset(train_dataset, cfg.action_clip_eps)
            val_dataset = _standardize_ogbench_dataset(val_dataset, cfg.action_clip_eps) if val_dataset is not None else None
            return env, eval_env, train_dataset, val_dataset, "ogbench"
        except Exception as e:
            if bench == "ogbench":
                raise
            print(f"[WARN] OGBench loading failed, trying D4RL. Reason: {repr(e)}")

    if bench in ["auto", "d4rl"]:
        try:
            import gymnasium as gym
            os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
            try:
                env = gym.make("GymV21Environment-v0", env_id=env_name)
                eval_env = gym.make("GymV21Environment-v0", env_id=env_name)
            except Exception:
                # fallback for environments registered directly in old gym/gymnasium
                env = gym.make(env_name)
                eval_env = gym.make(env_name)
            env = EpisodeMonitor(env)
            eval_env = EpisodeMonitor(eval_env)
            train_dataset = _d4rl_dataset_from_env(env, env_name, cfg.action_clip_eps)
            return env, eval_env, train_dataset, None, "d4rl"
        except Exception as e:
            raise RuntimeError(f"Failed to load env_name={env_name!r} as OGBench or D4RL. Last error: {repr(e)}")

    raise ValueError(f"Unsupported environment: {env_name}")


class OfflineDataset:
    """Numpy replay dataset compatible with official FAC sample semantics."""
    def __init__(self, data: Dict[str, np.ndarray]):
        self.data = {k: np.asarray(v) for k, v in data.items()}
        self.size = len(self.data["observations"])
        self.estimated_logp_min = None
        if "estimated_logp" not in self.data:
            self.data["estimated_logp"] = np.full((self.size,), np.nan, dtype=np.float32)
        if "estimated_logp_min" not in self.data:
            self.data["estimated_logp_min"] = np.full((self.size,), np.nan, dtype=np.float32)
        self.terminal_locs = np.nonzero(
            self.data.get("episode_end", self.data.get("terminals", np.zeros(self.size))) > 0
        )[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1]) if len(self.terminal_locs) > 0 else np.array([0])

    def sample(self, batch_size: int, idxs: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        if idxs is None:
            idxs = np.random.randint(self.size, size=batch_size)
        return {k: v[idxs] for k, v in self.data.items()}

    def get_subset(self, start: int, end: int) -> Dict[str, np.ndarray]:
        return {k: v[start:end] for k, v in self.data.items()}

    def attach_estimated_logp(self, logp: np.ndarray):
        assert len(logp) == self.size
        self.data["estimated_logp"][:self.size] = logp.astype(np.float32)
        logp_min = np.nanmin(logp).astype(np.float32)
        self.data["estimated_logp_min"][:self.size] = logp_min
        self.estimated_logp_min = float(logp_min)


# -----------------------------
# Networks: official FAC torch equivalents
# -----------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], output_dim: int, layer_norm: bool = False, activate_final: bool = False):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = i == len(dims) - 2
            if (not is_last) or activate_final:
                layers.append(nn.GELU())
                if layer_norm:
                    layers.append(nn.LayerNorm(dims[i + 1]))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class ActorVectorField(nn.Module):
    """Equivalent to FAC utils.networks.ActorVectorField."""
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int], layer_norm: bool = False, encoder=None):
        super().__init__()
        self.encoder = encoder
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.mlp = MLP(obs_dim + action_dim + 1, hidden_dims, action_dim, layer_norm=layer_norm, activate_final=False)

    def encode(self, observations):
        if self.encoder is not None and observations.ndim == 4:
            return self.encoder(observations)
        return observations

    def forward(self, observations: torch.Tensor, actions: torch.Tensor, times: Optional[torch.Tensor] = None):
        observations = self.encode(observations)
        if times is None:
            times = torch.zeros((*actions.shape[:-1], 1), device=actions.device, dtype=actions.dtype)
        x = torch.cat([observations, actions, times], dim=-1)
        return self.mlp(x)


class EnsembleCritic(nn.Module):
    """Equivalent to FAC Value(num_ensembles=num_critics) for Q(s,a)."""
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int], num_critics: int = 2, layer_norm: bool = True, encoder=None):
        super().__init__()
        self.encoder = encoder
        self.num_critics = num_critics
        self.qs = nn.ModuleList([
            MLP(obs_dim + action_dim, hidden_dims, 1, layer_norm=layer_norm, activate_final=False)
            for _ in range(num_critics)
        ])

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.encoder is not None:
            observations = self.encoder(observations)
        x = torch.cat([observations, actions], dim=-1)
        vals = [q(x).squeeze(-1) for q in self.qs]
        return torch.stack(vals, dim=0)  # [num_q, batch]


# -----------------------------
# FAC Agent Torch
# -----------------------------

class FACAgentTorch(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, cfg: SupportCertificateConfig, observation_shape=None):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.observation_shape = observation_shape
        self.bc_flow = ActorVectorField(obs_dim, action_dim, cfg.bc_hidden_dims, cfg.bc_layer_norm, self._make_encoder())
        self.critic = EnsembleCritic(obs_dim, action_dim, cfg.value_hidden_dims, cfg.num_critics, cfg.value_layer_norm, self._make_encoder())
        self.target_critic = copy.deepcopy(self.critic)
        self.actor_onestep = ActorVectorField(obs_dim, action_dim, cfg.actor_hidden_dims, cfg.actor_layer_norm, self._make_encoder())
        self.device = torch.device(cfg.device if torch.cuda.is_available() or "cuda" not in cfg.device else "cpu")
        self.to(self.device)
        self.bc_optimizer = torch.optim.Adam(self.bc_flow.parameters(), lr=cfg.lr_bc)
        ac_params = list(self.critic.parameters()) + list(self.actor_onestep.parameters())
        self.ac_optimizer = torch.optim.Adam(ac_params, lr=cfg.lr)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

    def _make_encoder(self):
        if self.observation_shape is None:
            return None
        from .visual import ImpalaSmall
        return ImpalaSmall(self.observation_shape)

    def as_torch(self, batch: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in batch.items():
            if k in ["observations", "actions", "next_observations", "rewards", "terminals", "masks", "estimated_logp", "estimated_logp_min"]:
                out[k] = torch.as_tensor(v, dtype=torch.float32, device=self.device)
        return out

    def sample_actions_tensor(self, observations: torch.Tensor, noises: Optional[torch.Tensor] = None) -> torch.Tensor:
        if observations.ndim == 1:
            observations = observations[None, :]
        if noises is None:
            noises = torch.randn((observations.shape[0], self.action_dim), device=observations.device, dtype=observations.dtype)
        actions = self.actor_onestep(observations, noises, None)
        return actions.clamp(-1.0, 1.0)

    def sample_actions(self, observations: np.ndarray) -> np.ndarray:
        self.eval()
        array = np.asarray(observations)
        single = array.ndim == (3 if self.observation_shape is not None else 1)
        with torch.no_grad():
            obs_t = torch.as_tensor(array[None] if single else array,
                                    dtype=torch.float32, device=self.device)
            act = self.sample_actions_tensor(obs_t)
        act_np = act.detach().cpu().numpy()
        return act_np[0] if single else act_np

    def bc_loss(self, batch_t: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        actions = batch_t["actions"]
        observations = batch_t["observations"]
        bsz = actions.shape[0]
        x0 = torch.randn_like(actions)
        x1 = actions
        t = torch.rand((bsz, 1), device=self.device, dtype=actions.dtype)
        xt = (1.0 - t) * x0 + t * x1
        vel = x1 - x0
        pred = self.bc_flow(observations, xt, t)
        loss = F.mse_loss(pred, vel)
        return loss, {"bc/bc_flow_loss": float(loss.detach().cpu())}

    @torch.no_grad()
    def compute_flow_actions(self, observations: torch.Tensor, noises: Optional[torch.Tensor] = None) -> torch.Tensor:
        observations = self.bc_flow.encode(observations)
        if noises is None:
            noises = torch.randn((observations.shape[0], self.action_dim), device=observations.device, dtype=observations.dtype)
        actions = noises
        for i in range(self.cfg.flow_steps):
            t = torch.full((observations.shape[0], 1), float(i) / float(self.cfg.flow_steps), device=observations.device, dtype=observations.dtype)
            vels = self.bc_flow(observations, actions, t)
            actions = actions + vels / float(self.cfg.flow_steps)
        return actions.clamp(-1.0, 1.0)

    def _divergence_exact(self, observations: torch.Tensor, actions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # Exact trace of Jacobian d v_i / d a_i, batched.
        actions_req = actions.detach().requires_grad_(True)
        vels = self.bc_flow(observations, actions_req, times)
        div = torch.zeros(actions_req.shape[0], device=actions_req.device, dtype=actions_req.dtype)
        for i in range(self.action_dim):
            grad_i = torch.autograd.grad(
                vels[:, i].sum(), actions_req, create_graph=False, retain_graph=True, only_inputs=True
            )[0][:, i]
            div = div + grad_i
        return div.detach(), vels.detach()

    def _divergence_hutchinson(self, observations: torch.Tensor, actions: torch.Tensor, times: torch.Tensor, gaussian: bool = False, probes: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        divs = []
        last_vels = None
        for _ in range(probes):
            actions_req = actions.detach().requires_grad_(True)
            vels = self.bc_flow(observations, actions_req, times)
            last_vels = vels.detach()
            if gaussian:
                eps = torch.randn_like(actions_req)
            else:
                eps = torch.empty_like(actions_req).bernoulli_(0.5).mul_(2.0).sub_(1.0)
            scalar = (vels * eps).sum()
            grad = torch.autograd.grad(scalar, actions_req, create_graph=False, retain_graph=False, only_inputs=True)[0]
            divs.append((grad * eps).sum(dim=-1).detach())
        return torch.stack(divs, dim=0).mean(dim=0), last_vels

    def logprob_given_actions(self, observations: torch.Tensor, actions_final: torch.Tensor, mode: Optional[str] = None, chunk: Optional[int] = None) -> torch.Tensor:
        """Official FAC equivalent: reverse Euler + divergence accumulation.
        Returns detached log-density under the trained BC flow.
        """
        mode = mode or self.cfg.logp_method
        if chunk is not None and observations.shape[0] > chunk:
            outs = []
            for start in range(0, observations.shape[0], chunk):
                outs.append(self.logprob_given_actions(observations[start:start+chunk], actions_final[start:start+chunk], mode=mode, chunk=None))
            return torch.cat(outs, dim=0)

        was_training = self.bc_flow.training
        self.bc_flow.eval()
        # Need autograd w.r.t. action, but result is detached and no parameter update is performed.
        N = self.cfg.flow_steps
        dt = 1.0 / float(N)
        a_t = actions_final.detach().clone().to(self.device)
        obs = observations.detach().clone().to(self.device)
        with torch.no_grad():
            obs = self.bc_flow.encode(obs)
        logp_div = torch.zeros((a_t.shape[0],), device=self.device, dtype=a_t.dtype)
        with torch.enable_grad():
            for k in range(N):
                t_k = float(N - k) / float(N)
                t_batch = torch.full((a_t.shape[0], 1), t_k, device=self.device, dtype=a_t.dtype)
                if mode == "exact":
                    divs, vels = self._divergence_exact(obs, a_t, t_batch)
                elif mode == "hutch-rade":
                    divs, vels = self._divergence_hutchinson(obs, a_t, t_batch, gaussian=False, probes=self.cfg.logp_hutch_probes)
                elif mode == "hutch-gaus":
                    divs, vels = self._divergence_hutchinson(obs, a_t, t_batch, gaussian=True, probes=self.cfg.logp_hutch_probes)
                else:
                    raise ValueError(f"Unknown logp method: {mode}")
                logp_div = logp_div + divs * dt
                a_t = (a_t - vels * dt).detach()
        base_logp = -0.5 * (a_t ** 2).sum(dim=-1) - 0.5 * self.action_dim * math.log(2.0 * math.pi)
        out = (base_logp - logp_div).detach()
        if was_training:
            self.bc_flow.train()
        return out

    def critic_loss(self, batch_t: Dict[str, torch.Tensor], use_cp: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.cfg
        obs = batch_t["observations"]
        actions = batch_t["actions"]
        next_obs = batch_t["next_observations"]
        rewards = batch_t["rewards"].reshape(-1)
        masks = batch_t["masks"].reshape(-1)

        with torch.no_grad():
            next_actions = self.sample_actions_tensor(next_obs).clamp(-1.0, 1.0)
            next_qs = self.target_critic(next_obs, next_actions)
            next_q = next_qs.min(dim=0).values if cfg.q_agg == "min" else next_qs.mean(dim=0)
            target_q = rewards + cfg.discount * masks * next_q

        q_pred = self.critic(obs, actions)
        td_loss = ((q_pred - target_q.unsqueeze(0)) ** 2).mean()

        critic_penalty = torch.zeros((), device=self.device)
        info_extra = {}
        if use_cp and cfg.fac_alpha != 0.0:
            if cfg.fac_threshold == "batch_adaptive":
                estimated_logp_beta = batch_t["estimated_logp"].reshape(-1)
            elif cfg.fac_threshold == "batch_wide_constant":
                estimated_logp_beta = torch.full_like(batch_t["estimated_logp"].reshape(-1), torch.nanmin(batch_t["estimated_logp"].reshape(-1)))
            elif cfg.fac_threshold == "dataset_wide_constant":
                estimated_logp_beta = batch_t["estimated_logp_min"].reshape(-1)
            else:
                # exact online-style recomputation then batch-wide min, mirroring official fallback
                estimated_logp_beta_re = self.logprob_given_actions(obs, actions, mode=cfg.logp_method)
                estimated_logp_beta = torch.full_like(estimated_logp_beta_re, torch.min(estimated_logp_beta_re))

            with torch.no_grad():
                penalty_actions = self.sample_actions_tensor(obs).clamp(-1.0, 1.0)
                estimated_logp_pi = self.logprob_given_actions(obs, penalty_actions, mode=cfg.logp_method)
                diff_logp = estimated_logp_pi - estimated_logp_beta
                if cfg.weight_type == "linear":
                    weight = 1.0 - torch.exp(torch.clamp(diff_logp, max=20.0))
                else:
                    if cfg.weight_type == "logarithmic":
                        temp = 1.0
                    elif cfg.weight_type == "convex":
                        temp = 0.5
                    elif cfg.weight_type == "concave":
                        temp = 2.0
                    else:
                        raise ValueError(f"Unknown weight_type={cfg.weight_type}")
                    # 1 - log(1 + exp(diff)^temp)/log(2), with stable clamp
                    expdiff = torch.exp(torch.clamp(diff_logp, min=-20.0, max=20.0))
                    weight = 1.0 - (torch.log1p(expdiff ** temp) / math.log(2.0))
                weight = torch.clamp(weight, 0.0, 1.0)
            qs_penalty_actions = self.critic(obs, penalty_actions)
            critic_penalty = cfg.fac_alpha * (weight.detach().unsqueeze(0) * qs_penalty_actions).mean()
            info_extra = {
                "critic/diff_logpi_mean": float(diff_logp.mean().detach().cpu()),
                "critic/diff_logpi_max": float(diff_logp.max().detach().cpu()),
                "critic/diff_logpi_min": float(diff_logp.min().detach().cpu()),
                "critic/est_logpi_mean": float(estimated_logp_pi.mean().detach().cpu()),
                "critic/est_logbeta_mean": float(estimated_logp_beta.mean().detach().cpu()),
                "critic/penalty_weight_mean": float(weight.mean().detach().cpu()),
                "critic/penalty_weight_max": float(weight.max().detach().cpu()),
            }
        loss = td_loss + critic_penalty
        info = {
            "critic/critic_loss": float(loss.detach().cpu()),
            "critic/td_loss": float(td_loss.detach().cpu()),
            "critic/penalty_mean": float(critic_penalty.detach().cpu()),
            "critic/q_mean": float(q_pred.mean().detach().cpu()),
            "critic/q_max": float(q_pred.max().detach().cpu()),
            "critic/q_min": float(q_pred.min().detach().cpu()),
            "critic/target_q_mean": float(target_q.mean().detach().cpu()),
            "critic/mask_mean": float(masks.mean().detach().cpu()),
        }
        info.update(info_extra)
        return loss, info

    def _set_critic_requires_grad(self, flag: bool):
        # Official JAX actor_loss calls the critic as a fixed value field: gradients should
        # propagate through the actor actions, not into critic parameters. This is critical;
        # otherwise the actor q-loss also updates Q and destabilizes late training.
        for p in self.critic.parameters():
            p.requires_grad_(flag)

    def actor_loss(self, batch_t: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.cfg
        obs = batch_t["observations"]
        bsz = obs.shape[0]
        noises = torch.randn((bsz, self.action_dim), device=self.device, dtype=obs.dtype)
        actor_actions = self.actor_onestep(obs, noises, None)
        distill_loss = torch.zeros((), device=self.device)
        if cfg.distil_loss:
            with torch.no_grad():
                target_flow_actions = self.compute_flow_actions(obs, noises=noises)
            # Official FAC distillation uses the unclipped one-step actor action.
            distill_loss = ((actor_actions - target_flow_actions) ** 2).mean()

        actor_actions_clipped = actor_actions.clamp(-1.0, 1.0)
        # Freeze critic parameters for actor update while preserving dQ/da.
        self._set_critic_requires_grad(False)
        qs = self.critic(obs, actor_actions_clipped)
        q = qs.mean(dim=0)
        q_loss = -q.mean()
        if cfg.normalize_q_loss:
            lam = (1.0 / q.detach().abs().mean().clamp_min(1e-6))
            q_loss = lam * q_loss
        loss = cfg.fac_lambda * distill_loss + q_loss
        self._set_critic_requires_grad(True)
        info = {
            "actor/actor_loss": float(loss.detach().cpu()),
            "actor/distill_loss": float(distill_loss.detach().cpu()),
            "actor/q_loss": float(q_loss.detach().cpu()),
            "actor/q": float(q.mean().detach().cpu()),
            "actor/action_abs_mean": float(actor_actions_clipped.abs().mean().detach().cpu()),
        }
        return loss, info

    def train_bc_step(self, batch_np: Dict[str, np.ndarray]) -> Dict[str, float]:
        self.train()
        batch_t = self.as_torch(batch_np)
        loss, info = self.bc_loss(batch_t)
        self.bc_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.bc_flow.parameters(), self.cfg.grad_clip_norm)
        self.bc_optimizer.step()
        return info

    def train_ac_step(self, batch_np: Dict[str, np.ndarray], use_cp: bool = True) -> Dict[str, float]:
        self.train()
        batch_t = self.as_torch(batch_np)
        critic_loss, critic_info = self.critic_loss(batch_t, use_cp=use_cp)
        actor_loss, actor_info = self.actor_loss(batch_t)
        # One optimizer step over the AC module, matching the official TrainState update,
        # but with actor_loss constructed so critic parameters receive no actor gradients.
        loss = critic_loss + actor_loss
        self.ac_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(list(self.critic.parameters()) + list(self.actor_onestep.parameters()), self.cfg.grad_clip_norm)
        self.ac_optimizer.step()
        self.soft_update_target()
        out = {"loss/total_loss": float(loss.detach().cpu())}
        out.update(critic_info)
        out.update(actor_info)
        return out

    @torch.no_grad()
    def soft_update_target(self):
        tau = self.cfg.tau
        for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "cfg": asdict(self.cfg),
            "bc_flow": self.bc_flow.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_onestep": self.actor_onestep.state_dict(),
            "bc_optimizer": self.bc_optimizer.state_dict(),
            "ac_optimizer": self.ac_optimizer.state_dict(),
        }, path)


def compute_and_attach_estimated_logp_torch(agent: FACAgentTorch, dataset: OfflineDataset, cfg: SupportCertificateConfig, desc: str = "compute logp"):
    agent.eval()
    logps = np.full((dataset.size,), np.nan, dtype=np.float32)
    chunk = min(cfg.logp_chunk_size, 256) if agent.observation_shape is not None else cfg.logp_chunk_size
    for start in tqdm(range(0, dataset.size, chunk), desc=desc, dynamic_ncols=True):
        end = min(start + chunk, dataset.size)
        batch = dataset.get_subset(start, end)
        obs = torch.as_tensor(batch["observations"], dtype=torch.float32, device=agent.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32, device=agent.device)
        with torch.no_grad():
            # logprob function internally enables action-grad; don't wrap full call in no_grad.
            pass
        reference_logp = getattr(agent, "critic_reference_logprob", agent.logprob_given_actions)
        logp = reference_logp(obs, actions, mode=cfg.logp_method, chunk=None)
        logps[start:end] = logp.detach().cpu().numpy().astype(np.float32)
    dataset.attach_estimated_logp(logps)
    return logps


def evaluate_agent(agent: FACAgentTorch, env, cfg: SupportCertificateConfig, episodes: int = 10) -> Dict[str, float]:
    agent.eval()
    returns, lengths, final_successes, any_successes, normalized_returns = [], [], [], [], []
    all_info_metrics = {}
    for ep in range(episodes):
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            obs, info = reset_out
        else:
            obs, info = reset_out, {}
        done = False
        total_return = 0.0
        length = 0
        any_success = 0.0
        final_info = {}
        while not done:
            action = agent.sample_actions(obs)
            action = np.clip(action, -1.0, 1.0)
            out = env.step(action.copy())
            if len(out) == 5:
                next_obs, reward, terminated, truncated, info = out
                done = bool(terminated or truncated)
            else:
                next_obs, reward, done, info = out
                terminated, truncated = bool(done), False
            total_return += float(reward)
            length += 1
            flat = flatten_dict(info)
            for k, v in flat.items():
                if isinstance(v, (int, float, np.number, bool)):
                    all_info_metrics.setdefault(k, []).append(float(v))
            if "success" in flat:
                any_success = max(any_success, float(flat["success"]))
            if cfg.max_episode_steps is not None and length >= cfg.max_episode_steps:
                done = True
            obs = next_obs
            final_info = info
        returns.append(total_return)
        lengths.append(length)
        final_flat = flatten_dict(final_info)
        if "success" in final_flat:
            final_successes.append(float(final_flat["success"]))
        elif "episode.success" in final_flat:
            final_successes.append(float(final_flat["episode.success"]))
        else:
            final_successes.append(any_success)
        any_successes.append(any_success)
        if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "get_normalized_score"):
            try:
                normalized_returns.append(float(env.unwrapped.get_normalized_score(total_return) * 100.0))
            except Exception:
                pass
        if "episode" in final_info and isinstance(final_info["episode"], dict) and "normalized_return" in final_info["episode"]:
            normalized_returns.append(float(final_info["episode"]["normalized_return"]))
    metrics = {
        "evaluation/return_mean": float(np.mean(returns)),
        "evaluation/return_std": float(np.std(returns)),
        "evaluation/length_mean": float(np.mean(lengths)),
        "evaluation/success": float(np.mean(final_successes)),
        "evaluation/any_success": float(np.mean(any_successes)),
    }
    if len(normalized_returns) > 0:
        metrics["evaluation/episode.normalized_return"] = float(np.mean(normalized_returns))
    # Match official record/offline_score convention.
    if "singletask" in cfg.env_name:
        metrics["record/offline_score"] = metrics["evaluation/success"] * 100.0
    elif "evaluation/episode.normalized_return" in metrics:
        metrics["record/offline_score"] = metrics["evaluation/episode.normalized_return"]
    for k, vs in all_info_metrics.items():
        if k not in metrics and len(vs) > 0:
            metrics[f"info/{k}"] = float(np.mean(vs))
    return metrics


def train_support_certificate_only(cfg: SupportCertificateConfig):
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() or "cuda" not in cfg.device else "cpu")
    cfg.device = str(device)
    run_name = cfg.make_run_name()
    run_dir = os.path.join(cfg.save_root, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    train_csv = os.path.join(run_dir, f"{run_name}.csv")
    logger = DynamicCSVLogger(train_csv)

    print(f"[RUN] {run_name}")
    print(f"[DIR] {run_dir}")
    print(f"[DEVICE] {cfg.device}")

    env, eval_env, train_raw, val_raw, detected = make_env_and_datasets_torch(cfg)
    train_ds = OfflineDataset(train_raw)
    val_ds = OfflineDataset(val_raw) if val_raw is not None else None
    obs_dim = train_ds.data["observations"].shape[-1]
    action_dim = train_ds.data["actions"].shape[-1]
    print(f"[DATA] benchmark={detected}, n={train_ds.size}, obs_dim={obs_dim}, action_dim={action_dim}, masks_mean={train_ds.data['masks'].mean():.4f}")

    agent = FACAgentTorch(obs_dim, action_dim, cfg)

    # Official main.py: bc_batch_size = batch_size * scale according to dataset size, except visual.
    if cfg.bc_batch_size is not None:
        bc_batch_size = cfg.bc_batch_size
    else:
        if "visual" not in cfg.env_name:
            scale = 1 if train_ds.size < 100000 else 4 if train_ds.size < 500000 else 16
            bc_batch_size = int(cfg.batch_size * scale)
        else:
            bc_batch_size = int(cfg.batch_size)
    print(f"[BC] bc_batch_size={bc_batch_size}, epoch_flow_proxy={cfg.epoch_flow_proxy}")

    # Train BC flow proxy first.
    iters_bc_train = (train_ds.size + bc_batch_size - 1) // bc_batch_size
    total_bc_iters = int(cfg.epoch_flow_proxy * iters_bc_train)
    last_info = {}
    for it in tqdm(range(1, total_bc_iters + 1), desc="Train BC flow", dynamic_ncols=True):
        batch = train_ds.sample(bc_batch_size)
        last_info = agent.train_bc_step(batch)
        if it % max(1, total_bc_iters // 20) == 0 or it == 1:
            logger.log({"phase": "bc", "step": -total_bc_iters + it, **last_info})
    agent.save(os.path.join(run_dir, "bc_flow.pt"))

    # Compute log-density on offline dataset and validation set.
    print("[LOGP] computing train estimated_logp")
    compute_and_attach_estimated_logp_torch(agent, train_ds, cfg, desc="compute train logp")
    if val_ds is not None:
        print("[LOGP] computing val estimated_logp")
        compute_and_attach_estimated_logp_torch(agent, val_ds, cfg, desc="compute val logp")
    print(f"[LOGP] train_logp_min={train_ds.estimated_logp_min:.4f}, mean={np.nanmean(train_ds.data['estimated_logp']):.4f}")

    # Train AC.
    print(f"[AC] offline_steps={cfg.offline_steps}")
    first_time = time.time()
    last_time = time.time()
    for step in tqdm(range(1, cfg.offline_steps + 1), desc="Train AC", dynamic_ncols=True):
        batch = train_ds.sample(cfg.batch_size)
        update_info = agent.train_ac_step(batch, use_cp=True)

        if step % cfg.log_interval == 0 or step == 1:
            row = {"phase": "ac", "step": step, **update_info}
            if val_ds is not None:
                val_batch = val_ds.sample(cfg.batch_size)
                with torch.no_grad():
                    # For validation, skip logp-heavy penalty if val logp exists still can evaluate but expensive.
                    pass
            row["time/epoch_time"] = (time.time() - last_time) / max(1, cfg.log_interval)
            row["time/total_time"] = time.time() - first_time
            last_time = time.time()
            logger.log(row)

        if cfg.eval_interval != 0 and (step == 1 or step % cfg.eval_interval == 0):
            eval_metrics = evaluate_agent(agent, eval_env, cfg, episodes=cfg.eval_episodes)
            logger.log({"phase": "eval", "step": step, **eval_metrics})
            print(f"[EVAL step={step}] " + ", ".join([f"{k}={v:.3f}" for k, v in eval_metrics.items() if isinstance(v, float) and (k in ['evaluation/return_mean','evaluation/success','record/offline_score','evaluation/episode.normalized_return'])]))

        if cfg.save_interval and step % cfg.save_interval == 0:
            agent.save(os.path.join(run_dir, f"agent_step{step}.pt"))

    agent.save(os.path.join(run_dir, "agent_final.pt"))
    print(f"[DONE] run_dir={run_dir}")
    print(f"[DONE] csv={train_csv}")
    return agent, train_ds, eval_env, run_dir, train_csv


# ================================================================
# DQF-v1 Clean: Data-Quality Guided Dual-Flow Offline RL
# Core rule: decouple support preservation from quality-aware behavior extraction.
#   support flow  -> faithful behavior support / flow-density support certificate
#   quality flow  -> DQI-tilted behavior distribution for actor extraction
# This clean release intentionally keeps only the main DQF-v1 algorithm and the
# required ablations: support_only, uniform, shuffled, return_only.
# DG / SCG / ESS / LRC / ARM / QAC research variants are disabled by default and
# should not be used for the main paper experiments.
# ================================================================

try:
    from sklearn.neighbors import NearestNeighbors
    _DQI_SKLEARN_AVAILABLE = True
except Exception:
    NearestNeighbors = None
    _DQI_SKLEARN_AVAILABLE = False


@dataclass
class DQFConfig(SupportCertificateConfig):
    algo_name: str = "DQF-v1-DataQualityGuidedDualFlow"

    # DQI computation.
    dqi_gamma: float = 0.99
    dqi_sparse_zero_threshold: float = 0.80
    dqi_success_reward_threshold: float = 0.5
    dqi_knn_k: int = 16
    dqi_knn_fit_size: int = 120000
    dqi_knn_query_chunk: int = 20000
    dqi_eta: float = 0.35
    dqi_weight_min: float = 0.25
    dqi_weight_max: float = 4.0
    dqi_save_outputs: bool = True

    # Local Rank-Calibrated DQI. This is the proposed DQI improvement.
    # It calibrates transition quality by comparing returns inside a local state neighborhood,
    # so quality-flow weights represent state-conditional action preference rather than global trajectory popularity.
    dqi_lrc_enable: bool = False
    dqi_lrc_k: int = 32
    dqi_lrc_fit_size: int = 120000
    dqi_lrc_query_chunk: int = 20000
    dqi_lrc_strength: float = 0.65
    dqi_lrc_margin_temp: float = 0.35
    dqi_lrc_min_neighbors: int = 8
    dqi_lrc_pair_metric_samples: int = 200000

    # Adaptive Reliability-Mixed DQI. This is the proposed safer DQI improvement.
    # It computes both the base DQI and the local-rank DQI candidate, then uses
    # dataset-internal reliability diagnostics to decide whether the local signal
    # should be mixed in. Default hard-select prevents LRC from degrading tasks
    # where base DQI already has stronger ranking reliability.
    dqi_arm_enable: bool = False
    dqi_arm_strength_max: float = 0.65
    dqi_arm_reliability_margin: float = 0.01
    dqi_arm_gap_weight: float = 0.25
    dqi_arm_pair_weight: float = 0.0
    dqi_arm_hard_select: bool = True
    dqi_arm_soft_kappa: float = 12.0

    # ESS-Calibrated DQI weighting.
    # This keeps the DQI quality tilt, but prevents the quality-flow training
    # distribution from collapsing onto too few transitions. It is computed once
    # before quality-flow training, hence it adds negligible training overhead.
    dqi_ess_calibrate: bool = False
    dqi_ess_min_ratio: float = 0.20
    dqi_ess_eta_max: float = 10.0
    dqi_ess_bisect_iters: int = 40
    dqi_ess_apply_after_clip: bool = True

    # DQF algorithm knobs.
    dqi_quality_flow_lambda: float = 1.0      # weight for training the quality flow.
    dqi_actor_quality_lambda: float = 0.25    # actor distillation to quality flow; start conservative.
    dqi_actor_support_lambda: Optional[float] = None  # None means use fac_lambda.
    dqi_replay_rho: float = 0.0               # optional weighted replay; default off.
    dqi_use_quality_flow: bool = True

    # Quality-Aligned Critic (QAC).
    # DQF-v1 actor is pulled toward the DQI-quality flow, but the FAC critic TD regression
    # is originally fit uniformly over the behavior dataset. QAC aligns the critic fitting
    # distribution with the actor-relevant quality region by DQI-weighting only the TD regression,
    # while leaving the Bellman target and FAC conservative penalty unchanged.
    dqi_qac_enable: bool = False
    dqi_qac_rho: float = 0.25
    dqi_qac_weight_min: float = 0.50
    dqi_qac_weight_max: float = 2.00
    dqi_qac_normalize_mean: bool = True

    # Official support-certificate alignment knobs.
    # If True, hyperparameters are overwritten according to flow-density support-certificate presets for known datasets.
    fac_official_auto_preset: bool = True
    # For D4RL, actor regularization coefficients are often much smaller than OGBench cube.
    # If True and dqi_keep_user_lambda=False, set dqi_actor_quality_lambda = fac_lambda * dqi_lambda_ratio.
    dqi_auto_scale_by_fac_lambda: bool = True
    dqi_lambda_ratio: float = 0.5
    dqi_keep_user_lambda: bool = False

    # DQF ablations and safety gate.
    # dqi_weight_mode:
    #   "full"       -> full DQI = return/trajectory/support/smoothness quality.
    #   "return_only"-> only return-to-go based quality.
    #   "uniform"    -> second flow trained uniformly; tests whether gains are only extra capacity.
    #   "shuffled"   -> DQI scores randomly permuted; tests whether DQI ranking is causal.
    dqi_weight_mode: str = "full"
    dqi_shuffle_seed_offset: int = 777
    dqi_coefficients: Tuple[float, float, float, float] = (0.45, 0.35, 0.20, -0.10)
    sadfl_variant: str = "full"
    sadfl_critic_reference: str = "support"
    sadfl_mixing: str = "adaptive"
    sadfl_independent_noise: bool = False
    sadfl_shared_backbone: bool = False
    sadfl_critic_checkpoint: Optional[str] = None
    sadfl_critic_weight_reducer: Optional[str] = None
    sadfl_critic_weight_transform: Optional[str] = None
    sadfl_endpoint_threshold: Optional[float] = None
    sadfl_endpoint_q_reducer: Optional[str] = None
    sadfl_latent_anchor: Optional[str] = None
    sadfl_diagnostic_rows: Optional[int] = None
    sadfl_diagnostic_steps: Optional[int] = None
    sadfl_diagnostic_trace: Optional[str] = None

    # DQF gate type for the quality-flow actor regularizer.
    #   "none" -> DQF-v1 / DQF-ESS, no actor gate. This is the main stable line.
    #   "support_certified" -> DQF-SCG ablation using relative support density risk.
    #   "disagreement" -> DQF-DG ablation using exp(-kappa * ||a_q-a_s||^2).
    dqf_gate_type: str = "none"

    # Backward-compatible DG knobs.
    dqf_disagreement_gate: bool = False
    dqf_disagreement_kappa: float = 1.0

    # Support-Certified Gate knobs.
    dqf_scg_kappa: float = 1.0
    dqf_scg_margin: float = 0.0
    dqf_gate_min: float = 0.05
    dqf_scg_logp_method: str = "same"  # "same", "exact", "hutch-rade", "hutch-gaus"

    # Density-Ratio Safe DQI Gate (DR-DQF).
    # Gate uses density-ratio DQI evidence e(s,a)=eta*(log p_quality(a|s)-log p_support(a|s))
    # and activates quality-flow actor extraction only when the evidence gain exceeds
    # support-disagreement risk. Critic/Bellman target are untouched.
    dqf_drdqf_eta: Optional[float] = None       # None -> use dqi_eta.
    dqf_drdqf_kappa: float = 1.0
    dqf_drdqf_margin: float = 0.0
    dqf_drdqf_temperature: float = 1.0
    dqf_drdqf_gate_min: float = 0.0            # 0 gives exact support-only fallback.
    dqf_drdqf_gate_max: float = 1.0
    dqf_drdqf_risk_normalize_dim: bool = True
    dqf_drdqf_logp_method: str = "same"        # "same", "exact", "hutch-rade", "hutch-gaus".
    dqf_drdqf_detach_gate: bool = True


def _rank01_np(x: np.ndarray) -> np.ndarray:
    """Historical stable ordinal ranks; tied values are NOT assigned midranks."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float64)
    order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return order.astype(np.float64) / float(len(x) - 1)


def _minmax01_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo = np.nanmin(x) if len(x) else 0.0
    hi = np.nanmax(x) if len(x) else 1.0
    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi - lo < eps:
        return np.zeros_like(x, dtype=np.float64)
    return np.clip((x - lo) / (hi - lo + eps), 0.0, 1.0)


def _make_trajs_from_terminals(terminals: np.ndarray, n: int):
    terminals = np.asarray(terminals).reshape(-1)
    trajs = []
    start = 0
    for i in range(n):
        if terminals[i] > 0.5 or i == n - 1:
            if i >= start:
                trajs.append(np.arange(start, i + 1, dtype=np.int64))
            start = i + 1
    if len(trajs) == 0:
        trajs = [np.arange(n, dtype=np.int64)]
    return trajs




def _ess_ratio_from_scores_np(scores: np.ndarray, eta: float) -> float:
    """ESS/N for exp((scores-mean(scores))/eta) normalized weights."""
    q = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(q)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    eta = max(float(eta), 1e-12)
    z = (q - float(np.mean(q))) / eta
    z = z - float(np.max(z))
    w = np.exp(z)
    sw = float(np.sum(w)) + 1e-300
    p = w / sw
    ess = 1.0 / (float(np.sum(p * p)) + 1e-300)
    return float(ess / n)


def _calibrate_eta_by_ess_np(scores: np.ndarray, eta0: float, min_ratio: float, eta_max: float, iters: int) -> Tuple[float, float, float]:
    """Return eta_eff, ess_ratio_at_eta0, ess_ratio_at_eta_eff.

    If eta0 already satisfies ESS/N >= min_ratio, keep eta0. Otherwise increase eta by bisection.
    """
    q = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(q)
    eta0 = max(float(eta0), 1e-6)
    min_ratio = float(np.clip(min_ratio, 1.0 / max(n, 1), 1.0))
    eta_max = max(float(eta_max), eta0)
    ess0 = _ess_ratio_from_scores_np(q, eta0)
    if ess0 >= min_ratio or n <= 1:
        return eta0, ess0, ess0
    hi = eta_max
    ess_hi = _ess_ratio_from_scores_np(q, hi)
    # Expand if user eta_max is too small, while avoiding absurd temperatures.
    while ess_hi < min_ratio and hi < 1e6:
        hi *= 2.0
        ess_hi = _ess_ratio_from_scores_np(q, hi)
    lo = eta0
    for _ in range(max(int(iters), 1)):
        mid = 0.5 * (lo + hi)
        if _ess_ratio_from_scores_np(q, mid) >= min_ratio:
            hi = mid
        else:
            lo = mid
    eta_eff = hi
    ess_eff = _ess_ratio_from_scores_np(q, eta_eff)
    return float(eta_eff), float(ess0), float(ess_eff)


def _normalized_ess_ratio_np(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = len(w)
    if n == 0:
        return 0.0
    sw = float(np.sum(w)) + 1e-300
    p = w / sw
    ess = 1.0 / (float(np.sum(p * p)) + 1e-300)
    return float(ess / n)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _safe_pearson_np(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    if n <= 2:
        return 0.0
    x = x[:n]
    y = y[:n]
    x = x - np.mean(x)
    y = y - np.mean(y)
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if den < eps or not np.isfinite(den):
        return 0.0
    return float(np.sum(x * y) / den)


def _spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    return _safe_pearson_np(_rank01_np(x), _rank01_np(y))


def _top_bottom_gap_np(score: np.ndarray, target: np.ndarray, frac: float = 0.20) -> float:
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    n = min(len(score), len(target))
    if n <= 4:
        return 0.0
    score = score[:n]
    target = target[:n]
    k = max(1, int(round(frac * n)))
    order = np.argsort(score)
    bot = target[order[:k]]
    top = target[order[-k:]]
    return float(np.mean(top) - np.mean(bot))


def _pairwise_rank_acc_np(score: np.ndarray, target: np.ndarray, samples: int, seed: int) -> float:
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    n = min(len(score), len(target))
    if n <= 2 or samples <= 0:
        return 0.0
    rng = np.random.default_rng(int(seed))
    m = min(int(samples), max(1, n * 4))
    i = rng.integers(0, n, size=m)
    j = rng.integers(0, n, size=m)
    ds = score[i] - score[j]
    dt = target[i] - target[j]
    valid = np.abs(dt) > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean((ds[valid] * dt[valid]) > 0.0))


def _compute_state_local_rank_quality_np(
    obs: np.ndarray,
    anchor: np.ndarray,
    cfg: DQFConfig,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """State-local DQI calibration.

    For each transition i, compare its anchor return/quality only against k nearest states.
    This estimates a state-conditional rank P(anchor_j <= anchor_i | s_j near s_i), which is
    the quantity needed by a conditional quality flow beta_q(a|s).
    """
    n = len(obs)
    anchor = np.asarray(anchor, dtype=np.float64).reshape(-1)
    debug: Dict[str, float] = {}
    if (not _DQI_SKLEARN_AVAILABLE) or n <= max(10, int(getattr(cfg, 'dqi_lrc_min_neighbors', 8)) + 2):
        local = _rank01_np(anchor)
        debug.update({
            "dqi/lrc_available": float(False),
            "dqi/lrc_local_rank_mean": float(np.mean(local)) if n else 0.0,
            "dqi/lrc_local_rank_std": float(np.std(local)) if n else 0.0,
        })
        return local.astype(np.float32), debug

    rng = np.random.default_rng(int(seed) + 12345)
    obs = np.asarray(obs, dtype=np.float32)
    obs_n = (obs - obs.mean(axis=0, keepdims=True)) / (obs.std(axis=0, keepdims=True) + 1e-6)
    fit_n = min(n, int(getattr(cfg, 'dqi_lrc_fit_size', 120000)))
    fit_idx = rng.choice(n, size=fit_n, replace=False) if n > fit_n else np.arange(n)
    k_req = int(getattr(cfg, 'dqi_lrc_k', 32))
    k = min(max(k_req, int(getattr(cfg, 'dqi_lrc_min_neighbors', 8))), fit_n)

    nn = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nn.fit(obs_n[fit_idx])
    local_rank = np.zeros(n, dtype=np.float64)
    local_margin = np.zeros(n, dtype=np.float64)
    chunk = int(getattr(cfg, 'dqi_lrc_query_chunk', 20000))
    temp = max(float(getattr(cfg, 'dqi_lrc_margin_temp', 0.35)), 1e-6)
    eps = 1e-12
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        _, ind_rel = nn.kneighbors(obs_n[start:end], return_distance=True)
        neigh = fit_idx[ind_rel]
        neigh_anchor = anchor[neigh]
        self_anchor = anchor[start:end].reshape(-1, 1)
        less = np.sum(neigh_anchor < self_anchor - eps, axis=1)
        equal = np.sum(np.abs(neigh_anchor - self_anchor) <= eps, axis=1)
        denom = np.maximum(neigh_anchor.shape[1], 1)
        local_rank[start:end] = (less + 0.5 * equal) / denom
        mu = np.mean(neigh_anchor, axis=1)
        sd = np.std(neigh_anchor, axis=1) + 1e-6
        z = (anchor[start:end] - mu) / (temp * sd)
        local_margin[start:end] = _sigmoid_np(z)

    local_quality = 0.70 * local_rank + 0.30 * local_margin
    local_quality = np.clip(local_quality, 0.0, 1.0)
    debug.update({
        "dqi/lrc_available": float(True),
        "dqi/lrc_k_effective": float(k),
        "dqi/lrc_fit_n": float(fit_n),
        "dqi/lrc_local_rank_mean": float(np.mean(local_rank)),
        "dqi/lrc_local_rank_std": float(np.std(local_rank)),
        "dqi/lrc_margin_mean": float(np.mean(local_margin)),
        "dqi/lrc_quality_mean": float(np.mean(local_quality)),
        "dqi/lrc_quality_std": float(np.std(local_quality)),
    })
    return local_quality.astype(np.float32), debug

def compute_and_attach_dqi(dataset: OfflineDataset, cfg: DQFConfig, run_dir: str = None) -> Dict[str, float]:
    """Compute fixed current-dataset-only DQI and attach transition scores/weights.

    This intentionally avoids any online critic/value training. It gives a stationary
    data-quality signal before FAC training begins.
    """
    data = dataset.data
    obs = np.asarray(data["observations"], dtype=np.float32)
    actions = np.asarray(data["actions"], dtype=np.float32)
    rewards = np.asarray(data["rewards"], dtype=np.float32).reshape(-1)
    terminals = np.asarray(data.get("terminals", np.zeros(len(obs))), dtype=np.float32).reshape(-1)
    masks = np.asarray(data.get("masks", np.ones(len(obs))), dtype=np.float32).reshape(-1)
    n = len(obs)

    # DQI uses recorded segment boundaries, independent from Bellman masks.
    # `terminals` is retained only as a backwards-compatibility fallback for
    # existing non-D4RL transition data without an explicit episode_end field.
    episode_end = np.asarray(data.get("episode_end", terminals), dtype=np.float32).reshape(-1)
    if len(episode_end) != n:
        raise ValueError("DQI episode_end must have one entry per retained transition")
    trajs = _make_trajs_from_terminals(episode_end, n)
    traj_id = np.zeros(n, dtype=np.int64)
    traj_return = np.zeros(len(trajs), dtype=np.float64)
    traj_disc_return = np.zeros(len(trajs), dtype=np.float64)
    traj_success = np.zeros(len(trajs), dtype=np.float64)
    traj_smooth = np.zeros(len(trajs), dtype=np.float64)
    rtg = np.zeros(n, dtype=np.float64)
    drtg = np.zeros(n, dtype=np.float64)
    local_smooth = np.zeros(n, dtype=np.float64)

    zero_frac = float(np.mean(np.abs(rewards) <= 1e-8)) if n else 1.0
    sparse_goal = zero_frac >= cfg.dqi_sparse_zero_threshold

    for tid, idxs in enumerate(trajs):
        r = rewards[idxs].astype(np.float64)
        a = actions[idxs].astype(np.float64)
        traj_id[idxs] = tid
        disc = np.power(cfg.dqi_gamma, np.arange(len(idxs), dtype=np.float64))
        traj_return[tid] = float(np.sum(r))
        traj_disc_return[tid] = float(np.sum(disc * r))
        # OGBench masks=0 is a strong success/task-completion boundary; reward threshold is fallback.
        traj_success[tid] = float(np.any(masks[idxs] < 0.5) or np.max(r) >= cfg.dqi_success_reward_threshold)
        if len(a) > 1:
            dif = np.sum(np.diff(a, axis=0) ** 2, axis=-1)
            traj_smooth[tid] = float(np.mean(dif))
            local_smooth[idxs[1:]] = dif
        # return-to-go and discounted return-to-go.
        running = 0.0
        running_disc = 0.0
        for j in range(len(idxs) - 1, -1, -1):
            running = float(r[j]) + running
            running_disc = float(r[j]) + cfg.dqi_gamma * running_disc
            rtg[idxs[j]] = running
            drtg[idxs[j]] = running_disc

    if sparse_goal:
        traj_quality = 0.55 * traj_success + 0.30 * _rank01_np(traj_disc_return) + 0.15 * _rank01_np(traj_return)
    else:
        traj_quality = 0.55 * _rank01_np(traj_disc_return) + 0.30 * _rank01_np(traj_return) + 0.15 * _rank01_np([len(x) for x in trajs])
    smooth_pen_traj = _rank01_np(traj_smooth)
    traj_quality = np.clip(traj_quality - 0.10 * smooth_pen_traj, 0.0, 1.0)

    # Nonparametric local support uncertainty in normalized (s,a) space.
    support_uncert = np.zeros(n, dtype=np.float64)
    support_debug = {"dqi/knn_available": float(_DQI_SKLEARN_AVAILABLE)}
    if _DQI_SKLEARN_AVAILABLE and n > max(10, cfg.dqi_knn_k + 2):
        rng = np.random.default_rng(cfg.seed)
        obs_n = (obs - obs.mean(axis=0, keepdims=True)) / (obs.std(axis=0, keepdims=True) + 1e-6)
        act_n = (actions - actions.mean(axis=0, keepdims=True)) / (actions.std(axis=0, keepdims=True) + 1e-6)
        x = np.concatenate([obs_n, act_n], axis=-1).astype(np.float32)
        fit_n = min(n, int(cfg.dqi_knn_fit_size))
        fit_idx = rng.choice(n, size=fit_n, replace=False) if n > fit_n else np.arange(n)
        # Historical convention: farthest of k+1 retrieved neighbors.
        # It does NOT guarantee uniform self-neighbor exclusion if the
        # reference is subsampled. Retained for numerical reproducibility.
        nn = NearestNeighbors(n_neighbors=min(cfg.dqi_knn_k + 1, fit_n), algorithm="auto")
        nn.fit(x[fit_idx])
        kth = np.zeros(n, dtype=np.float64)
        for start in range(0, n, int(cfg.dqi_knn_query_chunk)):
            end = min(n, start + int(cfg.dqi_knn_query_chunk))
            dist, _ = nn.kneighbors(x[start:end], return_distance=True)
            kth[start:end] = dist[:, -1]
        support_uncert = _rank01_np(kth)
        support_debug.update({
            "dqi/support_uncert_mean": float(np.mean(support_uncert)),
            "dqi/support_uncert_max": float(np.max(support_uncert)),
        })
    else:
        support_debug.update({"dqi/support_uncert_mean": 0.0, "dqi/support_uncert_max": 0.0})

    trans_ret_score = 0.5 * _rank01_np(drtg) + 0.5 * _rank01_np(rtg)
    trans_traj_score = traj_quality[traj_id]
    support_quality = 1.0 - support_uncert
    smooth_pen = _rank01_np(local_smooth)

    # Base DQI-v1: global return/trajectory/support/smoothness quality.
    w_ret, w_traj, w_cov, w_smooth = cfg.dqi_coefficients
    base_quality = (w_ret * trans_ret_score + w_traj * trans_traj_score
                    + w_cov * support_quality + w_smooth * smooth_pen)

    # DQF-ARM / DQF-LRC improvement: compute a state-local rank candidate, then either
    # (i) fixed-mix it as LRC, or (ii) adaptively mix it only when its dataset-internal
    # ranking reliability improves over the base DQI. This targets DQI quality itself,
    # rather than suppressing the quality-flow actor pull after the fact.
    lrc_debug: Dict[str, float] = {}
    arm_debug: Dict[str, float] = {}
    use_local_candidate = bool(getattr(cfg, "dqi_lrc_enable", False)) or bool(getattr(cfg, "dqi_arm_enable", False))

    if use_local_candidate:
        if sparse_goal:
            lrc_anchor = 0.50 * trans_ret_score + 0.50 * trans_traj_score
        else:
            lrc_anchor = 0.65 * trans_ret_score + 0.35 * trans_traj_score
        local_rank_quality, lrc_debug = _compute_state_local_rank_quality_np(
            obs=obs,
            anchor=lrc_anchor,
            cfg=cfg,
            seed=int(cfg.seed),
        )
        lrc_raw = (
            0.70 * local_rank_quality.astype(np.float64)
            + 0.20 * trans_traj_score
            + 0.10 * support_quality
            - 0.05 * smooth_pen
        )
        lrc_raw = np.clip(lrc_raw, 0.0, 1.0)

        base_sp = float(_spearman_np(base_quality, drtg))
        cand_sp = float(_spearman_np(lrc_raw, drtg))
        base_gap = float(_top_bottom_gap_np(base_quality, drtg))
        cand_gap = float(_top_bottom_gap_np(lrc_raw, drtg))
        base_pair = float(_pairwise_rank_acc_np(base_quality, drtg, int(getattr(cfg, "dqi_lrc_pair_metric_samples", 200000)), int(cfg.seed) + 991))
        cand_pair = float(_pairwise_rank_acc_np(lrc_raw, drtg, int(getattr(cfg, "dqi_lrc_pair_metric_samples", 200000)), int(cfg.seed) + 999))

        gap_rel_gain = (cand_gap - base_gap) / (abs(base_gap) + 1e-8)
        pair_gain = cand_pair - base_pair
        reliability_gain = (
            (cand_sp - base_sp)
            + float(getattr(cfg, "dqi_arm_gap_weight", 0.25)) * gap_rel_gain
            + float(getattr(cfg, "dqi_arm_pair_weight", 0.0)) * pair_gain
        )

        lrc_debug.update({
            "dqi/lrc_available": float(lrc_debug.get("dqi/lrc_available", 1.0)),
            "dqi/base_spearman_drtg": base_sp,
            "dqi/lrc_candidate_spearman_drtg": cand_sp,
            "dqi/base_top_bottom_gap_drtg": base_gap,
            "dqi/lrc_candidate_top_bottom_gap_drtg": cand_gap,
            "dqi/base_pair_acc_drtg": base_pair,
            "dqi/lrc_candidate_pair_acc_drtg": cand_pair,
        })

        if bool(getattr(cfg, "dqi_arm_enable", False)):
            alpha_max = float(np.clip(getattr(cfg, "dqi_arm_strength_max", 0.65), 0.0, 1.0))
            margin = float(getattr(cfg, "dqi_arm_reliability_margin", 0.01))
            if bool(getattr(cfg, "dqi_arm_hard_select", True)):
                alpha_star = alpha_max if reliability_gain > margin else 0.0
            else:
                kappa = float(getattr(cfg, "dqi_arm_soft_kappa", 12.0))
                alpha_star = alpha_max * float(_sigmoid_np(np.array([kappa * (reliability_gain - margin)], dtype=np.float64))[0])
            trans_quality = (1.0 - alpha_star) * base_quality + alpha_star * lrc_raw
            arm_debug.update({
                "dqi/arm_enabled": float(True),
                "dqi/arm_alpha": float(alpha_star),
                "dqi/arm_alpha_max": float(alpha_max),
                "dqi/arm_hard_select": float(bool(getattr(cfg, "dqi_arm_hard_select", True))),
                "dqi/arm_reliability_margin": float(margin),
                "dqi/arm_reliability_gain": float(reliability_gain),
                "dqi/arm_gap_relative_gain": float(gap_rel_gain),
                "dqi/arm_pair_gain": float(pair_gain),
                "dqi/arm_selected_lrc": float(alpha_star > 1e-12),
                "dqi/arm_spearman_drtg": float(_spearman_np(trans_quality, drtg)),
                "dqi/arm_top_bottom_gap_drtg": float(_top_bottom_gap_np(trans_quality, drtg)),
                "dqi/arm_pair_acc_drtg": float(_pairwise_rank_acc_np(trans_quality, drtg, int(getattr(cfg, "dqi_lrc_pair_metric_samples", 200000)), int(cfg.seed) + 1007)),
            })
            lrc_debug.update({
                "dqi/lrc_enabled": float(False),
                "dqi/lrc_strength": float(0.0),
            })
        elif bool(getattr(cfg, "dqi_lrc_enable", False)):
            lrc_strength = float(np.clip(getattr(cfg, "dqi_lrc_strength", 0.65), 0.0, 1.0))
            trans_quality = (1.0 - lrc_strength) * base_quality + lrc_strength * lrc_raw
            lrc_debug.update({
                "dqi/lrc_enabled": float(True),
                "dqi/lrc_strength": float(lrc_strength),
                "dqi/lrc_spearman_drtg": float(_spearman_np(trans_quality, drtg)),
                "dqi/lrc_top_bottom_gap_drtg": float(_top_bottom_gap_np(trans_quality, drtg)),
                "dqi/lrc_pair_acc_drtg": float(_pairwise_rank_acc_np(trans_quality, drtg, int(getattr(cfg, "dqi_lrc_pair_metric_samples", 200000)), int(cfg.seed) + 999)),
            })
        else:
            trans_quality = base_quality
            lrc_debug.update({"dqi/lrc_enabled": float(False)})
            arm_debug.update({"dqi/arm_enabled": float(False)})
    else:
        trans_quality = base_quality
        lrc_debug.update({
            "dqi/lrc_enabled": float(False),
            "dqi/base_spearman_drtg": float(_spearman_np(base_quality, drtg)),
            "dqi/base_top_bottom_gap_drtg": float(_top_bottom_gap_np(base_quality, drtg)),
        })
        arm_debug.update({"dqi/arm_enabled": float(False)})

    trans_quality = _minmax01_np(trans_quality).astype(np.float32)

    # DQF ablation modes. These modes affect only the quality-flow training weights,
    # not the raw support flow or conservative critic.
    weight_mode = str(getattr(cfg, "dqi_weight_mode", "full")).lower()
    if weight_mode == "full":
        pass
    elif weight_mode == "return_only":
        trans_quality = _minmax01_np(trans_ret_score).astype(np.float32)
    elif weight_mode == "uniform":
        trans_quality = np.full_like(trans_quality, 0.5, dtype=np.float32)
    elif weight_mode == "shuffled":
        rng_shuffle = np.random.default_rng(int(cfg.seed) + int(getattr(cfg, "dqi_shuffle_seed_offset", 777)))
        trans_quality = rng_shuffle.permutation(trans_quality).astype(np.float32)
    else:
        raise ValueError(f"Unknown dqi_weight_mode={weight_mode!r}. Expected full/return_only/uniform/shuffled.")

    # Exponential quality tilt, mean-normalized and clipped.
    # ESS calibration keeps the DQI-induced distribution shift statistically usable:
    # if exp(q/eta) concentrates on too few transitions, increase eta until ESS/N >= target.
    eta_base = float(cfg.dqi_eta)
    ess_base = _ess_ratio_from_scores_np(trans_quality, eta_base)
    eta_eff = eta_base
    ess_eff_unclipped = ess_base
    if bool(getattr(cfg, "dqi_ess_calibrate", False)) and weight_mode not in ["uniform"]:
        eta_eff, ess_base, ess_eff_unclipped = _calibrate_eta_by_ess_np(
            trans_quality,
            eta0=eta_base,
            min_ratio=float(getattr(cfg, "dqi_ess_min_ratio", 0.20)),
            eta_max=float(getattr(cfg, "dqi_ess_eta_max", 10.0)),
            iters=int(getattr(cfg, "dqi_ess_bisect_iters", 40)),
        )
    centered = trans_quality.astype(np.float64) - float(np.mean(trans_quality))
    z = centered / max(float(eta_eff), 1e-6)
    z = z - float(np.max(z))
    weights = np.exp(z)
    weights = weights / (np.mean(weights) + 1e-8)
    weights_unclipped = weights.copy()
    weights = np.clip(weights, cfg.dqi_weight_min, cfg.dqi_weight_max).astype(np.float32)
    probs = weights / np.sum(weights)
    ess_ratio_unclipped = _normalized_ess_ratio_np(weights_unclipped)
    ess_ratio_final = _normalized_ess_ratio_np(weights)

    dataset.data["dqi_quality"] = trans_quality.astype(np.float32)
    dataset.data["dqi_weight"] = weights.astype(np.float32)
    dataset.data["dqi_prob"] = probs.astype(np.float32)
    dataset.data["dqi_support_uncert"] = support_uncert.astype(np.float32)
    dataset.data["dqi_traj_quality"] = traj_quality[traj_id].astype(np.float32)

    summary = {
        "dqi/reward_zero_frac": zero_frac,
        "dqi/sparse_goal": float(sparse_goal),
        "dqi/transition_quality_mean": float(np.mean(trans_quality)),
        "dqi/transition_quality_std": float(np.std(trans_quality)),
        "dqi/weight_mean": float(np.mean(weights)),
        "dqi/weight_min": float(np.min(weights)),
        "dqi/weight_max": float(np.max(weights)),
        "dqi/traj_quality_mean": float(np.mean(traj_quality)),
        "dqi/trajectory_count": float(len(trajs)),
        "dqi/dataset_boundary_source_code": float(np.mean(data.get("boundary_source_code", np.full(n, 2.0)))),
        "dqi/traj_success_mean": float(np.mean(traj_success)),
        "dqi/weight_mode": weight_mode,
        **support_debug,
        **lrc_debug,
    }

    if cfg.dqi_save_outputs and run_dir is not None:
        os.makedirs(run_dir, exist_ok=True)
        np.save(os.path.join(run_dir, "dqi_transition_quality.npy"), trans_quality)
        np.save(os.path.join(run_dir, "dqi_transition_weight.npy"), weights)
        np.save(os.path.join(run_dir, "dqi_support_uncert.npy"), support_uncert.astype(np.float32))
        with open(os.path.join(run_dir, "dqi_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[DQI]", ", ".join([f"{k}={v:.4f}" for k, v in summary.items() if isinstance(v, float)]))
    return summary


class DQFAgent(FACAgentTorch):
    """FAC backbone + DQI-weighted quality flow.

    Support flow `bc_flow` remains raw behavior flow for FAC density and penalty.
    Quality flow is trained with DQI weights and only used as an actor regularizer.
    """
    def __init__(self, obs_dim: int, action_dim: int, cfg: DQFConfig, observation_shape=None):
        super().__init__(obs_dim, action_dim, cfg, observation_shape)
        self.quality_flow = ActorVectorField(obs_dim, action_dim, cfg.bc_hidden_dims, cfg.bc_layer_norm, self._make_encoder()).to(self.device)
        if cfg.sadfl_shared_backbone:
            # Identical support/quality trunks; keep separate velocity heads.
            support_stages = list(self.bc_flow.mlp.net.children())
            quality_head = list(self.quality_flow.mlp.net.children())[-1]
            self.quality_flow.mlp.net = nn.Sequential(*support_stages[:-1], quality_head)
            self.quality_flow.encoder = self.bc_flow.encoder
        # Shared parameters receive both losses but are stepped exactly once.
        support_parameter_ids = {id(p) for p in self.bc_flow.parameters()}
        self._quality_parameters = [
            p for p in self.quality_flow.parameters()
            if id(p) not in support_parameter_ids
        ]
        self.quality_optimizer = torch.optim.Adam(self._quality_parameters, lr=cfg.lr_bc)
        # Rebuild AC optimizer to make sure it excludes quality_flow.
        ac_params = list(self.critic.parameters()) + list(self.actor_onestep.parameters())
        self.ac_optimizer = torch.optim.Adam(ac_params, lr=cfg.lr)

    def as_torch(self, batch: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        out = super().as_torch(batch)
        for k in ["dqi_quality", "dqi_weight", "dqi_prob", "dqi_support_uncert", "dqi_traj_quality"]:
            if k in batch:
                out[k] = torch.as_tensor(batch[k], dtype=torch.float32, device=self.device).reshape(-1)
        return out

    def critic_loss(self, batch_t: Dict[str, torch.Tensor], use_cp: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
        """FAC critic loss with optional Quality-Aligned Critic (QAC) TD weighting.

        QAC changes only the supervised Bellman-regression weighting:
            E_D[(Q-y)^2]  ->  E_D[zeta_D(s,a) (Q-y)^2]
        where zeta_D is a clipped mixture of uniform behavior weighting and DQI weighting.
        It does not alter the Bellman target, target critic, actor action, or FAC conservative penalty.
        """
        cfg = self.cfg
        obs = batch_t["observations"]
        actions = batch_t["actions"]
        next_obs = batch_t["next_observations"]
        rewards = batch_t["rewards"].reshape(-1)
        masks = batch_t["masks"].reshape(-1)

        with torch.no_grad():
            next_actions = self.sample_actions_tensor(next_obs).clamp(-1.0, 1.0)
            next_qs = self.target_critic(next_obs, next_actions)
            next_q = next_qs.min(dim=0).values if cfg.q_agg == "min" else next_qs.mean(dim=0)
            target_q = rewards + cfg.discount * masks * next_q

        q_pred = self.critic(obs, actions)
        per_sample_td = ((q_pred - target_q.unsqueeze(0)) ** 2).mean(dim=0)
        td_loss_unweighted = per_sample_td.mean()

        qac_weight = torch.ones_like(per_sample_td)
        if bool(getattr(cfg, "dqi_qac_enable", False)):
            raw_w = batch_t.get("dqi_weight", torch.ones_like(per_sample_td)).detach().reshape(-1)
            if raw_w.numel() != per_sample_td.numel():
                raw_w = torch.ones_like(per_sample_td)
            if bool(getattr(cfg, "dqi_qac_normalize_mean", True)):
                raw_w = raw_w / (raw_w.mean().clamp_min(1e-6))
            rho = float(getattr(cfg, "dqi_qac_rho", 0.25))
            qac_weight = (1.0 - rho) + rho * raw_w
            qac_weight = qac_weight.clamp(
                min=float(getattr(cfg, "dqi_qac_weight_min", 0.50)),
                max=float(getattr(cfg, "dqi_qac_weight_max", 2.00)),
            )
            if bool(getattr(cfg, "dqi_qac_normalize_mean", True)):
                qac_weight = qac_weight / qac_weight.mean().clamp_min(1e-6)
            td_loss = (qac_weight.detach() * per_sample_td).mean()
        else:
            td_loss = td_loss_unweighted

        critic_penalty = torch.zeros((), device=self.device)
        info_extra = {}
        if use_cp and cfg.fac_alpha != 0.0:
            if cfg.fac_threshold == "batch_adaptive":
                estimated_logp_beta = batch_t["estimated_logp"].reshape(-1)
            elif cfg.fac_threshold == "batch_wide_constant":
                estimated_logp_beta = torch.full_like(batch_t["estimated_logp"].reshape(-1), torch.nanmin(batch_t["estimated_logp"].reshape(-1)))
            elif cfg.fac_threshold == "dataset_wide_constant":
                estimated_logp_beta = batch_t["estimated_logp_min"].reshape(-1)
            else:
                estimated_logp_beta_re = self.critic_reference_logprob(obs, actions, mode=cfg.logp_method)
                estimated_logp_beta = torch.full_like(estimated_logp_beta_re, torch.min(estimated_logp_beta_re))

            with torch.no_grad():
                penalty_actions = self.sample_actions_tensor(obs).clamp(-1.0, 1.0)
                estimated_logp_pi = self.critic_reference_logprob(obs, penalty_actions, mode=cfg.logp_method)
                diff_logp = estimated_logp_pi - estimated_logp_beta
                if cfg.weight_type == "linear":
                    weight = 1.0 - torch.exp(torch.clamp(diff_logp, max=20.0))
                else:
                    if cfg.weight_type == "logarithmic":
                        temp = 1.0
                    elif cfg.weight_type == "convex":
                        temp = 0.5
                    elif cfg.weight_type == "concave":
                        temp = 2.0
                    else:
                        raise ValueError(f"Unknown weight_type={cfg.weight_type}")
                    expdiff = torch.exp(torch.clamp(diff_logp, min=-20.0, max=20.0))
                    weight = 1.0 - (torch.log1p(expdiff ** temp) / math.log(2.0))
                weight = torch.clamp(weight, 0.0, 1.0)
            qs_penalty_actions = self.critic(obs, penalty_actions)
            critic_penalty = cfg.fac_alpha * (weight.detach().unsqueeze(0) * qs_penalty_actions).mean()
            info_extra = {
                "critic/diff_logpi_mean": float(diff_logp.mean().detach().cpu()),
                "critic/diff_logpi_max": float(diff_logp.max().detach().cpu()),
                "critic/diff_logpi_min": float(diff_logp.min().detach().cpu()),
                "critic/est_logpi_mean": float(estimated_logp_pi.mean().detach().cpu()),
                "critic/est_logbeta_mean": float(estimated_logp_beta.mean().detach().cpu()),
                "critic/penalty_weight_mean": float(weight.mean().detach().cpu()),
                "critic/penalty_weight_max": float(weight.max().detach().cpu()),
            }
        loss = td_loss + critic_penalty
        info = {
            "critic/critic_loss": float(loss.detach().cpu()),
            "critic/td_loss": float(td_loss.detach().cpu()),
            "critic/td_loss_unweighted": float(td_loss_unweighted.detach().cpu()),
            "critic/penalty_mean": float(critic_penalty.detach().cpu()),
            "critic/q_mean": float(q_pred.mean().detach().cpu()),
            "critic/q_max": float(q_pred.max().detach().cpu()),
            "critic/q_min": float(q_pred.min().detach().cpu()),
            "critic/target_q_mean": float(target_q.mean().detach().cpu()),
            "critic/mask_mean": float(masks.mean().detach().cpu()),
            "qac/enabled": float(bool(getattr(cfg, "dqi_qac_enable", False))),
            "qac/rho": float(getattr(cfg, "dqi_qac_rho", 0.25)),
            "qac/weight_mean": float(qac_weight.mean().detach().cpu()),
            "qac/weight_min": float(qac_weight.min().detach().cpu()),
            "qac/weight_max": float(qac_weight.max().detach().cpu()),
            "qac/weight_std": float(qac_weight.std(unbiased=False).detach().cpu()),
        }
        if "dqi_quality" in batch_t:
            dq = batch_t["dqi_quality"].reshape(-1).detach()
            info["qac/batch_quality_mean"] = float(dq.mean().cpu())
            try:
                q_hi = torch.quantile(dq, 0.80)
                q_lo = torch.quantile(dq, 0.20)
                hi_mask = dq >= q_hi
                lo_mask = dq <= q_lo
                if torch.any(hi_mask):
                    info["qac/top20_td_unweighted"] = float(per_sample_td.detach()[hi_mask].mean().cpu())
                if torch.any(lo_mask):
                    info["qac/bottom20_td_unweighted"] = float(per_sample_td.detach()[lo_mask].mean().cpu())
            except Exception:
                pass
        info.update(info_extra)
        return loss, info

    def quality_flow_loss(self, batch_t: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        actions = batch_t["actions"]
        observations = batch_t["observations"]
        bsz = actions.shape[0]
        x0 = torch.randn_like(actions)
        x1 = actions
        t = torch.rand((bsz, 1), device=self.device, dtype=actions.dtype)
        xt = (1.0 - t) * x0 + t * x1
        vel = x1 - x0
        pred = self.quality_flow(observations, xt, t)
        per = ((pred - vel) ** 2).sum(dim=-1)
        w = batch_t.get("dqi_weight", torch.ones_like(per)).detach()
        loss = (w * per).mean() / max(float(actions.shape[-1]), 1.0)
        return loss, {
            "bc/quality_flow_loss": float(loss.detach().cpu()),
            "dqi/batch_weight_mean": float(w.mean().detach().cpu()),
            "dqi/batch_quality_mean": float(batch_t.get("dqi_quality", torch.zeros_like(w)).mean().detach().cpu()),
        }

    @torch.no_grad()
    def compute_quality_flow_actions(self, observations: torch.Tensor, noises: Optional[torch.Tensor] = None) -> torch.Tensor:
        observations = self.quality_flow.encode(observations)
        if noises is None:
            noises = torch.randn((observations.shape[0], self.action_dim), device=observations.device, dtype=observations.dtype)
        actions = noises
        for i in range(self.cfg.flow_steps):
            t = torch.full((observations.shape[0], 1), float(i) / float(self.cfg.flow_steps), device=observations.device, dtype=observations.dtype)
            vels = self.quality_flow(observations, actions, t)
            actions = actions + vels / float(self.cfg.flow_steps)
        return actions.clamp(-1.0, 1.0)

    def _divergence_exact_with_flow(self, flow: nn.Module, observations: torch.Tensor, actions: torch.Tensor, times: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        actions_req = actions.detach().requires_grad_(True)
        vels = flow(observations, actions_req, times)
        div = torch.zeros(actions_req.shape[0], device=actions_req.device, dtype=actions_req.dtype)
        for i in range(self.action_dim):
            grad_i = torch.autograd.grad(
                vels[:, i].sum(), actions_req, create_graph=False, retain_graph=True, only_inputs=True
            )[0][:, i]
            div = div + grad_i
        return div.detach(), vels.detach()

    def _divergence_hutchinson_with_flow(self, flow: nn.Module, observations: torch.Tensor, actions: torch.Tensor, times: torch.Tensor, gaussian: bool = False, probes: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        divs = []
        last_vels = None
        for _ in range(probes):
            actions_req = actions.detach().requires_grad_(True)
            vels = flow(observations, actions_req, times)
            last_vels = vels.detach()
            eps = torch.randn_like(actions_req) if gaussian else torch.empty_like(actions_req).bernoulli_(0.5).mul_(2.0).sub_(1.0)
            scalar = (vels * eps).sum()
            grad = torch.autograd.grad(scalar, actions_req, create_graph=False, retain_graph=False, only_inputs=True)[0]
            divs.append((grad * eps).sum(dim=-1).detach())
        return torch.stack(divs, dim=0).mean(dim=0), last_vels

    def logprob_given_actions_with_flow(self, flow: nn.Module, observations: torch.Tensor, actions_final: torch.Tensor, mode: Optional[str] = None, chunk: Optional[int] = None, steps: Optional[int] = None) -> torch.Tensor:
        """Reverse-Euler CNF log-density under a chosen trained action flow.

        Used by DR-DQF to estimate log p_quality(a|s)-log p_support(a|s).
        Detached by construction; does not alter critic/Bellman updates.
        """
        mode = mode or self.cfg.logp_method
        if chunk is not None and observations.shape[0] > chunk:
            outs = []
            for start in range(0, observations.shape[0], chunk):
                outs.append(self.logprob_given_actions_with_flow(flow, observations[start:start+chunk], actions_final[start:start+chunk], mode=mode, chunk=None, steps=steps))
            return torch.cat(outs, dim=0)

        was_training = flow.training
        flow.eval()
        N = self.cfg.flow_steps if steps is None else steps
        if N < 1:
            raise ValueError("Score integration requires at least one step")
        dt = 1.0 / float(N)
        a_t = actions_final.detach().clone().to(self.device)
        obs = observations.detach().clone().to(self.device)
        with torch.no_grad():
            obs = flow.encode(obs)
        logp_div = torch.zeros((a_t.shape[0],), device=self.device, dtype=a_t.dtype)
        with torch.enable_grad():
            for k in range(N):
                t_k = float(N - k) / float(N)
                t_batch = torch.full((a_t.shape[0], 1), t_k, device=self.device, dtype=a_t.dtype)
                if mode == "exact":
                    divs, vels = self._divergence_exact_with_flow(flow, obs, a_t, t_batch)
                elif mode == "hutch-rade":
                    divs, vels = self._divergence_hutchinson_with_flow(flow, obs, a_t, t_batch, gaussian=False, probes=self.cfg.logp_hutch_probes)
                elif mode == "hutch-gaus":
                    divs, vels = self._divergence_hutchinson_with_flow(flow, obs, a_t, t_batch, gaussian=True, probes=self.cfg.logp_hutch_probes)
                else:
                    raise ValueError(f"Unknown logp method: {mode}")
                logp_div = logp_div + divs * dt
                a_t = (a_t - vels * dt).detach()
        base_logp = -0.5 * (a_t ** 2).sum(dim=-1) - 0.5 * self.action_dim * math.log(2.0 * math.pi)
        out = (base_logp - logp_div).detach()
        if was_training:
            flow.train()
        return out

    def logprob_quality_given_actions(self, observations: torch.Tensor, actions_final: torch.Tensor, mode: Optional[str] = None, chunk: Optional[int] = None) -> torch.Tensor:
        return self.logprob_given_actions_with_flow(self.quality_flow, observations, actions_final, mode=mode, chunk=chunk)

    def critic_reference_logprob(self, observations, actions, mode=None, chunk=None):
        if self.cfg.sadfl_critic_reference == "quality":
            return self.logprob_quality_given_actions(observations, actions, mode=mode, chunk=chunk)
        return self.logprob_given_actions(observations, actions, mode=mode, chunk=chunk)

    @torch.no_grad()
    def inverse_support(self, observations, actions):
        features = self.bc_flow.encode(observations)
        value = actions.clone()
        n = self.cfg.flow_steps
        for k in range(n, 0, -1):
            t = torch.full_like(value[:, :1], k / n)
            value = value - self.bc_flow(features, value, t) / n
        return value

    def train_bc_step(self, batch_np: Dict[str, np.ndarray]) -> Dict[str, float]:
        self.train()
        batch_t = self.as_torch(batch_np)
        support_loss, support_info = self.bc_loss(batch_t)
        if self.cfg.dqi_use_quality_flow and self.cfg.dqi_quality_flow_lambda != 0.0:
            quality_loss, quality_info = self.quality_flow_loss(batch_t)
            loss = support_loss + self.cfg.dqi_quality_flow_lambda * quality_loss
        else:
            # Transition-only support-only mode: there is no quality target.
            quality_info = {"bc/quality_flow_loss": 0.0, "dqi/quality_flow_disabled": 1.0}
            loss = support_loss
        self.bc_optimizer.zero_grad(set_to_none=True)
        self.quality_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.bc_flow.parameters(), self.cfg.grad_clip_norm)
            nn.utils.clip_grad_norm_(self._quality_parameters, self.cfg.grad_clip_norm)
        self.bc_optimizer.step()
        self.quality_optimizer.step()
        out = {"bc/combined_flow_loss": float(loss.detach().cpu())}
        out.update(support_info)
        out.update(quality_info)
        return out

    def sadfl_gate(self, evidence, risk):
        cfg = self.cfg
        if cfg.sadfl_mixing == "quality_only":
            return torch.ones_like(evidence)
        if cfg.sadfl_mixing == "fixed_half":
            return torch.full_like(evidence, 0.5)
        if cfg.sadfl_mixing == "evidence_only":
            return torch.sigmoid(evidence)
        if cfg.sadfl_mixing == "disagreement_only":
            return torch.sigmoid(-risk)
        gate = (evidence - cfg.dqf_drdqf_kappa * risk - cfg.dqf_drdqf_margin)
        gate = torch.sigmoid(gate / max(cfg.dqf_drdqf_temperature, 1e-6))
        return gate.clamp(min=cfg.dqf_drdqf_gate_min, max=cfg.dqf_drdqf_gate_max)

    @torch.no_grad()
    def sadfl_target(self, obs, z, support, quality, gate):
        cfg = self.cfg
        if cfg.sadfl_mixing == "hard_endpoint":
            gate = (gate >= cfg.sadfl_endpoint_threshold).to(gate.dtype)
        elif cfg.sadfl_mixing == "critic_selected_endpoint":
            support_q = self.critic(obs, support)
            quality_q = self.critic(obs, quality)
            if cfg.sadfl_endpoint_q_reducer == "min":
                v_s, v_q = support_q.min(0).values, quality_q.min(0).values
            else:
                v_s, v_q = support_q.mean(0), quality_q.mean(0)
            gate = (v_q > v_s).to(gate.dtype)
        expanded = gate.unsqueeze(-1)
        if cfg.sadfl_mixing == "latent_interpolation":
            zs = z if cfg.sadfl_latent_anchor == "source" else self.inverse_support(obs, support)
            zq = self.inverse_support(obs, quality)
            return self.compute_flow_actions(obs, noises=(1 - expanded) * zs + expanded * zq)
        return (1 - expanded) * support + expanded * quality

    def actor_loss(self, batch_t: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.cfg
        obs = batch_t["observations"]
        bsz = obs.shape[0]
        noises = torch.randn((bsz, self.action_dim), device=self.device, dtype=obs.dtype)
        actor_actions = self.actor_onestep(obs, noises, None)

        support_distill = torch.zeros((), device=self.device)
        quality_distill = torch.zeros((), device=self.device)
        quality_distill_raw = torch.zeros((), device=self.device)
        quality_gate_mean = torch.zeros((), device=self.device)
        support_quality_disagreement = torch.zeros((), device=self.device)

        scg_logp_support = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        scg_logp_quality = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        scg_density_gap = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        scg_excess_risk = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_logps_support_action = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_logps_quality_action = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_logpq_support_action = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_logpq_quality_action = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_e_support = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_e_quality = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_evidence_gain = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_risk = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_gate_pre = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_gate = torch.zeros((bsz,), device=self.device, dtype=obs.dtype)
        dr_gated_target_mse = torch.zeros((), device=self.device)

        if cfg.distil_loss:
            with torch.no_grad():
                support_target = self.compute_flow_actions(obs, noises=noises)
                quality_noise = torch.randn_like(noises) if cfg.sadfl_independent_noise else noises
                quality_target = (self.compute_quality_flow_actions(obs, noises=quality_noise)
                                  if cfg.dqi_use_quality_flow else support_target)

            gate_type = str(getattr(cfg, "dqf_gate_type", "none")).lower()

            if cfg.dqi_use_quality_flow and cfg.dqi_actor_quality_lambda != 0.0 and gate_type in ["density_ratio_dqi", "drdqf", "dr-dqf", "density_ratio", "dr_dqi"]:
                dr_method = str(getattr(cfg, "dqf_drdqf_logp_method", "same"))
                if dr_method == "same":
                    dr_method = cfg.logp_method
                eta_dr = float(getattr(cfg, "dqf_drdqf_eta", None) or getattr(cfg, "dqi_eta", 0.35))
                with torch.no_grad():
                    dr_logps_support_action = self.logprob_given_actions(obs, support_target, mode=dr_method)
                    dr_logps_quality_action = self.logprob_given_actions(obs, quality_target, mode=dr_method)
                    dr_logpq_support_action = self.logprob_quality_given_actions(obs, support_target, mode=dr_method)
                    dr_logpq_quality_action = self.logprob_quality_given_actions(obs, quality_target, mode=dr_method)

                    dr_e_support = eta_dr * (dr_logpq_support_action - dr_logps_support_action)
                    dr_e_quality = eta_dr * (dr_logpq_quality_action - dr_logps_quality_action)
                    dr_evidence_gain = dr_e_quality - dr_e_support
                    if bool(getattr(cfg, "dqf_drdqf_risk_normalize_dim", True)):
                        dr_risk = ((quality_target - support_target) ** 2).mean(dim=-1)
                    else:
                        dr_risk = ((quality_target - support_target) ** 2).sum(dim=-1)
                    dr_gate_pre = (
                        dr_evidence_gain
                        - float(getattr(cfg, "dqf_drdqf_kappa", 1.0)) * dr_risk
                        - float(getattr(cfg, "dqf_drdqf_margin", 0.0))
                    ) / max(float(getattr(cfg, "dqf_drdqf_temperature", 1.0)), 1e-6)
                    dr_gate = self.sadfl_gate(dr_evidence_gain, dr_risk)
                    if bool(getattr(cfg, "dqf_drdqf_detach_gate", True)):
                        dr_gate = dr_gate.detach()
                    gated_target = self.sadfl_target(obs, noises, support_target, quality_target, dr_gate)

                support_distill = ((actor_actions - gated_target) ** 2).mean()
                quality_per = ((actor_actions - quality_target) ** 2).mean(dim=-1)
                quality_distill_raw = quality_per.mean()
                quality_distill = torch.zeros((), device=self.device)
                quality_gate_mean = dr_gate.mean()
                support_quality_disagreement = ((quality_target - support_target) ** 2).sum(dim=-1).mean()
                dr_gated_target_mse = support_distill

            else:
                support_distill = ((actor_actions - support_target) ** 2).mean()
                if cfg.dqi_use_quality_flow and cfg.dqi_actor_quality_lambda != 0.0:
                    quality_per = ((actor_actions - quality_target) ** 2).mean(dim=-1)
                    quality_distill_raw = quality_per.mean()
                    support_quality_disagreement = ((quality_target - support_target) ** 2).sum(dim=-1).mean()
                    gate = torch.ones_like(quality_per)

                    if gate_type in ["support_certified", "scg"]:
                        scg_method = str(getattr(cfg, "dqf_scg_logp_method", "same"))
                        if scg_method == "same":
                            scg_method = cfg.logp_method
                        with torch.no_grad():
                            scg_logp_support = self.logprob_given_actions(obs, support_target, mode=scg_method)
                            scg_logp_quality = self.logprob_given_actions(obs, quality_target, mode=scg_method)
                            scg_density_gap = scg_logp_support - scg_logp_quality
                            scg_excess_risk = torch.relu(scg_density_gap - float(getattr(cfg, "dqf_scg_margin", 0.0)))
                            gate = torch.exp(-float(getattr(cfg, "dqf_scg_kappa", 1.0)) * scg_excess_risk)
                            gate = gate.clamp(min=float(getattr(cfg, "dqf_gate_min", 0.05)), max=1.0)
                    elif gate_type in ["disagreement", "dg"] or bool(getattr(cfg, "dqf_disagreement_gate", False)):
                        gate = torch.exp(-float(getattr(cfg, "dqf_disagreement_kappa", 1.0)) * ((quality_target - support_target) ** 2).sum(dim=-1))
                        gate = gate.clamp(min=float(getattr(cfg, "dqf_gate_min", 0.05)), max=1.0)
                    elif gate_type in ["none", "off", "v1"]:
                        gate = torch.ones_like(quality_per)
                    else:
                        raise ValueError(f"Unknown dqf_gate_type={gate_type!r}. Expected none/support_certified/disagreement/density_ratio_dqi.")

                    quality_gate_mean = gate.mean()
                    quality_distill = (gate.detach() * quality_per).mean()

        actor_actions_clipped = actor_actions.clamp(-1.0, 1.0)
        self._set_critic_requires_grad(False)
        qs = self.critic(obs, actor_actions_clipped)
        q = qs.mean(dim=0)
        q_loss = -q.mean()
        if cfg.normalize_q_loss:
            lam = (1.0 / q.detach().abs().mean().clamp_min(1e-6))
            q_loss = lam * q_loss
        self._set_critic_requires_grad(True)

        support_lambda = cfg.fac_lambda if cfg.dqi_actor_support_lambda is None else cfg.dqi_actor_support_lambda
        gate_type = str(getattr(cfg, "dqf_gate_type", "none")).lower()
        if gate_type in ["density_ratio_dqi", "drdqf", "dr-dqf", "density_ratio", "dr_dqi"]:
            # The D4RL protocol uses half the FAC coefficient on the mixed target.
            distill_lambda = support_lambda
            if cfg.benchmark == "d4rl" and cfg.dqi_use_quality_flow and cfg.dqi_actor_quality_lambda != 0.0:
                distill_lambda = 0.5 * cfg.fac_lambda
            loss = distill_lambda * support_distill + q_loss
        else:
            loss = support_lambda * support_distill + cfg.dqi_actor_quality_lambda * quality_distill + q_loss

        info = {
            "actor/actor_loss": float(loss.detach().cpu()),
            "actor/distill_loss": float(support_distill.detach().cpu()),
            "actor/q_loss": float(q_loss.detach().cpu()),
            "actor/q": float(q.mean().detach().cpu()),
            "actor/action_abs_mean": float(actor_actions_clipped.abs().mean().detach().cpu()),
            "dqi/actor_quality_distill_loss": float(quality_distill.detach().cpu()),
            "dqi/actor_quality_distill_raw": float(quality_distill_raw.detach().cpu()),
            "dqi/actor_support_distill_loss": float(support_distill.detach().cpu()),
            "dqf/quality_gate_mean": float(quality_gate_mean.detach().cpu()),
            "dqf/support_quality_disagreement": float(support_quality_disagreement.detach().cpu()),
            "dqf/scg_logp_support_mean": float(scg_logp_support.mean().detach().cpu()),
            "dqf/scg_logp_quality_mean": float(scg_logp_quality.mean().detach().cpu()),
            "dqf/scg_density_gap_mean": float(scg_density_gap.mean().detach().cpu()),
            "dqf/scg_excess_risk_mean": float(scg_excess_risk.mean().detach().cpu()),
            "drdqf/enabled": float(1.0 if gate_type in ["density_ratio_dqi", "drdqf", "dr-dqf", "density_ratio", "dr_dqi"] else 0.0),
            "drdqf/gate_mean": float(dr_gate.mean().detach().cpu()),
            "drdqf/gate_min": float(dr_gate.min().detach().cpu()),
            "drdqf/gate_max": float(dr_gate.max().detach().cpu()),
            "drdqf/gate_pre_mean": float(dr_gate_pre.mean().detach().cpu()),
            "drdqf/e_support_mean": float(dr_e_support.mean().detach().cpu()),
            "drdqf/e_quality_mean": float(dr_e_quality.mean().detach().cpu()),
            "drdqf/evidence_gain_mean": float(dr_evidence_gain.mean().detach().cpu()),
            "drdqf/evidence_gain_min": float(dr_evidence_gain.min().detach().cpu()),
            "drdqf/evidence_gain_max": float(dr_evidence_gain.max().detach().cpu()),
            "drdqf/risk_mean": float(dr_risk.mean().detach().cpu()),
            "drdqf/logps_support_action_mean": float(dr_logps_support_action.mean().detach().cpu()),
            "drdqf/logps_quality_action_mean": float(dr_logps_quality_action.mean().detach().cpu()),
            "drdqf/logpq_support_action_mean": float(dr_logpq_support_action.mean().detach().cpu()),
            "drdqf/logpq_quality_action_mean": float(dr_logpq_quality_action.mean().detach().cpu()),
            "drdqf/gated_target_mse": float(dr_gated_target_mse.detach().cpu()),
        }
        return loss, info

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "cfg": asdict(self.cfg),
            "observation_shape": self.observation_shape,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "bc_flow": self.bc_flow.state_dict(),
            "quality_flow": self.quality_flow.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_onestep": self.actor_onestep.state_dict(),
            "bc_optimizer": self.bc_optimizer.state_dict(),
            "quality_optimizer": self.quality_optimizer.state_dict(),
            "ac_optimizer": self.ac_optimizer.state_dict(),
        }, path)


def _sample_dataset_for_dqf(dataset: OfflineDataset, cfg: DQFConfig, batch_size: int) -> Dict[str, np.ndarray]:
    if cfg.dqi_replay_rho <= 0.0 or "dqi_prob" not in dataset.data:
        return dataset.sample(batch_size)
    n_weighted = int(round(batch_size * cfg.dqi_replay_rho))
    n_uniform = batch_size - n_weighted
    idxs = []
    if n_uniform > 0:
        idxs.append(np.random.randint(dataset.size, size=n_uniform))
    if n_weighted > 0:
        p = dataset.data["dqi_prob"]
        p = p / np.sum(p)
        idxs.append(np.random.choice(dataset.size, size=n_weighted, replace=True, p=p))
    idx = np.concatenate(idxs, axis=0)
    np.random.shuffle(idx)
    return dataset.sample(batch_size, idxs=idx)


def train_dqf(cfg: DQFConfig):
    cfg = apply_fac_official_alignment(cfg, verbose=True)
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() or "cuda" not in cfg.device else "cpu")
    cfg.device = str(device)
    settings = asdict(cfg)
    if cfg.benchmark == "ogbench" and cfg.env_name.startswith("visual-"):
        from .visual import visual_settings

        settings["visual"] = visual_settings()
    run_dir, train_csv, run_id = begin_run(cfg.save_root, cfg.make_run_name(), settings)
    run_name = os.path.basename(run_dir)
    logger = DynamicCSVLogger(train_csv, run_id=run_id)

    print(f"[RUN] {run_name}")
    print(f"[DIR] {run_dir}")
    print(f"[DEVICE] {cfg.device}")
    print("[VERSION] DQF-v1 Clean = Data-Quality Guided Dual-Flow Offline RL with quality-aligned critic option")

    observation_shape = None
    if cfg.benchmark == "ogbench" and cfg.env_name.startswith("visual-"):
        from .visual import EMBED_DIM, load_visual_run

        env, eval_env, train_ds, val_ds = load_visual_run(cfg)
        observation_shape = train_ds.observation_shape
        obs_dim, detected = EMBED_DIM, "ogbench"
    else:
        env, eval_env, train_raw, val_raw, detected = make_env_and_datasets_torch(cfg)
        train_ds = OfflineDataset(train_raw)
        val_ds = OfflineDataset(val_raw) if val_raw is not None else None
        if train_ds.data["observations"].ndim != 2:
            raise ValueError("Expected a matrix of state observations.")
        obs_dim = train_ds.data["observations"].shape[-1]
    action_dim = train_ds.data["actions"].shape[-1]
    print(f"[DATA] benchmark={detected}, n={train_ds.size}, obs_dim={obs_dim}, action_dim={action_dim}, masks_mean={train_ds.data['masks'].mean():.4f}")

    agent = DQFAgent(obs_dim, action_dim, cfg, observation_shape)
    if cfg.sadfl_critic_checkpoint is not None:
        from .experiments import attach_critic_weights
        dqi_summary = attach_critic_weights(agent, train_ds, cfg)
    elif bool(getattr(cfg, "dqi_use_quality_flow", True)):
        dqi_summary = compute_and_attach_dqi(train_ds, cfg, run_dir=run_dir)
    else:
        # Truly transition-only support-only fallback: no RTG, DRTG, kNN,
        # trajectory reconstruction or quality-dependent sampling is necessary.
        train_ds.data["dqi_quality"] = np.full(train_ds.size, 0.5, dtype=np.float32)
        train_ds.data["dqi_weight"] = np.ones(train_ds.size, dtype=np.float32)
        train_ds.data["dqi_prob"] = np.full(train_ds.size, 1.0 / train_ds.size, dtype=np.float32)
        dqi_summary = {"dqi/support_only_transition_fallback": 1.0}
    logger.log({"phase": "dqi", "step": 0, **dqi_summary})

    if cfg.bc_batch_size is not None:
        bc_batch_size = cfg.bc_batch_size
    else:
        if "visual" not in cfg.env_name:
            scale = 1 if train_ds.size < 100000 else 4 if train_ds.size < 500000 else 16
            bc_batch_size = int(cfg.batch_size * scale)
        else:
            bc_batch_size = int(cfg.batch_size)

    iters_bc_train = (train_ds.size + bc_batch_size - 1) // bc_batch_size
    total_bc_iters = int(cfg.epoch_flow_proxy * iters_bc_train)
    for it in tqdm(range(1, total_bc_iters + 1), desc="Train support+DQI-quality flows", dynamic_ncols=True):
        batch = train_ds.sample(bc_batch_size)
        last_info = agent.train_bc_step(batch)
        if it % max(1, total_bc_iters // 20) == 0 or it == 1:
            logger.log({"phase": "bc", "step": -total_bc_iters + it, **last_info})
    agent.save(os.path.join(run_dir, "bc_and_quality_flows.pt"))

    if cfg.sadfl_diagnostic_rows is not None:
        from .experiments import score_resolution_metrics
        diagnostic = score_resolution_metrics(agent, train_ds, cfg)
        with open(os.path.join(run_dir, "score_resolution.json"), "w", encoding="utf-8") as f:
            json.dump(diagnostic, f, indent=2)
        logger.log({"phase": "score_resolution", "step": 0, **diagnostic})

    print(f"[LOGP] computing train estimated_logp using {cfg.sadfl_critic_reference} reference")
    compute_and_attach_estimated_logp_torch(agent, train_ds, cfg, desc="compute train logp")
    if val_ds is not None:
        print("[LOGP] computing val estimated_logp using support behavior flow")
        compute_and_attach_estimated_logp_torch(agent, val_ds, cfg, desc="compute val logp")
    print(f"[LOGP] train_logp_min={train_ds.estimated_logp_min:.4f}, mean={np.nanmean(train_ds.data['estimated_logp']):.4f}")

    print(f"[AC] offline_steps={cfg.offline_steps}")
    first_time = time.time()
    last_time = time.time()
    for step in tqdm(range(1, cfg.offline_steps + 1), desc="Train DQF AC", dynamic_ncols=True):
        batch = _sample_dataset_for_dqf(train_ds, cfg, cfg.batch_size)
        update_info = agent.train_ac_step(batch, use_cp=True)

        if step % cfg.log_interval == 0 or step == 1:
            row = {"phase": "ac", "step": step, **update_info}
            row["time/epoch_time"] = (time.time() - last_time) / max(1, cfg.log_interval)
            row["time/total_time"] = time.time() - first_time
            last_time = time.time()
            # DQI batch diagnostics.
            if "dqi_quality" in batch:
                row["dqi/train_batch_quality_mean"] = float(np.mean(batch["dqi_quality"]))
                row["dqi/train_batch_weight_mean"] = float(np.mean(batch["dqi_weight"]))
            logger.log(row)

        if cfg.eval_interval != 0 and (step in (1, cfg.offline_steps) or step % cfg.eval_interval == 0):
            eval_metrics = evaluate_agent(agent, eval_env, cfg, episodes=cfg.eval_episodes)
            logger.log({"phase": "eval", "step": step, **eval_metrics})
            print(f"[EVAL step={step}] " + ", ".join([f"{k}={v:.3f}" for k, v in eval_metrics.items() if isinstance(v, float) and (k in ['evaluation/return_mean','evaluation/success','record/offline_score','evaluation/episode.normalized_return'])]))

        if cfg.save_interval and step % cfg.save_interval == 0:
            agent.save(os.path.join(run_dir, f"agent_step{step}.pt"))

    agent.save(os.path.join(run_dir, "agent_final.pt"))
    complete_run(run_dir, train_csv, run_id)
    print(f"[DONE] run_dir={run_dir}")
    print(f"[DONE] csv={train_csv}")
    return agent, train_ds, eval_env, run_dir, train_csv



# ================================================================
# D4RL compatibility patch v20260619
# This patch overrides the earlier D4RL loading/evaluation utilities.
# It prioritizes classic OpenAI Gym + d4rl, because legacy D4RL MuJoCo
# environments usually run under gym/mujoco-py rather than Gymnasium.
# ================================================================

def _standardize_d4rl_qlearning_dataset(dataset: Dict[str, Any], action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    """Standardize d4rl.qlearning_dataset output.

    Expected keys from d4rl.qlearning_dataset:
        observations, actions, next_observations, rewards, terminals
    Some versions also include timeouts.

    Bellman masks:
        masks = 1 - terminals
    Timeouts are retained for diagnostics but are not treated as true environment terminals.
    """
    obs = np.asarray(dataset["observations"], dtype=np.float32)
    actions = np.asarray(dataset["actions"], dtype=np.float32)
    next_obs = np.asarray(dataset["next_observations"], dtype=np.float32)
    rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1)

    terminals = np.asarray(
        dataset.get("terminals", np.zeros_like(rewards)),
        dtype=np.float32,
    ).reshape(-1)

    timeouts = np.asarray(
        dataset.get("timeouts", np.zeros_like(rewards)),
        dtype=np.float32,
    ).reshape(-1)

    n = min(len(obs), len(actions), len(next_obs), len(rewards), len(terminals), len(timeouts))
    obs = obs[:n]
    actions = actions[:n]
    next_obs = next_obs[:n]
    rewards = rewards[:n]
    terminals = terminals[:n]
    timeouts = timeouts[:n]

    masks = 1.0 - terminals
    actions = np.clip(actions, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)

    return {
        "observations": obs.astype(np.float32),
        "actions": actions.astype(np.float32),
        "next_observations": next_obs.astype(np.float32),
        "rewards": rewards.astype(np.float32),
        "terminals": terminals.astype(np.float32),
        "timeouts": timeouts.astype(np.float32),
        "masks": masks.astype(np.float32),
    }


def _standardize_d4rl_raw_dataset(raw: Dict[str, Any], action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    """Standardize env.get_dataset() raw D4RL output.

    Raw D4RL datasets usually contain observations/actions/rewards/terminals/timeouts
    and may not contain next_observations. If next_observations is absent, construct
    it by shifting observations while avoiding episode-boundary connections.
    """
    obs = np.asarray(raw["observations"], dtype=np.float32)
    actions = np.asarray(raw["actions"], dtype=np.float32)
    rewards = np.asarray(raw["rewards"], dtype=np.float32).reshape(-1)

    terminals = np.asarray(
        raw.get("terminals", np.zeros_like(rewards)),
        dtype=np.float32,
    ).reshape(-1)

    timeouts = np.asarray(
        raw.get("timeouts", np.zeros_like(rewards)),
        dtype=np.float32,
    ).reshape(-1)

    if "next_observations" in raw:
        next_obs = np.asarray(raw["next_observations"], dtype=np.float32)
        n = min(len(obs), len(actions), len(next_obs), len(rewards), len(terminals), len(timeouts))
        obs = obs[:n]
        actions = actions[:n]
        next_obs = next_obs[:n]
        rewards = rewards[:n]
        terminals = terminals[:n]
        timeouts = timeouts[:n]
        masks = 1.0 - terminals
        actions = np.clip(actions, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)
        return {
            "observations": obs.astype(np.float32),
            "actions": actions.astype(np.float32),
            "next_observations": next_obs.astype(np.float32),
            "rewards": rewards.astype(np.float32),
            "terminals": terminals.astype(np.float32),
            "timeouts": timeouts.astype(np.float32),
            "masks": masks.astype(np.float32),
        }

    obs_list, action_list, next_obs_list = [], [], []
    reward_list, terminal_list, timeout_list, mask_list = [], [], [], []

    n = len(rewards)
    for i in range(n - 1):
        terminal = float(terminals[i])
        timeout = float(timeouts[i])

        # Do not create artificial next_observation across an episode boundary.
        if terminal > 0.5 or timeout > 0.5:
            continue

        obs_list.append(obs[i])
        action_list.append(actions[i])
        next_obs_list.append(obs[i + 1])
        reward_list.append(rewards[i])
        terminal_list.append(terminal)
        timeout_list.append(timeout)
        mask_list.append(1.0 - terminal)

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.asarray(action_list, dtype=np.float32)
    next_arr = np.asarray(next_obs_list, dtype=np.float32)
    rew_arr = np.asarray(reward_list, dtype=np.float32)
    term_arr = np.asarray(terminal_list, dtype=np.float32)
    timeout_arr = np.asarray(timeout_list, dtype=np.float32)
    mask_arr = np.asarray(mask_list, dtype=np.float32)

    act_arr = np.clip(act_arr, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)

    return {
        "observations": obs_arr,
        "actions": act_arr,
        "next_observations": next_arr,
        "rewards": rew_arr,
        "terminals": term_arr,
        "timeouts": timeout_arr,
        "masks": mask_arr,
    }


def _d4rl_dataset_from_env(env, env_name: str, action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    """Robust D4RL dataset extraction.

    Prefer d4rl.qlearning_dataset(env), because D4RL states that it formats data
    for Q-learning by adding next_observations. Fall back to env.get_dataset().
    """
    import d4rl

    dataset = None
    qlearning_error = None

    try:
        dataset = d4rl.qlearning_dataset(env)
    except Exception as e:
        qlearning_error = repr(e)
        dataset = None

    if dataset is not None and "next_observations" in dataset:
        data = _standardize_d4rl_qlearning_dataset(dataset, action_clip_eps=action_clip_eps)
    else:
        if not hasattr(env, "get_dataset"):
            raise RuntimeError(
                "D4RL qlearning_dataset failed and env has no get_dataset(). "
                f"qlearning error: {qlearning_error}"
            )
        raw = env.get_dataset()
        data = _standardize_d4rl_raw_dataset(raw, action_clip_eps=action_clip_eps)

    # Preserve the previous FAC-style AntMaze reward shift used by many codebases.
    # This is kept local to antmaze and does not affect MuJoCo locomotion.
    if "antmaze" in env_name.lower():
        data["rewards"] = data["rewards"].astype(np.float32) - 1.0

    return data


def _try_seed_env(env, seed: int):
    """Best-effort seeding for old gym and gymnasium environments."""
    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass
    try:
        env.observation_space.seed(seed)
    except Exception:
        pass


def make_env_and_datasets_torch(cfg: SupportCertificateConfig):
    """Create env/dataset for OGBench or D4RL.

    OGBench path is unchanged.
    D4RL path is patched to prioritize classic gym + d4rl:
        import gym
        import d4rl
        env = gym.make(env_name)
        data = d4rl.qlearning_dataset(env)
    """
    env_name = cfg.env_name
    bench = cfg.benchmark.lower()
    if bench not in ["auto", "ogbench", "d4rl"]:
        raise ValueError("benchmark must be auto, ogbench, or d4rl")

    if bench in ["auto", "ogbench"] and "singletask" in env_name:
        try:
            import ogbench
            env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
            env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            eval_env = EpisodeMonitor(eval_env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            train_dataset = _standardize_ogbench_dataset(train_dataset, cfg.action_clip_eps)
            val_dataset = _standardize_ogbench_dataset(val_dataset, cfg.action_clip_eps) if val_dataset is not None else None
            return env, eval_env, train_dataset, val_dataset, "ogbench"
        except Exception as e:
            if bench == "ogbench":
                raise
            print(f"[WARN] OGBench loading failed, trying D4RL. Reason: {repr(e)}")

    if bench in ["auto", "d4rl"]:
        old_gym_error = None

        # Primary path: classic OpenAI Gym + D4RL.
        try:
            import gym
            import d4rl  # noqa: F401; required to register envs

            env_raw = gym.make(env_name)
            eval_env_raw = gym.make(env_name)
            _try_seed_env(env_raw, cfg.seed)
            _try_seed_env(eval_env_raw, cfg.seed + 100)

            train_dataset = _d4rl_dataset_from_env(env_raw, env_name, cfg.action_clip_eps)
            env = EpisodeMonitor(env_raw)
            eval_env = EpisodeMonitor(eval_env_raw)
            return env, eval_env, train_dataset, None, "d4rl"

        except Exception as e:
            old_gym_error = repr(e)

        # Fallback path: Gymnasium wrapper, useful in some mixed environments.
        try:
            import gymnasium as gymnasium
            import d4rl  # noqa: F401

            try:
                env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
                eval_env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
            except Exception:
                env_raw = gymnasium.make(env_name)
                eval_env_raw = gymnasium.make(env_name)

            # qlearning_dataset generally expects the underlying old-gym env if wrapped.
            dataset_env = getattr(env_raw, "env", env_raw)
            train_dataset = _d4rl_dataset_from_env(dataset_env, env_name, cfg.action_clip_eps)

            env = EpisodeMonitor(env_raw)
            eval_env = EpisodeMonitor(eval_env_raw)
            return env, eval_env, train_dataset, None, "d4rl"

        except Exception as e:
            raise RuntimeError(
                "Failed to load D4RL dataset.\n"
                f"env_name={env_name!r}\n"
                f"classic gym+d4rl error={old_gym_error}\n"
                f"gymnasium fallback error={repr(e)}\n"
                "For legacy D4RL MuJoCo tasks, use an environment with old gym, d4rl, mujoco-py, and MuJoCo 2.1."
            )

    raise ValueError(f"Unsupported environment: {env_name}")


def _get_d4rl_normalized_score(env, episode_return: float) -> Optional[float]:
    """Robust normalized score lookup for wrapped old gym / gymnasium envs."""
    candidates = [
        env,
        getattr(env, "env", None),
        getattr(getattr(env, "env", None), "env", None),
        getattr(env, "unwrapped", None),
        getattr(getattr(env, "env", None), "unwrapped", None),
    ]

    for e in candidates:
        if e is None:
            continue
        if hasattr(e, "get_normalized_score"):
            try:
                return float(e.get_normalized_score(episode_return) * 100.0)
            except Exception:
                pass

    return None


@torch.no_grad()
def evaluate_agent(agent: FACAgentTorch, env, cfg: SupportCertificateConfig, episodes: int = 10) -> Dict[str, float]:
    """Evaluation compatible with OGBench, old gym D4RL, and gymnasium wrappers."""
    agent.eval()
    returns, lengths, final_successes, any_successes, normalized_returns = [], [], [], [], []
    all_info_metrics = {}

    for ep in range(episodes):
        try:
            reset_out = env.reset(seed=cfg.seed + 10000 + ep)
        except TypeError:
            try:
                env.seed(cfg.seed + 10000 + ep)
            except Exception:
                pass
            reset_out = env.reset()

        if isinstance(reset_out, tuple):
            obs, info = reset_out
        else:
            obs, info = reset_out, {}

        done = False
        total_return = 0.0
        length = 0
        any_success = 0.0
        final_info = {}

        max_steps = cfg.max_episode_steps
        if max_steps is None:
            max_steps = getattr(env, "_max_episode_steps", None)
            if max_steps is None and getattr(env, "spec", None) is not None:
                max_steps = getattr(env.spec, "max_episode_steps", None)
            if max_steps is None and hasattr(env, "env") and getattr(env.env, "spec", None) is not None:
                max_steps = getattr(env.env.spec, "max_episode_steps", None)

        while not done:
            action = agent.sample_actions(obs)
            action = np.clip(action, -1.0, 1.0)

            out = env.step(action.copy())

            if isinstance(out, tuple) and len(out) == 5:
                next_obs, reward, terminated, truncated, info = out
                done = bool(terminated or truncated)
            elif isinstance(out, tuple) and len(out) == 4:
                next_obs, reward, done, info = out
                terminated, truncated = bool(done), False
            else:
                raise RuntimeError(f"Unexpected env.step return format: {type(out)}")

            total_return += float(reward)
            length += 1

            flat = flatten_dict(info)
            for k, v in flat.items():
                if isinstance(v, (int, float, np.number, bool)):
                    all_info_metrics.setdefault(k, []).append(float(v))

            if "success" in flat:
                any_success = max(any_success, float(flat["success"]))
            if "episode.success" in flat:
                any_success = max(any_success, float(flat["episode.success"]))

            if max_steps is not None and length >= int(max_steps):
                done = True

            obs = next_obs
            final_info = info

        returns.append(total_return)
        lengths.append(length)

        final_flat = flatten_dict(final_info)
        if "success" in final_flat:
            final_successes.append(float(final_flat["success"]))
        elif "episode.success" in final_flat:
            final_successes.append(float(final_flat["episode.success"]))
        else:
            final_successes.append(any_success)
        any_successes.append(any_success)

        norm = _get_d4rl_normalized_score(env, total_return)
        if norm is not None:
            normalized_returns.append(norm)
        elif "episode" in final_info and isinstance(final_info["episode"], dict) and "normalized_return" in final_info["episode"]:
            normalized_returns.append(float(final_info["episode"]["normalized_return"]))

    metrics = {
        "evaluation/return_mean": float(np.mean(returns)),
        "evaluation/return_std": float(np.std(returns)),
        "evaluation/length_mean": float(np.mean(lengths)),
        "evaluation/success": float(np.mean(final_successes)),
        "evaluation/any_success": float(np.mean(any_successes)),
    }

    if len(normalized_returns) > 0:
        metrics["evaluation/episode.normalized_return"] = float(np.mean(normalized_returns))

    if "singletask" in cfg.env_name:
        metrics["record/offline_score"] = metrics["evaluation/success"] * 100.0
    elif "evaluation/episode.normalized_return" in metrics:
        metrics["record/offline_score"] = metrics["evaluation/episode.normalized_return"]
    else:
        metrics["record/offline_score"] = metrics["evaluation/return_mean"]

    for k, vs in all_info_metrics.items():
        if k not in metrics and len(vs) > 0:
            metrics[f"info/{k}"] = float(np.mean(vs))

    return metrics


# =====================================================================
# PATCH v20260623b: Robust D4RL legacy Gym / Gym-0.26 / Gymnasium API fix
# =====================================================================
# Why this patch exists:
#   Classic D4RL locomotion envs contain d4rl.utils.wrappers.NormalizedBoxEnv,
#   whose step() originally expected the wrapped MuJoCo env to return the old
#   Gym API tuple: (obs, reward, done, info). With gym>=0.26 or API compatibility
#   wrappers, the wrapped env can return the new tuple:
#       (obs, reward, terminated, truncated, info)
#   That creates: ValueError: too many values to unpack (expected 4).
#
# This patch keeps the algorithm unchanged. It only fixes environment I/O:
#   1. monkey-patches D4RL NormalizedBoxEnv.step to accept both 4 and 5 returns;
#   2. prioritizes old gym + d4rl.qlearning_dataset for D4RL datasets;
#   3. keeps OGBench loading unchanged;
#   4. isolates eval RNG so evaluation does not perturb training randomness.


def _install_d4rl_normalizedboxenv_api_patch():
    """Patch D4RL NormalizedBoxEnv.step so it accepts both old and new Gym APIs."""
    try:
        import d4rl.utils.wrappers as d4rl_wrappers
    except Exception:
        return False

    cls = getattr(d4rl_wrappers, "NormalizedBoxEnv", None)
    if cls is None:
        return False
    if getattr(cls, "_dqifac_api_patched", False):
        return True

    def _patched_step(self, action):
        lb = self._wrapped_env.action_space.low
        ub = self._wrapped_env.action_space.high
        scaled_action = lb + (action + 1.0) * 0.5 * (ub - lb)
        scaled_action = np.clip(scaled_action, lb, ub)

        wrapped_step = self._wrapped_env.step(scaled_action)

        if isinstance(wrapped_step, tuple) and len(wrapped_step) == 5:
            next_obs, reward, terminated, truncated, info = wrapped_step
            done = bool(terminated or truncated)
            info = dict(info)
            info.setdefault("terminated", bool(terminated))
            info.setdefault("truncated", bool(truncated))
            if bool(truncated) and not bool(terminated):
                info.setdefault("TimeLimit.truncated", True)
        elif isinstance(wrapped_step, tuple) and len(wrapped_step) == 4:
            next_obs, reward, done, info = wrapped_step
            info = dict(info)
        else:
            raise RuntimeError(f"Unexpected D4RL wrapped env step return: {type(wrapped_step)}, {wrapped_step}")

        if getattr(self, "_should_normalize", False):
            next_obs = self._apply_normalize_obs(next_obs)

        reward_scale = getattr(self, "_reward_scale", 1.0)
        return next_obs, reward * reward_scale, done, info

    cls.step = _patched_step
    cls._dqifac_api_patched = True
    return True


def _make_old_gym_env_robust(env_name: str, seed: int = 0):
    """Create a D4RL env with old gym first; avoid Gymnasium unless unavoidable."""
    import gym
    import d4rl  # noqa: F401

    _install_d4rl_normalizedboxenv_api_patch()

    make_errors = []
    candidates = [
        {"disable_env_checker": True},
        {"disable_env_checker": True, "new_step_api": False},
        {"new_step_api": False},
        {},
    ]

    env = None
    for kwargs in candidates:
        try:
            env = gym.make(env_name, **kwargs)
            break
        except TypeError as e:
            make_errors.append((kwargs, repr(e)))
        except Exception as e:
            make_errors.append((kwargs, repr(e)))

    if env is None:
        raise RuntimeError(f"gym.make({env_name!r}) failed for all kwargs: {make_errors}")

    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass
    try:
        env.observation_space.seed(seed)
    except Exception:
        pass

    return env


def _standardize_d4rl_qlearning_dataset_robust(dataset, env_name: str, action_clip_eps: float = 1e-5):
    obs = np.asarray(dataset["observations"], dtype=np.float32)
    actions = np.asarray(dataset["actions"], dtype=np.float32)
    next_obs = np.asarray(dataset["next_observations"], dtype=np.float32)
    rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1)
    terminals = np.asarray(dataset.get("terminals", np.zeros_like(rewards)), dtype=np.float32).reshape(-1)
    timeouts = np.asarray(dataset.get("timeouts", np.zeros_like(rewards)), dtype=np.float32).reshape(-1)

    n = min(len(obs), len(actions), len(next_obs), len(rewards), len(terminals), len(timeouts))
    obs = obs[:n]
    actions = actions[:n]
    next_obs = next_obs[:n]
    rewards = rewards[:n]
    terminals = terminals[:n]
    timeouts = timeouts[:n]

    if "antmaze" in env_name:
        # D4RL AntMaze convention in many official implementations: sparse reward shifted by -1.
        rewards = rewards - 1.0

    # Bellman bootstrap mask. TimeLimit timeouts should not be treated as true MDP terminals.
    masks = 1.0 - terminals.astype(np.float32)
    actions = np.clip(actions, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)

    return {
        "observations": obs.astype(np.float32),
        "actions": actions.astype(np.float32),
        "next_observations": next_obs.astype(np.float32),
        "rewards": rewards.astype(np.float32),
        "terminals": terminals.astype(np.float32),
        "timeouts": timeouts.astype(np.float32),
        "masks": masks.astype(np.float32),
    }


def _d4rl_dataset_from_env(env, env_name: str, action_clip_eps: float = 1e-5) -> Dict[str, np.ndarray]:
    """Override earlier loader: use d4rl.qlearning_dataset and do not step env."""
    import d4rl
    dataset = d4rl.qlearning_dataset(env)
    if "next_observations" not in dataset:
        raise RuntimeError("d4rl.qlearning_dataset did not return next_observations.")
    return _standardize_d4rl_qlearning_dataset_robust(dataset, env_name, action_clip_eps)


def _reset_env_robust(env, seed=None):
    if seed is not None:
        try:
            out = env.reset(seed=seed)
        except TypeError:
            try:
                env.seed(seed)
            except Exception:
                pass
            out = env.reset()
    else:
        out = env.reset()
    if isinstance(out, tuple):
        return out[0], (out[1] if len(out) > 1 and isinstance(out[1], dict) else {})
    return out, {}


def _step_env_robust(env, action):
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated or truncated), bool(terminated), bool(truncated), info
    if isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        truncated = bool(isinstance(info, dict) and info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        return obs, float(reward), bool(done), terminated, truncated, info
    raise RuntimeError(f"Unexpected env.step return format: {type(out)}, {out}")


def make_env_and_datasets_torch(cfg: SupportCertificateConfig):
    """Override env loader: OGBench unchanged; D4RL uses robust old-gym path."""
    env_name = cfg.env_name
    bench = cfg.benchmark.lower()
    if bench not in ["auto", "ogbench", "d4rl"]:
        raise ValueError("benchmark must be auto, ogbench, or d4rl")

    if bench in ["auto", "ogbench"] and "singletask" in env_name:
        try:
            import ogbench
            env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
            env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            eval_env = EpisodeMonitor(eval_env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            train_dataset = _standardize_ogbench_dataset(train_dataset, cfg.action_clip_eps)
            val_dataset = _standardize_ogbench_dataset(val_dataset, cfg.action_clip_eps) if val_dataset is not None else None
            return env, eval_env, train_dataset, val_dataset, "ogbench"
        except Exception as e:
            if bench == "ogbench":
                raise
            print(f"[WARN] OGBench loading failed, trying D4RL. Reason: {repr(e)}")

    if bench in ["auto", "d4rl"]:
        try:
            os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
            env_raw = _make_old_gym_env_robust(env_name, seed=cfg.seed)
            eval_env_raw = _make_old_gym_env_robust(env_name, seed=cfg.seed + 10000)
            train_dataset = _d4rl_dataset_from_env(env_raw, env_name, cfg.action_clip_eps)
            env = EpisodeMonitor(env_raw)
            eval_env = EpisodeMonitor(eval_env_raw)
            return env, eval_env, train_dataset, None, "d4rl"
        except Exception as e_old:
            # Last-resort Gymnasium fallback. This is intentionally secondary because classic D4RL is old-gym-native.
            try:
                import gymnasium as gymnasium
                import d4rl  # noqa: F401
                _install_d4rl_normalizedboxenv_api_patch()
                env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
                eval_env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
                train_dataset = _d4rl_dataset_from_env(env_raw, env_name, cfg.action_clip_eps)
                env = EpisodeMonitor(env_raw)
                eval_env = EpisodeMonitor(eval_env_raw)
                return env, eval_env, train_dataset, None, "d4rl"
            except Exception as e_new:
                raise RuntimeError(
                    "Failed to load D4RL dataset.\n"
                    f"env_name={env_name!r}\n"
                    f"old gym+d4rl error={repr(e_old)}\n"
                    f"gymnasium fallback error={repr(e_new)}\n"
                    "Use an environment with compatible gym/d4rl/mujoco-py. This code patches D4RL NormalizedBoxEnv for gym>=0.26, "
                    "but incompatible binary MuJoCo installs can still fail before patching."
                )

    raise ValueError(f"Unsupported environment: {env_name}")


def _get_d4rl_normalized_score(env, episode_return: float) -> Optional[float]:
    candidates = [
        env,
        getattr(env, "env", None),
        getattr(getattr(env, "env", None), "env", None),
        getattr(getattr(getattr(env, "env", None), "env", None), "env", None),
        getattr(env, "unwrapped", None),
        getattr(getattr(env, "env", None), "unwrapped", None),
    ]
    for e in candidates:
        if e is None:
            continue
        if hasattr(e, "get_normalized_score"):
            try:
                return float(e.get_normalized_score(episode_return) * 100.0)
            except Exception:
                pass
    return None


@torch.no_grad()
def evaluate_agent(agent: FACAgentTorch, env, cfg: SupportCertificateConfig, episodes: int = 10) -> Dict[str, float]:
    """Robust evaluation with RNG isolation and old/new Gym API compatibility."""
    agent.eval()

    # Evaluation should not perturb the training RNG stream.
    torch_cpu_state = torch.get_rng_state()
    torch_cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np_state = np.random.get_state()
    py_state = random.getstate()

    try:
        returns, lengths, final_successes, any_successes, normalized_returns = [], [], [], [], []
        all_info_metrics = {}

        for ep in range(episodes):
            # Preserve older OGBench protocol unless explicitly using D4RL.
            if cfg.benchmark.lower() == "d4rl":
                obs, info = _reset_env_robust(env, seed=cfg.seed + 10000 + ep)
            else:
                obs, info = _reset_env_robust(env, seed=None)

            done = False
            total_return = 0.0
            length = 0
            any_success = 0.0
            final_info = {}

            max_steps = cfg.max_episode_steps
            if max_steps is None:
                max_steps = getattr(env, "_max_episode_steps", None)
                if max_steps is None and getattr(env, "spec", None) is not None:
                    max_steps = getattr(env.spec, "max_episode_steps", None)
                if max_steps is None and hasattr(env, "env") and getattr(env.env, "spec", None) is not None:
                    max_steps = getattr(env.env.spec, "max_episode_steps", None)
                if max_steps is None:
                    max_steps = 1000

            while not done and length < int(max_steps):
                action = agent.sample_actions(obs)
                action = np.clip(action, -1.0, 1.0)
                next_obs, reward, done, terminated, truncated, info = _step_env_robust(env, action.copy())

                total_return += float(reward)
                length += 1

                flat = flatten_dict(info)
                for k, v in flat.items():
                    if isinstance(v, (int, float, np.number, bool)):
                        all_info_metrics.setdefault(k, []).append(float(v))

                if "success" in flat:
                    any_success = max(any_success, float(flat["success"]))
                if "episode.success" in flat:
                    any_success = max(any_success, float(flat["episode.success"]))

                obs = next_obs
                final_info = info

            returns.append(total_return)
            lengths.append(length)

            final_flat = flatten_dict(final_info)
            if "success" in final_flat:
                final_successes.append(float(final_flat["success"]))
            elif "episode.success" in final_flat:
                final_successes.append(float(final_flat["episode.success"]))
            else:
                final_successes.append(any_success)
            any_successes.append(any_success)

            norm = _get_d4rl_normalized_score(env, total_return)
            if norm is not None:
                normalized_returns.append(norm)
            elif "episode" in final_info and isinstance(final_info["episode"], dict) and "normalized_return" in final_info["episode"]:
                normalized_returns.append(float(final_info["episode"]["normalized_return"]))

        metrics = {
            "evaluation/return_mean": float(np.mean(returns)),
            "evaluation/return_std": float(np.std(returns)),
            "evaluation/length_mean": float(np.mean(lengths)),
            "evaluation/success": float(np.mean(final_successes)),
            "evaluation/any_success": float(np.mean(any_successes)),
        }

        if len(normalized_returns) > 0:
            metrics["evaluation/episode.normalized_return"] = float(np.mean(normalized_returns))

        if "singletask" in cfg.env_name:
            metrics["record/offline_score"] = metrics["evaluation/success"] * 100.0
        elif "evaluation/episode.normalized_return" in metrics:
            metrics["record/offline_score"] = metrics["evaluation/episode.normalized_return"]
        else:
            metrics["record/offline_score"] = metrics["evaluation/return_mean"]

        for k, vs in all_info_metrics.items():
            if k not in metrics and len(vs) > 0:
                metrics[f"info/{k}"] = float(np.mean(vs))

        return metrics

    finally:
        torch.set_rng_state(torch_cpu_state)
        if torch_cuda_state is not None:
            torch.cuda.set_rng_state_all(torch_cuda_state)
        np.random.set_state(np_state)
        random.setstate(py_state)


# ================================================================
# FAC official hyperparameter alignment patch v20260624
# ================================================================
# This patch aligns DQF-SCG / DQF-v1 with the official FAC experimental setup.
# It does not change the algorithmic idea of DQF. It only ensures:
#   - D4RL uses FAC Table 7/8 hyperparameters (q_agg='min', epoch_flow_proxy=125 for MuJoCo, alpha/lambda table);
#   - OGBench uses FAC Table 8 hyperparameters when the environment pattern is recognized;
#   - DQI quality regularization is rescaled on D4RL relative to official FAC actor regularization.

_FAC_OFFICIAL_ALPHA_LAMBDA = {
    # D4RL MuJoCo domain: (critic penalization alpha, actor regularization lambda)
    "halfcheetah-medium-v2": (0.05, 0.0003),
    "hopper-medium-v2": (5.0, 0.1),
    "walker2d-medium-v2": (5.0, 0.03),
    "halfcheetah-medium-replay-v2": (0.05, 0.0003),
    "hopper-medium-replay-v2": (5.0, 0.1),
    "walker2d-medium-replay-v2": (5.0, 0.1),
    "halfcheetah-medium-expert-v2": (0.5, 0.003),
    "hopper-medium-expert-v2": (5.0, 0.3),
    "walker2d-medium-expert-v2": (5.0, 0.03),
    # D4RL AntMaze domain
    "antmaze-umaze-v2": (1.0, 0.1),
    "antmaze-umaze-diverse-v2": (1.0, 0.1),
    "antmaze-medium-play-v2": (0.5, 0.03),
    "antmaze-medium-diverse-v2": (5.0, 0.1),
    "antmaze-large-play-v2": (5.0, 0.03),
    "antmaze-large-diverse-v2": (1.0, 0.03),
    # D4RL Adroit domain
    "pen-human-v1": (10.0, 0.3),
    "pen-cloned-v1": (1.0, 0.1),
    "door-human-v1": (1.0, 3.0),
    "door-cloned-v1": (5.0, 10.0),
    "hammer-human-v1": (0.5, 0.03),
    "hammer-cloned-v1": (0.5, 1.0),
    "relocate-human-v1": (5.0, 10.0),
    "relocate-cloned-v1": (5.0, 10.0),
}


def _infer_ogbench_fac_alpha_lambda(env_name: str):
    name = env_name
    if "antmaze-large-navigate" in name:
        return 0.5, 0.1
    if "antmaze-giant-navigate" in name:
        return 1.0, 0.1
    if "humanoidmaze-medium-navigate" in name:
        return 0.5, 0.3
    if "humanoidmaze-large-navigate" in name:
        return 0.5, 0.1
    if "antsoccer-arena-navigate" in name:
        return 1.0, 0.1
    if "cube-single-play" in name or "visual-cube-single-play" in name:
        return 0.5, 10.0
    if "cube-double-play" in name or "visual-cube-double-play" in name:
        return 1.0, 1.0
    if "scene-play" in name or "visual-scene-play" in name:
        return 1.0, 1.0
    if "puzzle-3x3-play" in name or "visual-puzzle-3x3-play" in name:
        return 1.0, 1.0
    if "puzzle-4x4-play" in name or "visual-puzzle-4x4-play" in name:
        return 5.0, 0.3
    return None


def _is_d4rl_mujoco_env(env_name: str) -> bool:
    return any(x in env_name for x in ["halfcheetah", "hopper", "walker2d"])


def _is_d4rl_antmaze_env(env_name: str) -> bool:
    return "antmaze" in env_name


def _is_d4rl_adroit_env(env_name: str) -> bool:
    return any(x in env_name for x in ["pen-", "door-", "hammer-", "relocate-"])


def apply_fac_official_alignment(cfg: DQFConfig, verbose: bool = True) -> DQFConfig:
    """Mutate config to official FAC-aligned hyperparameters.

    Official FAC uses:
      - 1M gradient steps by default;
      - 256 minibatch;
      - [512,512,512,512] MLPs, GELU, critic LayerNorm;
      - tau=0.005, discount=0.995, flow_steps=10;
      - D4RL MuJoCo flow proxy epochs=125;
      - clipped double Q aggregation Min for D4RL by default;
      - alpha/lambda values from FAC Table 8.

    DQF-specific rule:
      - OGBench cube keeps the empirically validated dqi_actor_quality_lambda, default 0.25.
      - D4RL rescales DQI quality regularization relative to official FAC actor lambda by default:
        dqi_actor_quality_lambda = fac_lambda * dqi_lambda_ratio.
    """
    if not getattr(cfg, "fac_official_auto_preset", True):
        if verbose:
            print("[FAC official preset] disabled; using user config as-is.")
        return cfg

    env_name = cfg.env_name
    bench = str(cfg.benchmark).lower()
    # Explicit benchmark choices override legacy name heuristics. Both
    # D4RL and OGBench contain environments with "antmaze" in their names.
    is_probably_ogbench = bench == "ogbench" or (bench == "auto" and "singletask" in env_name)
    is_probably_d4rl = bench == "d4rl" or (
        bench == "auto" and not is_probably_ogbench
        and (env_name in _FAC_OFFICIAL_ALPHA_LAMBDA or _is_d4rl_mujoco_env(env_name)
             or _is_d4rl_antmaze_env(env_name) or _is_d4rl_adroit_env(env_name))
    )

    # Universal official FAC defaults.
    cfg.batch_size = 256
    cfg.lr = 3e-4
    cfg.lr_bc = 3e-4
    cfg.tau = 0.005
    cfg.discount = 0.995
    cfg.flow_steps = 10
    cfg.normalize_q_loss = True
    cfg.distil_loss = True
    cfg.actor_hidden_dims = (512, 512, 512, 512)
    cfg.value_hidden_dims = (512, 512, 512, 512)
    cfg.bc_hidden_dims = (512, 512, 512, 512)
    cfg.actor_layer_norm = False
    cfg.value_layer_norm = True
    cfg.bc_layer_norm = False
    cfg.num_critics = 2
    cfg.fac_threshold = "batch_adaptive"
    cfg.weight_type = "linear"
    cfg.logp_method = "exact"

    if cfg.offline_steps < 1_000_000:
        # Keep smoke-test values if user deliberately set very small steps? No: official alignment means full default.
        # Users can manually override after constructing cfg if they want a smoke test.
        pass

    if is_probably_d4rl:
        cfg.benchmark = "d4rl"
        cfg.q_agg = "min"
        if getattr(cfg, 'official_eval_episodes', False) and not getattr(cfg, 'keep_user_eval_settings', True):
            cfg.eval_episodes = 25
        if _is_d4rl_mujoco_env(env_name):
            cfg.epoch_flow_proxy = 125
        else:
            cfg.epoch_flow_proxy = 250
        if _is_d4rl_adroit_env(env_name):
            cfg.logp_method = "hutch-rade"
            cfg.logp_hutch_probes = 8
        if _is_d4rl_antmaze_env(env_name):
            cfg.fac_threshold = "dataset_wide_constant"

        if env_name in _FAC_OFFICIAL_ALPHA_LAMBDA:
            cfg.fac_alpha, cfg.fac_lambda = _FAC_OFFICIAL_ALPHA_LAMBDA[env_name]
        else:
            if verbose:
                print(f"[WARN] No exact FAC Table-8 alpha/lambda preset for {env_name}; keeping user alpha/lambda.")

        if getattr(cfg, "dqi_use_quality_flow", True) and getattr(cfg, "dqi_auto_scale_by_fac_lambda", True) and not getattr(cfg, "dqi_keep_user_lambda", False):
            cfg.dqi_actor_quality_lambda = float(cfg.fac_lambda) * float(getattr(cfg, "dqi_lambda_ratio", 0.5))

    elif is_probably_ogbench:
        cfg.benchmark = "ogbench"
        cfg.q_agg = "mean"
        if getattr(cfg, 'official_eval_episodes', False) and not getattr(cfg, 'keep_user_eval_settings', True):
            cfg.eval_episodes = max(int(cfg.eval_episodes), 50)
        preset = _infer_ogbench_fac_alpha_lambda(env_name)
        if preset is not None:
            cfg.fac_alpha, cfg.fac_lambda = preset
        if any(x in env_name for x in ["antmaze", "antsoccer"]):
            cfg.fac_threshold = "dataset_wide_constant"
            cfg.q_agg = "min" if "antmaze" in env_name else cfg.q_agg
        if "visual" in env_name:
            cfg.epoch_flow_proxy = 125
            if cfg.offline_steps > 500_000:
                cfg.offline_steps = 500_000
        # Keep validated OGBench DQI lambda unless user explicitly changed it.

    if verbose:
        print(
            "[FAC official preset] "
            f"benchmark={cfg.benchmark}, env={cfg.env_name}, "
            f"alpha={cfg.fac_alpha}, lambda={cfg.fac_lambda}, q_agg={cfg.q_agg}, "
            f"epoch_flow_proxy={cfg.epoch_flow_proxy}, eval_interval={cfg.eval_interval}, eval_episodes={cfg.eval_episodes}, "
            f"threshold={cfg.fac_threshold}, logp_method={cfg.logp_method}, "
            f"DQI_lambda={getattr(cfg, 'dqi_actor_quality_lambda', None)}"
        )
    return cfg



def configure_support_only(cfg: DQFConfig) -> DQFConfig:
    """Support-only baseline: same flow-density support certificate and critic,
    but no DQI quality flow. This is the clean codebase equivalent of the
    support-certified flow actor-critic backbone.
    """
    cfg.dqi_use_quality_flow = False
    cfg.dqi_quality_flow_lambda = 0.0
    cfg.dqi_actor_quality_lambda = 0.0
    cfg.dqi_replay_rho = 0.0
    cfg.dqf_gate_type = "none"
    cfg.dqi_weight_mode = "uniform"
    cfg.dqi_qac_enable = False
    cfg.dqi_arm_enable = False
    cfg.dqi_lrc_enable = False
    cfg.dqi_ess_calibrate = False
    cfg.algo_name = "DQF-SupportOnly-FlowDensitySupportCertificate-OfficialAligned"
    return cfg


def _dqf_algo_name_from_mode(cfg: DQFConfig) -> str:
    """Return a run-name-safe algorithm label for clean DQF-v1 experiments."""
    mode = str(getattr(cfg, "dqi_weight_mode", "full")).lower()
    if mode == "full":
        return "DQF-v1-DataQualityGuidedDualFlow-OfficialAligned"
    if mode == "uniform":
        return "DQF-UniformDualFlow-OfficialAligned"
    if mode == "shuffled":
        return "DQF-ShuffledDQIDualFlow-OfficialAligned"
    if mode == "return_only":
        return "DQF-ReturnOnlyQualityDualFlow-OfficialAligned"
    safe_mode = safe_env_name(mode)
    return f"DQF-{safe_mode}-DataQualityGuidedDualFlow-OfficialAligned"


def configure_dqf(cfg: DQFConfig, dqi_ratio: float = None, keep_user_lambda: bool = None) -> DQFConfig:
    """Clean DQF-v1 configuration.

    It preserves the support flow and flow-density support certificate, and uses
    a DQI-weighted quality flow only for policy extraction. Evaluation settings
    are controlled only by user fields `eval_interval` and `eval_episodes`.
    """
    cfg.dqi_use_quality_flow = True
    cfg.dqi_quality_flow_lambda = 1.0
    cfg.dqi_replay_rho = 0.0
    cfg.dqf_gate_type = "none"
    cfg.dqf_disagreement_gate = False
    cfg.dqi_qac_enable = False
    cfg.dqi_arm_enable = False
    cfg.dqi_lrc_enable = False
    cfg.dqi_ess_calibrate = False
    if dqi_ratio is not None:
        cfg.dqi_lambda_ratio = float(dqi_ratio)
    if keep_user_lambda is not None:
        cfg.dqi_keep_user_lambda = bool(keep_user_lambda)
    cfg.algo_name = _dqf_algo_name_from_mode(cfg)
    return cfg


def configure_drdqf(cfg: DQFConfig, dqi_ratio: float = None, keep_user_lambda: bool = None) -> DQFConfig:
    """DR-DQF: Density-Ratio Safe DQI Gate on top of DQF-v1.

    Keeps the original DQF-v1 OfficialAligned critic/Bellman update and support
    flow intact. Only actor extraction changes: quality-flow influence is gated by
    density-ratio DQI evidence minus support-disagreement risk.
    """
    cfg = configure_dqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    cfg.dqf_gate_type = "density_ratio_dqi"
    cfg.dqf_disagreement_gate = False
    cfg.dqi_qac_enable = False
    cfg.dqi_arm_enable = False
    cfg.dqi_lrc_enable = False
    cfg.dqi_ess_calibrate = False
    cfg.algo_name = "DR-DQF-DensityRatioSafeDQIGate-OfficialAligned"
    return cfg


def configure_algorithm_variant(
    cfg: DQFConfig,
    variant: str = "v1",
    dqi_ratio: float = None,
    keep_user_lambda: bool = None,
) -> DQFConfig:
    """Legacy low-level preset helper; paper comparisons use sadfl.experiments.

    The SADFL manuscript runner does not use the legacy uniform or shuffled
    variants below: these disable the gate by construction.

    Supported variants:
        "support_only" / "fac" -> support-flow baseline with no DQI quality flow.
        "v1" / "dqf"           -> DQF-v1: full DQI quality flow.
        "uniform"              -> dual-flow capacity control, uniform quality weights.
        "shuffled"             -> DQI scores randomly permuted, tests DQI causal ordering.
        "return_only"          -> DQI ablation using only return-to-go quality.
        "drdqf" / "safe_gate" -> DR-DQF density-ratio safe DQI gate.

    Intentionally excluded from clean main code: DG, SCG, ESS, LRC, ARM, QAC.
    Those were negative/unstable research variants and should remain appendix-only.
    """
    v = str(variant).lower().strip()
    aliases = {
        "fac": "support_only", "pure_fac": "support_only", "support": "support_only",
        "support-only": "support_only", "support_only": "support_only", "baseline": "support_only",
        "dqf": "v1", "dqf_v1": "v1", "full": "v1", "main": "v1", "v1": "v1",
        "uniform": "uniform", "uniform_dual": "uniform", "uniform-dual": "uniform",
        "shuffled": "shuffled", "shuffle": "shuffled", "shuffled_dqi": "shuffled",
        "return_only": "return_only", "return-only": "return_only", "rtg": "return_only",
        "drdqf": "drdqf", "dr-dqf": "drdqf", "dr_dqf": "drdqf", "density_ratio": "drdqf",
        "density_ratio_dqi": "drdqf", "safe_gate": "drdqf", "drsafe": "drdqf",
    }
    v = aliases.get(v, v)
    if v == "support_only":
        return configure_support_only(cfg)
    if v == "v1":
        cfg.dqi_weight_mode = "full"
        return configure_dqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    if v == "uniform":
        cfg.dqi_weight_mode = "uniform"
        return configure_dqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    if v == "shuffled":
        cfg.dqi_weight_mode = "shuffled"
        return configure_dqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    if v == "return_only":
        cfg.dqi_weight_mode = "return_only"
        return configure_dqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    if v == "drdqf":
        cfg.dqi_weight_mode = "full"
        return configure_drdqf(cfg, dqi_ratio=dqi_ratio, keep_user_lambda=keep_user_lambda)
    raise ValueError("Unknown variant=%r. Expected one of: support_only, v1, drdqf, uniform, shuffled, return_only." % (variant,))


# =====================================================================
# PATCH v20260624c: Universal old-gym D4RL/OGBench environment compatibility
# =====================================================================
# This patch intentionally changes ONLY environment creation/evaluation IO.
# It keeps FAC/DQF losses, replay buffer semantics, critic target, and actor loss unchanged.
# Main fixes:
#   1) D4RL AntMaze/Maze2D with gym>=0.26 can fail at gym.make because Gym's MujocoEnv
#      requires observation_space. We patch Gym MujocoEnv to accept legacy D4RL's 2-arg init.
#   2) For D4RL AntMaze we force gym.envs.mujoco.mujoco_env.MujocoEnv to use MuJocoPyEnv
#      when available, matching D4RL's mujoco-py based Ant implementation.
#   3) D4RL NormalizedBoxEnv.step accepts both old 4-tuple and new 5-tuple APIs.
#   4) Evaluation RNG is isolated so eval does not perturb training randomness.

import sys as _sys
import inspect as _inspect


def _install_gym_mujoco_legacy_d4rl_patch(verbose: bool = True):
    """Patch Gym>=0.26 MujocoEnv API so legacy D4RL AntMaze can be constructed.

    D4RL AntEnv calls `mujoco_env.MujocoEnv.__init__(self, file_path, frame_skip)`.
    Gym>=0.26 requires a third `observation_space` argument. This patch supplies a
    temporary Box and then corrects observation_space after model initialization.
    When MuJocoPyEnv is available, we alias MujocoEnv to MuJocoPyEnv before D4RL
    imports AntMaze, because D4RL Ant uses mujoco_py-style `self.sim` internally.
    """
    try:
        import numpy as _np
        import gym as _gym
        from gym import spaces as _spaces
        from gym.envs.mujoco import mujoco_env as _mujoco_env
    except Exception as e:
        if verbose:
            print(f"[D4RL gym patch] skipped: {repr(e)}")
        return False

    # Prefer MuJocoPyEnv for legacy D4RL if available.
    try:
        if hasattr(_mujoco_env, "MuJocoPyEnv"):
            _mujoco_env.MujocoEnv = _mujoco_env.MuJocoPyEnv
    except Exception:
        pass

    patched_any = False

    def _patch_class(cls, cls_name):
        nonlocal patched_any
        if cls is None or getattr(cls, "_dqifac_legacy_obs_space_patch", False):
            return
        orig_init = cls.__init__
        try:
            sig = _inspect.signature(orig_init)
            needs_observation_space = "observation_space" in sig.parameters
        except Exception:
            needs_observation_space = True
        if not needs_observation_space:
            return

        def patched_init(self, model_path, frame_skip, observation_space=None, *args, **kwargs):
            if observation_space is None:
                observation_space = _spaces.Box(
                    low=-_np.inf,
                    high=_np.inf,
                    shape=(1,),
                    dtype=_np.float64,
                )
            orig_init(self, model_path, frame_skip, observation_space, *args, **kwargs)
            # Correct the dummy observation space when subclass exposes _get_obs.
            try:
                obs = self._get_obs()
                obs_arr = _np.asarray(obs)
                self.observation_space = _spaces.Box(
                    low=-_np.inf,
                    high=_np.inf,
                    shape=obs_arr.shape,
                    dtype=obs_arr.dtype if obs_arr.dtype != _np.dtype("O") else _np.float64,
                )
            except Exception:
                pass

        cls.__init__ = patched_init
        cls._dqifac_legacy_obs_space_patch = True
        patched_any = True
        if verbose:
            print(f"[D4RL gym patch] patched gym.envs.mujoco.mujoco_env.{cls_name}.__init__")

    _patch_class(getattr(_mujoco_env, "MujocoEnv", None), "MujocoEnv")
    _patch_class(getattr(_mujoco_env, "MuJocoPyEnv", None), "MuJocoPyEnv")
    return patched_any


def _install_d4rl_normalizedboxenv_api_patch(verbose: bool = False):
    """Patch D4RL NormalizedBoxEnv.step to accept old/new Gym APIs.

    This overrides previous versions with a stricter API-stable implementation.
    """
    try:
        import numpy as _np
        from d4rl.utils import wrappers as _d4rl_wrappers
    except Exception as e:
        if verbose:
            print(f"[D4RL NormalizedBoxEnv patch] skipped: {repr(e)}")
        return False

    cls = getattr(_d4rl_wrappers, "NormalizedBoxEnv", None)
    if cls is None:
        return False
    if getattr(cls, "_dqifac_api_stable_patch", False):
        return True

    def _patched_step(self, action):
        lb = self._wrapped_env.action_space.low
        ub = self._wrapped_env.action_space.high
        scaled_action = lb + (action + 1.0) * 0.5 * (ub - lb)
        scaled_action = _np.clip(scaled_action, lb, ub)

        wrapped_step = self._wrapped_env.step(scaled_action)
        if isinstance(wrapped_step, tuple) and len(wrapped_step) == 5:
            next_obs, reward, terminated, truncated, info = wrapped_step
            done = bool(terminated or truncated)
            if isinstance(info, dict):
                info = dict(info)
                if truncated and not terminated:
                    info.setdefault("TimeLimit.truncated", True)
        elif isinstance(wrapped_step, tuple) and len(wrapped_step) == 4:
            next_obs, reward, done, info = wrapped_step
        else:
            raise RuntimeError(f"Unexpected wrapped env step return: {type(wrapped_step)}, {wrapped_step}")

        if getattr(self, "_should_normalize", False):
            next_obs = self._apply_normalize_obs(next_obs)

        return next_obs, reward * self._reward_scale, done, info

    cls.step = _patched_step
    cls._dqifac_api_stable_patch = True
    if verbose:
        print("[D4RL NormalizedBoxEnv patch] installed")
    return True


def _make_old_gym_env_robust(env_name: str, seed: int = 0, verbose: bool = False):
    """Create a D4RL env using old Gym path with D4RL compatibility patches."""
    os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

    # Important: patch Gym MujocoEnv before importing d4rl AntMaze modules.
    _install_gym_mujoco_legacy_d4rl_patch(verbose=verbose)

    import gym
    try:
        gym.logger.set_level(40)
    except Exception:
        pass

    # Import d4rl after Gym patch so AntMaze sees patched MujocoEnv.
    import d4rl  # noqa: F401
    _install_d4rl_normalizedboxenv_api_patch(verbose=verbose)

    make_errors = []
    make_kwargs_list = [
        {"disable_env_checker": True},
        {"new_step_api": False},
        {"disable_env_checker": True, "new_step_api": False},
        {},
    ]
    env = None
    for kwargs in make_kwargs_list:
        try:
            env = gym.make(env_name, **kwargs)
            break
        except TypeError as e:
            make_errors.append((kwargs, repr(e)))
        except Exception as e:
            make_errors.append((kwargs, repr(e)))

    if env is None:
        raise RuntimeError(f"gym.make({env_name!r}) failed for all kwargs after D4RL patches: {make_errors}")

    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass
    try:
        env.observation_space.seed(seed)
    except Exception:
        pass
    return env


def _standardize_d4rl_qlearning_dataset_robust(dataset, env_name: str, action_clip_eps: float = 1e-5):
    """Standardize d4rl.qlearning_dataset output for MuJoCo/AntMaze/Adroit.

    This does not step the env. It only consumes arrays from D4RL.
    """
    obs = np.asarray(dataset["observations"], dtype=np.float32)
    actions = np.asarray(dataset["actions"], dtype=np.float32)
    next_obs = np.asarray(dataset["next_observations"], dtype=np.float32)
    rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1)
    terminals = np.asarray(dataset.get("terminals", np.zeros_like(rewards)), dtype=np.float32).reshape(-1)
    timeouts = np.asarray(dataset.get("timeouts", np.zeros_like(rewards)), dtype=np.float32).reshape(-1)

    n = min(len(obs), len(actions), len(next_obs), len(rewards), len(terminals), len(timeouts))
    obs, actions, next_obs, rewards, terminals, timeouts = obs[:n], actions[:n], next_obs[:n], rewards[:n], terminals[:n], timeouts[:n]

    if "antmaze" in env_name.lower():
        # Common D4RL AntMaze offline-RL convention used by many algorithms.
        rewards = rewards - 1.0

    masks = 1.0 - terminals.astype(np.float32)
    actions = np.clip(actions, -1.0 + action_clip_eps, 1.0 - action_clip_eps).astype(np.float32)
    return {
        "observations": obs.astype(np.float32),
        "actions": actions.astype(np.float32),
        "next_observations": next_obs.astype(np.float32),
        "rewards": rewards.astype(np.float32),
        "terminals": terminals.astype(np.float32),
        "timeouts": timeouts.astype(np.float32),
        "masks": masks.astype(np.float32),
    }


def _d4rl_dataset_from_env(
    env, env_name: str, action_clip_eps: float = 1e-5,
    boundary_mode: str = "strict_raw",
):
    """Load historical Q-learning transitions, retaining independent DQI boundaries.

    We do NOT mark timeouts as Bellman terminations. Raw get_dataset() arrays
    supply the episode information discarded by qlearning_dataset() by default.
    Strict mode checks raw-to-Q-learning row alignment before trusting it.
    """
    import d4rl
    from .d4rl_boundaries import get_qlearning_episode_ends

    dataset = d4rl.qlearning_dataset(env)
    if "next_observations" not in dataset:
        raise RuntimeError("D4RL qlearning_dataset did not return next_observations")

    raw = None
    horizon = None
    if boundary_mode == "strict_raw":
        # Gym TimeLimit and wrapped D4RL environments expose attributes at
        # different nesting levels. Try both the direct and unwrapped dataset.
        from .d4rl_boundaries import get_d4rl_max_episode_steps, get_d4rl_raw_dataset
        raw = get_d4rl_raw_dataset(env)
        horizon = get_d4rl_max_episode_steps(env)
    ends, source = get_qlearning_episode_ends(
        dataset, raw, mode=boundary_mode, max_episode_steps=horizon
    )
    data = _standardize_d4rl_qlearning_dataset_robust(dataset, env_name, action_clip_eps)
    data["episode_end"] = ends
    data["boundary_source_code"] = np.full(
        (len(ends),), {"raw_aligned": 2, "horizon_aligned": 2,
                      "inferred_approximate": 1,
                      "legacy_terminal_only": 0, "not_required": -1}[source], dtype=np.float32
    )
    return data


def _reset_env_robust(env, seed=None):
    if seed is not None:
        try:
            out = env.reset(seed=seed)
        except TypeError:
            try:
                env.seed(seed)
            except Exception:
                pass
            out = env.reset()
    else:
        out = env.reset()
    if isinstance(out, tuple):
        return out[0], (out[1] if len(out) > 1 and isinstance(out[1], dict) else {})
    return out, {}


def _step_env_robust(env, action):
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated or truncated), bool(terminated), bool(truncated), info
    if isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        truncated = bool(isinstance(info, dict) and info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        return obs, float(reward), bool(done), terminated, truncated, info
    raise RuntimeError(f"Unexpected env.step return format: {type(out)}, {out}")


def make_env_and_datasets_torch(cfg: SupportCertificateConfig):
    """Final override: one loader for OGBench and all D4RL domains in the same notebook.

    OGBench path is unchanged. D4RL path uses old Gym + D4RL with compatibility
    patches for MuJoCo locomotion, AntMaze, Maze2D, Adroit, and Kitchen as far as
    the installed local packages support them.
    """
    env_name = cfg.env_name
    bench = cfg.benchmark.lower()
    if bench not in ["auto", "ogbench", "d4rl"]:
        raise ValueError("benchmark must be auto, ogbench, or d4rl")

    if bench in ["auto", "ogbench"] and "singletask" in env_name:
        try:
            import ogbench
            env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
            env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            eval_env = EpisodeMonitor(eval_env, filter_regexes=[".*privileged.*", ".*proprio.*"])
            train_dataset = _standardize_ogbench_dataset(train_dataset, cfg.action_clip_eps)
            val_dataset = _standardize_ogbench_dataset(val_dataset, cfg.action_clip_eps) if val_dataset is not None else None
            return env, eval_env, train_dataset, val_dataset, "ogbench"
        except Exception as e:
            if bench == "ogbench":
                raise
            print(f"[WARN] OGBench loading failed, trying D4RL. Reason: {repr(e)}")

    if bench in ["auto", "d4rl"]:
        try:
            env_raw = _make_old_gym_env_robust(env_name, seed=cfg.seed, verbose=True)
            eval_env_raw = _make_old_gym_env_robust(env_name, seed=cfg.seed + 10000, verbose=False)
            train_dataset = _d4rl_dataset_from_env(
                env_raw, env_name, cfg.action_clip_eps,
                boundary_mode=(getattr(cfg, "d4rl_boundary_mode", "strict_raw")
                               if getattr(cfg, "dqi_use_quality_flow", True)
                               else "not_required"),
            )
            env = EpisodeMonitor(env_raw)
            eval_env = EpisodeMonitor(eval_env_raw)
            return env, eval_env, train_dataset, None, "d4rl"
        except Exception as e_old:
            # Optional fallback only if user installed shimmy. This is not required for old-gym-native use.
            try:
                import gymnasium as gymnasium
                import d4rl  # noqa: F401
                _install_d4rl_normalizedboxenv_api_patch(verbose=True)
                env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
                eval_env_raw = gymnasium.make("GymV21Environment-v0", env_id=env_name)
                train_dataset = _d4rl_dataset_from_env(
                    env_raw, env_name, cfg.action_clip_eps,
                    boundary_mode=(getattr(cfg, "d4rl_boundary_mode", "strict_raw")
                                   if getattr(cfg, "dqi_use_quality_flow", True)
                                   else "not_required"),
                )
                env = EpisodeMonitor(env_raw)
                eval_env = EpisodeMonitor(eval_env_raw)
                return env, eval_env, train_dataset, None, "d4rl"
            except Exception as e_new:
                raise RuntimeError(
                    "Failed to load D4RL dataset after universal compatibility patches.\n"
                    f"env_name={env_name!r}\n"
                    f"old gym+d4rl patched error={repr(e_old)}\n"
                    f"gymnasium fallback error={repr(e_new)}\n\n"
                    "This is not a replay-buffer error: failure happened before dataset construction. "
                    "Check whether local d4rl/gym/mujoco-py packages can run: `import gym, d4rl; gym.make(env_name)`."
                )

    raise ValueError(f"Unsupported environment: {env_name}")


def _get_d4rl_normalized_score(env, episode_return: float):
    candidates = [
        env,
        getattr(env, "env", None),
        getattr(getattr(env, "env", None), "env", None),
        getattr(getattr(getattr(env, "env", None), "env", None), "env", None),
        getattr(env, "unwrapped", None),
        getattr(getattr(env, "env", None), "unwrapped", None),
    ]
    for e in candidates:
        if e is None:
            continue
        if hasattr(e, "get_normalized_score"):
            try:
                return float(e.get_normalized_score(episode_return) * 100.0)
            except Exception:
                pass
    return None


@torch.no_grad()
def evaluate_agent(agent: DQFAgent, env, cfg: SupportCertificateConfig, episodes: int = 50) -> Dict[str, float]:
    """Final override: robust eval with RNG isolation and old/new API support."""
    # Save RNG states so evaluation does not perturb training RNG stream.
    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    try:
        device = torch.device(cfg.device)
        returns, lengths, final_successes, any_successes, normalized_returns = [], [], [], [], []
        all_info_metrics = {}
        ogbench = str(cfg.benchmark).lower() == "ogbench"
        if episodes <= 0:
            raise ValueError("Evaluation requires at least one episode")

        for ep in range(episodes):
            # Preserve old OGBench behavior: do not forcibly seed each reset.
            # For D4RL, seeding eval resets is useful and matches deterministic evaluation practice.
            seed = cfg.seed + 10000 + ep if str(cfg.benchmark).lower() == "d4rl" else None
            obs, _ = _reset_env_robust(env, seed=seed)
            ep_ret = 0.0
            ep_len = 0
            done = False
            final_success = 0.0
            any_success = 0.0
            max_steps = cfg.max_episode_steps or getattr(env, "_max_episode_steps", None) or getattr(getattr(env, "spec", None), "max_episode_steps", None) or 1000

            while not done and ep_len < int(max_steps):
                action = agent.sample_actions(np.asarray(obs, dtype=np.float32))
                action = np.clip(action, -1.0, 1.0)
                next_obs, reward, done, terminated, truncated, info = _step_env_robust(env, action.copy())
                if not np.isfinite(float(reward)):
                    raise ValueError("Non-finite evaluation reward")
                ep_ret += float(reward)
                ep_len += 1
                if isinstance(info, dict):
                    for key, val in info.items():
                        if isinstance(val, (int, float, np.number, bool)):
                            all_info_metrics.setdefault(str(key), []).append(float(val))
                    if ogbench:
                        # OGBench's official single-task terminal indicator is info["success"].
                        if "success" in info:
                            value = info["success"]
                            if not isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)) or value not in (0, 1):
                                raise ValueError("OGBench success must be a binary numeric or boolean flag")
                            final_success = float(value)
                            any_success = max(any_success, final_success)
                    else:
                        for key in ["success", "is_success", "goal_achieved", "solved"]:
                            if key in info:
                                try:
                                    final_success = float(info[key])
                                    any_success = max(any_success, final_success)
                                except Exception:
                                    pass
                        if "episode" in info and isinstance(info["episode"], dict):
                            for key in ["success", "is_success"]:
                                if key in info["episode"]:
                                    try:
                                        final_success = float(info["episode"][key])
                                        any_success = max(any_success, final_success)
                                    except Exception:
                                        pass
                obs = next_obs

            if ogbench and (not done or not isinstance(info, dict) or "success" not in info):
                raise ValueError("OGBench evaluation requires a completed episode with terminal success")
            if not np.isfinite(ep_ret):
                raise ValueError("Non-finite evaluation episode return")
            returns.append(ep_ret)
            lengths.append(ep_len)
            final_successes.append(final_success)
            any_successes.append(any_success)
            if str(cfg.benchmark).lower() == "d4rl":
                norm = _get_d4rl_normalized_score(env, ep_ret)
                if norm is not None and np.isfinite(norm):
                    normalized_returns.append(norm)

        metrics = {
            "evaluation/return_mean": float(np.mean(returns)),
            "evaluation/return_std": float(np.std(returns)),
            "evaluation/length_mean": float(np.mean(lengths)),
            "evaluation/success": float(np.mean(final_successes)),
            "evaluation/any_success": float(np.mean(any_successes)),
        }
        # A subset of normalized episodes is not the requested evaluation.
        if episodes > 0 and len(normalized_returns) == episodes:
            metrics["evaluation/episode.normalized_return"] = float(np.mean(normalized_returns))

        if "singletask" in cfg.env_name:
            metrics["record/offline_score"] = metrics["evaluation/success"] * 100.0
        elif "evaluation/episode.normalized_return" in metrics:
            metrics["record/offline_score"] = metrics["evaluation/episode.normalized_return"]
        else:
            metrics["record/offline_score"] = metrics["evaluation/return_mean"]

        for k, vs in all_info_metrics.items():
            if k not in metrics and len(vs) > 0:
                metrics[f"info/{k}"] = float(np.mean(vs))
        return metrics
    finally:
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)


# =====================================================================
# PATCH v20260624e: stronger D4RL AntMaze/Maze2D legacy Gym compatibility
# =====================================================================
# This patch is intentionally appended after previous loader definitions and
# overrides only the environment construction layer. FAC/DQI losses are unchanged.
# It fixes a common Gym>=0.26 vs legacy D4RL AntMaze failure where Gym's
# BaseMujocoEnv asserts metadata/render_fps or requires observation_space.

import os as _os
import inspect as _inspect


def _install_gym_mujoco_legacy_d4rl_patch(verbose: bool = True):
    """Patch Gym>=0.26 MuJoCo classes so legacy D4RL AntMaze/Maze2D can be built.

    Legacy D4RL AntEnv calls:
        mujoco_env.MujocoEnv.__init__(self, file_path, frame_skip)
    but Gym>=0.26 expects:
        MujocoEnv.__init__(model_path, frame_skip, observation_space, ...)
    and BaseMujocoEnv asserts metadata fields that legacy D4RL subclasses do not set.

    This patch:
      1) patches BaseMujocoEnv.__init__ to remove render metadata assertions;
      2) supplies a temporary observation_space when missing;
      3) infers observation_space from _get_obs() after simulation init;
      4) provides old-style seed() and reset() behavior compatible with D4RL wrappers;
      5) aliases MujocoEnv to MuJocoPyEnv when available, because D4RL Ant uses self.sim.
    """
    try:
        import numpy as _np
        import gym as _gym
        from gym import spaces as _spaces
        from gym.envs.mujoco import mujoco_env as _mujoco_env
    except Exception as e:
        if verbose:
            print(f"[D4RL gym patch v20260624e] skipped: {repr(e)}")
        return False

    patched_any = False

    # ------------------------------------------------------------------
    # Patch BaseMujocoEnv.__init__ to remove Gym>=0.26 metadata assertions.
    # ------------------------------------------------------------------
    BaseCls = getattr(_mujoco_env, "BaseMujocoEnv", None)
    if BaseCls is not None and not getattr(BaseCls, "_dqifac_no_assert_base_patch", False):
        def _patched_base_init(
            self,
            model_path,
            frame_skip,
            observation_space,
            render_mode=None,
            width=getattr(_mujoco_env, "DEFAULT_SIZE", 480),
            height=getattr(_mujoco_env, "DEFAULT_SIZE", 480),
            camera_id=None,
            camera_name=None,
        ):
            if str(model_path).startswith("/"):
                self.fullpath = model_path
            else:
                self.fullpath = _os.path.join(_os.path.dirname(_mujoco_env.__file__), "assets", model_path)
            if not _os.path.exists(self.fullpath):
                raise OSError(f"File {self.fullpath} does not exist")

            self.width = width
            self.height = height
            self._initialize_simulation()
            self.init_qpos = self.data.qpos.ravel().copy()
            self.init_qvel = self.data.qvel.ravel().copy()
            self._viewers = {}
            self.frame_skip = frame_skip
            self.viewer = None

            # Legacy D4RL subclasses often do not define Gym>=0.26 metadata.
            # We set sane values and deliberately do not assert them.
            try:
                render_fps = int(_np.round(1.0 / self.dt))
            except Exception:
                render_fps = 20
            self.metadata = {
                "render_modes": ["human", "rgb_array", "depth_array"],
                "render_fps": render_fps,
            }

            self.observation_space = observation_space
            self._set_action_space()
            self.render_mode = render_mode
            self.camera_name = camera_name
            self.camera_id = camera_id

        BaseCls.__init__ = _patched_base_init
        BaseCls._dqifac_no_assert_base_patch = True
        patched_any = True
        if verbose:
            print("[D4RL gym patch v20260624e] patched BaseMujocoEnv.__init__ without metadata assertions")

    # ------------------------------------------------------------------
    # Patch seed/reset to old-D4RL-friendly behavior.
    # ------------------------------------------------------------------
    def _legacy_seed(self, seed=None):
        self.np_random = _np.random.RandomState(seed)
        return [seed]

    def _legacy_reset(self, *args, seed=None, options=None, **kwargs):
        if seed is not None or not hasattr(self, "np_random"):
            _legacy_seed(self, seed)
        try:
            self._reset_simulation()
        except Exception:
            pass
        ob = self.reset_model()
        try:
            if getattr(self, "render_mode", None) == "human":
                self.render()
        except Exception:
            pass
        # Old Gym / D4RL wrappers expect observation only.
        return ob

    for cls_name in ["BaseMujocoEnv", "MujocoEnv", "MuJocoPyEnv"]:
        cls = getattr(_mujoco_env, cls_name, None)
        if cls is not None:
            try:
                cls.seed = _legacy_seed
                cls.reset = _legacy_reset
                patched_any = True
            except Exception:
                pass

    # Prefer MuJocoPyEnv for D4RL Ant because D4RL code accesses self.sim.
    try:
        if hasattr(_mujoco_env, "MuJocoPyEnv"):
            _mujoco_env.MujocoEnv = _mujoco_env.MuJocoPyEnv
            if verbose:
                print("[D4RL gym patch v20260624e] aliased MujocoEnv -> MuJocoPyEnv")
    except Exception:
        pass

    # ------------------------------------------------------------------
    # Patch MuJocoPyEnv/MujocoEnv __init__ to allow missing observation_space.
    # ------------------------------------------------------------------
    def _patch_mujoco_class(cls, cls_name):
        nonlocal patched_any
        if cls is None or getattr(cls, "_dqifac_obs_space_patch_v20260624e", False):
            return
        orig_init = cls.__init__
        try:
            sig = _inspect.signature(orig_init)
            needs_observation_space = "observation_space" in sig.parameters
        except Exception:
            needs_observation_space = True
        if not needs_observation_space:
            return

        def _patched_init(self, model_path, frame_skip, observation_space=None, *args, **kwargs):
            if observation_space is None:
                observation_space = _spaces.Box(
                    low=-_np.inf,
                    high=_np.inf,
                    shape=(1,),
                    dtype=_np.float64,
                )
            orig_init(self, model_path, frame_skip, observation_space, *args, **kwargs)
            # Infer actual obs shape after simulation init.
            try:
                obs = self._get_obs()
                obs_arr = _np.asarray(obs)
                self.observation_space = _spaces.Box(
                    low=-_np.inf,
                    high=_np.inf,
                    shape=obs_arr.shape,
                    dtype=obs_arr.dtype if obs_arr.dtype != _np.dtype("O") else _np.float64,
                )
            except Exception:
                pass

        cls.__init__ = _patched_init
        cls._dqifac_obs_space_patch_v20260624e = True
        patched_any = True
        if verbose:
            print(f"[D4RL gym patch v20260624e] patched {cls_name}.__init__ observation_space")

    _patch_mujoco_class(getattr(_mujoco_env, "MuJocoPyEnv", None), "MuJocoPyEnv")
    _patch_mujoco_class(getattr(_mujoco_env, "MujocoEnv", None), "MujocoEnv")

    return patched_any


def _make_old_gym_env_robust(env_name: str, seed: int = 0, verbose: bool = False):
    """Create D4RL env with old Gym path after stronger legacy patches."""
    _os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

    # Patch before importing d4rl registration modules.
    _install_gym_mujoco_legacy_d4rl_patch(verbose=verbose)

    import gym
    try:
        gym.logger.set_level(40)
    except Exception:
        pass

    import d4rl  # noqa: F401
    _install_d4rl_normalizedboxenv_api_patch(verbose=verbose)

    make_errors = []
    # In old-gym environments, passing new kwargs can itself trigger errors.
    # Try the clean old-gym call first, then compatibility kwargs.
    make_kwargs_list = [
        {},
        {"new_step_api": False},
        {"disable_env_checker": True},
        {"disable_env_checker": True, "new_step_api": False},
    ]
    env = None
    for kwargs in make_kwargs_list:
        try:
            env = gym.make(env_name, **kwargs)
            if verbose:
                print(f"[D4RL env] gym.make({env_name!r}, {kwargs}) OK")
            break
        except Exception as e:
            make_errors.append((kwargs, type(e).__name__, repr(e)))

    if env is None:
        # Last-resort direct registry construction for old Gym registry variants.
        try:
            spec = gym.spec(env_name)
            entry_point = spec.entry_point
            env_kwargs = dict(getattr(spec, "kwargs", {}) or {})
            from gym.envs.registration import load as _gym_load
            if isinstance(entry_point, str):
                creator = _gym_load(entry_point)
            else:
                creator = entry_point
            env = creator(**env_kwargs)
            if verbose:
                print(f"[D4RL env] direct registry construction for {env_name!r} OK")
        except Exception as e:
            make_errors.append(("direct_registry", type(e).__name__, repr(e)))

    if env is None:
        raise RuntimeError(f"gym.make({env_name!r}) failed for all kwargs/direct after D4RL patches v20260624e: {make_errors}")

    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass
    try:
        env.observation_space.seed(seed)
    except Exception:
        pass
    return env



# ============================================================
# Patch v20260625f: D4RL MuJoCo renderer compatibility
# ============================================================
# Purpose:
#   Some local stacks combine legacy D4RL environments with gym>=0.26 MuJoCo
#   classes. In these stacks, Hopper/Walker/HalfCheetah step() may call
#   self.renderer.render_step(), while D4RL Offline*Env instances were created
#   through a legacy path and do not have self.renderer. This patch injects a
#   no-op renderer into the wrapped MuJoCo env before every evaluation step.
#   It does not change training loss, replay buffer, dataset, or rewards.

class _DQIFACNoOpRenderer:
    def render_step(self):
        return None
    def reset(self):
        return None
    def close(self):
        return None


def _dqifac_is_probably_mujoco_env(obj):
    if obj is None:
        return False
    cls = obj.__class__
    name = cls.__name__.lower()
    module = getattr(cls, "__module__", "").lower()
    if any(k in name for k in ["hopper", "walker", "halfcheetah", "ant", "humanoid", "mujoco"]):
        return True
    if "mujoco" in module or "d4rl" in module:
        if hasattr(obj, "sim") or hasattr(obj, "model") or hasattr(obj, "do_simulation"):
            return True
    return False


def _iter_env_chain(env):
    stack = [env]
    seen = set()
    while stack:
        obj = stack.pop()
        if obj is None:
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        yield obj
        for attr in ["env", "unwrapped", "_wrapped_env", "wrapped_env", "_env"]:
            try:
                child = getattr(obj, attr, None)
            except Exception:
                child = None
            if child is not None and id(child) not in seen:
                stack.append(child)


def _ensure_d4rl_mujoco_renderer(env):
    """Install a no-op renderer on legacy D4RL MuJoCo env objects if absent."""
    patched = 0
    for obj in _iter_env_chain(env):
        if _dqifac_is_probably_mujoco_env(obj):
            try:
                renderer = getattr(obj, "renderer", None)
            except Exception:
                renderer = None
            if renderer is None or not hasattr(renderer, "render_step"):
                try:
                    setattr(obj, "renderer", _DQIFACNoOpRenderer())
                    patched += 1
                except Exception:
                    pass
    return patched


# Keep references to previous definitions if present.
try:
    _DQIFAC_PREV_INSTALL_NORMALIZEDBOX_PATCH = _install_d4rl_normalizedboxenv_api_patch
except NameError:
    _DQIFAC_PREV_INSTALL_NORMALIZEDBOX_PATCH = None

try:
    _DQIFAC_PREV_MAKE_OLD_GYM_ENV = _make_old_gym_env_robust
except NameError:
    _DQIFAC_PREV_MAKE_OLD_GYM_ENV = None


def _install_d4rl_normalizedboxenv_api_patch(verbose: bool = False):
    """Final D4RL NormalizedBoxEnv patch: old/new API + missing renderer."""
    try:
        import numpy as _np
        from d4rl.utils import wrappers as _d4rl_wrappers
    except Exception as e:
        if verbose:
            print(f"[D4RL NormalizedBoxEnv renderer patch] skipped: {repr(e)}")
        return False

    cls = getattr(_d4rl_wrappers, "NormalizedBoxEnv", None)
    if cls is None:
        return False

    def _patched_step(self, action):
        lb = self._wrapped_env.action_space.low
        ub = self._wrapped_env.action_space.high
        scaled_action = lb + (action + 1.0) * 0.5 * (ub - lb)
        scaled_action = _np.clip(scaled_action, lb, ub)

        _ensure_d4rl_mujoco_renderer(self._wrapped_env)
        try:
            wrapped_step = self._wrapped_env.step(scaled_action)
        except AttributeError as e:
            # Retry once after installing renderer. This fixes:
            #   AttributeError: 'OfflineHopperEnv' object has no attribute 'renderer'
            if "renderer" in str(e):
                _ensure_d4rl_mujoco_renderer(self._wrapped_env)
                wrapped_step = self._wrapped_env.step(scaled_action)
            else:
                raise

        if isinstance(wrapped_step, tuple) and len(wrapped_step) == 5:
            next_obs, reward, terminated, truncated, info = wrapped_step
            done = bool(terminated or truncated)
            if isinstance(info, dict):
                info = dict(info)
                if truncated and not terminated:
                    info.setdefault("TimeLimit.truncated", True)
        elif isinstance(wrapped_step, tuple) and len(wrapped_step) == 4:
            next_obs, reward, done, info = wrapped_step
        else:
            raise RuntimeError(f"Unexpected wrapped env step return: {type(wrapped_step)}, {wrapped_step}")

        if getattr(self, "_should_normalize", False):
            next_obs = self._apply_normalize_obs(next_obs)

        return next_obs, reward * self._reward_scale, done, info

    cls.step = _patched_step
    cls._dqifac_renderer_api_patch = True
    if verbose:
        print("[D4RL NormalizedBoxEnv renderer patch] installed")
    return True


def _make_old_gym_env_robust(env_name: str, seed: int = 0, verbose: bool = False):
    """Create env with previous robust loader, then install renderer on env chain."""
    if _DQIFAC_PREV_MAKE_OLD_GYM_ENV is None:
        raise RuntimeError("Previous _make_old_gym_env_robust is missing; load the full Cell 1 first.")
    _install_d4rl_normalizedboxenv_api_patch(verbose=verbose)
    env = _DQIFAC_PREV_MAKE_OLD_GYM_ENV(env_name, seed=seed, verbose=verbose)
    n = _ensure_d4rl_mujoco_renderer(env)
    if verbose and n > 0:
        print(f"[D4RL renderer patch] installed no-op renderer on {n} wrapped env object(s)")
    return env


def _reset_env_robust(env, seed=None):
    _ensure_d4rl_mujoco_renderer(env)
    if seed is not None:
        try:
            out = env.reset(seed=seed)
        except TypeError:
            try:
                env.seed(seed)
            except Exception:
                pass
            out = env.reset()
    else:
        out = env.reset()
    _ensure_d4rl_mujoco_renderer(env)
    if isinstance(out, tuple):
        return out[0], (out[1] if len(out) > 1 and isinstance(out[1], dict) else {})
    return out, {}


def _step_env_robust(env, action):
    _ensure_d4rl_mujoco_renderer(env)
    try:
        out = env.step(action)
    except AttributeError as e:
        if "renderer" in str(e):
            _ensure_d4rl_mujoco_renderer(env)
            out = env.step(action)
        else:
            raise

    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated or truncated), bool(terminated), bool(truncated), info
    if isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        truncated = bool(isinstance(info, dict) and info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        return obs, float(reward), bool(done), terminated, truncated, info
    raise RuntimeError(f"Unexpected env.step return format: {type(out)}, {out}")



# ================================================================
# Backward-compatible aliases for older notebooks/scripts.
# ================================================================
DQISupportCertificateConfig = DQFConfig
DQIFACAgent = DQFAgent
train_dqi_fac = train_dqf
configure_dqi_fac = configure_dqf


# ================================================================
# PATCH v20260626h: No-alias D4RL AntMaze/Maze2D MuJoCo compatibility
# ================================================================
# This final override fixes the failure pattern:
#   TypeError('super(type, obj): obj must be an instance or subtype of type')
# caused by aggressive aliasing `MujocoEnv -> MuJocoPyEnv` in mixed gym stacks.
# It does NOT change DQF/DQI/FAC losses. It only changes environment creation.
#
# Core idea:
#   1) Do NOT alias MujocoEnv to MuJocoPyEnv. That alias can create class-MRO
#      inconsistencies for D4RL AntMaze classes and produce super(type,obj).
#   2) Patch the actual gym.envs.mujoco.mujoco_env.MujocoEnv.__init__ in-place
#      so legacy D4RL calls `MujocoEnv.__init__(self, file_path, frame_skip)`
#      remain valid under gym>=0.26.
#   3) Provide a legacy-compatible `self.sim` proxy for D4RL code that expects
#      mujoco-py-style `self.sim.data`.

import os as _os_v26h
import inspect as _inspect_v26h
import types as _types_v26h


def _dqf_make_sim_proxy_v20260626h(env_obj):
    """Create a tiny mujoco-py-like sim proxy for legacy D4RL code."""
    class _DQFSimProxy:
        def __init__(self, owner):
            self._owner = owner
        @property
        def data(self):
            return getattr(self._owner, "data", None)
        @property
        def model(self):
            return getattr(self._owner, "model", None)
        def reset(self):
            try:
                return self._owner._reset_simulation()
            except Exception:
                return None
        def forward(self):
            try:
                return self._owner.mujoco.mj_forward(self.model, self.data)
            except Exception:
                return None
        def step(self):
            try:
                return self._owner.do_simulation(None, 1)
            except Exception:
                return None
    return _DQFSimProxy(env_obj)


def _install_gym_mujoco_legacy_d4rl_patch(verbose: bool = True):
    """No-alias compatibility patch for legacy D4RL AntMaze/Maze2D.

    This replaces the earlier aliasing patch. It avoids assigning
    `mujoco_env.MujocoEnv = mujoco_env.MuJocoPyEnv`, because that can create
    inconsistent class identity in Jupyter / mixed gym installations and trigger
    `super(type, obj): obj must be an instance or subtype of type`.
    """
    try:
        import numpy as _np
        from gym import spaces as _spaces
        from gym.envs.mujoco import mujoco_env as _mujoco_env
    except Exception as e:
        if verbose:
            print(f"[D4RL gym patch v20260626h] skipped: {repr(e)}")
        return False

    patched_any = False

    # ------------------------------------------------------------------
    # Patch BaseMujocoEnv.__init__ to remove metadata assertions and to
    # tolerate legacy D4RL subclasses that don't define Gym>=0.26 metadata.
    # ------------------------------------------------------------------
    BaseCls = getattr(_mujoco_env, "BaseMujocoEnv", None)
    if BaseCls is not None and not getattr(BaseCls, "_dqf_no_assert_base_patch_v20260626h", False):
        def _patched_base_init(
            self,
            model_path,
            frame_skip,
            observation_space,
            render_mode=None,
            width=getattr(_mujoco_env, "DEFAULT_SIZE", 480),
            height=getattr(_mujoco_env, "DEFAULT_SIZE", 480),
            camera_id=None,
            camera_name=None,
        ):
            import numpy as _np2
            if str(model_path).startswith("/"):
                self.fullpath = model_path
            else:
                self.fullpath = _os_v26h.path.join(_os_v26h.path.dirname(_mujoco_env.__file__), "assets", model_path)
            if not _os_v26h.path.exists(self.fullpath):
                raise OSError(f"File {self.fullpath} does not exist")

            self.width = width
            self.height = height
            self._initialize_simulation()
            self.init_qpos = self.data.qpos.ravel().copy()
            self.init_qvel = self.data.qvel.ravel().copy()
            self._viewers = {}
            self.frame_skip = frame_skip
            self.viewer = None

            try:
                render_fps = int(_np2.round(1.0 / self.dt))
            except Exception:
                render_fps = 20
            self.metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": render_fps}
            self.observation_space = observation_space
            self._set_action_space()
            self.render_mode = render_mode
            self.camera_name = camera_name
            self.camera_id = camera_id
            if not hasattr(self, "renderer"):
                try:
                    self.renderer = _DQIFACNoOpRenderer()
                except Exception:
                    pass
            if not hasattr(self, "sim"):
                try:
                    self.sim = _dqf_make_sim_proxy_v20260626h(self)
                except Exception:
                    pass

        BaseCls.__init__ = _patched_base_init
        BaseCls._dqf_no_assert_base_patch_v20260626h = True
        patched_any = True
        if verbose:
            print("[D4RL gym patch v20260626h] patched BaseMujocoEnv.__init__ without aliasing")

    # ------------------------------------------------------------------
    # Patch MujocoEnv and MuJocoPyEnv in place to accept legacy 2-arg call.
    # Do NOT alias the classes.
    # ------------------------------------------------------------------
    def _patch_mujoco_class(cls, cls_name):
        nonlocal patched_any
        if cls is None or getattr(cls, "_dqf_obs_space_patch_v20260626h", False):
            return
        orig_init = cls.__init__
        try:
            sig = _inspect_v26h.signature(orig_init)
            has_observation_space = "observation_space" in sig.parameters
        except Exception:
            has_observation_space = True

        def _patched_init(self, model_path, frame_skip, observation_space=None, *args, **kwargs):
            import numpy as _np3
            # Gym>=0.26 path: observation_space is required. Legacy D4RL omits it.
            if has_observation_space:
                if observation_space is None:
                    observation_space = _spaces.Box(low=-_np3.inf, high=_np3.inf, shape=(1,), dtype=_np3.float64)
                orig_init(self, model_path, frame_skip, observation_space, *args, **kwargs)
            else:
                # Old gym path.
                orig_init(self, model_path, frame_skip, *args, **kwargs)

            # Legacy D4RL expects mujoco-py-style attributes.
            if not hasattr(self, "sim"):
                try:
                    self.sim = _dqf_make_sim_proxy_v20260626h(self)
                except Exception:
                    pass
            if not hasattr(self, "renderer"):
                try:
                    self.renderer = _DQIFACNoOpRenderer()
                except Exception:
                    pass
            # Infer actual observation space if possible.
            try:
                obs = self._get_obs()
                obs_arr = _np3.asarray(obs)
                if obs_arr.shape and obs_arr.dtype != _np3.dtype("O"):
                    self.observation_space = _spaces.Box(low=-_np3.inf, high=_np3.inf, shape=obs_arr.shape, dtype=obs_arr.dtype)
            except Exception:
                pass

        cls.__init__ = _patched_init
        cls._dqf_obs_space_patch_v20260626h = True
        patched_any = True
        if verbose:
            print(f"[D4RL gym patch v20260626h] patched {cls_name}.__init__ in-place; no alias")

    _patch_mujoco_class(getattr(_mujoco_env, "MujocoEnv", None), "MujocoEnv")
    _patch_mujoco_class(getattr(_mujoco_env, "MuJocoPyEnv", None), "MuJocoPyEnv")

    # Old-D4RL-friendly seed/reset without forcing class aliasing.
    import numpy as _np
    def _legacy_seed(self, seed=None):
        self.np_random = _np.random.RandomState(seed)
        return [seed]

    def _legacy_reset(self, *args, seed=None, options=None, **kwargs):
        if seed is not None or not hasattr(self, "np_random"):
            _legacy_seed(self, seed)
        try:
            self._reset_simulation()
        except Exception:
            try:
                self.sim.reset()
            except Exception:
                pass
        ob = self.reset_model()
        if not hasattr(self, "renderer"):
            try:
                self.renderer = _DQIFACNoOpRenderer()
            except Exception:
                pass
        return ob

    for cls_name in ["BaseMujocoEnv", "MujocoEnv", "MuJocoPyEnv"]:
        cls = getattr(_mujoco_env, cls_name, None)
        if cls is not None:
            try:
                cls.seed = _legacy_seed
                cls.reset = _legacy_reset
                patched_any = True
            except Exception:
                pass

    return patched_any


# Replace the env factory again so it uses the no-alias patch above.
def _make_old_gym_env_robust(env_name: str, seed: int = 0, verbose: bool = False):
    _os_v26h.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

    _install_gym_mujoco_legacy_d4rl_patch(verbose=verbose)

    import gym
    try:
        gym.logger.set_level(40)
    except Exception:
        pass

    import d4rl  # noqa: F401
    _install_d4rl_normalizedboxenv_api_patch(verbose=verbose)

    make_errors = []
    make_kwargs_list = [
        {},
        {"new_step_api": False},
        {"disable_env_checker": True},
        {"disable_env_checker": True, "new_step_api": False},
    ]
    env = None
    for kwargs in make_kwargs_list:
        try:
            env = gym.make(env_name, **kwargs)
            if verbose:
                print(f"[D4RL env v20260626h] gym.make({env_name!r}, {kwargs}) OK")
            break
        except Exception as e:
            make_errors.append((kwargs, type(e).__name__, repr(e)))

    if env is None:
        try:
            spec = gym.spec(env_name)
            entry_point = spec.entry_point
            env_kwargs = dict(getattr(spec, "kwargs", {}) or {})
            from gym.envs.registration import load as _gym_load
            creator = _gym_load(entry_point) if isinstance(entry_point, str) else entry_point
            env = creator(**env_kwargs)
            if verbose:
                print(f"[D4RL env v20260626h] direct registry construction for {env_name!r} OK")
        except Exception as e:
            make_errors.append(("direct_registry", type(e).__name__, repr(e)))

    if env is None:
        raise RuntimeError(
            f"gym.make({env_name!r}) failed for all kwargs/direct after no-alias D4RL patches v20260626h: {make_errors}"
        )

    try:
        env.seed(seed)
    except Exception:
        pass
    try:
        env.action_space.seed(seed)
    except Exception:
        pass
    try:
        env.observation_space.seed(seed)
    except Exception:
        pass
    _ensure_d4rl_mujoco_renderer(env)
    return env

