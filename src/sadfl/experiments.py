"""Paper-facing SADFL configurations; importing this module does not train."""
import argparse
import copy
import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev

from .run_records import check_run_id


OG_FAMILIES = (
    "antmaze-large-navigate", "antmaze-giant-navigate",
    "humanoidmaze-medium-navigate", "humanoidmaze-large-navigate",
    "antsoccer-arena-navigate", "cube-single-play", "cube-double-play",
    "scene-play", "puzzle-3x3-play", "puzzle-4x4-play",
)
OG_STATE = tuple(f"{family}-singletask-task{goal}-v0"
                 for family in OG_FAMILIES for goal in range(1, 6))
PIXEL_TASKS = tuple(f"visual-{name}-play-singletask-task1-v0" for name in
                    ("cube-single","cube-double","scene","puzzle-3x3","puzzle-4x4"))
D4RL = (
    *(f"{agent}-{data}-v2" for data in ("medium", "medium-replay", "medium-expert")
      for agent in ("halfcheetah", "hopper", "walker2d")),
    "antmaze-umaze-v2", "antmaze-umaze-diverse-v2", "antmaze-medium-play-v2",
    "antmaze-medium-diverse-v2", "antmaze-large-play-v2", "antmaze-large-diverse-v2",
    *(f"{task}-{data}-v1" for task in ("pen", "door", "hammer", "relocate")
      for data in ("human", "cloned")),
)
MAIN_TASKS = OG_STATE + tuple(PIXEL_TASKS) + D4RL
COMPONENT_TASKS = tuple(
    [task for task in OG_STATE if task.startswith(("cube-", "scene-"))] + list(D4RL)
)
TABLE2B_VARIANTS = (
    "full", "support_only", "quality_only", "uniform_second_flow", "shuffled_dqi",
    "quality_flow_critic", "fixed_half", "evidence_only", "disagreement_only",
    "independent_noise",
)
TABLE2C_VARIANTS = (
    "critic_weighted_flow", "dqi_perturbation", "shared_two_head_flow",
    "hard_endpoint", "critic_selected_endpoint", "latent_interpolation",
)
VARIANTS = TABLE2B_VARIANTS + TABLE2C_VARIANTS
GROUP_COUNTS = dict(cube=10, scene=5, locomotion=9, antmaze=6, adroit=8)

DQI_PROFILE_FIELDS = {
    "dqi_coefficients", "dqi_sparse_zero_threshold", "dqi_success_reward_threshold",
    "dqi_knn_k", "dqi_knn_fit_size", "dqi_knn_query_chunk",
    "dqi_eta", "dqi_weight_min", "dqi_weight_max",
}


def _load_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def _dump_json(data):
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


def _task_group(task):
    if task in PIXEL_TASKS:
        return "visual"
    if task in OG_STATE:
        family = task.split("-singletask-", 1)[0]
        return "cube" if family.startswith("cube-") else (
            "scene" if family == "scene-play" else family)
    if task in D4RL:
        if task.startswith("antmaze"):
            return "antmaze"
        if task.startswith(("halfcheetah", "hopper", "walker2d")):
            return "locomotion"
        return "adroit"
    raise ValueError(f"Not a SADFL manuscript task: {task!r}")


def _task_benchmark(task):
    _task_group(task)
    return "d4rl" if task in D4RL else "ogbench"


def _task_steps(task):
    _task_group(task)
    return 500_000 if task in PIXEL_TASKS else 1_000_000


def _episodes(task):
    return 10 if _task_group(task) in {"locomotion", "adroit"} else 100


def _require(value, description):
    if value is None:
        raise ValueError(f"{description} not reported in manuscript; supply it explicitly")
    return value


def configure_run(task, seed, variant="full", options=None, *,
                  device="cuda:0", save_root="logs"):
    """One manuscript task/seed/variant; no training until train_dqf is called."""
    from .runner import build_sadfl_config
    from .sadfl import apply_fac_official_alignment, configure_support_only
    o = dict(options or {})
    cfg = build_sadfl_config(
        benchmark=_task_benchmark(task), env_name=task, seed=seed, device=device,
        save_root=save_root, offline_steps=_task_steps(task), eval_interval=100_000,
        eval_episodes=_episodes(task), log_interval=10_000, save_interval=100_000,
    )
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    cfg.sadfl_variant = variant
    # Section 4.3 fixes the score contrast scale independently of DQI Eq. (3).
    cfg.dqf_drdqf_eta = 0.35
    if variant == "support_only":
        configure_support_only(cfg)
    elif variant == "uniform_second_flow":
        cfg.dqi_weight_mode = "uniform"
    elif variant == "shuffled_dqi":
        cfg.dqi_weight_mode = "shuffled"
    elif variant == "quality_flow_critic":
        cfg.sadfl_critic_reference = "quality"
    elif variant == "independent_noise":
        cfg.sadfl_independent_noise = True
    elif variant == "shared_two_head_flow":
        cfg.sadfl_shared_backbone = True
    elif variant == "critic_weighted_flow":
        cfg.sadfl_critic_checkpoint = _require(o.pop("critic_checkpoint", None), "Reference critic checkpoint")
        cfg.sadfl_critic_weight_reducer = _require(o.pop("critic_weight_reducer", None), "Reference critic reducer (mean or min)")
        cfg.sadfl_critic_weight_transform = _require(o.pop("critic_weight_transform", None), "Weight rule (score_exp or rank_exp)")
        if cfg.sadfl_critic_weight_reducer not in {"mean", "min"}:
            raise ValueError("Critic weight reducer must be mean or min")
        if cfg.sadfl_critic_weight_transform not in {"score_exp", "rank_exp"}:
            raise ValueError("Critic weight transform must be score_exp or rank_exp")
    elif variant == "dqi_perturbation":
        profile = _require(o.pop("dqi_profile", None), "DQI perturbation profile")
        if not isinstance(profile, dict) or not profile or (set(profile) - DQI_PROFILE_FIELDS):
            raise ValueError(f"Use only DQI profile fields: {sorted(DQI_PROFILE_FIELDS)}")
        for key, value in profile.items():
            if key == "dqi_coefficients":
                if not isinstance(value, (tuple, list)) or len(value) != 4 or not all(math.isfinite(float(x)) for x in value):
                    raise ValueError("DQI coefficients require four finite values")
                value = tuple(map(float, value))
            elif key.startswith("dqi_knn_"):
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
            else:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"{key} must be finite")
            setattr(cfg, key, value)
        if not 0 <= cfg.dqi_sparse_zero_threshold <= 1:
            raise ValueError("DQI sparse reward threshold must be in [0,1]")
        if cfg.dqi_eta <= 0 or not 0 < cfg.dqi_weight_min <= cfg.dqi_weight_max:
            raise ValueError("DQI temperature and weight bounds must be positive and ordered")
        if cfg.dqi_knn_fit_size < cfg.dqi_knn_k + 1:
            raise ValueError("DQI kNN reference cap must accommodate k+1 neighbors")
    elif variant != "full":
        cfg.sadfl_mixing = variant
        if variant == "hard_endpoint":
            cfg.sadfl_endpoint_threshold = float(_require(o.pop("endpoint_threshold", None), "Hard gate decision threshold"))
            if not 0 <= cfg.sadfl_endpoint_threshold <= 1:
                raise ValueError("Decision threshold must be in [0,1]")
        elif variant == "critic_selected_endpoint":
            cfg.sadfl_endpoint_q_reducer = _require(o.pop("endpoint_q_reducer", None), "Endpoint critic reducer (mean or min)")
            if cfg.sadfl_endpoint_q_reducer not in {"mean", "min"}:
                raise ValueError("Endpoint critic reducer must be mean or min")
        elif variant == "latent_interpolation":
            cfg.sadfl_latent_anchor = _require(o.pop("latent_anchor", None), "Latent anchor choice (source or inverse_both)")
            if cfg.sadfl_latent_anchor not in {"source", "inverse_both"}:
                raise ValueError("Latent anchor must be source or inverse_both")
    if any(k.startswith("diagnostic_") for k in o):
        if variant != "full":
            raise ValueError("The paired score diagnostic is defined for Full SADFL")
        cfg.sadfl_diagnostic_rows = int(_require(o.pop("diagnostic_rows", None), "Diagnostic sample size"))
        cfg.sadfl_diagnostic_steps = int(_require(o.pop("diagnostic_steps", None), "Fine integration step count"))
        cfg.sadfl_diagnostic_trace = _require(o.pop("diagnostic_trace", None), "Diagnostic divergence mode")
        if cfg.sadfl_diagnostic_rows < 1 or cfg.sadfl_diagnostic_steps <= 10:
            raise ValueError("Use at least one row and more than ten integration steps")
        if cfg.sadfl_diagnostic_trace not in {"exact", "hutch-rade", "hutch-gaus"}:
            raise ValueError("Unsupported diagnostic divergence mode")
    if o:
        raise ValueError(f"Unexpected variant settings: {sorted(o)}")
    cfg.algo_name = f"SADFL-{variant}"
    cfg = apply_fac_official_alignment(cfg, verbose=False)
    if variant == "support_only" and cfg.benchmark == "d4rl":
        # Keep the Full D4RL distillation coefficient so the experiment
        # changes the reference rather than the strength of distillation.
        cfg.dqi_actor_support_lambda = 0.5 * cfg.fac_lambda
    return cfg


def _reduce(q, how):
    return q.min(dim=0).values if how == "min" else q.mean(dim=0)


def attach_critic_weights(agent, dataset, cfg):
    """Replace fixed DQI by a caller-declared frozen critic signal."""
    import numpy as np
    import torch
    from .sadfl import _rank01_np
    ckpt = torch.load(cfg.sadfl_critic_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "critic" not in ckpt:
        raise ValueError("Expected a trusted SADFL-format checkpoint with 'critic'")
    metadata = ckpt.get("cfg", {})
    if metadata.get("env_name") != cfg.env_name:
        raise ValueError("Reference critic must declare the same dataset/task")
    critic = copy.deepcopy(agent.critic).eval()
    critic.load_state_dict(ckpt["critic"], strict=True)
    scores = np.empty(dataset.size, dtype=np.float64)
    for start in range(0, dataset.size, 256):
        end = min(start + 256, dataset.size)
        batch = dataset.get_subset(start, end)
        obs = torch.as_tensor(batch["observations"], dtype=torch.float32, device=agent.device)
        act = torch.as_tensor(batch["actions"], dtype=torch.float32, device=agent.device)
        with torch.no_grad():
            q = _reduce(critic(obs, act), cfg.sadfl_critic_weight_reducer)
        scores[start:end] = q.detach().cpu().numpy()
    if not scores.size or not np.all(np.isfinite(scores)):
        raise ValueError("Reference critic produced missing or nonfinite scores")
    if cfg.sadfl_critic_weight_transform == "rank_exp":
        scores = _rank01_np(scores)
    z = (scores - scores.max()) / cfg.dqi_eta
    weights = np.exp(z)
    weights = np.clip(weights / weights.mean(), cfg.dqi_weight_min, cfg.dqi_weight_max)
    dataset.data["dqi_quality"] = scores.astype(np.float32)
    dataset.data["dqi_weight"] = weights.astype(np.float32)
    dataset.data["dqi_prob"] = (weights / weights.sum()).astype(np.float32)
    return {"dqi/weight_mean": float(weights.mean()), "dqi/weight_min": float(weights.min()),
            "dqi/weight_max": float(weights.max()), "dqi/weight_mode": "frozen_critic"}


def score_resolution_metrics(agent, dataset, cfg, *, sample_seed=None):
    """Paired 10-step/finer comparisons, keeping sampled actions fixed."""
    import numpy as np
    import torch
    n = min(dataset.size, cfg.sadfl_diagnostic_rows)
    if n < 1:
        raise ValueError("The diagnostic requires at least one logged observation")
    sample_seed = cfg.seed + 1013 if sample_seed is None else sample_seed
    rng = np.random.default_rng(sample_seed)
    rows = rng.choice(dataset.size, size=n, replace=False)
    devices = ([agent.device.index if agent.device.index is not None else torch.cuda.current_device()]
               if agent.device.type == "cuda" else [])
    lerr, gerr = 0.0, 0.0
    eta = cfg.dqf_drdqf_eta or cfg.dqi_eta
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(sample_seed)
        for start in range(0, n, 64):
            idx = rows[start:start + 64]
            # Dataset.sample augments pixel training inputs; get_subset is clean.
            observations = np.concatenate(
                [dataset.get_subset(int(i), int(i)+1)["observations"] for i in idx], axis=0
            )
            obs = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
            with torch.no_grad():
                z = torch.randn((len(idx), agent.action_dim), device=obs.device, dtype=obs.dtype)
                a_s = agent.compute_flow_actions(obs, noises=z)
                a_q = agent.compute_quality_flow_actions(obs, noises=z)
                risk = (a_q - a_s).square().mean(dim=-1)
            bank = ((agent.bc_flow, a_s), (agent.bc_flow, a_q),
                    (agent.quality_flow, a_s), (agent.quality_flow, a_q))
            coarse, fine = [], []
            for flow, action in bank:
                # Match the divergence-probe RNG prefix when using a stochastic trace.
                cpu_state = torch.random.get_rng_state()
                cuda_state = [torch.cuda.get_rng_state(d) for d in devices]
                coarse.append(agent.logprob_given_actions_with_flow(
                    flow, obs, action, mode=cfg.sadfl_diagnostic_trace, steps=10))
                torch.random.set_rng_state(cpu_state)
                for device_index, state in zip(devices, cuda_state):
                    torch.cuda.set_rng_state(state, device_index)
                fine.append(agent.logprob_given_actions_with_flow(
                    flow, obs, action, mode=cfg.sadfl_diagnostic_trace, steps=cfg.sadfl_diagnostic_steps))
            lerr += sum(float((a-b).abs().sum().cpu()) for a, b in zip(coarse, fine))
            def gate(scores):
                ls_s, ls_q, lq_s, lq_q = scores
                return agent.sadfl_gate(eta*((lq_q-ls_q)-(lq_s-ls_s)), risk)
            gerr += float((gate(coarse)-gate(fine)).abs().sum().cpu())
    return dict(task=cfg.env_name, seed=cfg.seed, sample_seed=sample_seed,
                rows=n, coarse_steps=10, fine_steps=cfg.sadfl_diagnostic_steps,
                trace_mode=cfg.sadfl_diagnostic_trace,
                log_score_mae=lerr/(4*n), gate_mae=gerr/n)


def _validate_probe_seeds(seeds, mode):
    if mode not in ("hutch-rade", "hutch-gaus"):
        raise ValueError("The split diagnostic requires a Hutchinson probe mode")
    if (len(seeds) < 2 or any(type(n) is not int or not 0 <= n < 2**64 for n in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Supply at least two distinct nonnegative 64-bit probe seeds")
    return tuple(seeds)


def _split_score_bank(score, steps, mode, seeds):
    """The callback uses one fixed endpoint bank for every call."""
    coarse_exact = score("exact", 10, None)
    fine_exact = score("exact", steps, None)
    return coarse_exact, fine_exact, {
        seed: score(mode, steps, seed) for seed in seeds
    }


def split_score_resolution_metrics(agent, dataset, cfg, *, sample_seed, probe_seeds):
    """Separate step-resolution and trace effects on one frozen action bank."""
    import numpy as np
    import torch
    mode = cfg.sadfl_diagnostic_trace
    seeds = _validate_probe_seeds(probe_seeds, mode)
    fine_steps = cfg.sadfl_diagnostic_steps
    n = min(dataset.size, cfg.sadfl_diagnostic_rows)
    if n < 1 or fine_steps <= 10:
        raise ValueError("Expected positive rows and a 10-versus-finer diagnostic")
    rows = np.random.default_rng(sample_seed).choice(dataset.size, size=n, replace=False)
    noise = torch.Generator(device=agent.device).manual_seed(sample_seed)
    devices = ([agent.device.index if agent.device.index is not None else torch.cuda.current_device()]
               if agent.device.type == "cuda" else [])
    eta = cfg.dqf_drdqf_eta or cfg.dqi_eta
    totals = [0.0, 0.0]
    probe_totals = {seed: [0.0, 0.0] for seed in seeds}

    def accumulate(sums, left, right, risk):
        sums[0] += sum(float((x-y).abs().sum().cpu()) for x, y in zip(left, right))
        def gate(scores):
            ls_s, ls_q, lq_s, lq_q = scores
            return agent.sadfl_gate(eta*((lq_q-ls_q)-(lq_s-ls_s)), risk)
        sums[1] += float((gate(left)-gate(right)).abs().sum().cpu())

    for start in range(0, n, 64):
        idx = rows[start:start + 64]
        observations = np.concatenate(
            [dataset.get_subset(int(i), int(i)+1)["observations"] for i in idx], axis=0
        )
        obs = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
        with torch.no_grad():
            z = torch.randn((len(idx), agent.action_dim), device=obs.device,
                            dtype=obs.dtype, generator=noise)
            a_s = agent.compute_flow_actions(obs, noises=z)
            a_q = agent.compute_quality_flow_actions(obs, noises=z)
            risk = (a_q-a_s).square().mean(dim=-1)
        bank = ((agent.bc_flow, a_s), (agent.bc_flow, a_q),
                (agent.quality_flow, a_s), (agent.quality_flow, a_q))

        def score(trace, steps, seed):
            def compute():
                return tuple(agent.logprob_given_actions_with_flow(
                    flow, obs, action, mode=trace, steps=steps
                ) for flow, action in bank)
            if seed is None:
                return compute()
            batch_seed = int(np.random.SeedSequence([seed, start]).generate_state(
                1, dtype=np.uint64
            )[0])
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(batch_seed)
                if devices:
                    with torch.cuda.device(devices[0]):
                        torch.cuda.manual_seed(batch_seed)
                return compute()

        coarse, fine, probes = _split_score_bank(score, fine_steps, mode, seeds)
        accumulate(totals, coarse, fine, risk)
        for seed, scores in probes.items():
            accumulate(probe_totals[seed], scores, fine, risk)

    def result(sums):
        return dict(log_score_mae=sums[0]/(4*n), gate_mae=sums[1]/n)
    runs = [dict(probe_seed=seed, **result(probe_totals[seed])) for seed in seeds]
    mean = {key: math.fsum(row[key] for row in runs)/len(runs)
            for key in ("log_score_mae", "gate_mae")}
    return dict(task=cfg.env_name, seed=cfg.seed, sample_seed=sample_seed, rows=n,
                exact_resolution=dict(coarse_steps=10, fine_steps=fine_steps,
                                      **result(totals)),
                fixed_grid_trace=dict(steps=fine_steps, mode=mode,
                                      probes_per_step=cfg.logp_hutch_probes,
                                      per_seed=runs, mean=mean))


def diagnose_checkpoint(task, seed, checkpoint, *, rows, fine_steps, trace_mode,
                        sample_seed, device="cpu", probe_seeds=None):
    """Section 5.3: score frozen flows without retraining or running evaluation episodes."""
    import torch
    from .sadfl import DQFAgent, OfflineDataset, make_env_and_datasets_torch
    cfg = configure_run(
        task, seed, "full", {"diagnostic_rows":rows, "diagnostic_steps":fine_steps,
                             "diagnostic_trace":trace_mode},
        device=device,
    )
    if not 0 <= sample_seed < 2**64:
        raise ValueError("Diagnostic sample seed must be a nonnegative 64-bit integer")
    if probe_seeds is not None:
        probe_seeds = _validate_probe_seeds(probe_seeds, trace_mode)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("cfg"), dict):
        raise ValueError("Expected a saved SADFL checkpoint and its configuration")
    old = ckpt["cfg"]
    for k in ("env_name","seed","benchmark","flow_steps","dqi_use_quality_flow",
              "dqi_weight_mode","sadfl_variant","sadfl_mixing","sadfl_independent_noise",
              "sadfl_shared_backbone","bc_hidden_dims","bc_layer_norm","action_clip_eps"):
        wanted = getattr(cfg,k)
        got = old.get(k)
        if k == "bc_hidden_dims":
            got = tuple(got or ())
        if wanted != got:
            raise ValueError(f"Checkpoint must match the Full SADFL configuration for {k}")
    if old.get("dqf_gate_type") != "density_ratio_dqi":
        raise ValueError("Checkpoint must use the Full SADFL gate")
    for k in ("dqf_drdqf_kappa", "dqf_drdqf_margin", "dqf_drdqf_temperature",
              "dqf_drdqf_risk_normalize_dim", "dqf_drdqf_gate_min", "dqf_drdqf_gate_max"):
        if getattr(cfg,k) != old.get(k):
            raise ValueError(f"Checkpoint gate parameter differs: {k}")
    if (old.get("dqf_drdqf_eta") or old.get("dqi_eta")) != cfg.dqf_drdqf_eta:
        raise ValueError("Checkpoint gate evidence scale differs")
    if not {"bc_flow","quality_flow"} <= set(ckpt):
        raise ValueError("Expected both frozen flow state dictionaries")
    if torch.device(cfg.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if task in PIXEL_TASKS:
        from .visual import EMBED_DIM, load_visual_run
        env, eval_env, replay, _val = load_visual_run(cfg, needs_dqi=False)
        obs_dim, obs_shape = EMBED_DIM, replay.observation_shape
    else:
        env, eval_env, raw, _val, _suite = make_env_and_datasets_torch(cfg)
        replay = OfflineDataset(raw)
        obs_dim, obs_shape = replay.data["observations"].shape[-1], None
    try:
        action_dim = replay.data["actions"].shape[-1]
        checkpoint_shape = ckpt.get("observation_shape")
        if checkpoint_shape is not None:
            checkpoint_shape = tuple(checkpoint_shape)
        if (ckpt.get("obs_dim"), ckpt.get("action_dim"), checkpoint_shape) != (obs_dim, action_dim, obs_shape):
            raise ValueError("Checkpoint feature/action dimensions do not match the task")
        agent = DQFAgent(obs_dim, action_dim, cfg, obs_shape)
        agent.bc_flow.load_state_dict(ckpt["bc_flow"], strict=True)
        agent.quality_flow.load_state_dict(ckpt["quality_flow"], strict=True)
        agent.eval()
        agent.bc_flow.requires_grad_(False)
        agent.quality_flow.requires_grad_(False)
        if probe_seeds is not None:
            return split_score_resolution_metrics(
                agent, replay, cfg, sample_seed=sample_seed, probe_seeds=probe_seeds
            )
        return score_resolution_metrics(agent, replay, cfg, sample_seed=sample_seed)
    finally:
        for wrapped in (env, eval_env):
            close = getattr(wrapped, "close", None)
            if callable(close):
                close()


_DIAGNOSTIC_METRICS = ("log_score_mae", "gate_mae")


def _diagnostic_errors(record):
    if not isinstance(record, dict):
        raise ValueError("Malformed diagnostic error record")
    values = {}
    for name in _DIAGNOSTIC_METRICS:
        value = record.get(name)
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid {name}")
        values[name] = value
    if values["gate_mae"] > 1:
        raise ValueError("Sigmoid gate MAE cannot exceed 1")
    return values


def _pool_diagnostic_errors(records):
    """Pool per-observation MAEs, not the number of stochastic replicates."""
    rows = sum(value["rows"] for value in records)
    return dict(rows=rows, runs=len(records), **{
        name: math.fsum(value[name] * (value["rows"] / rows) for value in records)
        for name in _DIAGNOSTIC_METRICS
    })


def _summarize_split_diagnostics(runs):
    """Pool exact-grid errors and fixed-grid trace errors independently.

    Each run contributes its sampled observations once to each comparison.
    Trace means average that run's probe repetitions first; trace modes and
    probes-per-step settings are never pooled. Per-probe-seed statistics
    expose the actual coverage without counting repeated sample rows again.
    """
    identities = set()
    resolutions = set()
    exact = {}
    grouped = defaultdict(list)
    for record in runs:
        _task_group(record.get("task"))
        seed, sample_seed, rows = (record.get(key) for key in ("seed", "sample_seed", "rows"))
        if (type(seed) is not int or seed < 0 or type(sample_seed) is not int
                or not 0 <= sample_seed < 2**64):
            raise ValueError("Invalid diagnostic seed")
        if type(rows) is not int or rows < 1:
            raise ValueError("Expected a positive diagnostic sample size")
        bank = (record["task"], seed)
        resolution = record.get("exact_resolution")
        trace = record.get("fixed_grid_trace")
        if not isinstance(resolution, dict) or not isinstance(trace, dict):
            raise ValueError("Expected both exact_resolution and fixed_grid_trace")
        coarse, fine = resolution.get("coarse_steps"), resolution.get("fine_steps")
        if type(coarse) is not int or coarse != 10 or type(fine) is not int or fine <= coarse:
            raise ValueError("Expected a 10-versus-finer exact diagnostic")
        resolutions.add(fine)
        exact_errors = dict(rows=rows, **_diagnostic_errors(resolution))
        if type(trace.get("steps")) is not int or trace["steps"] != fine:
            raise ValueError("Trace comparison must use the exact fine-step grid")
        count = trace.get("probes_per_step")
        if type(count) is not int or count < 1:
            raise ValueError("Expected positive integer probes per step")
        per_seed = trace.get("per_seed")
        if not isinstance(per_seed, list) or not all(isinstance(row, dict) for row in per_seed):
            raise ValueError("Expected a list of per-probe-seed error records")
        mode = trace.get("mode")
        seeds = _validate_probe_seeds([row.get("probe_seed") for row in per_seed], mode)
        identity = (*bank, mode, count)
        if identity in identities:
            raise ValueError(f"Duplicate diagnostic for task/seed/mode/probe count: {identity}")
        identities.add(identity)
        # Different trace estimators may be tested on the same frozen bank.
        # Its exact-resolution comparison must match and is counted only once.
        exact_record = (sample_seed, fine, exact_errors)
        if bank in exact and exact[bank] != exact_record:
            raise ValueError(f"Conflicting exact-resolution diagnostic bank: {bank}")
        exact[bank] = exact_record
        errors = {seed: _diagnostic_errors(row) for seed, row in zip(seeds, per_seed)}
        # Recompute the trace mean from its constituent repeats. An inconsistent
        # saved mean must not silently override the individual simulations.
        mean = {name: fmean(row[name] for row in errors.values()) for name in _DIAGNOSTIC_METRICS}
        declared = _diagnostic_errors(trace.get("mean"))
        if any(not math.isclose(mean[name], declared[name], rel_tol=1e-9, abs_tol=1e-12)
               for name in _DIAGNOSTIC_METRICS):
            raise ValueError("Fixed-grid trace mean does not match per-seed errors")
        grouped[(mode, count)].append((rows, mean, errors))
    if len(resolutions) != 1:
        raise ValueError("Do not pool different fine-step resolutions")
    steps = resolutions.pop()
    groups = []
    for (mode, count), members in sorted(grouped.items()):
        pooled = _pool_diagnostic_errors([dict(rows=rows, **mean) for rows, mean, _ in members])
        per_seed = defaultdict(list)
        for rows, _, errors in members:
            for seed, values in errors.items():
                per_seed[seed].append(dict(rows=rows, **values))
        group = dict(mode=mode, probes_per_step=count, **pooled,
                     probe_repetitions=sum(len(errors) for _, _, errors in members),
                     per_seed=[dict(probe_seed=seed, **_pool_diagnostic_errors(records))
                               for seed, records in sorted(per_seed.items())])
        # An across-probe SD is comparable only for a common seed roster and
        # thus the same set of runs/observations for every reported seed.
        matched = all(set(errors) == set(per_seed) for _, _, errors in members)
        group["matched_probe_seed_roster"] = matched
        group["probe_seed_sd"] = {
            name: stdev(row[name] for row in group["per_seed"])
            for name in _DIAGNOSTIC_METRICS
        } if matched else None
        groups.append(group)
    return dict(exact_resolution=dict(coarse_steps=10, fine_steps=steps,
                                      **_pool_diagnostic_errors([values for _, _, values in exact.values()])),
                fixed_grid_trace=dict(steps=steps, groups=groups))


def summarize_diagnostics(runs):
    """Aggregate either legacy paired-resolution or split diagnostic outputs."""
    if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) for r in runs):
        raise ValueError("Expected a nonempty array of diagnostic outputs")
    is_split = ["exact_resolution" in r or "fixed_grid_trace" in r for r in runs]
    if any(is_split):
        if not all(is_split) or any(
                {"coarse_steps", "fine_steps", "trace_mode", *_DIAGNOSTIC_METRICS} & set(r)
                for r in runs):
            raise ValueError("Do not combine legacy paired-resolution and split diagnostics")
        return _summarize_split_diagnostics(runs)
    # Keep the legacy diagnostic format and its historical aggregate intact.

    seen = set()
    resolutions = set()
    grouped = defaultdict(list)
    for r in runs:
        _task_group(r["task"])
        key = (r["task"], r["seed"])
        if key in seen:
            raise ValueError(f"Duplicate diagnostic for task/seed: {key}")
        seen.add(key)
        if any(type(r[k]) is not int or r[k] < 0 for k in ("seed","sample_seed")):
            raise ValueError("Invalid diagnostic seed")
        if any(type(r[k]) is not int for k in ("rows","coarse_steps","fine_steps")):
            raise ValueError("Invalid diagnostic sample or step count")
        if r["rows"] < 1 or r["coarse_steps"] != 10 or r["fine_steps"] <= 10:
            raise ValueError("Expected positive rows and a 10-versus-finer diagnostic")
        mode = r["trace_mode"]
        if mode not in {"exact","hutch-rade","hutch-gaus"}:
            raise ValueError("Unknown divergence mode")
        for field in ("log_score_mae","gate_mae"):
            v = r[field]
            if isinstance(v, bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid {field}")
        if r["gate_mae"] > 1:
            raise ValueError("Sigmoid gate MAE cannot exceed 1")
        resolutions.add(r["fine_steps"])
        grouped[mode].append(r)
    if len(resolutions) != 1:
        raise ValueError("Do not pool different fine-step resolutions")
    def pool(items):
        count = sum(x["rows"] for x in items)
        return dict(
            rows=count, runs=len(items),
            log_score_mae=math.fsum(x["log_score_mae"] * x["rows"] for x in items)/count,
            gate_mae=math.fsum(x["gate_mae"] * x["rows"] for x in items)/count,
        )
    return dict(coarse_steps=10, fine_steps=resolutions.pop(), pooled=pool(runs),
                per_trace_mode={mode:pool(items) for mode,items in grouped.items()})


PAPER_SEEDS = tuple(range(10))


def parse_seeds(source):
    seeds = tuple(map(int, source.split(",")))
    if len(seeds) != 10 or len(set(seeds)) != 10 or min(seeds) < 0:
        raise ValueError("Provide the ten distinct, nonnegative training seed IDs")
    return seeds


def make_plan(scope, seeds, tasks=None, variants=None, variant_options=None):
    if scope == "main":
        permitted_tasks, permitted_variants = MAIN_TASKS, ("full",)
    elif scope == "table2b":
        permitted_tasks, permitted_variants = COMPONENT_TASKS, TABLE2B_VARIANTS
    elif scope == "table2c":
        if not tasks:
            raise ValueError("Table 2(c) does not list exact matched task IDs; supply them explicitly")
        permitted_tasks, permitted_variants = MAIN_TASKS, ("full", *TABLE2C_VARIANTS)
    else:
        raise ValueError("Unknown scope")
    tasks = tuple(tasks or permitted_tasks)
    variants = tuple(variants or permitted_variants)
    for got, permitted in ((tasks, permitted_tasks), (variants, permitted_variants)):
        if len(got) != len(set(got)) or not set(got) <= set(permitted):
            raise ValueError("Duplicate or out-of-scope task/variant")
    plan = [dict(task=t, benchmark=_task_benchmark(t), variant=v, seed=i,
                 final_step=_task_steps(t), eval_episodes=_episodes(t))
            for t in tasks for v in variants for i in seeds]
    if variant_options is not None:
        plan = attach_plan_options(plan, variant_options)
    return plan


def attach_plan_options(plan, settings):
    """Lock contributor-provided per-variant settings before launching matched runs."""
    if not isinstance(settings, dict) or set(settings) - {"defaults", "overrides"}:
        raise ValueError("Variant options must provide defaults and/or overrides")
    defaults, overrides = settings.get("defaults", {}), settings.get("overrides", [])
    plan_variants = {p["variant"] for p in plan}
    if not isinstance(defaults, dict) or set(defaults) - plan_variants:
        raise ValueError("Unknown variant defaults in this plan")
    if any(not isinstance(opts,dict) for opts in defaults.values()):
        raise ValueError("Variant defaults must be JSON objects")
    if not isinstance(overrides, list):
        raise ValueError("Overrides must be an array of keyed settings")
    keys = {(r["task"],r["variant"],r["seed"]) for r in plan}
    per_run = {}
    for record in overrides:
        if not isinstance(record,dict) or set(record) != {"task","variant","seed","options"}:
            raise ValueError("Override requires task, variant, seed and options")
        k = tuple(record[x] for x in ("task","variant","seed"))
        if k not in keys or k in per_run or not isinstance(record["options"],dict):
            raise ValueError(f"Duplicate, unexpected or invalid override: {k}")
        per_run[k] = record["options"]
    return [dict(p, options={**defaults.get(p["variant"],{}),
                             **per_run.get((p["task"],p["variant"],p["seed"]),{})}) for p in plan]


def planned_run(plan, index):
    """Select one zero-based plan row and revalidate paper budgets before execution."""
    if not isinstance(plan, list) or index < 0 or index >= len(plan):
        raise ValueError("Plan index is outside the available rows")
    r = plan[index]
    if not isinstance(r,dict) or {"task","variant","seed","benchmark","final_step","eval_episodes"} - set(r):
        raise ValueError("Malformed plan row")
    if type(r["seed"]) is not int or r["seed"] < 0 or r["variant"] not in VARIANTS:
        raise ValueError("Invalid plan seed or variant")
    if (r["benchmark"], r["final_step"], r["eval_episodes"]) != (
            _task_benchmark(r["task"]), _task_steps(r["task"]), _episodes(r["task"])):
        raise ValueError("Plan row does not match manuscript benchmark and budget")
    if not isinstance(r.get("options",{}),dict):
        raise ValueError("Plan row options must be a JSON object")
    return r


def _sample_stats(series):
    return {"mean": fmean(series), "sd": stdev(series) if len(series) > 1 else None,
            "n": len(series)}


def _summarize_tasks(by_task, seeds, scope, tasks):
    def avg_over(selected):
        selected = tuple(selected)
        if not selected:
            return None
        return _sample_stats([fmean(by_task[t][s] for t in selected) for s in seeds])
    out = {}
    if scope == "main":
        for name in OG_FAMILIES:
            chosen = [t for t in tasks if t.startswith(name+"-singletask-")]
            if chosen:
                out[name] = avg_over(chosen)
        state_grps = [[t for t in tasks if t.startswith(name+"-singletask-")]
                      for name in OG_FAMILIES]
        state_grps = [g for g in state_grps if g]
        if state_grps:
            out["state_mean"] = _sample_stats([
                fmean(fmean(by_task[t][s] for t in g) for g in state_grps) for s in seeds])
        for name in ("visual", "locomotion", "antmaze", "adroit"):
            selected = [t for t in tasks if _task_group(t) == name]
            if selected:
                out[name] = avg_over(selected)
        d4 = [t for t in tasks if t in D4RL]
        if d4:
            out["d4rl_overall"] = avg_over(d4)
    elif scope == "table2b":
        groups = [[t for t in tasks if _task_group(t)==g] for g in GROUP_COUNTS]
        for name, selected in zip(GROUP_COUNTS, groups):
            if selected:
                out[name] = avg_over(selected)
        # Unlike Table 2(a), the five groups are weighted equally.
        if all(groups):
            out["five_group_mean"] = _sample_stats([
                fmean(fmean(by_task[t][s] for t in g) for g in groups) for s in seeds])
    else:
        for name in ("ogbench", "d4rl"):
            selected = [t for t in tasks if _task_benchmark(t)==name]
            if selected:
                out[name] = avg_over(selected)
    return out


def _protocol_settings(config):
    if not isinstance(config, dict):
        raise ValueError("Missing or malformed saved training configuration; rerun score-row")
    # Device and output location are runtime metadata, not protocol parameters.
    return {key: json.dumps(value, sort_keys=True, allow_nan=False)
            for key, value in config.items() if key not in {"device", "save_root"}}


def _expected_protocol_settings(row):
    from .sadfl import apply_fac_official_alignment
    config = configure_run(row["task"], row["seed"], row["variant"], row.get("options"))
    # The trainer applies its FAC alignment once more before saving config.json.
    settings = asdict(apply_fac_official_alignment(config, verbose=False))
    if _task_group(row["task"]) == "visual":
        from .visual import visual_settings
        settings["visual"] = visual_settings()
    return _protocol_settings(settings)


def summarize(scope, plan, rows):
    """Strictly validate plan membership and final-checkpoint seed records."""
    if not isinstance(plan, list):
        raise ValueError("Expected a list of planned runs")
    validated = [planned_run(plan, i) for i in range(len(plan))]
    expected = {(p["task"], p["variant"], p["seed"]): p for p in validated}
    if len(expected) != len(plan) or not expected:
        raise ValueError("Duplicate or empty plan")
    # An aggregate scope is not only a label: it fixes eligible tasks/variants.
    # Explicit subsets are still supported by the public planner.
    make_plan(scope, PAPER_SEEDS,
              tasks=sorted({p["task"] for p in validated}),
              variants=sorted({p["variant"] for p in validated}))
    actual = {}
    seen_runs = set()
    for r in rows:
        key = (r["task"], r["variant"], int(r["seed"]))
        if key in actual or key not in expected:
            raise ValueError(f"Duplicate or unplanned final score: {key}")
        p = expected[key]
        if int(r["final_step"]) != p["final_step"] or int(r["eval_episodes"]) != p["eval_episodes"]:
            raise ValueError(f"Wrong final step or evaluation episode count: {key}")
        saved = _protocol_settings(r.get("configuration"))
        wanted = _expected_protocol_settings(p)
        fields = [name for name in sorted(saved.keys() | wanted.keys())
                  if saved.get(name) != wanted.get(name)]
        if fields:
            raise ValueError(f"Final score configuration does not match plan: {key}: " + ", ".join(fields))
        run_id = check_run_id(r.get("run_id"))
        if run_id in seen_runs:
            raise ValueError(f"Training run reused for multiple plan entries: {run_id}")
        sources = r.get("sources")
        if not isinstance(sources, dict) or set(sources) != {"config", "csv"} or not all(
                isinstance(path, str) and Path(path).is_absolute() for path in sources.values()):
            raise ValueError("Missing original run files; regenerate with score-row")
        current = final_score_row(sources["config"], sources["csv"])
        if current != r:
            raise ValueError(f"Final score row has changed or does not match its training files: {key}")
        seen_runs.add(run_id)
        val = current["score"]
        if not math.isfinite(val):
            raise ValueError(f"Invalid score: {key}")
        actual[key] = val
    if set(actual) != set(expected):
        raise ValueError(f"Missing {len(set(expected)-set(actual))} final scores")
    grouped = defaultdict(lambda: defaultdict(dict))
    for (task, variant, seed), score in actual.items():
        grouped[variant][task][seed] = score
    out = {"variants": {}, "matched_delta_vs_full": {}}
    for variant, tasks in grouped.items():
        seeds = sorted(next(iter(tasks.values())))
        if len(seeds) != 10 or any(set(x)!=set(seeds) for x in tasks.values()):
            raise ValueError(f"Expected identical ten seeds in every task: {variant}")
        out["variants"][variant] = _summarize_tasks(tasks, seeds, scope, tasks)
        if variant != "full":
            full = grouped.get("full", {})
            if set(full) != set(tasks) or any(set(full[t])!=set(seeds) for t in tasks):
                raise ValueError(f"Full and {variant} must have matching tasks and seeds")
            delta = {t: {s: tasks[t][s]-full[t][s] for s in seeds} for t in tasks}
            out["matched_delta_vs_full"][variant] = _summarize_tasks(delta,seeds,scope,tasks)
    return out


def final_score_row(config_path, csv_path):
    """Identify exactly one evaluation at the declared final checkpoint."""
    config = Path(config_path).resolve(strict=True)
    log = Path(csv_path).resolve(strict=True)
    cfg = _load_json(config)
    if not isinstance(cfg, dict):
        raise ValueError("Malformed saved training configuration")
    run_id = check_run_id(cfg.pop("run_id", None))
    if config.name != "config.json" or log.parent != config.parent:
        raise ValueError("Configuration and metrics must belong to the same run directory")
    receipt = config.with_name("run_complete.json")
    if not receipt.is_file() or receipt.is_symlink():
        raise ValueError("Missing completed training run record")
    if _load_json(receipt) != {"run_id": run_id, "metrics_file": log.name}:
        raise ValueError("Completion record does not match the configuration and metrics file")
    with log.open(encoding="utf-8", newline="") as f:
        hits = []
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"run_id", "phase", "step"} <= set(reader.fieldnames):
            raise ValueError("Metrics do not contain a training run ID")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Duplicate metrics columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed metrics row")
            if row["run_id"] != run_id:
                raise ValueError("Metrics contain rows from a different training run")
            if row["phase"] == "eval" and int(row["step"]) == cfg["offline_steps"]:
                hits.append(row)
    if len(hits) != 1:
        raise ValueError("Expected exactly one final-checkpoint evaluation row")
    hit = hits[0]
    task = cfg["env_name"]
    benchmark = _task_benchmark(task)

    def numeric_metric(column, description):
        try:
            value = float(hit[column])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Missing or invalid {description}") from exc
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {description}")
        return value

    score = numeric_metric("record/offline_score", "final score")
    if benchmark == "d4rl":
        # D4RL normalized scores can legitimately lie outside 0–100.
        expected_score = numeric_metric("evaluation/episode.normalized_return",
                                        "D4RL normalized return")
    else:
        success = numeric_metric("evaluation/success", "OGBench success fraction")
        if not 0 <= success <= 1 or not 0 <= score <= 100:
            raise ValueError("OGBench success fraction or score is outside its valid range")
        episodes = cfg["eval_episodes"]
        if type(episodes) is not int or episodes <= 0:
            raise ValueError("OGBench requires a positive integer evaluation episode count")
        successes = success * episodes
        if not math.isclose(successes, round(successes), rel_tol=0, abs_tol=1e-8):
            raise ValueError("OGBench success fraction cannot arise from the evaluation episode count")
        expected_score = 100 * success
    if not math.isclose(score, expected_score, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Final score does not match its benchmark evaluation metric")
    return {"task": task, "variant": cfg["sadfl_variant"], "seed": cfg["seed"],
            "final_step": cfg["offline_steps"], "eval_episodes": cfg["eval_episodes"],
            "score": score, "configuration": cfg, "run_id": run_id,
            "sources": {"config": str(config), "csv": str(log)}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="cmd")
    q = sub.add_parser("plan", help="Emit exact task grids and caller-supplied seed IDs")
    q.add_argument("--scope", choices=("main","table2b","table2c"), required=True)
    q.add_argument("--seeds", default=",".join(map(str, PAPER_SEEDS)),
                   help="Ten comma-separated training seeds (default: 0–9).")
    q.add_argument("--task", action="append")
    q.add_argument("--variant", action="append", choices=VARIANTS)
    q.add_argument("--variant-options", help="JSON defaults and per-run overrides for this plan")
    q = sub.add_parser("run", help="Build or execute one benchmark run")
    q.add_argument("--task", choices=MAIN_TASKS)
    q.add_argument("--seed", type=int)
    q.add_argument("--variant", choices=VARIANTS)
    q.add_argument("--plan", help="Run a row from a frozen plan instead of supplying task/seed")
    q.add_argument("--index", type=int, help="Zero-based plan row")
    q.add_argument("--variant-config", help="Explicit JSON settings for unreported choices")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--save-root", default="logs")
    q.add_argument("--execute", action="store_true", help="Actually load data and train; omitted by default")
    q = sub.add_parser("score-row", help="Extract one final-checkpoint score from one local run")
    q.add_argument("--config", required=True)
    q.add_argument("--csv", required=True)
    q = sub.add_parser("aggregate", help="Aggregate strict final-score rows against a plan")
    q.add_argument("--scope", choices=("main","table2b","table2c"), required=True)
    q.add_argument("--plan", required=True)
    q.add_argument("--rows", required=True, help="JSON array of score-row objects")
    q = sub.add_parser("diagnose", help="Section 5.3 scoring on a frozen Full SADFL checkpoint; no training")
    q.add_argument("--task", choices=MAIN_TASKS, required=True)
    q.add_argument("--seed", type=int, required=True, help="Checkpoint training seed")
    q.add_argument("--checkpoint", required=True, help="Local pretrained Full SADFL checkpoint")
    q.add_argument("--sample-seed", type=int, required=True, help="Explicit observation/noise sampling seed")
    q.add_argument("--rows", type=int, required=True)
    q.add_argument("--fine-steps", type=int, required=True)
    q.add_argument("--trace", required=True, choices=("exact","hutch-rade","hutch-gaus"))
    q.add_argument("--probe-seeds", type=int, nargs="+",
                   help="Use the split diagnostic with two or more distinct trace seeds")
    q.add_argument("--device", default="cpu")
    q = sub.add_parser("aggregate-diagnostics", help="Pool legacy paired or split integration/trace diagnostic errors separately")
    q.add_argument("--runs", required=True, help="JSON array of diagnose outputs")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        options = _load_json(a.variant_options) if a.variant_options else None
        _dump_json(make_plan(a.scope, parse_seeds(a.seeds), a.task, a.variant, options))
    elif a.cmd == "run":
        if a.plan is not None:
            if a.index is None or any(x is not None for x in (a.task,a.seed,a.variant,a.variant_config)):
                p.error("--plan requires --index and cannot be combined with direct task/seed/variant/options")
            row = planned_run(_load_json(a.plan), a.index)
            task, seed, variant, options = row["task"], row["seed"], row["variant"], row.get("options")
        else:
            if a.index is not None or a.task is None or a.seed is None:
                p.error("Supply --task and --seed, or --plan and --index")
            task, seed, variant = a.task, a.seed, a.variant or "full"
            options = _load_json(a.variant_config) if a.variant_config else None
        cfg = configure_run(task, seed, variant, options,
                            device=a.device, save_root=a.save_root)
        _dump_json(asdict(cfg))
        if a.execute:
            from .sadfl import train_dqf
            _, _, _, run_dir, csv_path = train_dqf(cfg)
            _dump_json({"run_dir": str(run_dir), "csv_path": str(csv_path)})
    elif a.cmd == "score-row":
        _dump_json(final_score_row(a.config, a.csv))
    elif a.cmd == "diagnose":
        split_options = {}
        if a.probe_seeds is not None:
            try:
                split_options["probe_seeds"] = _validate_probe_seeds(a.probe_seeds, a.trace)
            except ValueError as exc:
                p.error(str(exc))
        _dump_json(diagnose_checkpoint(a.task, a.seed, a.checkpoint, rows=a.rows,
                  fine_steps=a.fine_steps, trace_mode=a.trace,
                  sample_seed=a.sample_seed, device=a.device, **split_options))
    elif a.cmd == "aggregate-diagnostics":
        _dump_json(summarize_diagnostics(_load_json(a.runs)))
    else:
        _dump_json(summarize(a.scope, _load_json(a.plan), _load_json(a.rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

