"""Paper-facing SADFL configurations; importing this module does not train."""
import argparse
import copy
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev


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


def score_resolution_metrics(agent, dataset, cfg):
    """Paired 10-step/finer comparisons, keeping sampled actions fixed."""
    import numpy as np
    import torch
    n = min(dataset.size, cfg.sadfl_diagnostic_rows)
    if n < 1:
        raise ValueError("The diagnostic requires at least one logged observation")
    rng = np.random.default_rng(cfg.seed + 1013)
    rows = rng.choice(dataset.size, size=n, replace=False)
    devices = ([agent.device.index if agent.device.index is not None else torch.cuda.current_device()]
               if agent.device.type == "cuda" else [])
    lerr, gerr = 0.0, 0.0
    eta = cfg.dqf_drdqf_eta or cfg.dqi_eta
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg.seed + 1013)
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
    return dict(rows=n, coarse_steps=10, fine_steps=cfg.sadfl_diagnostic_steps,
                trace_mode=cfg.sadfl_diagnostic_trace,
                log_score_mae=lerr/(4*n), gate_mae=gerr/n)


PAPER_SEEDS = tuple(range(10))


def parse_seeds(source):
    seeds = tuple(map(int, source.split(",")))
    if len(seeds) != 10 or len(set(seeds)) != 10 or min(seeds) < 0:
        raise ValueError("Provide the ten distinct, nonnegative training seed IDs")
    return seeds


def make_plan(scope, seeds, tasks=None, variants=None):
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
    return [dict(task=t, benchmark=_task_benchmark(t), variant=v, seed=i,
                 final_step=_task_steps(t), eval_episodes=_episodes(t))
            for t in tasks for v in variants for i in seeds]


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


def summarize(scope, plan, rows):
    """Strictly validate plan membership and final-checkpoint seed records."""
    expected = {(p["task"], p["variant"], int(p["seed"])): p for p in plan}
    if len(expected) != len(plan) or not expected:
        raise ValueError("Duplicate or empty plan")
    actual = {}
    for r in rows:
        key = (r["task"], r["variant"], int(r["seed"]))
        if key in actual or key not in expected:
            raise ValueError(f"Duplicate or unplanned final score: {key}")
        p = expected[key]
        if int(r["final_step"]) != p["final_step"] or int(r["eval_episodes"]) != p["eval_episodes"]:
            raise ValueError(f"Wrong final step or evaluation episode count: {key}")
        val = float(r["score"])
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
    cfg = _load_json(config_path)
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        hits = [row for row in csv.DictReader(f)
                if row["phase"] == "eval" and int(row["step"]) == cfg["offline_steps"]]
    if len(hits) != 1:
        raise ValueError("Expected exactly one final-checkpoint evaluation row")
    hit = hits[0]
    task = cfg["env_name"]
    if task in D4RL and not hit.get("evaluation/episode.normalized_return"):
        raise ValueError("D4RL results require normalized return; raw-score fallback is not reportable")
    return {"task": task, "variant": cfg["sadfl_variant"], "seed": cfg["seed"],
            "final_step": cfg["offline_steps"], "eval_episodes": cfg["eval_episodes"],
            "score": float(hit["record/offline_score"])}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="cmd")
    q = sub.add_parser("plan", help="Emit exact task grids and caller-supplied seed IDs")
    q.add_argument("--scope", choices=("main","table2b","table2c"), required=True)
    q.add_argument("--seeds", default=",".join(map(str, PAPER_SEEDS)),
                   help="Ten comma-separated training seeds (default: 0–9).")
    q.add_argument("--task", action="append")
    q.add_argument("--variant", action="append", choices=VARIANTS)
    q = sub.add_parser("run", help="Build or execute one benchmark run")
    q.add_argument("--task", required=True, choices=MAIN_TASKS)
    q.add_argument("--seed", required=True, type=int)
    q.add_argument("--variant", choices=VARIANTS, default="full")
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
    a = p.parse_args(argv)
    if a.cmd == "plan":
        _dump_json(make_plan(a.scope, parse_seeds(a.seeds), a.task, a.variant))
    elif a.cmd == "run":
        from dataclasses import asdict
        cfg = configure_run(a.task, a.seed, a.variant,
                            _load_json(a.variant_config) if a.variant_config else None,
                            device=a.device, save_root=a.save_root)
        _dump_json(asdict(cfg))
        if a.execute:
            from .sadfl import train_dqf
            _, _, _, run_dir, csv_path = train_dqf(cfg)
            _dump_json({"run_dir": str(run_dir), "csv_path": str(csv_path)})
    elif a.cmd == "score-row":
        _dump_json(final_score_row(a.config, a.csv))
    else:
        _dump_json(summarize(a.scope, _load_json(a.plan), _load_json(a.rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

