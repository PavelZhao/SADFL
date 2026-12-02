"""Training interface for Support-Quality Dual Flows (SQDF)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .original_sqdf import (DQFConfig, apply_fac_official_alignment,
                            configure_algorithm_variant, train_dqf)


def recommended_eval_episodes(benchmark: str, env_name: str) -> int:
    """Task-family evaluation episode counts used in the paper."""
    suite = str(benchmark).strip().lower()
    name = str(env_name).strip().lower()
    if suite == "ogbench":
        return 100
    if suite == "d4rl":
        return 100 if ("antmaze" in name or name.startswith("am-")) else 10
    raise ValueError("Unknown benchmark: " + str(benchmark))


def build_original_sqdf_config(
    *,
    benchmark: str,
    env_name: str,
    seed: int,
    device: str,
    save_root: str,
    offline_steps: int,
    eval_interval: int,
    eval_episodes: int | None,
    log_interval: int,
    save_interval: int,
    d4rl_boundary_mode: str = "strict_raw",
) -> DQFConfig:
    """Resolve the fixed SQDF adaptive configuration.

    The public runner intentionally exposes no alternative semantic mechanism.
    DQI coefficients, clipping, density-ratio gate parameters, critic structure,
    actor structure and flow solver are the historical Original SQDF values.
    """
    benchmark = str(benchmark).strip().lower()
    if benchmark not in {"ogbench", "d4rl"}:
        raise ValueError("benchmark must be 'ogbench' or 'd4rl'")
    if int(seed) < 0:
        raise ValueError("seed must be a nonnegative integer")
    if eval_episodes is None:
        eval_episodes = recommended_eval_episodes(benchmark, env_name)
    cfg = DQFConfig(
        benchmark=benchmark,
        env_name=str(env_name),
        seed=int(seed),
        device=str(device),
        save_root=str(save_root),
        offline_steps=int(offline_steps),
        eval_interval=int(eval_interval),
        eval_episodes=int(eval_episodes),
        log_interval=int(log_interval),
        save_interval=int(save_interval),
        d4rl_boundary_mode=str(d4rl_boundary_mode),
        fac_official_auto_preset=True,
        keep_user_eval_settings=True,
        official_eval_episodes=False,
        dqi_auto_scale_by_fac_lambda=True,
        dqi_lambda_ratio=0.5,
        dqi_keep_user_lambda=False,
        dqi_actor_quality_lambda=0.25,
        dqi_quality_flow_lambda=1.0,
        dqi_replay_rho=0.0,
        dqi_weight_mode="full",
        dqi_qac_enable=False,
        dqi_lrc_enable=False,
        dqi_arm_enable=False,
        dqi_ess_calibrate=False,
        dqf_disagreement_gate=False,
        dqf_drdqf_eta=None,
        dqf_drdqf_kappa=1.0,
        dqf_drdqf_margin=0.0,
        dqf_drdqf_temperature=1.0,
        dqf_drdqf_gate_min=0.0,
        dqf_drdqf_gate_max=1.0,
        dqf_drdqf_risk_normalize_dim=True,
        dqf_drdqf_logp_method="same",
        dqf_drdqf_detach_gate=True,
    )
    if benchmark == "d4rl":
        cfg = configure_algorithm_variant(
            cfg,
            variant="drdqf",
            dqi_ratio=0.5,
            keep_user_lambda=False,
        )
    else:
        cfg = configure_algorithm_variant(
            cfg,
            variant="drdqf",
            dqi_ratio=None,
            keep_user_lambda=True,
        )
    cfg.dqi_weight_mode = "full"
    cfg.dqf_drdqf_gate_min = 0.0
    cfg.dqf_drdqf_gate_max = 1.0
    cfg.dqf_drdqf_gate_transform = "sigmoid"
    cfg.algo_name = "Original-SQDF-AdaptiveDensityRatioGate-OfficialAligned"
    assert cfg.dqf_gate_type == "density_ratio_dqi"
    assert cfg.dqi_qac_enable is False
    assert cfg.dqi_lrc_enable is False
    assert cfg.dqi_arm_enable is False
    assert cfg.dqi_ess_calibrate is False
    return cfg


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SQDF.")
    parser.add_argument("--benchmark", choices=("ogbench", "d4rl"), required=True)
    parser.add_argument("--env-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offline-steps", type=int, default=1_000_000)
    parser.add_argument("--eval-interval", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="If omitted: 100 for OGBench and D4RL AntMaze; 10 for other D4RL tasks")
    parser.add_argument("--log-interval", type=int, default=10_000)
    parser.add_argument("--save-interval", type=int, default=100_000)
    parser.add_argument("--save-root", default="./logs")
    parser.add_argument(
        "--d4rl-boundary-mode",
        choices=("strict_raw", "infer", "legacy"),
        default="strict_raw",
        help=("DQI trajectory boundaries: strict_raw verifies raw-row alignment "
              "using raw timeouts OR D4RL-1.1 episode horizon; infer is approximate; "
              "legacy reproduces terminal-only segmentation"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print the frozen configuration without loading a dataset.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = build_original_sqdf_config(
        benchmark=args.benchmark,
        env_name=args.env_name,
        seed=args.seed,
        device=args.device,
        save_root=args.save_root,
        offline_steps=args.offline_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        d4rl_boundary_mode=args.d4rl_boundary_mode,
    )
    visual_options = {}
    if cfg.benchmark == "ogbench" and cfg.env_name.startswith("visual-"):
        from .visual import PIXEL_TASKS, visual_settings

        if cfg.env_name not in PIXEL_TASKS:
            raise SystemExit(f"Select one of the supported OGBench pixel tasks: {PIXEL_TASKS}")
        cfg = apply_fac_official_alignment(cfg, verbose=False)
        visual_options = {"visual": visual_settings()}
    print(json.dumps({**asdict(cfg), **visual_options}, indent=2, sort_keys=True, default=str))
    if args.dry_run:
        return 0
    Path(cfg.save_root).mkdir(parents=True, exist_ok=True)
    _, _, _, run_dir, csv_path = train_dqf(cfg)
    print(json.dumps({"run_dir": str(run_dir), "csv_path": str(csv_path)}, indent=2))
    return 0
