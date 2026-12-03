# SADFL: Support-Anchored Dual-Flow Learning for Offline Reinforcement Learning

SADFL supports vector observations and OGBench RGB observations.

SADFL trains two conditional flow models with distinct roles: an unweighted support flow for the logged behavior distribution and conservative critic scores, and a fixed-DQI-weighted quality flow for policy guidance. Shared-noise proposals are combined using cross-flow numerical scores and endpoint disagreement to train a one-step actor. At deployment, the one-step actor consumes the observation features directly.

## What is included

- `src/sadfl/sadfl.py`: training model, fixed DQI preprocessing, flows, actor, critic and evaluation utilities.
- `src/sadfl/visual.py`: OGBench RGB preprocessing and frame stacking.
- `src/sadfl/d4rl_boundaries.py`: trajectory-boundary recovery for D4RL 1.1 datasets.
- `src/sadfl/runner.py` and `scripts/train.py`: training entry point and task-family evaluation settings.
- `notebooks/SADFL_Training.ipynb`: optional two-cell training interface.
- `tests/`: lightweight synthetic-data tests for key losses and dataset handling.

## Requirements

Python 3.10 is recommended. Training needs a CUDA-enabled PyTorch installation. Install the applicable PyTorch build for your GPU, and the relevant benchmark package with its system dependencies:

- OGBench 1.2.0 for OGBench environments;
- D4RL 1.1, Gym and MuJoCo for D4RL environments.

Then install the SADFL Python package:

```bash
python -m pip install -e .
```

`requirements.txt` and `environment.yml` provide the main research dependencies. Please consult the benchmark projects for environment assets and datasets.

## Run

A configuration-only check that does not download data or train:

```bash
python scripts/train.py --benchmark ogbench \
  --env-name cube-double-play-singletask-task2-v0 \
  --seed 0 --device cuda:0 --dry-run
```

A D4RL configuration-only check:

```bash
python scripts/train.py --benchmark d4rl \
  --env-name antmaze-umaze-v2 \
  --seed 0 --device cuda:0 --dry-run
```

Remove `--dry-run` to start training with the installed environment and dataset. Pass `--save-root <directory>` to set the output location. The defaults are 1 million actor-critic updates and evaluation every 100,000 updates. **Evaluation uses 100 episodes per seed for OGBench and D4RL AntMaze; D4RL Locomotion and Adroit use 10.** The manuscript reports SADFL final-checkpoint averages across ten independent training seeds; this entry point runs one seed per invocation. Set the actual seed IDs according to the experiment record.

For additional command-line options:

```bash
python scripts/train.py --help
```

The two-cell notebook uses the same configuration and training functions.

### OGBench RGB observations

```bash
python scripts/train.py --benchmark ogbench \
  --env-name visual-cube-double-play-singletask-task1-v0 \
  --seed 0 --device cuda:0
```

The RGB preset follows [FAC](https://github.com/JongseongChae/FAC): `impala_small` encoders, a three-frame stack, and paired random shifts (padding 3; applied to half of training batches). Evaluation does not augment the frames. DQI uses fixed pooled RGB features for its neighborhood term before fitting the flows. The one-step actor checkpoint contains its visual encoder.

The RGB option supports `cube-single`, `cube-double`, `scene`, `puzzle-3x3`, and `puzzle-4x4` in the `visual-<task>-play-singletask-task1-v0` form. Defaults are 125 flow pretraining epochs and 500,000 actor-critic updates, with 100 evaluation episodes every 100,000 updates.


## DQI trajectory boundaries

Full DQI requires ordered trajectories and identifiable episode boundaries. For D4RL, the default `--d4rl-boundary-mode strict_raw` uses raw dataset information (including the episode horizon when no `timeouts` field exists) to verify the Q-learning transitions and recover boundaries. Bellman continuation flags are kept distinct. `legacy` explicitly uses terminal-only segmentation; `infer` is an approximate fallback. These modes can produce different DQI weights and should not be mixed when reporting results.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License and attribution

The released source is available under the [MIT License](LICENSE). Benchmark environments, dependencies, and datasets are obtained separately and retain their own terms. For the flow-based conservative actor–critic background, see [Flow Actor-Critic (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c4e7c50f41480db1de200689c9c8f32d-Abstract-Conference.html).

## Manuscript experiment entry points

Install the benchmark releases listed above. These commands configure, run, and summarize the manuscript’s experiment designs.

    python -m sadfl.experiments plan --scope main --seeds <ten-comma-separated-training-seeds>
    python -m sadfl.experiments plan --scope table2b --seeds <ten-comma-separated-training-seeds>
    python -m sadfl.experiments run --task cube-double-play-singletask-task2-v0 --seed 0 --variant uniform_second_flow

The main plan enumerates 50 OGBench state goals, five RGB tasks, and 23 D4RL tasks. Table 2(b) enumerates both cube families, Scene, and the three D4RL domains. Supply the ten actual training seed IDs; the single-run seed above is an example. Run prints the resolved configuration by default; add --execute to start training. State-based runs retain replay-size-dependent flow-pretraining batch sizes; actor–critic and RGB pretraining use 256.

### Controlled comparisons

| Manuscript design | Variant | Scope of change |
| --- | --- | --- |
| Table 2(b) | full, support_only, quality_only | Full, support endpoint without a trained quality flow, or quality endpoint with the support critic retained |
| Table 2(b) | uniform_second_flow, shuffled_dqi | Change only the quality-flow weights; retain the adaptive gate and support critic |
| Table 2(b) | quality_flow_critic | Switch both penalty-action scores and logged thresholds to the quality flow; leave TD regression unweighted |
| Table 2(b) | fixed_half, evidence_only, disagreement_only, independent_noise | Change only the indicated gate weight, gate input, or proposal-noise coupling |
| Table 2(c) | shared_two_head_flow | Share encoder/hidden trunk, keep separate velocity heads, step shared parameters once |
| Table 2(c) | critic_weighted_flow | Supply a matching frozen reference critic checkpoint and explicit critic_weight_reducer (mean/min) and critic_weight_transform (rank_exp/score_exp) |
| Table 2(c) | dqi_perturbation | Supply a dqi_profile for each comparison; DQI coefficient, sparse reward criterion, neighbor, temperature and clipping changes do not vary the gate evidence scale |
| Table 2(c) | hard_endpoint, critic_selected_endpoint, latent_interpolation | Supply endpoint_threshold, endpoint_q_reducer (mean/min), or latent_anchor (source/inverse_both), respectively |

Provide the variant settings via --variant-config <json-file>. For Table 2(c), specify the matched task IDs with one --task per task and use the same list for the Full reference and each control. Run and aggregate different DQI perturbation profiles separately against the same frozen Full plan. Support-only keeps Full SADFL’s D4RL distillation coefficient to isolate the reference change.

For the §5.3 numerical comparison, run Full with variant JSON containing diagnostic_rows, diagnostic_steps (>10), and diagnostic_trace (exact, hutch-rade, or hutch-gaus). It reuses frozen action pairs for coarse/fine scoring and records log-score and gate mean absolute differences in score_resolution.json, without changing the actor objective. An exact trace isolates integration resolution; a stochastic trace includes probe effects. Set the diagnostic row count, fine resolution and trace method explicitly in the run configuration.

### Final-checkpoint aggregation

Use the score-row subcommand with --config <run/config.json> and --csv <run/log.csv> to extract one final checkpoint row. Collect the resulting objects into one JSON array. Use the aggregate subcommand with --scope <main|table2b|table2c>, --plan <plan.json>, and --rows <rows.json>. Aggregation validates task/seed membership, final update budgets, episode counts, and normalized D4RL scores. It reports across-seed sample SDs, D4RL equal-task averages, an equal-state-category OGBench mean, a separate RGB mean, and matched differences from Full SADFL. Table 2(b) weights its five groups equally. For explicitly selected Table 2(c) tasks, tasks within each benchmark receive equal weight. Published baseline scores retain their sources’ protocols and are not generated by this runner.
