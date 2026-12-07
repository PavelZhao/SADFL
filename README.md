# SADFL: Support-Anchored Dual-Flow Learning

SADFL uses an unweighted support flow for the critic's density reference and a DQI-weighted quality flow for actor guidance. Both proposals use the same noise and are combined during training. Deployment uses the one-step actor.

## Install

Use Python 3.10 and the PyTorch build for your device. Install [OGBench 1.2.0](https://github.com/seohongpark/ogbench) for OGBench, or [D4RL 1.1](https://github.com/Farama-Foundation/D4RL) with Gym and MuJoCo for D4RL. Benchmark datasets are obtained separately. Dependency files are [requirements.txt](requirements.txt) and [environment.yml](environment.yml).

```bash
python -m pip install -e .
```

## Train and evaluate

```bash
python -m sadfl.experiments run --task cube-double-play-singletask-task2-v0 --seed 0
python -m sadfl.experiments run --task antmaze-umaze-v2 --seed 0 --device cuda:0 --execute
python -m sadfl.experiments run --task visual-cube-double-play-singletask-task1-v0 --seed 0 --execute
```

`run` prints the resolved configuration unless `--execute` is supplied. Use `--save-root` to set the output directory. For one-task training with custom budgets, use `python scripts/train.py --help` or [the training notebook](notebooks/SADFL_Training.ipynb).

- Actor–critic training uses 1,000,000 updates for state inputs and 500,000 for RGB. Flow pretraining uses 125 or 250 epochs by task preset. Both stages use Adam, learning rate 3e-4 and batch size 256.
- Evaluation runs every 100,000 updates: 100 episodes for OGBench and D4RL AntMaze, 10 for D4RL Locomotion and Adroit.
- The RGB preset follows [FAC](https://github.com/JongseongChae/FAC), with `impala_small`, three-frame stacking, and paired training shifts (padding 3, probability 0.5; no shifts at evaluation). DQI uses pooled RGB features for neighbor search. The five tasks are Cube Single, Cube Double, Scene, Puzzle 3×3, and Puzzle 4×4.
- The D4RL default `strict_raw` recovers DQI trajectory boundaries from raw data without changing Bellman continuation flags. The direct training CLI also accepts `--d4rl-boundary-mode infer` or `legacy`; keep boundary mode fixed within a comparison.

## Run matched experiments

```bash
python -m sadfl.experiments plan --scope main > main.json
python -m sadfl.experiments plan --scope table2b > component-plan.json
python -m sadfl.experiments plan --scope table2c \
  --task cube-double-play-singletask-task2-v0 \
  --variant full --variant shared_two_head_flow > shared.json
python -m sadfl.experiments run --plan shared.json --index 10 --execute
```

The main plan covers 50 OGBench state tasks, five RGB tasks, and 23 D4RL tasks. The component plan covers both Cube families, Scene, and all three D4RL domains. Matched plans use ten distinct seeds per task, defaulting to `0,1,2,3,4,5,6,7,8,9`; use `--seeds` to supply a different list. Plan indices are zero-based. For a matched subset, repeat `--task` and include `--variant full` alongside the desired control.

Use `--variant-config FILE` for one direct run or `--variant-options FILE` when building a plan. Plan files accept a `defaults` object keyed by variant, plus optional `overrides` entries with `task`, `variant`, `seed`, and `options`.

- Presets requiring no extra options: `full`, `support_only`, `quality_only`, `uniform_second_flow`, `shuffled_dqi`, `quality_flow_critic`, `fixed_half`, `evidence_only`, `disagreement_only`, `independent_noise`, and `shared_two_head_flow`. Uniform and shuffled weights retain the adaptive gate and support critic.
- `critic_weighted_flow`: local `critic_checkpoint`, `critic_weight_reducer` (`mean` or `min`), and `critic_weight_transform` (`rank_exp` or `score_exp`).
- `dqi_perturbation`: a `dqi_profile` with the DQI coefficients, sparse reward criterion, neighbor settings, temperature, or clipping bounds to change. Use one profile per matched comparison.
- `hard_endpoint`: `endpoint_threshold`. `critic_selected_endpoint`: `endpoint_q_reducer` (`mean` or `min`). `latent_interpolation`: `latent_anchor` (`source` or `inverse_both`).

Extract each final checkpoint with `score-row`. Collect the JSON objects into an array, then aggregate against the same plan and scope:

```bash
python -m sadfl.experiments score-row --config RUN/config.json --csv RUN/TRAINING.csv
python -m sadfl.experiments aggregate --scope table2c --plan shared.json --rows rows.json
```

## Check frozen-flow scoring

Use a local Full SADFL checkpoint and supply the task, checkpoint training seed, sampling seed, observation count, finer integration step count, and trace mode. The command fixes the action pairs and does not train.

```bash
python -m sadfl.experiments diagnose --task "$TASK" --seed "$TRAIN_SEED" \
  --checkpoint "$CHECKPOINT" --rows "$ROWS" --sample-seed "$SAMPLE_SEED" \
  --fine-steps "$FINE_STEPS" --trace exact
python -m sadfl.experiments aggregate-diagnostics --runs diagnostics.json
```

For pooling, collect the diagnostic JSON objects without `--probe-seeds` into an array and use the same finer resolution. To distinguish discretization from trace sampling, use `--trace hutch-rade` or `hutch-gaus` with `--probe-seeds` and at least two distinct IDs. `exact_resolution` compares exact traces at the two step counts; `fixed_grid_trace` compares exact and stochastic traces on the finer grid. These are separate contrasts, reported per run rather than fed into `aggregate-diagnostics`. To run the original comparison during Full training, set `diagnostic_rows`, `diagnostic_steps`, and `diagnostic_trace` in the variant JSON.

## Tests and license

```bash
python -m unittest discover -s tests -v
```

[MIT License](LICENSE). Benchmark assets retain their own terms. See [Flow Actor-Critic](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c4e7c50f41480db1de200689c9c8f32d-Abstract-Conference.html) for the conservative actor–critic background.
