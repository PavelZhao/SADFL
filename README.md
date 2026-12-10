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

The task presets set training budgets, evaluation intervals, and preprocessing for state and RGB inputs. Keep the D4RL boundary mode fixed within comparisons.

## Run experiments

- **Benchmarks.** Use `plan --scope main` for the OGBench state and RGB tasks and the D4RL tasks.
- **Component ablations.** Compare the full method with the behavior, quality, weighting, and critic controls in the [component plan](src/sadfl/experiments.py#L503-L507).
- **Guidance and architecture controls.** Pair the full method with the selected control using the [matched control plan](src/sadfl/experiments.py#L508-L525). Use `--task` and `--variant` to narrow the comparison. Pass `--variant-options` when a control needs a checkpoint or settings.
- **Frozen-flow scoring.** Use `diagnose` with a full-method checkpoint and `--trace exact` to compare integration resolutions. Add `--trace hutch-rade` or `--trace hutch-gaus` and `--probe-seeds` to compare trace estimates on a fixed grid. No training is needed.

```sh
python -m sadfl.experiments plan --scope main > benchmark.json
python -m sadfl.experiments run --plan benchmark.json --index 0 --execute
```

Plans use ten seeds per task by default; run each zero-based index in the chosen plan. Collect per-run results with `score-row`, then use `aggregate` with the same plan and scope. Keep each completed run’s configuration, metrics, and completion record together locally. Aggregation reopens these files; if you move a run, regenerate its score row at the new location. Use `python -m sadfl.experiments --help` for commands and options.

## Tests and license

```sh
python -m unittest discover -s tests -v
```

[MIT License](LICENSE). Benchmark assets retain their own terms. See [Flow Actor-Critic](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c4e7c50f41480db1de200689c9c8f32d-Abstract-Conference.html) for background.
