# SADFL: Support-Anchored Dual-Flow Learning for Offline Reinforcement Learning

SADFL supports vector observations and OGBench RGB observations. The Python package retains its original `sqdf` module name for compatibility with the training scripts.

SADFL trains two conditional flow models with distinct roles: an unweighted support flow for the logged behavior distribution and conservative critic scores, and a fixed-DQI-weighted quality flow for policy guidance. Shared-noise proposals are combined using cross-flow numerical scores and endpoint disagreement to train a one-step actor. At deployment, the one-step actor consumes the observation features directly.

## What is included

- `src/sqdf/original_sqdf.py`: training model, fixed DQI preprocessing, flows, actor, critic and evaluation utilities.
- `src/sqdf/visual.py`: OGBench RGB preprocessing and frame stacking.
- `src/sqdf/d4rl_boundaries.py`: trajectory-boundary recovery for D4RL 1.1 datasets.
- `src/sqdf/runner.py` and `scripts/train.py`: training entry point and task-family evaluation settings.
- `notebooks/SQDF_Training.ipynb`: optional two-cell training interface.
- `tests/`: lightweight synthetic-data tests for key losses and dataset handling.

## Requirements

Python 3.10 is recommended. Training needs a CUDA-enabled PyTorch installation. Install the applicable PyTorch build for your GPU, and the relevant benchmark package with its system dependencies:

- OGBench 1.2.0 for OGBench environments;
- D4RL 1.1, Gym and MuJoCo for D4RL environments.

Then install the SQDF Python package:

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
