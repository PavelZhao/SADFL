# SADFL

## Environment and installation

Use Python 3.10 and a device-compatible PyTorch build. Install [OGBench 1.2.0](https://github.com/seohongpark/ogbench) for state and RGB experiments, or [D4RL 1.1](https://github.com/Farama-Foundation/D4RL) with Gym and MuJoCo for D4RL experiments. Obtain the benchmark datasets separately.

~~~sh
python -m pip install -e .
~~~

## Run experiments

Example: train and evaluate full SADFL on one OGBench state-input task using its built-in configuration.

~~~sh
python -m sadfl.experiments run --task cube-double-play-singletask-task2-v0 \
  --seed 0 --device cuda:0 --execute
~~~

- **Main benchmarks:** Generate a plan with `python -m sadfl.experiments plan --scope main > benchmark.json`. It covers D4RL and OGBench (state and RGB). Run a plan entry with `python -m sadfl.experiments run --plan benchmark.json --index 0 --execute`; change the index to select another entry. Seeds and task-specific hyperparameters come from the plan and the built-in task configuration.
- **Component and guidance comparisons:** Use `plan --scope table2b` for component ablations or `plan --scope table2c` for matched guidance and architecture controls; execute entries as in the main benchmark. Use `--task` and `--variant` for a subset. If the planner or runner requires a setting not supplied by the paper, provide it explicitly with `--variant-options`; do not treat a custom setting as a paper value.
- **Frozen-flow scoring:** Use `python -m sadfl.experiments diagnose --help` and supply a local full-method checkpoint, the task, training seed, sample seed, sample size, and finer step count. Choose `--trace exact` for integration error or a Hutchinson trace and explicit `--probe-seeds` for the fixed-grid comparison.

## License

[MIT](LICENSE). Benchmark assets retain their own terms.
