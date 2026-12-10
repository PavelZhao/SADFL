"""Bind local experiment artifacts to one invocation of the trainer."""
import json
import os
from pathlib import Path
from uuid import UUID, uuid4


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def begin_run(root, name, settings):
    run_id = uuid4().hex
    directory = Path(root) / f"{name}_{run_id}"
    directory.mkdir(parents=True, exist_ok=False)
    _write_json(directory / "config.json", {**settings, "run_id": run_id})
    return str(directory), str(directory / "metrics.csv"), run_id


def complete_run(run_dir, csv_path, run_id):
    _write_json(Path(run_dir) / "run_complete.json",
                {"run_id": run_id, "metrics_file": Path(csv_path).name})


def check_run_id(run_id):
    if not isinstance(run_id, str) or len(run_id) != 32:
        raise ValueError("Missing or invalid training run ID")
    try:
        parsed = UUID(hex=run_id)
    except ValueError as exc:
        raise ValueError("Missing or invalid training run ID") from exc
    if parsed.version != 4 or parsed.hex != run_id:
        raise ValueError("Missing or invalid training run ID")
    return run_id
