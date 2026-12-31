import csv
from pathlib import Path

from sadfl.experiments import final_score_row
from sadfl.run_records import begin_run, complete_run


def make_record(root, config, score=1.0, *, normalized=True, completed=True, source_score=None):
    directory, log, run_id = begin_run(root, "synthetic", config)
    log = Path(log)
    metric = ("evaluation/success" if "singletask" in config["env_name"]
              else "evaluation/episode.normalized_return")
    source = score / 100 if metric == "evaluation/success" else score
    if source_score is not None:
        source = source_score
    with log.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "phase", "step", "record/offline_score",
                         metric])
        writer.writerow([run_id, "ac", 1, "", ""])
        writer.writerow([run_id, "eval", config["offline_steps"], score,
                         source if normalized else ""])
    if completed:
        complete_run(directory, log, run_id)
    return Path(directory) / "config.json", log


def score_record(root, config, score):
    return final_score_row(*make_record(root, config, score))
