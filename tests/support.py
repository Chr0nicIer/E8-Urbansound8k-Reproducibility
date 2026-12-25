"""Synthetic result fixtures for runner tests; no training or dataset required."""

from __future__ import annotations

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from src.io_utils import json_fingerprint, write_json
from src.results import seal_result, transfer_provenance
from src.runner import (
    ROOT,
    Task,
    config_fingerprint,
    expected_identity,
    materialize_configs,
    stage_dir,
    task_config,
)


def reduced_configs(directory: Path) -> Path:
    configs = directory / "configs"
    (configs / "stage1").mkdir(parents=True, exist_ok=True)
    for name in ("original_us8k", "official_corrected", "random_corrected"):
        config = yaml.safe_load((ROOT / "configs/stage1" / f"{name}.yaml").read_text())
        config["folds"] = [1]
        if name == "original_us8k":
            config["seeds"] = [42]
        else:
            config["repeats"] = config["repeats"][:1]
        _ = (configs / "stage1" / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config = yaml.safe_load((ROOT / "configs/transfer_esc50.yaml").read_text())
    config.update(variants=["full", "clean"], repeats=config["repeats"][:1], folds=[1])
    _ = (configs / "transfer_esc50.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return configs


def provenance(run_root: Path, task: Task) -> dict[str, Any]:
    config = task_config(run_root, task)
    values = {
        "stage": task.experiment,
        "variant": task.variant,
        "repeat": task.repeat,
        "train_seed": task.seed,
        "esc50_metadata_sha256": "esc-metadata",
        "training_sha256": json_fingerprint(config["training"]),
        "validation_sha256": "validation",
    }
    if task.experiment == "source":
        values["urban_metadata_sha256"] = "urban-metadata"
    else:
        values.update(fold=task.fold, source_checkpoint_sha256="source-checkpoint")
    return transfer_provenance(values)


@contextmanager
def synthetic_facts():
    with patch("src.runner._corrected_split_facts", return_value=(2, "urban-metadata")), patch(
        "src.runner.expected_provenance", side_effect=provenance
    ), patch("src.runner.sha256", return_value="urban-metadata"):
        yield


def predictions(path: Path, size: int, transfer: bool) -> None:
    fields = ["source_index", "y_true", "y_pred", "correct"]
    fields += ["urban_overlap", "src_file"] if transfer else ["fsid_in_development", "fsid_class_in_development"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(size):
            row = {"source_index": index, "y_true": 0, "y_pred": 0, "correct": True}
            if transfer:
                row.update(urban_overlap=False, src_file=index)
            else:
                row.update(fsid_in_development=False, fsid_class_in_development=False)
            writer.writerow(row)


def make_result(run_root: Path, task: Task) -> None:
    directory = task.directory(run_root)
    directory.mkdir(parents=True, exist_ok=True)
    identity = expected_identity(run_root, task)
    for name in ("best.pt", "history.csv", "environment.txt", "split.csv"):
        _ = (directory / name).write_text(f"{task.key}:{name}\n")
    if task.experiment == "original_us8k":
        _ = (directory / "report-entry.txt").write_text(f"US8K fold : {task.fold}\n[0.75]\n")
        summary = {"complete": True, "train_seed": task.seed, "fold": task.fold,
                   "test_accuracy": 0.75, "identity": identity}
    elif task.stage == 1:
        write_json(directory / "split_audit.json", {"test_size": 2})
        predictions(directory / "predictions.csv", 2, False)
        summary = {"complete": True, "repeat": task.repeat, "fold": task.fold,
                   "train_seed": task.seed, "identity": identity}
    elif task.experiment == "source":
        facts = provenance(run_root, task)
        write_json(directory / "source_manifest.json", {
            "variant": task.variant, "train_seed": task.seed,
            "esc50_metadata_sha256": facts["esc50_metadata_sha256"],
        })
        summary = {"complete": True, **facts, "identity": identity}
    else:
        facts = provenance(run_root, task)
        write_json(directory / "split_audit.json", {"test_size": 400})
        predictions(directory / "predictions.csv", 400, True)
        summary = {"complete": True, **facts, "identity": identity}
    write_json(directory / "run.json", summary)
    _ = seal_result(directory, identity, config_fingerprint(run_root, task.stage), ROOT)


def prepare_run(directory: Path, stage: int) -> Path:
    run = directory / "run"
    configs = reduced_configs(directory)
    materialize_configs(run, stage, configs)
    return run


def state(run: Path, stage: int) -> dict[str, Any]:
    return json.loads((stage_dir(run, stage) / "state.json").read_text())
