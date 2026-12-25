"""Aggregate and compare ESC-50 transfer and US8K source results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score

from src.evaluation.core import (
    classification_metrics,
    cluster_interval,
    resolve_from_root,
)

ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path) as file:
        return yaml.safe_load(file)


def evaluate_source(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path | None = None,
) -> None:
    config = load_config(config_path)
    root = Path(project_root).resolve() if project_root is not None else ROOT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    shared_fsids = None
    for variant in config["variants"]:
        for repeat_index, repeat in enumerate(config["repeats"]):
            seed = repeat["train_seed"]
            directory = resolve_from_root(config["source_output_dir"], root) / variant / f"seed_{seed}"
            summary_path = directory / "run.json"
            manifest_path = directory / "source_manifest.json"
            if not summary_path.exists() or not manifest_path.exists():
                raise FileNotFoundError(f"Missing source result: {directory}")
            summary = json.loads(summary_path.read_text())
            manifest = json.loads(manifest_path.read_text())
            if not summary.get("complete"):
                raise ValueError(f"Incomplete source result: {directory}")
            if shared_fsids is None:
                shared_fsids = manifest["shared_fsids"]
            elif shared_fsids != manifest["shared_fsids"]:
                raise ValueError("Source overlap manifests differ")
            rows.append(
                {
                    "variant": variant,
                    "repeat": repeat_index,
                    "train_seed": seed,
                    "train_size": manifest["train_size"],
                    "validation_size": manifest["validation_size"],
                    "best_epoch": summary["best_epoch"],
                    "best_validation_accuracy": summary["best_validation_accuracy"],
                    "epochs_completed": summary["epochs_completed"],
                    "runtime_seconds": summary["runtime_seconds"],
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No source runs configured")
    _ = frame.to_csv(output_dir / "source_pretraining_summary.csv", index=False)
    metadata = {
        "stage": "source",
        "complete_runs": len(frame),
        "variants": list(config["variants"]),
        "seeds": [repeat["train_seed"] for repeat in config["repeats"]],
        "shared_fsids": shared_fsids,
        "shared_fsid_count": len(shared_fsids or []),
        "esc50_commit": config["esc50_commit"],
    }
    _ = (output_dir / "transfer_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_target_predictions(config: dict[str, Any], project_root: str | Path | None = None):
    root = Path(project_root).resolve() if project_root is not None else ROOT
    predictions = {}
    rows = []
    for variant in config["variants"]:
        for repeat_index, repeat in enumerate(config["repeats"]):
            frames = []
            for fold in config["folds"]:
                path = (
                    resolve_from_root(config["target_output_dir"], root)
                    / variant
                    / f"repeat_{repeat_index:02d}"
                    / f"fold_{fold:02d}"
                    / "predictions.csv"
                )
                if not path.exists():
                    raise FileNotFoundError(f"Missing target predictions: {path}")
                frames.append(pd.read_csv(path))
            combined = pd.concat(frames, ignore_index=True)
            if len(combined) != 2000 or combined["source_index"].nunique() != 2000:
                raise ValueError(f"Expected one prediction per ESC-50 clip: {variant} repeat {repeat_index}")
            predictions[(variant, repeat_index)] = combined
            fold_accuracy = combined.groupby("fold").apply(
                lambda frame: accuracy_score(frame["y_true"], frame["y_pred"]), include_groups=False
            )
            row = {
                "variant": variant,
                "repeat": repeat_index,
                "train_seed": repeat["train_seed"],
                "fold_accuracy_mean": float(fold_accuracy.mean()),
                "fold_accuracy_std": float(fold_accuracy.std(ddof=1)),
            }
            for subset, frame in (
                ("all", combined),
                ("overlap", combined[combined["urban_overlap"]]),
                ("nonoverlap", combined[~combined["urban_overlap"]]),
            ):
                values = classification_metrics(frame)
                row[f"{subset}_accuracy"] = values["accuracy"]
                row[f"{subset}_macro_f1"] = values["macro_f1"]
                row[f"{subset}_count"] = values["count"]
            rows.append(row)
    return predictions, pd.DataFrame(rows)


def bootstrap_difference(left: pd.DataFrame, right: pd.DataFrame, samples: int, seed: int) -> dict[str, Any]:
    paired = left[["source_index", "src_file", "correct"]].merge(
        right[["source_index", "correct"]],
        on="source_index",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("Transfer comparisons require the same test clips in both variants")
    if paired.empty:
        return {
            "delta_accuracy": float("nan"),
            "ci_95_lower": float("nan"),
            "ci_95_upper": float("nan"),
            "test_clip_count": 0,
            "bootstrap_samples": 0,
            "src_file_clusters": 0,
        }
    differences = paired["correct_left"].to_numpy(dtype=float) - paired["correct_right"].to_numpy(dtype=float)
    groups = paired.groupby("src_file", sort=False).indices
    lower, upper = cluster_interval(differences, groups, samples, seed)
    return {
        "delta_accuracy": float(differences.mean()),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "test_clip_count": len(paired),
        "bootstrap_samples": samples,
        "src_file_clusters": len(groups),
    }


def evaluate_target(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path | None = None,
) -> None:
    config = load_config(config_path)
    if not config["variants"] or not config["repeats"]:
        raise ValueError("Target evaluation requires non-empty variants and repeats")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions, repeat_metrics = load_target_predictions(config, project_root)
    repeat_metrics.to_csv(output_dir / "metrics_by_repeat.csv", index=False)
    summary = repeat_metrics.groupby("variant").agg(
        repeats=("repeat", "count"),
        fold_accuracy_mean=("fold_accuracy_mean", "mean"),
        fold_accuracy_std_across_repeats=("fold_accuracy_mean", "std"),
        pooled_accuracy_mean=("all_accuracy", "mean"),
        pooled_accuracy_std=("all_accuracy", "std"),
        pooled_macro_f1_mean=("all_macro_f1", "mean"),
        overlap_accuracy_mean=("overlap_accuracy", "mean"),
        nonoverlap_accuracy_mean=("nonoverlap_accuracy", "mean"),
    ).reset_index()
    _ = summary.to_csv(output_dir / "summary.csv", index=False)
    rows = []
    samples = config["evaluation"]["bootstrap_samples"]
    bootstrap_seed = config["evaluation"]["bootstrap_seed"]
    variants = set(config["variants"])
    comparison_specs = [
        (comparison, left_variant)
        for comparison, left_variant in (("full-clean", "full"), ("random-control-clean", "random-control"))
        if left_variant in variants and "clean" in variants
    ]
    for repeat_index in range(len(config["repeats"])):
        for comparison, left_variant in comparison_specs:
            left = predictions[(left_variant, repeat_index)]
            right = predictions[("clean", repeat_index)]
            for subset in ("all", "overlap", "nonoverlap"):
                if subset == "overlap":
                    left_subset = left[left["urban_overlap"]]
                    right_subset = right[right["urban_overlap"]]
                elif subset == "nonoverlap":
                    left_subset = left[~left["urban_overlap"]]
                    right_subset = right[~right["urban_overlap"]]
                else:
                    left_subset, right_subset = left, right
                row = {
                    "repeat": repeat_index,
                    "comparison": comparison,
                    "subset": subset,
                    "delta_macro_f1": classification_metrics(left_subset)["macro_f1"] - classification_metrics(right_subset)["macro_f1"],
                    **bootstrap_difference(left_subset, right_subset, samples, bootstrap_seed + repeat_index),
                }
                if subset == "all":
                    fold_means = repeat_metrics.loc[
                        repeat_metrics["repeat"] == repeat_index
                    ].set_index("variant")["fold_accuracy_mean"]
                    row["delta_fold_mean_accuracy"] = fold_means[left_variant] - fold_means["clean"]
                rows.append(row)
    if rows:
        comparisons = pd.DataFrame(rows)
    else:
        comparisons = pd.DataFrame(columns=cast(Any, [
            "repeat", "comparison", "subset", "delta_macro_f1", "delta_accuracy",
            "ci_95_lower", "ci_95_upper", "test_clip_count", "bootstrap_samples",
            "src_file_clusters", "delta_fold_mean_accuracy",
        ]))
    _ = comparisons.to_csv(output_dir / "paired_comparisons_by_repeat.csv", index=False)
    comparison_summary = comparisons.groupby(["comparison", "subset"]).agg(
        repeats=("repeat", "count"),
        test_clip_count=("test_clip_count", "first"),
        src_file_clusters=("src_file_clusters", "first"),
        delta_accuracy_mean=("delta_accuracy", "mean"),
        delta_accuracy_std=("delta_accuracy", "std"),
        delta_macro_f1_mean=("delta_macro_f1", "mean"),
        delta_fold_mean_accuracy_mean=("delta_fold_mean_accuracy", "mean"),
    ).reset_index()
    _ = comparison_summary.to_csv(output_dir / "paired_comparison_summary.csv", index=False)
    manifest = {
        "target": "ESC-50",
        "variants": list(config["variants"]),
        "runs_per_variant": len(config["repeats"]) * len(config["folds"]),
        "total_target_runs": len(config["variants"]) * len(config["repeats"]) * len(config["folds"]),
        "primary_comparisons": [comparison for comparison, _ in comparison_specs],
        "subsets": ["all", "overlap", "nonoverlap"],
        "bootstrap_cluster": "src_file",
        "bootstrap_intervals": "Per paired repeat in paired_comparisons_by_repeat.csv",
        "uncertainty_scope": "Bootstrap intervals are conditional on the fitted models. The summary reports SD across paired repeats.",
    }
    _ = (output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
