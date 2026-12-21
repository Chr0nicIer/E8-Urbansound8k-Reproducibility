import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation.core import cluster_interval

ROOT = Path(__file__).resolve().parents[2]


def metrics(frame):
    if frame.empty:
        return {"accuracy": float("nan"), "macro_f1": float("nan"), "count": 0}
    return {
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)),
        "count": int(len(frame)),
    }


def load_config(config_path: str | Path) -> dict:
    with open(config_path) as file:
        return yaml.safe_load(file)


def evaluate_source(config_path: str | Path, output_dir: str | Path) -> None:
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    shared_fsids = None
    for variant in config["variants"]:
        for repeat_index, repeat in enumerate(config["repeats"]):
            seed = repeat["train_seed"]
            directory = ROOT / config["source_output_dir"] / variant / f"seed_{seed}"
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
    frame.to_csv(output_dir / "source_pretraining_summary.csv", index=False)
    metadata = {
        "stage": "source",
        "complete_runs": len(frame),
        "variants": list(config["variants"]),
        "seeds": [repeat["train_seed"] for repeat in config["repeats"]],
        "shared_fsids": shared_fsids,
        "shared_fsid_count": len(shared_fsids),
        "esc50_commit": config["esc50_commit"],
    }
    (output_dir / "transfer_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_target_predictions(config):
    predictions = {}
    rows = []
    for variant in config["variants"]:
        for repeat_index, repeat in enumerate(config["repeats"]):
            frames = []
            for fold in config["folds"]:
                path = (
                    ROOT
                    / config["target_output_dir"]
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
                values = metrics(frame)
                row[f"{subset}_accuracy"] = values["accuracy"]
                row[f"{subset}_macro_f1"] = values["macro_f1"]
                row[f"{subset}_count"] = values["count"]
            rows.append(row)
    return predictions, pd.DataFrame(rows)


def bootstrap_difference(left, right, samples, seed):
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


def evaluate_target(config_path: str | Path, output_dir: str | Path) -> None:
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions, repeat_metrics = load_target_predictions(config)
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
    summary.to_csv(output_dir / "summary.csv", index=False)
    rows = []
    samples = config["evaluation"]["bootstrap_samples"]
    bootstrap_seed = config["evaluation"]["bootstrap_seed"]
    for repeat_index in range(len(config["repeats"])):
        for comparison, left_variant in (("full-clean", "full"), ("random-control-clean", "random-control")):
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
                    "delta_macro_f1": metrics(left_subset)["macro_f1"] - metrics(right_subset)["macro_f1"],
                    **bootstrap_difference(left_subset, right_subset, samples, bootstrap_seed + repeat_index),
                }
                if subset == "all":
                    fold_means = repeat_metrics.loc[
                        repeat_metrics["repeat"] == repeat_index
                    ].set_index("variant")["fold_accuracy_mean"]
                    row["delta_fold_mean_accuracy"] = fold_means[left_variant] - fold_means["clean"]
                rows.append(row)
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(output_dir / "paired_comparisons_by_repeat.csv", index=False)
    comparison_summary = comparisons.groupby(["comparison", "subset"]).agg(
        repeats=("repeat", "count"),
        test_clip_count=("test_clip_count", "first"),
        src_file_clusters=("src_file_clusters", "first"),
        delta_accuracy_mean=("delta_accuracy", "mean"),
        delta_accuracy_std=("delta_accuracy", "std"),
        delta_macro_f1_mean=("delta_macro_f1", "mean"),
        delta_fold_mean_accuracy_mean=("delta_fold_mean_accuracy", "mean"),
    ).reset_index()
    comparison_summary.to_csv(output_dir / "paired_comparison_summary.csv", index=False)
    manifest = {
        "target": "ESC-50",
        "variants": list(config["variants"]),
        "runs_per_variant": len(config["repeats"]) * len(config["folds"]),
        "total_target_runs": len(config["variants"]) * len(config["repeats"]) * len(config["folds"]),
        "primary_comparisons": ["full-clean", "random-control-clean"],
        "subsets": ["all", "overlap", "nonoverlap"],
        "bootstrap_cluster": "src_file",
        "bootstrap_intervals": "Per paired repeat in paired_comparisons_by_repeat.csv",
        "uncertainty_scope": "Bootstrap intervals are conditional on the fitted models. The summary reports SD across paired repeats.",
    }
    (output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
