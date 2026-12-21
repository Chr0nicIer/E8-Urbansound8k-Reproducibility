import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(frame: pd.DataFrame) -> dict:
    return {
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(
            f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)
        ),
        "count": int(len(frame)),
    }


def load_controlled(config_paths: list[str | Path]):
    predictions = {}
    repeat_rows = []
    for config_path in config_paths:
        config_path = Path(config_path)
        with config_path.open() as file:
            config = yaml.safe_load(file)
        config_dir = config_path.resolve().parent
        if config_dir.name == "stage1":
            config_dir = config_dir.parent
        root = config_dir.parent
        for repeat_index in range(len(config["repeats"])):
            frames = []
            for fold in config["folds"]:
                path = (
                    root
                    / config["output_dir"]
                    / f"repeat_{repeat_index:02d}"
                    / f"fold_{fold:02d}"
                    / "predictions.csv"
                )
                if not path.exists():
                    raise FileNotFoundError(f"Missing predictions: {path}")
                frames.append(pd.read_csv(path))
            combined = pd.concat(frames, ignore_index=True)
            if len(combined) != 8732 or combined["source_index"].nunique() != 8732:
                raise ValueError(
                    f"Expected one prediction per clip for {config['experiment']} repeat {repeat_index}"
                )
            required_columns = {
                "fsid_in_train",
                "fsid_in_development",
                "fsid_class_in_train",
                "fsid_class_in_development",
            }
            if not required_columns.issubset(combined.columns):
                raise ValueError("Predictions lack the two-level leakage audit; rerun the fold")
            if (
                config["experiment"] == "official_corrected"
                and combined["fsid_class_in_development"].any()
            ):
                raise ValueError("Official predictions contain (fsID, classID) leakage")
            key = (config["experiment"], repeat_index)
            predictions[key] = combined
            fold_metrics = combined.groupby("fold").apply(
                lambda frame: accuracy_score(frame["y_true"], frame["y_pred"]),
                include_groups=False,
            )
            pooled = classification_metrics(combined)
            repeat_rows.append(
                {
                    "experiment": config["experiment"],
                    "repeat": repeat_index,
                    "train_seed": int(combined["train_seed"].iloc[0]),
                    "split_seed": int(combined["split_seed"].iloc[0]),
                    "fold_accuracy_mean": float(fold_metrics.mean()),
                    "fold_accuracy_std": float(fold_metrics.std(ddof=1)),
                    "pooled_accuracy": pooled["accuracy"],
                    "pooled_macro_f1": pooled["macro_f1"],
                    "test_leakage_fraction": float(combined["fsid_in_train"].mean()),
                    "test_development_leakage_fraction": float(
                        combined["fsid_in_development"].mean()
                    ),
                    "test_fsid_class_leakage_fraction": float(
                        combined["fsid_class_in_train"].mean()
                    ),
                    "test_fsid_class_development_leakage_fraction": float(
                        combined["fsid_class_in_development"].mean()
                    ),
                }
            )
    return predictions, pd.DataFrame(repeat_rows)


def load_original_summaries(original_dir: str | Path) -> pd.DataFrame:
    rows = []
    for report in sorted(Path(original_dir).glob("seed_*/report.txt")):
        seed = int(report.parent.name.split("_")[-1])
        lines = [line.strip() for line in report.read_text().splitlines() if line.strip()]
        records = []
        for index, line in enumerate(lines[:-1]):
            if line.startswith("US8K fold :"):
                fold = int(line.split(":")[-1])
                scores = ast.literal_eval(lines[index + 1])
                records.append({"fold": fold, "accuracy": float(scores[0])})
        records = records[-10:]
        if len(records) != 10 or {row["fold"] for row in records} != set(range(1, 11)):
            raise ValueError(f"Expected ten US8K folds in {report}")
        frame = pd.DataFrame(records)
        rows.append(
            {
                "experiment": "original_us8k",
                "train_seed": seed,
                "fold_accuracy_mean": float(frame["accuracy"].mean()),
                "fold_accuracy_std": float(frame["accuracy"].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def cluster_interval(differences: np.ndarray, groups: dict, samples: int, seed: int):
    """Return percentile bounds for the mean after resampling whole recordings."""
    if samples < 1 or not groups:
        raise ValueError("Cluster bootstrap needs a positive sample count and at least one recording")
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples)
    for index in range(samples):
        selected = rng.integers(0, len(members), size=len(members))
        positions = np.concatenate([members[group] for group in selected])
        deltas[index] = differences[positions].mean()
    lower, upper = np.percentile(deltas, [2.5, 97.5])
    return lower, upper


def paired_cluster_bootstrap(
    paired: pd.DataFrame,
    samples: int,
    seed: int,
) -> dict:
    differences = paired["correct_random"].to_numpy(dtype=float) - paired[
        "correct_official"
    ].to_numpy(dtype=float)
    observed = float(differences.mean())
    groups = paired.groupby("fsID", sort=False).indices
    lower, upper = cluster_interval(differences, groups, samples, seed)
    return {
        "delta_pooled_accuracy": observed,
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "bootstrap_samples": samples,
        "fsid_clusters": len(groups),
    }


def make_comparisons(
    predictions: dict,
    metrics: pd.DataFrame,
    samples: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    repeats = sorted(
        set(metrics.loc[metrics["experiment"] == "official_corrected", "repeat"]).intersection(
            metrics.loc[metrics["experiment"] == "random_corrected", "repeat"]
        )
    )
    for repeat in repeats:
        official = predictions[("official_corrected", repeat)]
        random = predictions[("random_corrected", repeat)]
        paired = official[["source_index", "fsID", "correct"]].merge(
            random[["source_index", "correct"]],
            on="source_index",
            suffixes=("_official", "_random"),
            validate="one_to_one",
        )
        if len(paired) != 8732:
            raise ValueError(f"Invalid paired predictions for repeat {repeat}")
        official_fold_mean = metrics.loc[
            (metrics["experiment"] == "official_corrected")
            & (metrics["repeat"] == repeat),
            "fold_accuracy_mean",
        ].iloc[0]
        random_fold_mean = metrics.loc[
            (metrics["experiment"] == "random_corrected")
            & (metrics["repeat"] == repeat),
            "fold_accuracy_mean",
        ].iloc[0]
        rows.append(
            {
                "repeat": repeat,
                "delta_fold_mean_accuracy": float(random_fold_mean - official_fold_mean),
                "delta_pooled_macro_f1": (
                    classification_metrics(random)["macro_f1"]
                    - classification_metrics(official)["macro_f1"]
                ),
                **paired_cluster_bootstrap(paired, samples, seed + repeat),
            }
        )
    return pd.DataFrame(rows)


def make_leakage_analysis(predictions: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    subgroup_rows = []
    class_rows = []
    leakage_columns = (
        "fsid_in_train",
        "fsid_in_development",
        "fsid_class_in_train",
        "fsid_class_in_development",
    )
    for (experiment, repeat), frame in sorted(predictions.items()):
        if experiment != "random_corrected":
            continue
        for leakage_column in leakage_columns:
            for leaked, group in frame.groupby(leakage_column):
                subgroup_rows.append(
                    {
                        "repeat": repeat,
                        "leakage_view": leakage_column,
                        "leaked": bool(leaked),
                        **classification_metrics(group),
                    }
                )
                for class_id, class_group in group.groupby("classID"):
                    class_rows.append(
                        {
                            "repeat": repeat,
                            "leakage_view": leakage_column,
                            "leaked": bool(leaked),
                            "classID": int(class_id),
                            "class": class_group["class"].iloc[0],
                            **classification_metrics(class_group),
                        }
                    )
    return pd.DataFrame(subgroup_rows), pd.DataFrame(class_rows)


def make_official_overlap_audit(predictions: dict) -> pd.DataFrame:
    rows = []
    for (experiment, repeat), frame in sorted(predictions.items()):
        if experiment != "official_corrected":
            continue
        overlap = frame.loc[frame["fsid_in_development"]]
        for fsid, group in overlap.groupby("fsID"):
            rows.append(
                {
                    "repeat": repeat,
                    "fsID": int(fsid),
                    "folds": ";".join(str(value) for value in sorted(group["fold"].unique())),
                    "classes": ";".join(sorted(group["class"].unique())),
                    "clip_count": int(group["source_index"].nunique()),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["repeat", "fsID", "folds", "classes", "clip_count"],
    )


def make_class_comparisons(predictions: dict) -> pd.DataFrame:
    rows = []
    repeats = sorted(
        repeat
        for experiment, repeat in predictions
        if experiment == "random_corrected"
    )
    for repeat in repeats:
        official = predictions[("official_corrected", repeat)]
        random = predictions[("random_corrected", repeat)]
        paired = official[
            ["source_index", "classID", "class", "correct"]
        ].merge(
            random[
                [
                    "source_index",
                    "correct",
                    "fsid_in_train",
                    "fsid_in_development",
                    "fsid_class_in_train",
                    "fsid_class_in_development",
                ]
            ],
            on="source_index",
            suffixes=("_official", "_random"),
            validate="one_to_one",
        )
        for class_id, frame in paired.groupby("classID"):
            official_accuracy = float(frame["correct_official"].mean())
            random_accuracy = float(frame["correct_random"].mean())
            rows.append(
                {
                    "repeat": repeat,
                    "classID": int(class_id),
                    "class": frame["class"].iloc[0],
                    "count": len(frame),
                    "official_accuracy": official_accuracy,
                    "random_accuracy": random_accuracy,
                    "delta_accuracy": random_accuracy - official_accuracy,
                    "train_leakage_fraction": float(frame["fsid_in_train"].mean()),
                    "development_leakage_fraction": float(
                        frame["fsid_in_development"].mean()
                    ),
                    "train_fsid_class_leakage_fraction": float(
                        frame["fsid_class_in_train"].mean()
                    ),
                    "development_fsid_class_leakage_fraction": float(
                        frame["fsid_class_in_development"].mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def evaluate(config_paths: list[str | Path], original_dir: str | Path, output_dir: str | Path) -> None:
    config_paths = [Path(path) for path in config_paths]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions, repeat_metrics = load_controlled(config_paths)
    repeat_metrics.to_csv(output_dir / "metrics_by_repeat.csv", index=False)
    summary = (
        repeat_metrics.groupby("experiment")
        .agg(
            repeats=("repeat", "count"),
            fold_accuracy_mean=("fold_accuracy_mean", "mean"),
            fold_accuracy_std_across_repeats=("fold_accuracy_mean", "std"),
            pooled_accuracy_mean=("pooled_accuracy", "mean"),
            pooled_accuracy_std=("pooled_accuracy", "std"),
            pooled_macro_f1_mean=("pooled_macro_f1", "mean"),
            test_leakage_fraction=("test_leakage_fraction", "mean"),
            test_development_leakage_fraction=("test_development_leakage_fraction", "mean"),
            test_fsid_class_leakage_fraction=("test_fsid_class_leakage_fraction", "mean"),
            test_fsid_class_development_leakage_fraction=(
                "test_fsid_class_development_leakage_fraction",
                "mean",
            ),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "summary.csv", index=False)

    with config_paths[0].open() as file:
        evaluation = yaml.safe_load(file)["evaluation"]
    comparisons = make_comparisons(
        predictions,
        repeat_metrics,
        evaluation["bootstrap_samples"],
        evaluation["bootstrap_seed"],
    )
    comparisons.to_csv(output_dir / "random_minus_official_by_repeat.csv", index=False)
    comparison_summary = comparisons.agg(
        {
            "delta_fold_mean_accuracy": ["mean", "std"],
            "delta_pooled_accuracy": ["mean", "std"],
            "delta_pooled_macro_f1": ["mean", "std"],
        }
    )
    comparison_summary.to_csv(output_dir / "random_minus_official_summary.csv")

    original = load_original_summaries(original_dir)
    original.to_csv(output_dir / "original_summary.csv", index=False)
    official = repeat_metrics.loc[repeat_metrics["experiment"] == "official_corrected"]
    best_on_test = original.merge(official, on="train_seed", suffixes=("_original", "_corrected"))
    best_on_test["best_on_test_delta"] = (
        best_on_test["fold_accuracy_mean_original"]
        - best_on_test["fold_accuracy_mean_corrected"]
    )
    best_on_test.to_csv(output_dir / "original_vs_official_corrected.csv", index=False)

    subgroup, random_by_class = make_leakage_analysis(predictions)
    subgroup.to_csv(output_dir / "random_overlap_subgroups.csv", index=False)
    random_by_class.to_csv(output_dir / "random_overlap_by_class.csv", index=False)
    make_class_comparisons(predictions).to_csv(output_dir / "official_vs_random_by_class.csv", index=False)
    make_official_overlap_audit(predictions).to_csv(
        output_dir / "official_fold_fsid_overlap.csv", index=False
    )
    manifest = {
        "controlled_experiments": sorted({key[0] for key in predictions}),
        "repeats_per_experiment": int(repeat_metrics.groupby("experiment").size().min()),
        "leakage_units": ["fsID", "(fsID, classID)"],
        "official_overlap_policy": (
            "Official folds are preserved; (fsID, classID) overlap is rejected, "
            "while cross-class fsID overlap is recorded"
        ),
        "primary_effect_scope": (
            "Difference between random and official evaluation protocols; "
            "not a fully isolated causal effect of recording overlap"
        ),
        "bootstrap_samples": evaluation["bootstrap_samples"],
        "bootstrap_seed": evaluation["bootstrap_seed"],
        "bootstrap_cluster": "fsID",
        "uncertainty_scope": (
            "Cluster bootstrap describes recording-level sampling variability conditional on "
            "three paired runs; split-seed and training-seed effects are not separately identified"
        ),
    }
    (output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
