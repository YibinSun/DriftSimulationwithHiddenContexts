# %% Imports and configuration
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mpl_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE_DIR / ".cache"))
# CapyMOA JVM heap/stack configuration (override from shell if needed).
os.environ.setdefault("CAPYMOA_JVM_ARGS", "-Xmx24g -Xss10M")

import matplotlib.pyplot as plt
import pandas as pd
from capymoa.classifier import (
    AdaptiveRandomForestClassifier,
    StreamingGradientBoostedTrees,
    StreamingRandomPatches,
)
from capymoa.evaluation import prequential_evaluation
from capymoa.regressor import (
    AdaptiveRandomForestRegressor,
    SOKNL,
    StreamingGradientBoostedRegression,
)
from capymoa.stream import ARFFStream

# Ground truth drift episodes provided by user.
# Abrupt drifts are represented as (point, point).
# Gradual/Incremental drifts are represented as (start, end).
DRIFT_EPISODES: dict[str, list[tuple[int, int]]] = {
    "ElecNormNew_chatterjee": [
        (2727, 2727),  # A
        (5454, 8181),  # I
        (10908, 13635),  # G
        (16362, 19089),  # G
        (21816, 24543),  # I
        (27270, 27270),  # A
    ],
    "WISDM_shapley": [
        (2727, 2727),  # A
        (5454, 8181),  # G
        (10908, 10908),  # A
        (13635, 16362),  # I
        (19089, 21816),  # I
        (24543, 27270),  # G
    ],
    "superconductivity_shapley": [
        (2727, 5454),  # I
        (8181, 10908),  # I
        (13635, 13635),  # A
        (16362, 19089),  # G
        (21816, 24543),  # G
        (27270, 27270),  # A
    ],
    "superconductivity_chatterjee": [
        (2727, 5454),  # I
        (8181, 10908),  # G
        (13635, 16362),  # I
        (19089, 19089),  # A
        (21816, 21816),  # A
        (24543, 27270),  # G
    ],
}

# Drift type sequence aligned by position with DRIFT_EPISODES.
# A = Abrupt, G = Gradual, I = Incremental
DRIFT_TYPES: dict[str, list[str]] = {
    "ElecNormNew_chatterjee": ["A", "I", "G", "G", "I", "A"],
    "WISDM_shapley": ["A", "G", "A", "I", "I", "G"],
    "superconductivity_shapley": ["I", "I", "A", "G", "G", "A"],
    "superconductivity_chatterjee": ["I", "G", "I", "A", "A", "G"],
}

DATASET_DISPLAY_NAMES: dict[str, str] = {
    "ElecNormNew_chatterjee": r"Elec$_{\mathrm{cha}}$",
    "WISDM_shapley": r"WISDM$_{\mathrm{shap}}$",
    "superconductivity_chatterjee": r"SCD$_{\mathrm{cha}}$",
    "superconductivity_shapley": r"SCD$_{\mathrm{shap}}$",
}

RANDOM_SEED = 42
ENSEMBLE_SIZE = 30
PREQUENTIAL_WINDOW = 545
MAX_INSTANCES: int | None = None
SHOW_PLOTS = True
PLOT_DIR = Path("stream_plots")
PLOT_DIR.mkdir(exist_ok=True)

# %% Dataset discovery
DATA_DIR = BASE_DIR / "generated_data/data/"
ARFF_FILES = sorted(DATA_DIR.glob("*.arff"))
if not ARFF_FILES:
    raise FileNotFoundError(f"No .arff files found in {DATA_DIR}")

print("Datasets found:")
for path in ARFF_FILES:
    print(f" - {path.name}")


# %% Experiment utilities
def get_task_type(dataset_path: Path) -> str:
    schema = ARFFStream(dataset_path).get_schema()
    if schema.is_classification():
        return "classification"
    if schema.is_regression():
        return "regression"
    raise ValueError(f"Unsupported task type for dataset: {dataset_path.name}")


def build_classification_learners(schema) -> dict[str, object]:
    return {
        "ARF": AdaptiveRandomForestClassifier(
            schema=schema,
            random_seed=RANDOM_SEED,
            ensemble_size=ENSEMBLE_SIZE,
        ),
        "SRP": StreamingRandomPatches(
            schema=schema,
            random_seed=RANDOM_SEED,
            ensemble_size=ENSEMBLE_SIZE,
        ),
        "SGBT": StreamingGradientBoostedTrees(
            schema=schema,
            random_seed=RANDOM_SEED,
            boosting_iterations=ENSEMBLE_SIZE,
        ),
    }


def build_regression_learners(schema) -> dict[str, object]:
    return {
        "ARF-Reg": AdaptiveRandomForestRegressor(
            schema=schema,
            random_seed=RANDOM_SEED,
            ensemble_size=ENSEMBLE_SIZE,
        ),
        "SOKNL": SOKNL(
            schema=schema,
            random_seed=RANDOM_SEED,
            ensemble_size=ENSEMBLE_SIZE,
        ),
        "SGBT-Reg": StreamingGradientBoostedRegression(
            schema=schema,
            random_seed=RANDOM_SEED,
            boosting_iterations=ENSEMBLE_SIZE,
        ),
    }


def add_drift_marks(ax: plt.Axes, dataset_stem: str) -> None:
    episodes = DRIFT_EPISODES.get(dataset_stem, [])
    types = DRIFT_TYPES.get(dataset_stem, [])
    if not episodes:
        return

    labeled_abrupt = False
    labeled_gradual = False
    labeled_incremental = False

    for idx, (start, end) in enumerate(episodes):
        drift_type = types[idx] if idx < len(types) else ("A" if start == end else "G")

        if drift_type == "A" or start == end:
            ax.axvline(
                x=start,
                color="black",
                linestyle="--",
                linewidth=1.0,
                alpha=0.85,
                label="Abrupt drift" if not labeled_abrupt else None,
            )
            labeled_abrupt = True
        elif drift_type == "G":
            ax.axvspan(
                start,
                end,
                color="#5DA5DA",
                alpha=0.20,
                label="Gradual drift" if not labeled_gradual else None,
            )
            labeled_gradual = True
        elif drift_type == "I":
            ax.axvspan(
                start,
                end,
                color="#F17CB0",
                alpha=0.20,
                label="Incremental drift" if not labeled_incremental else None,
            )
            labeled_incremental = True


def run_dataset_experiment(dataset_path: Path) -> tuple[pd.DataFrame, str]:
    dataset_name = dataset_path.stem
    dataset_label = DATASET_DISPLAY_NAMES.get(dataset_name, dataset_name)
    stream = ARFFStream(dataset_path)
    schema = stream.get_schema()
    task = get_task_type(dataset_path)

    if task == "classification":
        learners = build_classification_learners(schema)
        metric = "accuracy"
        metric_label = "Accuracy (%)"
    else:
        learners = build_regression_learners(schema)
        metric = "r2"
        metric_label = r"$R^2$"

    results_per_learner: list[pd.DataFrame] = []
    summary_rows: list[dict[str, float | str]] = []

    print(f"\nRunning {task} experiments for {dataset_label} ({dataset_path.name})")

    for learner_name, learner in learners.items():
        eval_stream = ARFFStream(dataset_path)
        result = prequential_evaluation(
            stream=eval_stream,
            learner=learner,
            max_instances=MAX_INSTANCES,
            window_size=PREQUENTIAL_WINDOW,
            progress_bar=False,
        )
        metrics_df = result.metrics_per_window().copy()
        metrics_df["learner"] = learner_name
        results_per_learner.append(metrics_df)

        final_metric_value = float(metrics_df[metric].iloc[-1])
        summary_rows.append(
            {
                "dataset": dataset_name,
                "task": task,
                "learner": learner_name,
                f"final_{metric}": final_metric_value,
            }
        )

    combined_df = pd.concat(results_per_learner, ignore_index=True)

    fig, ax = plt.subplots(figsize=(25, 6))
    for learner_name, learner_df in combined_df.groupby("learner"):
        ax.plot(learner_df["instances"], learner_df[metric], label=learner_name, linewidth=2.8)

    add_drift_marks(ax=ax, dataset_stem=dataset_name)
    x_min = float(combined_df["instances"].min())
    x_max = float(combined_df["instances"].max())
    ax.set_xlim(x_min, x_max)
    ax.margins(x=0)

    ax.set_title(f"{dataset_label} - {metric_label}", fontsize=18)
    ax.set_xlabel("Processed instances", fontsize=15)
    ax.set_ylabel(metric_label, fontsize=15)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(alpha=0.15)
    ax.legend(
        loc="upper left",
        # bbox_to_anchor=(0.0, 1.16),
        # ncol=3,
        fontsize=12,
        frameon=False,
    )
    fig.tight_layout()

    output_path = PLOT_DIR / f"{dataset_name}_{task}_prequential.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    print(f"Saved plot: {output_path}")

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    return summary_df, task


# %% Run all datasets in folder
def run_all_datasets() -> pd.DataFrame:
    all_summaries: list[pd.DataFrame] = []
    for arff_path in ARFF_FILES:
        summary_df, _ = run_dataset_experiment(arff_path)
        all_summaries.append(summary_df)

    if all_summaries:
        return pd.concat(all_summaries, ignore_index=True)
    return pd.DataFrame()


# %% Consolidated results table
if __name__ == "__main__":
    full_summary = run_all_datasets()
    if not full_summary.empty:
        print("\nConsolidated final prequential metrics:")
        print(full_summary.to_string(index=False))
