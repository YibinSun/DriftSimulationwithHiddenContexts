from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from capymoa.classifier import NaiveBayes
from capymoa.drift import detectors as capy_detectors
from capymoa.drift.eval_detector import EvaluateDriftDetector
from capymoa.stream import NumpyStream

DATASETS = [
    "ElecNormNew_chatterjee.csv",
    "superconductivity_shapley.csv",
    "superconductivity_chatterjee.csv",
    "WISDM_shapley.csv",
]

CHUNK_SIZE = 2727
MAX_DELAY = 100
RESULTS_CSV = "drift_detection_results.csv"
RESULTS_TEX = "drift_detection_results.tex"
RESULTS_COMPACT_TEX = "drift_detection_results_compact.tex"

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


@dataclass
class DatasetBundle:
    name: str
    X: np.ndarray
    scalar_signal: np.ndarray
    studd_labels: np.ndarray
    drift_episodes: list[tuple[int, int]]
    n_instances: int


def _discover_detector_names() -> list[str]:
    names: list[str] = []
    for name in dir(capy_detectors):
        if name.startswith("_"):
            continue
        obj = getattr(capy_detectors, name)
        if inspect.isclass(obj):
            names.append(name)
    return sorted(names)


def _prepare_studd_labels(y: pd.Series, n_bins: int = 10) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 20:
        # STUDD needs categorical labels for the student model.
        binned = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        codes = binned.to_numpy(dtype=float)
        if np.isnan(codes).any():
            fill = np.nanmedian(codes)
            codes = np.where(np.isnan(codes), fill, codes)
        return codes.astype(int)
    codes, _ = pd.factorize(y, sort=False)
    return codes.astype(int)


def _load_dataset(csv_path: str) -> DatasetBundle:
    df = pd.read_csv(csv_path)
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.shape[1] < 2:
        raise ValueError(
            f"{csv_path}: expected at least one numeric feature plus target column."
        )

    work = numeric_df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(
        drop=True
    )
    X = work.iloc[:, :-1].to_numpy(dtype=float)
    y = work.iloc[:, -1]
    n_instances = len(work)

    baseline_len = max(1, min(CHUNK_SIZE, n_instances))
    baseline = X[:baseline_len]
    mu = baseline.mean(axis=0)
    sigma = baseline.std(axis=0)
    sigma[sigma == 0] = 1.0
    Xz = (X - mu) / sigma

    # A single scalar stream used by univariate detectors.
    scalar_signal = Xz.mean(axis=1).astype(float)
    studd_labels = _prepare_studd_labels(y)
    if Path(csv_path).stem not in DRIFT_EPISODES:
        raise ValueError(
            f"No drift episodes configured for dataset: {Path(csv_path).stem}"
        )
    drift_episodes = DRIFT_EPISODES[Path(csv_path).stem]

    return DatasetBundle(
        name=Path(csv_path).stem,
        X=Xz.astype(float),
        scalar_signal=scalar_signal,
        studd_labels=studd_labels,
        drift_episodes=drift_episodes,
        n_instances=n_instances,
    )


def _build_studd_factory(bundle: DatasetBundle) -> Callable[[], object]:
    stream = NumpyStream(
        X=bundle.X,
        y=bundle.studd_labels,
        dataset_name=bundle.name,
        target_type="categorical",
    )
    schema = stream.get_schema()

    def _factory():
        student = NaiveBayes(schema=schema)
        return capy_detectors.STUDD(student=student, detector=capy_detectors.ADWIN())

    return _factory


def _instantiate_detector(name: str, bundle: DatasetBundle):
    cls = getattr(capy_detectors, name)
    if name == "STUDD":
        return _build_studd_factory(bundle)()
    return cls()


def _run_detector(name: str, bundle: DatasetBundle):
    detector = _instantiate_detector(name, bundle)
    if name == "STUDD":
        for x_i, y_i in zip(bundle.X, bundle.studd_labels):
            detector.add_element(x_i, int(y_i))
    else:
        for value in bundle.scalar_signal:
            detector.add_element(float(value))
    return np.asarray(detector.detection_index, dtype=int)


def _to_latex_table(results: pd.DataFrame) -> str:
    def _fmt(x):
        if pd.isna(x):
            return "-"
        return f"{x:.4f}"

    safe = results.copy()
    safe["dataset"] = safe["dataset"].str.replace("_", r"\_", regex=False)
    safe["detector"] = safe["detector"].str.replace("_", r"\_", regex=False)
    safe["f1"] = safe["f1"].map(_fmt)
    safe["avg_detection_delay"] = safe["avg_detection_delay"].map(_fmt)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Drift detection performance on generated datasets (max delay = 100).}",
        r"\label{tab:drift_detection_results}",
        r"\begin{tabular}{llrr}",
        r"\hline",
        r"Dataset & Detector & F1 & Avg. Detection Delay \\",
        r"\hline",
    ]
    for _, row in safe.iterrows():
        lines.append(
            f"{row['dataset']} & {row['detector']} & {row['f1']} & {row['avg_detection_delay']} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _to_compact_latex_table(results: pd.DataFrame) -> str:
    datasets = [
        "ElecNormNew_chatterjee",
        "WISDM_shapley",
        "superconductivity_chatterjee",
        "superconductivity_shapley",
    ]
    detectors = sorted(results["detector"].dropna().unique().tolist())

    # Pivot for easy lookup.
    idx_cols = ["detector", "dataset"]
    f1_lookup = (
        results[idx_cols + ["f1"]]
        .set_index(idx_cols)["f1"]
        .to_dict()
    )
    add_lookup = (
        results[idx_cols + ["avg_detection_delay"]]
        .set_index(idx_cols)["avg_detection_delay"]
        .to_dict()
    )

    def _fmt(x):
        if pd.isna(x):
            return "-"
        return f"{x:.4f}"

    def _esc(s: str) -> str:
        return s.replace("_", r"\_")

    lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\caption{Compact drift detection results (max delay = 100). Each detector has two subrows: F1 and average detection delay (ADD).}",
        r"\label{tab:drift_detection_results_compact}",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Detector & Metric & ElecNormNew\_chatterjee & WISDM\_shapley & superconductivity\_chatterjee & superconductivity\_shapley \\",
        r"\hline",
    ]

    for detector in detectors:
        f1_cells = [_fmt(f1_lookup.get((detector, ds), np.nan)) for ds in datasets]
        add_cells = [_fmt(add_lookup.get((detector, ds), np.nan)) for ds in datasets]

        lines.append(
            r"\multirow{2}{*}{"
            + _esc(detector)
            + r"} & F1 & "
            + " & ".join(f1_cells)
            + r" \\"
        )
        lines.append(
            r" & ADD & "
            + " & ".join(add_cells)
            + r" \\"
        )
        lines.append(r"\hline")

    lines.extend([r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    detector_names = _discover_detector_names()
    evaluator = EvaluateDriftDetector(max_delay=MAX_DELAY)

    rows = []
    for csv_name in DATASETS:
        bundle = _load_dataset(csv_name)
        trues = bundle.drift_episodes
        print(
            f"[dataset={bundle.name}] instances={bundle.n_instances}, "
            f"drifts={len(trues)}, detectors={len(detector_names)}"
        )

        for detector_name in detector_names:
            try:
                preds = _run_detector(detector_name, bundle)
                metrics = evaluator.calc_performance(
                    trues=trues,
                    preds=preds,
                    tot_n_instances=bundle.n_instances,
                )
                rows.append(
                    {
                        "dataset": bundle.name,
                        "detector": detector_name,
                        "f1": metrics.f1,
                        "avg_detection_delay": metrics.mdt,
                        "tp": metrics.tp,
                        "fp": metrics.fp,
                        "fn": metrics.fn,
                        "n_alarms": metrics.n_alarms,
                    }
                )
                print(
                    f"  - {detector_name:>20} | F1={metrics.f1:.4f} "
                    f"| Delay={metrics.mdt:.2f} | alarms={len(preds)}"
                )
            except Exception as exc:
                rows.append(
                    {
                        "dataset": bundle.name,
                        "detector": detector_name,
                        "f1": np.nan,
                        "avg_detection_delay": np.nan,
                        "tp": np.nan,
                        "fp": np.nan,
                        "fn": np.nan,
                        "n_alarms": np.nan,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"  - {detector_name:>20} | ERROR: {type(exc).__name__}: {exc}")

    results = pd.DataFrame(rows).sort_values(["dataset", "detector"]).reset_index(
        drop=True
    )
    results.to_csv(RESULTS_CSV, index=False)
    latex_table = _to_latex_table(results[["dataset", "detector", "f1", "avg_detection_delay"]])
    compact_latex_table = _to_compact_latex_table(
        results[["dataset", "detector", "f1", "avg_detection_delay"]]
    )
    Path(RESULTS_TEX).write_text(latex_table, encoding="utf-8")
    Path(RESULTS_COMPACT_TEX).write_text(compact_latex_table, encoding="utf-8")

    print(f"\nSaved CSV: {RESULTS_CSV}")
    print(f"Saved LaTeX: {RESULTS_TEX}")
    print(f"Saved Compact LaTeX: {RESULTS_COMPACT_TEX}")


if __name__ == "__main__":
    main()
