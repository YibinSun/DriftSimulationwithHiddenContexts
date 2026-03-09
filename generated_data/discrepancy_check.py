import numpy as np
import pandas as pd
from pathlib import Path

# ----------------------------
# User placeholders (fill these)
# ----------------------------
DATASETS = [
    {"csv_path": "superconductivity_chatterjee.csv", "label": r"SCD$_{\mathrm{cha}}$"},
    {"csv_path": "superconductivity_shapley.csv",    "label": r"SCD$_{\mathrm{shap}}$"},
    {"csv_path": "ElecNormNew_chatterjee.csv", "label": r"Elec$_{\mathrm{cha}}$"},
    {"csv_path": "WISDM_shapley.csv",    "label": r"WISDM$_{\mathrm{shap}}$"},
    # {"csv_path": "dataset3.csv", "label": "dataset3"},
    # {"csv_path": "dataset4.csv", "label": "dataset4"},
]
OUTPUT_CSV = "mmd_scores.csv"        # <-- TODO: set output path if you want
WINDOW_SIZE = 273                   # fixed per your request
STEP = 273                        # change to 1 for true sliding window
RBF_GAMMA = "median"                 # "median" or a float like 0.5
PLOT_OUTPUT_DIR = "discrepancy_plots"

# Optional:
DROP_COLS = []                       # e.g., ["timestamp"]
TARGET_COL = None                    # e.g., "label" (set None to ignore)
PLOT = True

DRIFT_EPISODES: dict[str, list[dict[str, int | str]]] = {
    "ElecNormNew_chatterjee": [
        {"type": "A", "start": 2727, "end": 2727},
        {"type": "I", "start": 5454, "end": 8181},
        {"type": "G", "start": 10908, "end": 13635},
        {"type": "G", "start": 16362, "end": 19089},
        {"type": "I", "start": 21816, "end": 24543},
        {"type": "A", "start": 27270, "end": 27270},
    ],
    "WISDM_shapley": [
        {"type": "A", "start": 2727, "end": 2727},
        {"type": "G", "start": 5454, "end": 8181},
        {"type": "A", "start": 10908, "end": 10908},
        {"type": "I", "start": 13635, "end": 16362},
        {"type": "I", "start": 19089, "end": 21816},
        {"type": "G", "start": 24543, "end": 27270},
    ],
    "superconductivity_shapley": [
        {"type": "I", "start": 2727, "end": 5454},
        {"type": "I", "start": 8181, "end": 10908},
        {"type": "A", "start": 13635, "end": 13635},
        {"type": "G", "start": 16362, "end": 19089},
        {"type": "G", "start": 21816, "end": 24543},
        {"type": "A", "start": 27270, "end": 27270},
    ],
    "superconductivity_chatterjee": [
        {"type": "I", "start": 2727, "end": 5454},
        {"type": "G", "start": 8181, "end": 10908},
        {"type": "I", "start": 13635, "end": 16362},
        {"type": "A", "start": 19089, "end": 19089},
        {"type": "A", "start": 21816, "end": 21816},
        {"type": "G", "start": 24543, "end": 27270},
    ],
}


# requires matplotlib


# ----------------------------
# MMD (RBF kernel) utilities
# ----------------------------
def _pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    # ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x·y
    X_norm = (X ** 2).sum(axis=1, keepdims=True)
    Y_norm = (Y ** 2).sum(axis=1, keepdims=True)
    return X_norm + Y_norm.T - 2.0 * (X @ Y.T)

def _median_heuristic_gamma(X: np.ndarray) -> float:
    # gamma = 1 / (2 * sigma^2), sigma = median distance
    # Use a subsample if very large; here windows are 100 so it's fine.
    D2 = _pairwise_sq_dists(X, X)
    # take upper triangle (exclude diag)
    iu = np.triu_indices_from(D2, k=1)
    dists = np.sqrt(np.maximum(D2[iu], 0.0))
    med = np.median(dists[dists > 0]) if np.any(dists > 0) else 1.0
    sigma2 = med ** 2
    if sigma2 <= 0:
        sigma2 = 1.0
    return 1.0 / (2.0 * sigma2)

def mmd2_rbf_unbiased(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    """
    Unbiased estimator of MMD^2 with RBF kernel: k(x,y)=exp(-gamma*||x-y||^2)
    """
    n = X.shape[0]
    m = Y.shape[0]
    if n < 2 or m < 2:
        return np.nan

    Dxx = _pairwise_sq_dists(X, X)
    Dyy = _pairwise_sq_dists(Y, Y)
    Dxy = _pairwise_sq_dists(X, Y)

    Kxx = np.exp(-gamma * Dxx)
    Kyy = np.exp(-gamma * Dyy)
    Kxy = np.exp(-gamma * Dxy)

    # remove diagonal terms for unbiased estimate
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / (n * (n - 1))
    term_yy = Kyy.sum() / (m * (m - 1))
    term_xy = Kxy.mean()

    return float(term_xx + term_yy - 2.0 * term_xy)


# ----------------------------
# Main: read data, compute MMD between consecutive windows
# ----------------------------
def compute_mmd_over_windows(
    df: pd.DataFrame,
    window_size: int = 100,
    step: int = 100,
    gamma_setting: str | float = "median",
) -> pd.DataFrame:
    # Keep only numeric feature columns (drop target if provided)
    work = df.copy()
    if DROP_COLS:
        work = work.drop(columns=[c for c in DROP_COLS if c in work.columns])

    if TARGET_COL is not None and TARGET_COL in work.columns:
        work = work.drop(columns=[TARGET_COL])

    # numeric only
    work = work.select_dtypes(include=[np.number]).dropna(axis=0)
    Xall = work.to_numpy(dtype=float)

    n = len(Xall)
    if n < 2 * window_size:
        raise ValueError(f"Need at least {2*window_size} rows after cleaning, got {n}.")

    # precompute gamma if you want it global; often better to compute per-pair
    rows = []
    starts = list(range(0, n - window_size + 1, step))
    for s1, s2 in zip(starts[:-1], starts[1:]):
        W1 = Xall[s1:s1 + window_size]
        W2 = Xall[s2:s2 + window_size]

        if gamma_setting == "median":
            # median heuristic on pooled sample (recommended)
            pooled = np.vstack([W1, W2])
            gamma = _median_heuristic_gamma(pooled)
        else:
            gamma = float(gamma_setting)

        score = mmd2_rbf_unbiased(W1, W2, gamma=gamma)

        rows.append({
            "start_A": s1,
            "end_A": s1 + window_size,
            "start_B": s2,
            "end_B": s2 + window_size,
            "gamma": gamma,
            "mmd2": score,
        })

    return pd.DataFrame(rows)


def main():
    all_scores = []
    n_instances = None

    for ds in DATASETS:
        df = pd.read_csv(ds["csv_path"])
        dataset_key = Path(ds["csv_path"]).stem
        if n_instances is None:
            n_instances = len(df)
        scores = compute_mmd_over_windows(
            df,
            window_size=WINDOW_SIZE,
            step=STEP,
            gamma_setting=RBF_GAMMA
        )
        scores["dataset"] = ds["label"]
        scores["dataset_key"] = dataset_key
        all_scores.append(scores)
        print(f"[{ds['label']}] {len(scores)} windows computed.")

    combined = pd.concat(all_scores, ignore_index=True)
    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved: {OUTPUT_CSV}")

    if PLOT:
        try:
            import matplotlib.pyplot as plt
            output_dir = Path(PLOT_OUTPUT_DIR)
            output_dir.mkdir(parents=True, exist_ok=True)

            for ds_scores in all_scores:
                x_vals = ds_scores["end_B"].to_numpy()
                y_vals = ds_scores["mmd2"].to_numpy()

                # Normalize to [0, 1] within this dataset
                y_min, y_max = y_vals.min(), y_vals.max()
                y_norm = (y_vals - y_min) / (y_max - y_min) if y_max > y_min else np.zeros_like(y_vals)

                dataset_label = ds_scores["dataset"].iloc[0]
                dataset_key = ds_scores["dataset_key"].iloc[0]
                drift_episodes = DRIFT_EPISODES.get(dataset_key, [])

                fig, ax = plt.subplots(figsize=(18, 2.2))

                # Drift annotations first so the discrepancy curve is on top.
                g_labeled = False
                i_labeled = False
                a_labeled = False
                for event in drift_episodes:
                    d_type = str(event["type"])
                    start = int(event["start"])
                    end = int(event["end"])

                    if d_type == "G":
                        ax.axvspan(
                            start,
                            end,
                            color="blue",
                            alpha=0.15,
                            label="Gradual" if not g_labeled else None,
                        )
                        g_labeled = True
                    elif d_type == "I":
                        ax.axvspan(
                            start,
                            end,
                            color="red",
                            alpha=0.15,
                            label="Incremental" if not i_labeled else None,
                        )
                        i_labeled = True
                    elif d_type == "A":
                        ax.axvline(
                            start,
                            linestyle="--",
                            linewidth=1.2,
                            color="black",
                            alpha=0.8,
                            label="Abrupt" if not a_labeled else None,
                        )
                        a_labeled = True

                ax.plot(x_vals, y_norm, color="tab:green", linewidth=1.8, label="Normalized MMD²")
                ax.set_xlabel("Instance Index")
                ax.set_ylabel("Norm MMD²")
                ax.set_title(f"{dataset_label}: Max Mean Discrepancy with Drift Annotations")
                ax.set_xlim(0, n_instances)
                ax.grid(axis="y", alpha=0.2, linewidth=0.6)
                ax.legend(loc="upper right", ncol=4, fontsize=8)

                plt.tight_layout()
                output_path = output_dir / f"{dataset_key}_discrepancy.png"
                fig.savefig(output_path, dpi=220, bbox_inches="tight")
                print(f"Saved plot: {output_path}")
                plt.show()
                plt.close(fig)
        except Exception as e:
            print("Plot skipped:", e)


if __name__ == "__main__":
    main()
