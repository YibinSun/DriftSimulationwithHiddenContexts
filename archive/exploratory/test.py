from generate import generate_stream
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple

LENGTH = 3000
NUM_ABRUPT = 2
NUM_GRADUAL = 2
NUM_INCREMENTAL = 2
NUM_RECURRENT = 2
PLOT = True


def _run_one(task: Tuple[str, str]) -> Tuple[str, str, int]:
    m, d = task
    df, metadata, drifting_data, drifting_feature = generate_stream(
        length=LENGTH,
        num_abrupt=NUM_ABRUPT,
        num_gradual=NUM_GRADUAL,
        num_incremental=NUM_INCREMENTAL,
        num_recurrent=NUM_RECURRENT,
        data_generator_path=f"saved_generators/gaussian_copula/{d}_gcw.pkl",
        data_file_path=f"real_data/{d}.arff",
        drifting_feature_method=m,
        enforce_unique=False,
        max_resample_rounds=5,
    )
    df.to_csv(f"generated_data/{d}_{m}.csv", index=False)

    import pandas as pd

    drifting_df = pd.DataFrame({
        "time_step": range(len(drifting_data)),
        drifting_feature: drifting_data
    })
    drifting_df.to_csv(f"generated_data/{d}_{m}_drifting_feature.csv", index=False)

    print(f"[DONE] {d} / {m} -> rows={len(df)}")
    return d, m, len(df)


def main() -> None:
    methods = [
        "chatterjee",
        # "shapley",
    ]
    datasets = [
        # "abalone",
        # "bike",
        # "ElecNormNew",
        "House8L",
        # "Metrotraffic",
        # "Nomao",
        # "Sensor",
        # "superconductivity",
        # "CoverTypeNorm",
        # "WISDM",
    ]

    tasks = [(m, d) for m in methods for d in datasets]

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(_run_one, t) for t in tasks]
        for f in as_completed(futures):
            try:
                d, m, n = f.result()
                print(f"[RESULT] {d} / {m} -> {n}")
            except Exception as e:
                print(f"[FAIL] {e}")

    if PLOT:
        # Optional plotting (run sequentially to avoid matplotlib thread issues)
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        for m, d in tasks:
            df = pd.read_csv(f"generated_data/{d}_{m}.csv")
            drifting_df = pd.read_csv(f"generated_data/{d}_{m}_drifting_feature.csv")
            y = drifting_df["drifting_feature"].to_numpy()
            x = np.arange(len(y))
            plt.figure(figsize=(15, 4))
            plt.scatter(x, y, s=1)
            plt.xlabel("Time step")
            plt.ylabel("Drifting feature value")
            plt.title(f"Drifting Feature Over Time ({d} / {m})")
            plt.tight_layout()
            plt.show()


if __name__ == "__main__":
    main()
