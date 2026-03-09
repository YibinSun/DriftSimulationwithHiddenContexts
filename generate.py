from structurer import structure_stream
from data_source import DataSource, load_generator
from drifting_features import (
    Concept,
    Drift,
    AbruptDrift as AD,
    GradualDrift as GD,
    IncrementalDrift as ID,
    DriftingFeature,
    determine_drifting_feature_by_shapley,
    determine_drifting_feature_by_chatterjee
)
from sampling_from_source import sample_for_concept, sample_for_drift
import pandas as pd
import numpy as np

# LENGTH = 10000
# NUM_ABRUPT = 1
# NUM_GRADUAL = 1
# NUM_INCREMENTAL = 1
# NUM_RECURRENT = 1
# DATA_GENERATOR_PATH = 'saved_generators/tabddpm/bike_tabddpm.pkl'
# DATA_FILE_PATH = 'real_data/bike.arff'

# DATA_SOURCE = load_generator(DATA_GENERATOR_PATH)
# drifting_feature = determine_drifting_feature_by_shapley(DATA_FILE_PATH)
# # drifting_feature = determine_drifting_feature_by_chatterjee(DATA_FILE_PATH)

# structure = structure_stream(NUM_ABRUPT, NUM_GRADUAL, NUM_INCREMENTAL, NUM_RECURRENT, DATA_SOURCE)

# chunk_size = int(LENGTH/(len(structure) - NUM_ABRUPT))


# data_chuck = []

# for i, item in enumerate(structure):
#     if isinstance(item, Concept):
#         data_chuck.append(sample_for_concept(DATA_SOURCE, drifting_feature=drifting_feature, concept=item, length=chunk_size))
#     if isinstance(item, Drift):
#         drift = sample_for_drift(drifting_feature, item, structure[i-1], structure[i+1], DATA_SOURCE,length=chunk_size)

# df = pd.concat(data_chuck, ignore_index=True)

def generate_stream(
    length=10000,
    num_abrupt=1,
    num_gradual=1,
    num_incremental=1,
    num_recurrent=1,
    data_generator_path='saved_generators/tabddpm/bike_tabddpm.pkl',
    data_file_path='real_data/bike.arff',
    drifting_feature_method='shapley',
    drop_drifting_feature: bool = True,
    enforce_unique: bool = True,
    max_resample_rounds: int = 50,
):
    print(f"[generate_stream] loading generator: {data_generator_path}")
    DATA_SOURCE = load_generator(data_generator_path)
    print(f"[generate_stream] drifting feature method: {drifting_feature_method}")
    if drifting_feature_method == 'shapley':
        drifting_feature = determine_drifting_feature_by_shapley(data_file_path)
    elif drifting_feature_method == 'chatterjee':
        drifting_feature = determine_drifting_feature_by_chatterjee(data_file_path)
    else:
        raise ValueError(f"Unknown drifting_feature_method: {drifting_feature_method}")

    print(f"[generate_stream] building structure: abrupt={num_abrupt}, gradual={num_gradual}, incremental={num_incremental}, recurrent={num_recurrent}")
    structure = structure_stream(num_abrupt, num_gradual, num_incremental, num_recurrent, drifting_feature)

    # Abrupt drifts are instantaneous boundaries and should not contribute rows.
    generated_periods = [p for p in structure if not isinstance(p, AD)]
    if len(generated_periods) == 0:
        raise ValueError("structure_stream produced no generated periods")

    chunk_size = int(length / len(generated_periods))


    data_chuck = []

    metadata = {
        "length": length,
        "chunk_size": chunk_size,
        "num_abrupt": num_abrupt,
        "num_gradual": num_gradual,
        "num_incremental": num_incremental,
        "num_recurrent": num_recurrent,
        "drifting_feature": drifting_feature.name if hasattr(drifting_feature, "name") else str(drifting_feature),
        "structure": []
    }

    # --- Uniqueness control ---
    # We maintain a global set of row-signatures so duplicates are avoided across the whole stream.
    # Note: enforcing strict uniqueness can be hard for some generators; we cap resampling rounds.
    seen_row_sigs = set()

    def _row_signatures(df_: pd.DataFrame) -> np.ndarray:
        # A stable, fast row hash across all columns in the current frame
        return pd.util.hash_pandas_object(df_, index=False).to_numpy(dtype=np.uint64)

    def _append_unique(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
        if new_df is None or len(new_df) == 0:
            return existing_df
        sigs = _row_signatures(new_df)
        keep_mask = np.fromiter((s not in seen_row_sigs for s in sigs), dtype=bool, count=len(sigs))
        if keep_mask.any():
            for s in sigs[keep_mask]:
                seen_row_sigs.add(int(s))
            new_df = new_df.loc[keep_mask].copy()
            if existing_df is None:
                return new_df
            return pd.concat([existing_df, new_df], ignore_index=True)
        return existing_df

    def _sample_period(get_df_fn, target_n: int) -> pd.DataFrame:
        """Repeatedly sample and keep only unseen rows until we reach target_n or hit max rounds."""
        if target_n <= 0:
            return pd.DataFrame()
        out_df = None
        rounds = 0
        # Sample in modest batches to reduce overhead; adapt to remaining.
        batch = min(max(256, target_n), max(1024, target_n))
        while True:
            have = 0 if out_df is None else len(out_df)
            if have >= target_n:
                return out_df.iloc[:target_n].reset_index(drop=True)
            if rounds >= max_resample_rounds:
                # Fall back: return what we have; caller may accept shorter chunk.
                return (out_df if out_df is not None else pd.DataFrame()).reset_index(drop=True)
            need = target_n - have
            n_req = int(min(batch, max(1, need)))
            cand = get_df_fn(n_req)
            # Ensure we got a DataFrame
            if not isinstance(cand, pd.DataFrame):
                cand = pd.DataFrame(cand)
            out_df = _append_unique(out_df, cand)
            rounds += 1

    for i, item in enumerate(structure):
        if item.__class__.__name__ == 'Concept':
            print(f"[generate_stream] concept {i}: sampling chunk_size={chunk_size}")
            if enforce_unique:
                def _get_df(n):
                    return sample_for_concept(DATA_SOURCE, drifting_feature=drifting_feature, concept=item, length=n)
                chunk_df = _sample_period(_get_df, chunk_size)
            else:
                chunk_df = sample_for_concept(DATA_SOURCE, drifting_feature=drifting_feature, concept=item, length=chunk_size)

            data_chuck.append(chunk_df)
            metadata["structure"].append({
                "type": "concept",
                "concept_id": item.concept_id if hasattr(item, "concept_id") else i,
                "details": item.__dict__,
            })
        if item.__class__.__name__ == 'AbruptDrift':
            # Abrupt drift is a boundary between two concepts; no rows are generated here.
            print(f"[generate_stream] abrupt drift {i}: no rows")
            metadata["structure"].append({
                "type": "drift",
                "drift_type": item.__class__.__name__,
                "details": item.__dict__,
            })
            continue

        if item.__class__.__name__ in ['GradualDrift', 'IncrementalDrift']:
            print(f"[generate_stream] {item.__class__.__name__} {i}: sampling chunk_size={chunk_size}")
            if enforce_unique:
                def _get_df(n):
                    return sample_for_drift(
                        drifting_feature,
                        item,
                        structure[i - 1],
                        structure[i + 1],
                        DATA_SOURCE,
                        length=n,
                    )
                drift_df = _sample_period(_get_df, chunk_size)
            else:
                drift_df = sample_for_drift(
                    drifting_feature,
                    item,
                    structure[i - 1],
                    structure[i + 1],
                    DATA_SOURCE,
                    length=chunk_size,
                )

            data_chuck.append(drift_df)
            metadata["structure"].append({
                "type": "drift",
                "drift_type": item.__class__.__name__,
                "details": item.__dict__,
            })

    df = pd.concat(data_chuck, ignore_index=True)
    if enforce_unique:
        # As a final guard (e.g., if generator returned duplicates within the same batch)
        df = df.drop_duplicates(ignore_index=True)
    # Safety check to help diagnose missing drifts
    if drifting_feature.name not in df.columns:
        raise KeyError(f"Drifting feature '{drifting_feature.name}' not found in generated dataframe columns: {list(df.columns)}")
    drifting_data = df[drifting_feature.name]
    if drop_drifting_feature:
        df = df.drop(columns=[drifting_feature.name])
    return df, metadata, drifting_data, drifting_feature.name
