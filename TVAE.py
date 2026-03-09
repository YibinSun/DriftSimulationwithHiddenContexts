# tvae_wrapper.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union, List

import pandas as pd

# ---------- Optional ARFF reader (scipy first, then liac-arff) ----------
def _read_arff(path: Union[str, Path]) -> pd.DataFrame:
    path = str(path)
    # Attempt 1: scipy.io.arff
    try:
        from scipy.io import arff  # type: ignore
        data, meta = arff.loadarff(path)
        df = pd.DataFrame(data)
        for c in df.columns:
            if pd.api.types.is_object_dtype(df[c]):
                if len(df[c]) and isinstance(df[c].iloc[0], (bytes, bytearray)):
                    df[c] = df[c].apply(lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x)
        return df
    except Exception:
        pass
    # Attempt 2: liac-arff
    try:
        import arff  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            obj = arff.load(f)
        return pd.DataFrame(obj["data"], columns=[a[0] for a in obj["attributes"]])
    except Exception as e:
        raise ImportError(
            "Failed to read ARFF. Install one of:\n"
            "  - scipy (pip install scipy), or\n"
            "  - liac-arff (pip install liac-arff)\n"
            f"Original error: {e}"
        )

# ---------- SDV / TVAE ----------
from sdv.metadata import SingleTableMetadata
from sdv.single_table import TVAESynthesizer
# Optional determinism:
# from sdv.randomness import set_random_state


class TVAEWrapper:
    """
    Thin wrapper around SDV's TVAESynthesizer.

    Create with any TVAESynthesizer kwargs, e.g.:
    - epochs, batch_size, embedding_dim, compress_dims, decompress_dims,
      loss_factor, l2scale, cuda, etc.

    Example:
        w = TVAEWrapper(epochs=300, batch_size=512, cuda=True)
        w.fit_file("train.csv", drop_cols=["id"]).sample(10000, to_csv="syn.csv")
    """

    def __init__(self, **synth_kwargs: Any) -> None:
        self.synth_kwargs: Dict[str, Any] = synth_kwargs
        self._synth: Optional[TVAESynthesizer] = None
        self._metadata: Optional[SingleTableMetadata] = None
        self._fitted: bool = False

    # ---------- Public API ----------
    def fit_file(
        self,
        path: Union[str, Path],
        *,
        drop_cols: Optional[Iterable[str]] = None,
        na_strategy: str = "drop",   # or "fill"
        na_fill_value: Any = 0,
    ) -> "TVAEWrapper":
        """Load CSV/ARFF and fit TVAE."""
        path = Path(path)
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() == ".arff":
            df = _read_arff(path)
        else:
            raise ValueError(f"Unsupported file extension: {path.suffix}. Use .csv or .arff")

        return self.fit_dataframe(
            df,
            drop_cols=drop_cols,
            na_strategy=na_strategy,
            na_fill_value=na_fill_value,
            categorical_columns=[df.columns[-1]],
        )

    def fit_dataframe(
        self,
        df: pd.DataFrame,
        *,
        drop_cols: Optional[Iterable[str]] = None,
        na_strategy: str = "drop",
        na_fill_value: Any = 0,
        categorical_columns: Optional[List[str]] = None,
        datetime_columns: Optional[List[str]] = None,
    ) -> "TVAEWrapper":
        """
        Fit TVAE from a pandas DataFrame.

        If you know specific categorical/datetime columns, pass them to improve encoding.
        Otherwise metadata detection will infer types automatically.
        """
        df = df.copy()

        # Drop unwanted columns
        if drop_cols:
            for c in drop_cols:
                if c in df.columns:
                    df = df.drop(columns=[c])

        # NA handling
        if na_strategy not in {"drop", "fill"}:
            raise ValueError("na_strategy must be 'drop' or 'fill'")
        df = df.dropna() if na_strategy == "drop" else df.fillna(na_fill_value)

        # Build metadata
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)

        # Optional overrides
        if categorical_columns:
            print('entered')
            for col in categorical_columns:
                if col in df.columns:
                    metadata.update_column(col, sdtype="categorical")
        if datetime_columns:
            for col in datetime_columns:
                if col in df.columns:
                    metadata.update_column(col, sdtype="datetime")

        self._metadata = metadata

        # Create & fit synthesizer
        synth = TVAESynthesizer(metadata, **self.synth_kwargs)
        self._synth = synth
        synth.fit(df)

        self._fitted = True
        return self

    def sample(
        self,
        num_rows: int,
        *,
        to_csv: Optional[Union[str, Path]] = None,
        index: bool = False,
    ) -> pd.DataFrame:
        """Sample synthetic rows and (optionally) save to CSV."""
        self._ensure_fitted()
        df_syn = self._synth.sample(num_rows=num_rows)  # type: ignore
        if to_csv is not None:
            Path(to_csv).parent.mkdir(parents=True, exist_ok=True)
            df_syn.to_csv(to_csv, index=index)
        return df_syn

    def sample_conditions(
        self,
        conditions: Dict[str, Any],
        num_rows: int,
        *,
        to_csv: Optional[Union[str, Path]] = None,
        index: bool = False,
    ) -> pd.DataFrame:
        """
        Conditional sampling: generate rows matching given column values.

        Example:
            # e.g., generate rows where category='A' or near a numeric target value
            df_cond = w.sample_conditions({'category': 'A'}, 5000)
        """
        self._ensure_fitted()
        df_syn = self._synth.sample_conditions(conditions=conditions, num_rows=num_rows)  # type: ignore
        if to_csv is not None:
            Path(to_csv).parent.mkdir(parents=True, exist_ok=True)
            df_syn.to_csv(to_csv, index=index)
        return df_syn

    def save_metadata_json(self, path: Union[str, Path]) -> None:
        """Save detected/edited table metadata to JSON."""
        self._ensure_fitted()
        assert self._metadata is not None
        self._metadata.to_json(str(path))

    # ---------- Helpers ----------
    def _ensure_fitted(self) -> None:
        if not self._fitted or self._synth is None:
            raise RuntimeError("Model is not fitted. Call fit_file(...) or fit_dataframe(...) first.")
