from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

import pandas as pd
import numpy as np
from drifting_features import DriftingFeature




@dataclass
class DataSource:
    """A thin wrapper around a (synthetic) data generator.

    The goal of this class is to provide a unified interface for sampling:
    - `sample(n)` for unconditional sampling
    - `sample_condition(drifting_feature, value)` for conditional sampling of ONE row

    The wrapped generator can be any object that exposes one of these common APIs:
    - `.sample(n)` (e.g., SDV-like generators)
    - `.sample(num_rows=n)`
    - `.generate(n)`
    - `.generate(num_rows=n)`
    - `.generate(count=n)` (SynthCity)
    - `.sample(num_rows=n)` / `.sample(n)` (SDV-style)

    For conditional sampling, supported patterns include:
    - `.sample_conditions(conditions=..., num_rows=n)`
    - `.sample_conditions(conditions=..., n=n)`
    - `.sample(n, conditions=...)`
    - `.sample(num_rows=n, conditions=...)`
    - `.generate(..., conditions=...)`

    Note: many generators do not support exact-value conditioning natively; this wrapper will then use rejection sampling.
    """

    generator: Any
    columns: Optional[List[str]] = None

    def _to_dataframe(self, obj: Any) -> pd.DataFrame:
        """Convert generator output to a pandas DataFrame."""
        if obj is None:
            return pd.DataFrame(columns=self.columns or None)

        # SynthCity plugins often return a `GenericDataLoader` (or similar) which
        # exposes a `.dataframe()` method.
        if hasattr(obj, "dataframe") and callable(getattr(obj, "dataframe")):
            try:
                obj = obj.dataframe()
            except Exception:
                return pd.DataFrame(columns=self.columns or None)
            if not isinstance(obj, pd.DataFrame):
                return pd.DataFrame(columns=self.columns or None)

        # Some libraries wrap the underlying DataFrame as `.data`
        if hasattr(obj, "data") and isinstance(getattr(obj, "data"), pd.DataFrame):
            obj = getattr(obj, "data")

        if isinstance(obj, pd.DataFrame):
            df = obj
        elif isinstance(obj, (list, tuple)):
            # list of dicts or list of rows
            if len(obj) == 0:
                df = pd.DataFrame(columns=self.columns or None)
            elif isinstance(obj[0], dict):
                df = pd.DataFrame(obj)
            else:
                df = pd.DataFrame(obj, columns=self.columns or None)
        elif isinstance(obj, dict):
            # dict of columns -> values
            df = pd.DataFrame(obj)
        else:
            # try best-effort conversion
            try:
                df = pd.DataFrame(obj)
            except Exception:
                return pd.DataFrame(columns=self.columns or None)

        # If columns were provided, enforce order when possible.
        if self.columns is not None:
            missing = [c for c in self.columns if c not in df.columns]
            if not missing:
                df = df[self.columns]
        return df

    def sample(self, n: int) -> pd.DataFrame:
        """Sample `n` rows unconditionally."""
        try:
            n = int(n)
        except Exception:
            n = 0
        if n <= 0:
            return pd.DataFrame(columns=self.columns or None)

        g = self.generator
        # Common APIs (try in a robust order)
        if hasattr(g, "sample"):
            try:
                return self._to_dataframe(g.sample(n))
            except TypeError:
                # some libs use num_rows
                try:
                    return self._to_dataframe(g.sample(num_rows=n))
                except Exception:
                    return pd.DataFrame(columns=self.columns or None)
            except Exception:
                return pd.DataFrame(columns=self.columns or None)

        if hasattr(g, "generate"):
            # Different libs use different parameter names.
            try:
                return self._to_dataframe(g.generate(n))
            except TypeError:
                pass
            except Exception:
                return pd.DataFrame(columns=self.columns or None)
            try:
                return self._to_dataframe(g.generate(num_rows=n))
            except TypeError:
                pass
            except Exception:
                return pd.DataFrame(columns=self.columns or None)
            try:
                # SynthCity plugins typically use `count=`.
                return self._to_dataframe(g.generate(count=n))
            except Exception:
                return pd.DataFrame(columns=self.columns or None)

        return pd.DataFrame(columns=self.columns or None)

    def sample_condition(
        self,
        drifting_feature: DriftingFeature,
        value: Any,
        *,
        max_tries: int = 100,
        tolerance_rate: float = 5e-4,
        batch_size: Optional[int] = 10240,
    ) -> pd.DataFrame:
        """Sample exactly ONE row where `drifting_feature == value`.

        This tries native conditional-sampling APIs on the underlying generator
        first. If unavailable, it falls back to rejection sampling.

        Returns a single-row DataFrame.
        """
        g = self.generator
        # Use column name as key for conditions mapping
        if drifting_feature is None:
            return pd.DataFrame(columns=self.columns or None)
        conditions: Mapping[str, Any] = {drifting_feature.name: value}

        # 1) Native conditional APIs (request one row)
        # NOTE: GaussianCopulaSynthesizer's native conditional APIs (via sample_from_conditions)
        # can return numerically-encoded categoricals. We skip native conditionals for the
        # GaussianCopula adapter and use rejection sampling instead.
        if not isinstance(g, GaussianCopulaGeneratorAdapter):
            if hasattr(g, "sample_conditions"):
                try:
                    df = self._to_dataframe(g.sample_conditions(conditions=conditions, num_rows=1))
                except TypeError:
                    try:
                        df = self._to_dataframe(g.sample_conditions(conditions=conditions, n=1))
                    except Exception:
                        df = pd.DataFrame()
                except Exception:
                    df = pd.DataFrame()
                if len(df) >= 1:
                    return df.head(1).reset_index(drop=True)

            if hasattr(g, "sample"):
                # Some generators support sample(1, conditions=...)
                try:
                    df = self._to_dataframe(g.sample(1, conditions=conditions))
                    if len(df) >= 1:
                        return df.head(1).reset_index(drop=True)
                except TypeError:
                    pass
                except Exception:
                    pass

                # Some use num_rows
                try:
                    df = self._to_dataframe(g.sample(num_rows=1, conditions=conditions))
                    if len(df) >= 1:
                        return df.head(1).reset_index(drop=True)
                except TypeError:
                    pass
                except Exception:
                    pass

            if hasattr(g, "generate"):
                try:
                    df = self._to_dataframe(g.generate(1, conditions=conditions))
                    if len(df) >= 1:
                        return df.head(1).reset_index(drop=True)
                except TypeError:
                    pass
                except Exception:
                    pass

                try:
                    df = self._to_dataframe(g.generate(num_rows=1, conditions=conditions))
                    if len(df) >= 1:
                        return df.head(1).reset_index(drop=True)
                except TypeError:
                    pass
                except Exception:
                    pass

                try:
                    df = self._to_dataframe(g.generate(count=1, conditions=conditions))
                    if len(df) >= 1:
                        return df.head(1).reset_index(drop=True)
                except TypeError:
                    pass
                except Exception:
                    pass

        # 2) Fallback: rejection sampling
        try:
            bs = int(batch_size) if batch_size is not None else 512
        except Exception:
            bs = 512

        import pandas as pd

        for i in range(max_tries):
            df = self.sample(bs)

            if drifting_feature.name not in df.columns:
                return pd.DataFrame(columns=self.columns or None)

            tol = float(tolerance_rate) * float(i + 1)
            v = pd.to_numeric(df[drifting_feature.name], errors="coerce")
            try:
                if pd.isna(value):
                    matched = df.loc[v.isna()]
                else:
                    center = float(value)
                    width = max(abs(center) * tol, tol)  # absolute fallback when center≈0
                    matched = df.loc[v.between(center - width, center + width)]
            except Exception:
                matched = pd.DataFrame()
            if not matched.empty:
                return matched.head(1).reset_index(drop=True)

        return pd.DataFrame(columns=self.columns or None)


class _EmptyGenerator:
    """Fallback generator that never raises and returns empty data."""

    def __init__(self, columns: Optional[List[str]] = None) -> None:
        self.columns = list(columns) if columns is not None else None

    def sample(self, n: int, *args: Any, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame(columns=self.columns)

    def sample_conditions(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame(columns=self.columns)

# === SDV TVAE Adapter ===
class TVAEGeneratorAdapter:
    """Adapter that exposes a stable `.sample(...)` / `.sample_conditions(...)` API for SDV TVAE synthesizers.

    This is intentionally thin: SDV TVAE synthesizers already expose `sample(num_rows=...)`
    and (often) `sample_conditions(conditions=..., num_rows=...)`.

    We also keep `params` (hyperparameters / training metadata) alongside the synthesizer
    when they were saved separately.
    """

    def __init__(self, synthesizer: Any, *, params: Optional[Mapping[str, Any]] = None) -> None:
        self.synthesizer = synthesizer
        self.params = dict(params) if isinstance(params, Mapping) else (params or None)

    def sample(self, n: int, *, conditions: Optional[Mapping[str, Any]] = None, num_rows: Optional[int] = None) -> pd.DataFrame:
        """Generate samples. Supports SDV-like signatures: sample(n) or sample(num_rows=n).

        If `conditions` is provided, we try SDV's conditional APIs first; if unavailable,
        we fall back to unconditional sampling.
        """
        if num_rows is not None:
            n = int(num_rows)
        n = int(n)
        if n <= 0:
            return pd.DataFrame()

        s = self.synthesizer

        # Conditional sampling (best-effort)
        if conditions:
            # SDV 1.x single-table synthesizers typically support `sample_conditions`.
            if hasattr(s, "sample_conditions"):
                try:
                    out = s.sample_conditions(conditions=conditions, num_rows=n)
                    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                except TypeError:
                    try:
                        out = s.sample_conditions(conditions=conditions, n=n)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except Exception:
                        pass

            # Some SDV versions use `sample_from_conditions`.
            if hasattr(s, "sample_from_conditions"):
                try:
                    out = s.sample_from_conditions(conditions=conditions, num_rows=n)
                    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                except TypeError:
                    try:
                        out = s.sample_from_conditions(conditions=conditions, n=n)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except Exception:
                        pass

        # Unconditional sampling
        if hasattr(s, "sample"):
            try:
                out = s.sample(num_rows=n)
                return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
            except TypeError:
                out = s.sample(n)
                return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)

        return pd.DataFrame()

    def sample_conditions(self, *, conditions: Mapping[str, Any], num_rows: int = 1, n: Optional[int] = None) -> pd.DataFrame:
        if n is not None:
            num_rows = int(n)
        return self.sample(int(num_rows), conditions=conditions)


# === SDV Gaussian Copula Adapter ===
class GaussianCopulaGeneratorAdapter:
    """Adapter for SDV GaussianCopulaSynthesizer or wrappers around it.

    This mirrors the TVAE adapter but is a bit more flexible about where
    the underlying synthesizer is stored.
    """

    def __init__(self, wrapper: Any, *, params: Optional[Mapping[str, Any]] = None) -> None:
        self.wrapper = wrapper
        self.params = dict(params) if isinstance(params, Mapping) else (params or None)

    def _get_synth(self) -> Any:
        for attr in ("synthesizer", "model", "copula", "gc", "_synth", "_model"):
            if hasattr(self.wrapper, attr):
                try:
                    return getattr(self.wrapper, attr)
                except Exception:
                    pass
        return self.wrapper

    def sample(self, n: int, *, conditions: Optional[Mapping[str, Any]] = None, num_rows: Optional[int] = None) -> pd.DataFrame:
        if num_rows is not None:
            n = int(num_rows)
        n = int(n)
        if n <= 0:
            return pd.DataFrame()

        s = self.wrapper
        inner = self._get_synth()

        # Conditional sampling (best-effort)
        if conditions:
            # SDV GaussianCopula's conditional APIs can return numerically encoded categoricals.
            # Prefer rejection sampling in DataSource.sample_condition instead.
            try:
                name = s.__class__.__name__.lower()
                if "gaussiancopula" in name or "gaussian_copula" in name:
                    conditions = None
            except Exception:
                pass

        if conditions:
            for obj in (s, inner):
                if hasattr(obj, "sample_conditions"):
                    try:
                        out = obj.sample_conditions(conditions=conditions, num_rows=n)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except TypeError:
                        try:
                            out = obj.sample_conditions(conditions=conditions, n=n)
                            return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                        except Exception:
                            pass
                    except Exception:
                        pass
                if hasattr(obj, "sample_from_conditions"):
                    try:
                        out = obj.sample_from_conditions(conditions=conditions, num_rows=n)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except TypeError:
                        try:
                            out = obj.sample_from_conditions(conditions=conditions, n=n)
                            return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                        except Exception:
                            pass
                    except Exception:
                        pass
                if hasattr(obj, "sample"):
                    try:
                        out = obj.sample(n, conditions=conditions)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except Exception:
                        pass

        # Unconditional sampling
        for obj in (s, inner):
            if hasattr(obj, "sample"):
                try:
                    out = obj.sample(num_rows=n)
                    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                except TypeError:
                    try:
                        out = obj.sample(n)
                        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
                    except Exception:
                        pass
                except Exception:
                    pass

        return pd.DataFrame()

    def sample_conditions(self, *, conditions: Mapping[str, Any], num_rows: int = 1, n: Optional[int] = None) -> pd.DataFrame:
        if n is not None:
            num_rows = int(n)
        return self.sample(int(num_rows), conditions=conditions)


# === DECI Adapter ===
class DECIGeneratorAdapter:
    """Adapter that exposes a stable `.sample(...)` API for a trained DECI model.

    DECI itself does not (in our simplified implementation) provide native conditional
    sampling. This adapter therefore only implements unconditional sampling.
    The `DataSource.sample_condition(...)` wrapper will fall back to rejection sampling
    when conditions are requested.

    Expected DECI interface:
      - model.sample(n: int) -> np.ndarray of shape (n, d)
    """

    def __init__(self, model: Any, *, columns: Optional[List[str]] = None) -> None:
        self.model = model
        self.columns = list(columns) if columns is not None else None

    def sample(
        self,
        n: int,
        *,
        conditions: Optional[Mapping[str, Any]] = None,
        num_rows: Optional[int] = None,
    ) -> pd.DataFrame:
        """Generate samples.

        Parameters mirror SDV-like signatures so `DataSource.sample` can call it.
        If `conditions` is provided, we ignore it here and rely on the outer
        `DataSource.sample_condition` rejection sampling when needed.
        """
        if num_rows is not None:
            n = int(num_rows)
        n = int(n)
        if n <= 0:
            return pd.DataFrame(columns=self.columns)

        arr = self.model.sample(n)
        if isinstance(arr, pd.DataFrame):
            df = arr
        else:
            arr = np.asarray(arr)
            if arr.ndim != 2:
                return pd.DataFrame(columns=self.columns)
            if self.columns is None:
                self.columns = [f"x{i}" for i in range(arr.shape[1])]
            df = pd.DataFrame(arr, columns=self.columns)
        return df

    # Convenience alias used by some generators
    def sample_conditions(self, *, conditions: Mapping[str, Any], num_rows: int = 1, n: Optional[int] = None) -> pd.DataFrame:
        if n is not None:
            num_rows = int(n)
        return self.sample(int(num_rows), conditions=conditions)

def load_generator(pickle_path: str, *, columns: Optional[List[str]] = None) -> DataSource:
    """Load a saved tabular generator and wrap it as a :class:`DataSource`.

    This project has used multiple generator ecosystems over time (e.g., pickled models,
    SynthCity plugins such as TabDDPM, SDV synthesizers). Different
    libraries serialize models differently, so this loader tries a few common
    deserialization routes in a safe, best-effort order.

    Parameters
    ----------
    pickle_path:
        Path to the saved model file (typically a `.pkl` / `.pickle`).
    columns:
        Optional column order to enforce on returned samples.

    Returns
    -------
    DataSource
        A wrapped generator instance.
    """
    from pathlib import Path

    model_path = Path(pickle_path)
    if not model_path.exists():
        return DataSource(generator=_EmptyGenerator(columns=columns), columns=columns)

    # 0) SDV single-table synthesizers saved via .save(...)
    # This covers GaussianCopulaSynthesizer.load(...) and similar SDV formats.
    try:
        from sdv.single_table import GaussianCopulaSynthesizer

        synth = GaussianCopulaSynthesizer.load(str(model_path))
        adapter = GaussianCopulaGeneratorAdapter(wrapper=synth, params=None)

        cols = None
        if hasattr(synth, "metadata"):
            try:
                md = getattr(synth, "metadata")
                if hasattr(md, "columns"):
                    cols = list(getattr(md, "columns"))
            except Exception:
                pass
        return DataSource(generator=adapter, columns=columns or (list(cols) if isinstance(cols, (list, tuple)) else None))
    except Exception:
        pass

    # 0.5) SDV TVAE synthesizer bundle (.pkl/.pickle) with optional sidecar params
    # This supports a few common save formats:
    #   A) a dict containing {'synthesizer': <TVAE>, 'params': {...}} saved via pickle/torch/joblib
    #   B) a plain synthesizer object saved via pickle/joblib/cloudpickle, plus a sidecar params file
    #      next to it: <stem>.params.pkl OR <stem>_params.pkl OR <stem>.params.json OR <stem>_params.json
    try:
        def _load_any_pickle(path: "Path") -> Any:
            # joblib
            try:
                import joblib  # type: ignore
                return joblib.load(str(path))
            except Exception:
                pass
            # cloudpickle
            try:
                import cloudpickle  # type: ignore
                with open(path, "rb") as f:
                    return cloudpickle.load(f)
            except Exception:
                pass
            # stdlib pickle
            import pickle
            with open(path, "rb") as f:
                return pickle.load(f)

        def _load_params_sidecar(path: "Path") -> Optional[Mapping[str, Any]]:
            from pathlib import Path as _Path
            import json

            stem = path.with_suffix("")
            candidates = [
                _Path(str(stem) + ".params.pkl"),
                _Path(str(stem) + "_params.pkl"),
                _Path(str(stem) + ".params.json"),
                _Path(str(stem) + "_params.json"),
            ]
            for p in candidates:
                if p.exists() and p.is_file():
                    if p.suffix.lower() == ".json":
                        with open(p, "r", encoding="utf-8") as f:
                            obj = json.load(f)
                        return obj if isinstance(obj, Mapping) else {"params": obj}
                    obj = _load_any_pickle(p)
                    return obj if isinstance(obj, Mapping) else {"params": obj}
            return None

        def _looks_like_gaussian_copula(obj: Any) -> bool:
            try:
                name = obj.__class__.__name__.lower()
            except Exception:
                name = ""
            if "gaussiancopula" in name or "gaussian_copula" in name:
                return True
            if "gaussiancopulawrapper" in name:
                return True
            # Check common inner attributes
            for attr in ("synthesizer", "model", "copula", "gc", "_synth", "_model"):
                if hasattr(obj, attr):
                    try:
                        inner = getattr(obj, attr)
                        iname = inner.__class__.__name__.lower()
                        if "gaussiancopula" in iname or "gaussian_copula" in iname:
                            return True
                    except Exception:
                        continue
            return False

        obj = _load_any_pickle(model_path)

        # Format A: dict bundle
        if isinstance(obj, dict) and ("synthesizer" in obj or "model" in obj):
            synth = obj.get("synthesizer", None) or obj.get("model", None)
            params = obj.get("params", None) or obj.get("config", None) or obj.get("kwargs", None)
            if synth is not None:
                if _looks_like_gaussian_copula(synth):
                    adapter = GaussianCopulaGeneratorAdapter(wrapper=synth, params=params if isinstance(params, Mapping) else None)
                else:
                    adapter = TVAEGeneratorAdapter(synthesizer=synth, params=params if isinstance(params, Mapping) else None)
                # Prefer explicit column order from params when provided
                cols = None
                if isinstance(params, Mapping):
                    cols = params.get("columns") or params.get("field_names")
                return DataSource(generator=adapter, columns=columns or (list(cols) if isinstance(cols, (list, tuple)) else None))

        # Format B: plain synthesizer + optional sidecar params
        # Heuristic: SDV single-table synthesizers have `.sample` and `.fit` and often a `.metadata` attribute.
        if hasattr(obj, "sample") and hasattr(obj, "fit"):
            params = _load_params_sidecar(model_path)
            adapter = TVAEGeneratorAdapter(synthesizer=obj, params=params)

            cols = None
            if isinstance(params, Mapping):
                cols = params.get("columns") or params.get("field_names")
            # Some SDV objects expose metadata columns
            if cols is None and hasattr(obj, "metadata"):
                try:
                    md = getattr(obj, "metadata")
                    if hasattr(md, "columns"):
                        cols = list(getattr(md, "columns"))
                except Exception:
                    pass

            return DataSource(generator=adapter, columns=columns or (list(cols) if isinstance(cols, (list, tuple)) else None))

        # GaussianCopula wrapper or synthesizer
        if _looks_like_gaussian_copula(obj):
            params = _load_params_sidecar(model_path)
            adapter = GaussianCopulaGeneratorAdapter(wrapper=obj, params=params)

            cols = None
            if isinstance(params, Mapping):
                cols = params.get("columns") or params.get("field_names")
            if cols is None and hasattr(obj, "metadata"):
                try:
                    md = getattr(obj, "metadata")
                    if hasattr(md, "columns"):
                        cols = list(getattr(md, "columns"))
                except Exception:
                    pass
            return DataSource(generator=adapter, columns=columns or (list(cols) if isinstance(cols, (list, tuple)) else None))

    except Exception:
        # Not an SDV TVAE bundle/object, or failed to load. Continue.
        pass

    # 1) SynthCity serialization (recommended for SynthCity plugins, e.g., TabDDPM)
    try:
        from synthcity.utils.serialization import load_from_file

        plugin = load_from_file(str(model_path))
        return DataSource(generator=plugin, columns=columns)
    except Exception:
        # Not a SynthCity model, or synthcity isn't installed. Fall through.
        pass

    # 2) Generic pickle / joblib / cloudpickle fallbacks.
    # This commonly works for CTABGAN(+)/CTGAN objects that were saved via pickle.
    last_err: Optional[Exception] = None

    # joblib is sometimes used for large numpy/torch-ish objects.
    try:
        import joblib  # type: ignore

        obj = joblib.load(str(model_path))
        return DataSource(generator=obj, columns=columns)
    except Exception as e:
        last_err = e

    # cloudpickle can deserialize more objects than stdlib pickle in some setups.
    try:
        import cloudpickle  # type: ignore

        with open(model_path, "rb") as f:
            obj = cloudpickle.load(f)
        return DataSource(generator=obj, columns=columns)
    except Exception as e:
        last_err = e

    # stdlib pickle as fallback
    try:
        import pickle

        with open(model_path, "rb") as f:
            obj = pickle.load(f)
        return DataSource(generator=obj, columns=columns)
    except Exception as e:
        last_err = e

    # Final fallback: return an empty generator instead of raising
    return DataSource(generator=_EmptyGenerator(columns=columns), columns=columns)

    # 0.25) DECI checkpoint saved via torch.save / pickle (dict with state_dict and meta)
    # Supported formats:
    #   A) {'model_type': 'deci', 'state_dict': ..., 'd': <int>, 'columns': [...], 'cfg': {...}}
    #   B) {'deci_state_dict': ..., 'd': <int>, 'columns': [...], 'cfg': {...}}
    #   C) Plain DECI object pickled (has `.sample` and `.fit`), possibly alongside columns
    # try:
    #     def _is_deci_state_dict(sd: Any) -> bool:
    #         if not isinstance(sd, dict):
    #             return False
    #         # Heuristic keys from our simplified DECI implementation
    #         keys = set(sd.keys())
    #         needed = {"edge_logits", "u", "log_sigma"}
    #         return len(needed.intersection(keys)) == len(needed)
    #
    #     def _load_deci_any(path: "Path") -> Any:
    #         # Try torch first (common on servers)
    #         try:
    #             import torch
    #             return torch.load(str(path), map_location="cpu", weights_only=False)
    #         except Exception:
    #             pass
    #         # joblib
    #         try:
    #             import joblib  # type: ignore
    #             return joblib.load(str(path))
    #         except Exception:
    #             pass
    #         # cloudpickle
    #         try:
    #             import cloudpickle  # type: ignore
    #             with open(path, "rb") as f:
    #                 return cloudpickle.load(f)
    #         except Exception:
    #             pass
    #         # stdlib pickle
    #         import pickle
    #         with open(path, "rb") as f:
    #             return pickle.load(f)
    #
    #     obj = _load_deci_any(model_path)
    #
    #     # Case C: direct DECI object
    #     if hasattr(obj, "sample") and hasattr(obj, "fit") and hasattr(obj, "expected_adjacency"):
    #         cols = None
    #         try:
    #             cols = getattr(obj, "columns", None)
    #         except Exception:
    #             cols = None
    #         adapter = DECIGeneratorAdapter(model=obj, columns=columns or cols)
    #         return DataSource(generator=adapter, columns=columns or cols)
    #
    #     # Case A/B: dict checkpoint
    #     if isinstance(obj, dict):
    #         sd = obj.get("state_dict") or obj.get("deci_state_dict")
    #         if sd is not None and _is_deci_state_dict(sd):
    #             d = obj.get("d") or obj.get("num_vars") or obj.get("n_vars")
    #             if d is None:
    #                 # infer from edge logits
    #                 try:
    #                     d = int(sd["edge_logits"].shape[0])
    #                 except Exception:
    #                 return DataSource(generator=_EmptyGenerator(columns=columns), columns=columns)
    #             d = int(d)
    #
    #             # Import DECI implementation from sibling file `DECI.py`
    #             import importlib.util
    #             import sys
    #             from pathlib import Path as _Path
    #
    #             here = _Path(__file__).resolve().parent
    #             deci_path = here / "DECI.py"
    #             if not deci_path.exists():
    #                 # allow alternative filenames
    #                 for alt in ["deci.py", "Deci.py", "deci_model.py"]:
    #                     p = here / alt
    #                     if p.exists():
    #                         deci_path = p
    #                         break
    #
    #             if not deci_path.exists():
    #                 return DataSource(generator=_EmptyGenerator(columns=columns), columns=columns)
    #
    #             spec = importlib.util.spec_from_file_location("deci_impl", str(deci_path))
    #             if spec is None or spec.loader is None:
    #                 return DataSource(generator=_EmptyGenerator(columns=columns), columns=columns)
    #             mod = importlib.util.module_from_spec(spec)
    #             sys.modules["deci_impl"] = mod
    #             spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    #
    #             DECI = getattr(mod, "DECI")
    #             DeciConfig = getattr(mod, "DeciConfig", None)
    #
    #             cfg_dict = obj.get("cfg") or obj.get("config") or {}
    #             cfg = None
    #             if DeciConfig is not None and isinstance(cfg_dict, dict):
    #                 try:
    #                     cfg = DeciConfig(**cfg_dict)
    #                 except Exception:
    #                     cfg = DeciConfig()
    #             model = DECI(d=d, cfg=cfg) if cfg is not None else DECI(d=d)
    #             model.load_state_dict(sd)
    #             try:
    #                 model.eval()
    #             except Exception:
    #                 pass
    #
    #             cols = obj.get("columns") or obj.get("col_names") or obj.get("feature_names")
    #             if cols is not None and not isinstance(cols, list):
    #                 try:
    #                     cols = list(cols)
    #                 except Exception:
    #                     cols = None
    #
    #             adapter = DECIGeneratorAdapter(model=model, columns=columns or cols)
    #             return DataSource(generator=adapter, columns=columns or cols)
    #
    # except Exception:
    #     # Not a DECI checkpoint/object. Continue.
    #     pass
