from __future__ import annotations


class Concept:
    """A lightweight container describing a drifting concept/feature.

    This is intentionally simple and is used to store summary statistics
    about a feature/concept that may drift over time.
    """

    def __init__(
        self,
        feature_name: str,
        min_val: float | int | None = None,
        max_val: float | int | None = None,
        average: float | int | None = None,
        median: float | int | None = None,
    ):
        self._feature_name = str(feature_name)
        self._min = None if min_val is None else float(min_val)
        self._max = None if max_val is None else float(max_val)
        self._average = None if average is None else float(average)
        self._median = None if median is None else float(median)

        # basic consistency check when both bounds are present
        if self._min is not None and self._max is not None and self._min > self._max:
            raise ValueError(f"min ({self._min}) cannot be greater than max ({self._max}).")

    # -----------------------------
    # Properties (pythonic getters/setters)
    # -----------------------------
    @property
    def feature_name(self) -> str:
        return self._feature_name

    @feature_name.setter
    def feature_name(self, value: str) -> None:
        self._feature_name = str(value)

    @property
    def min(self) -> float | None:
        return self._min

    @min.setter
    def min(self, value: float | int | None) -> None:
        self._min = None if value is None else float(value)
        if self._min is not None and self._max is not None and self._min > self._max:
            raise ValueError(f"min ({self._min}) cannot be greater than max ({self._max}).")

    @property
    def max(self) -> float | None:
        return self._max

    @max.setter
    def max(self, value: float | int | None) -> None:
        self._max = None if value is None else float(value)
        if self._min is not None and self._max is not None and self._min > self._max:
            raise ValueError(f"min ({self._min}) cannot be greater than max ({self._max}).")

    @property
    def average(self) -> float | None:
        return self._average

    @average.setter
    def average(self, value: float | int | None) -> None:
        self._average = None if value is None else float(value)

    @property
    def median(self) -> float | None:
        return self._median

    @median.setter
    def median(self, value: float | int | None) -> None:
        self._median = None if value is None else float(value)

    # -----------------------------
    # Explicit getters / setters (requested)
    # -----------------------------
    def get_feature_name(self) -> str:
        return self.feature_name

    def set_feature_name(self, value: str) -> None:
        self.feature_name = value

    def get_min(self) -> float | None:
        return self.min

    def set_min(self, value: float | int | None) -> None:
        self.min = value

    def get_max(self) -> float | None:
        return self.max

    def set_max(self, value: float | int | None) -> None:
        self.max = value

    def get_average(self) -> float | None:
        return self.average

    def set_average(self, value: float | int | None) -> None:
        self.average = value

    def get_median(self) -> float | None:
        return self.median

    def set_median(self, value: float | int | None) -> None:
        self.median = value

    def to_dict(self) -> dict:
        return {
            "feature_name": self.feature_name,
            "min": self.min,
            "max": self.max,
            "average": self.average,
            "median": self.median,
        }

    def __repr__(self) -> str:
        return (
            "Concept("  # noqa: W503
            f"feature_name={self.feature_name!r}, "
            f"min={self.min}, max={self.max}, "
            f"average={self.average}, median={self.median}"
            ")"
        )



class Drift:
    """Base drift specification.

    Parameters
    ----------
    feature_name:
        Name of the feature/concept this drift applies to.
    length:
        Duration/length of the drift segment (e.g., number of time steps).
    """

    def __init__(self, feature_name: str, length: int):
        self._feature_name = str(feature_name)
        self._length = int(length)
        if self._length <= 0:
            raise ValueError(f"length must be a positive integer, got {self._length}.")

    # -----------------------------
    # Properties (pythonic getters/setters)
    # -----------------------------
    @property
    def feature_name(self) -> str:
        return self._feature_name

    @feature_name.setter
    def feature_name(self, value: str) -> None:
        self._feature_name = str(value)

    @property
    def length(self) -> int:
        return self._length

    @length.setter
    def length(self, value: int) -> None:
        v = int(value)
        if v <= 0:
            raise ValueError(f"length must be a positive integer, got {v}.")
        self._length = v

    # -----------------------------
    # Explicit getters / setters (consistent with Concept)
    # -----------------------------
    def get_feature_name(self) -> str:
        return self.feature_name

    def set_feature_name(self, value: str) -> None:
        self.feature_name = value

    def get_length(self) -> int:
        return self.length

    def set_length(self, value: int) -> None:
        self.length = value

    def to_dict(self) -> dict:
        return {
            "feature_name": self.feature_name,
            "length": self.length,
        }

    def __repr__(self) -> str:
        return f"Drift(feature_name={self.feature_name!r}, length={self.length})"

class AbruptDrift(Drift):
    """Abrupt drift: an instantaneous change.

    This drift type is modeled as having length 0.
    """

    def __init__(self, feature_name: str):
        # Bypass Drift.__init__ because Drift enforces length > 0.
        self._feature_name = str(feature_name)
        self._length = 0

    @property
    def length(self) -> int:
        return 0

    @length.setter
    def length(self, value: int) -> None:
        # Length is fixed for abrupt drift.
        self._length = 0

    def to_dict(self) -> dict:
        return {
            "type": "abrupt",
            "feature_name": self.feature_name,
            "length": 0,
        }

    def __repr__(self) -> str:
        return f"AbruptDrift(feature_name={self.feature_name!r}, length=0)"


class GradualDrift(Drift):
    """Gradual drift: a transition over a (positive) length.

    Parameters
    ----------
    feature_name:
        Name of the feature/concept this drift applies to.
    length:
        Duration of the transition (must be > 0).
    uniform:
        If True, use a uniform transition; otherwise the caller may interpret
        this as a non-uniform transition (e.g., sigmoid).
    """

    def __init__(self, feature_name: str, length: int, *, uniform: bool = False):
        super().__init__(feature_name=feature_name, length=length)
        self._uniform = bool(uniform)

    @property
    def uniform(self) -> bool:
        return self._uniform

    @uniform.setter
    def uniform(self, value: bool) -> None:
        self._uniform = bool(value)

    # Explicit getter/setter (consistent with Concept/Drift)
    def get_uniform(self) -> bool:
        return self.uniform

    def set_uniform(self, value: bool) -> None:
        self.uniform = value

    def to_dict(self) -> dict:
        return {
            "type": "gradual",
            "feature_name": self.feature_name,
            "length": self.length,
            "uniform": self.uniform,
        }

    def __repr__(self) -> str:
        return (
            f"GradualDrift(feature_name={self.feature_name!r}, "
            f"length={self.length}, uniform={self.uniform})"
        )


class IncrementalDrift(Drift):
    """Incremental drift: a stepwise transition over a (positive) length.
    """

    def __init__(self, feature_name: str, length: int):
        super().__init__(feature_name=feature_name, length=length)

    def to_dict(self) -> dict:
        return {
            "type": "incremental",
            "feature_name": self.feature_name,
            "length": self.length,
        }

    def __repr__(self) -> str:
        return f"IncrementalDrift(feature_name={self.feature_name!r}, length={self.length})"

class DriftingFeature:
    """A feature container with basic descriptive statistics.

    Notes
    -----
    - `values` is stored as a 1D numpy array of floats (NaNs allowed).
    - Statistics are computed with NaN-aware numpy functions.
    - You can optionally override computed statistics by providing the
      corresponding keyword arguments.
    """

    def __init__(
        self,
        name: str,
        index: int,
        values,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
        mean: float | None = None,
        median: float | None = None,
    ):
        import numpy as np

        self.name = str(name)
        self.index = int(index)

        arr = np.asarray(values)
        if arr.size == 0:
            raise ValueError("DriftingFeature.values cannot be empty.")

        # Flatten and coerce to float when possible.
        # If values are non-numeric, we keep them as-is but stats will error.
        arr = np.ravel(arr)
        try:
            arr = arr.astype(float)
        except Exception as e:
            raise TypeError(
                "DriftingFeature.values must be numeric (or convertible to float)."
            ) from e

        self.values = arr

        # Compute stats (NaN-aware)
        computed_min = float(np.nanmin(arr))
        computed_max = float(np.nanmax(arr))
        computed_mean = float(np.nanmean(arr))
        computed_median = float(np.nanmedian(arr))

        self.min_val = computed_min if min_val is None else float(min_val)
        self.max_val = computed_max if max_val is None else float(max_val)
        self.value_range = (self.min_val, self.max_val)

        self.mean = computed_mean if mean is None else float(mean)
        self.median = computed_median if median is None else float(median)

        if self.min_val > self.max_val:
            raise ValueError(
                f"min_val ({self.min_val}) cannot be greater than max_val ({self.max_val})."
            )

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "index": self.index,
            "min": self.min_val,
            "max": self.max_val,
            "mean": self.mean,
            "median": self.median,
        }

    def __repr__(self) -> str:
        return (
            f"DriftingFeature(name={self.name}, index={self.index}, "
            f"range={self.value_range}, mean={self.mean:.4f}, "
            f"median={self.median:.4f})"
        )


def xi_score(x, y, *, max_cat_orders: int = 50, random_state=None) -> float:
    """Compute Chatterjee's xi (ξ) dependence score between two variables.

    Parameters
    ----------
    x : array-like
        First input. Must be numeric.
    y : array-like
        Second input. Can be numeric or categorical.
        If categorical, we randomly try up to `max_cat_orders` orderings of the
        categories, map categories to integers according to each ordering, and
        return the *best* (maximum) xi across tried orderings.
    max_cat_orders : int, default=50
        Maximum number of random category orderings to try when `y` is categorical.
    random_state : None | int | numpy.random.Generator
        Random seed / generator for category-order trials.

    Returns
    -------
    float
        Chatterjee xi score.

    Notes
    -----
    - Uses `xicorpy` (install with: pip install xicorpy).
    - NaN pairs are dropped.
    """
    import numpy as np

    try:
        # xicorpy API varies a bit across versions
        from xicorpy import xi as _xicorpy_xi  # type: ignore
    except Exception:
        try:
            from xicorpy import compute_xi_correlation as _xicorpy_xi  # type: ignore
        except Exception as e:
            raise ImportError(
                "`xicorpy` is required for xi_score. Install it with: pip install xicorpy"
            ) from e

    x_arr = np.asarray(x)
    y_arr = np.asarray(y)

    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"x and y must have the same length, got {x_arr.shape[0]} and {y_arr.shape[0]}"
        )

    # x must be numeric
    if x_arr.dtype.kind in {"O", "U", "S"}:
        raise TypeError("x must be numeric (int/float).")

    # Flatten
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        x_arr = np.ravel(x_arr)
        y_arr = np.ravel(y_arr)

    # Drop NaN/None pairs
    mask = np.ones_like(x_arr, dtype=bool)
    mask &= ~np.isnan(x_arr)

    if y_arr.dtype.kind in {"i", "u", "f"}:
        mask &= ~np.isnan(y_arr)
    else:
        mask &= np.array(
            [v is not None and not (isinstance(v, float) and np.isnan(v)) for v in y_arr],
            dtype=bool,
        )

    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    if x_arr.size == 0:
        raise ValueError("After dropping NaNs, no data points remain.")

    def xi_fn(a, b) -> float:
        """Compute xi using xicorpy, normalizing return types."""
        out = _xicorpy_xi(a, b)
        if isinstance(out, dict):
            if "xi" in out:
                return float(out["xi"])
            if "statistic" in out:
                return float(out["statistic"])
        if isinstance(out, (tuple, list)) and len(out) > 0:
            try:
                return float(out[0])
            except Exception:
                pass
        return float(out)

    # Numeric y: compute directly
    y_is_numeric = y_arr.dtype.kind in {"i", "u", "f"}
    if y_is_numeric:
        return xi_fn(x_arr, y_arr)

    # Categorical y: try random orderings
    try:
        import pandas as pd  # type: ignore

        cats = list(pd.unique(y_arr))
    except Exception:
        seen = set()
        cats = []
        for v in y_arr.tolist():
            if v not in seen:
                seen.add(v)
                cats.append(v)

    if len(cats) <= 1:
        return 0.0

    if isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng(random_state)

    def _map_with_order(order):
        mapping = {c: i for i, c in enumerate(order)}
        return np.array([mapping[v] for v in y_arr], dtype=float)

    best = float("-inf")

    # original order first
    y_mapped = _map_with_order(cats)
    best = max(best, xi_fn(x_arr, y_mapped))

    # random permutations
    n_trials = max(0, int(max_cat_orders) - 1)
    for _ in range(n_trials):
        perm = cats.copy()
        rng.shuffle(perm)
        y_mapped = _map_with_order(perm)
        best = max(best, xi_fn(x_arr, y_mapped))

    return float(best)


def determine_drifting_feature_by_chatterjee(
    data,
    target=None,
    *,
    max_cat_orders: int = 50,
    random_state=None,
):
    """Return the single feature with the highest Chatterjee xi score vs target.

    Parameters
    ----------
    data : pandas.DataFrame | str | pathlib.Path
        Input data as a DataFrame or a path to a CSV/ARFF file.
    target : str | int | None
        Target column name or column index. If None, uses the last column.
    max_cat_orders : int
        Passed to `xi_score` for categorical targets.
    random_state : None | int | numpy.random.Generator
        Passed to `xi_score`.

    Returns
    -------
    DriftingFeature
        The DriftingFeature with the highest xi score (excluding the target column).
        The returned object has an additional attribute `.xi` containing the score.
    """
    from pathlib import Path

    import numpy as np

    try:
        import pandas as pd  # type: ignore
    except Exception as e:
        raise ImportError("pandas is required for determine_drifting_feature_by_chatterjee") from e

    # -----------------------------
    # Load input
    # -----------------------------
    if hasattr(data, "__dataframe__") or isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        path = Path(str(data))
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix == ".arff":
            try:
                from scipy.io import arff  # type: ignore
            except Exception as e:
                raise ImportError(
                    "Reading ARFF requires SciPy. Install it with: pip install -U scipy"
                ) from e

            rec, _meta = arff.loadarff(str(path))
            df = pd.DataFrame(rec)

            # Decode byte strings (common in ARFF)
            for col in df.columns:
                if df[col].dtype == object:
                    try:
                        df[col] = df[col].apply(
                            lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
                        )
                    except Exception:
                        pass
        else:
            raise ValueError(
                f"Unsupported file type: {suffix}. Provide a DataFrame, .csv, or .arff file."
            )

    if df.shape[1] < 2:
        raise ValueError("Data must contain at least one feature column and one target column.")

    # -----------------------------
    # Resolve target column
    # -----------------------------
    if target is None:
        target_col = df.columns[-1]
    elif isinstance(target, int):
        target_col = df.columns[target]
    else:
        target_col = target

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in columns: {list(df.columns)}")

    y = df[target_col].to_numpy()

    # -----------------------------
    # Score each feature and keep the best
    # -----------------------------
    best_feat = None
    best_score = float("-inf")

    for j, col in enumerate(df.columns):
        if col == target_col:
            continue

        x_series = pd.to_numeric(df[col], errors="coerce")
        x = x_series.to_numpy()

        if np.all(np.isnan(x)):
            continue

        score = float(xi_score(x, y, max_cat_orders=max_cat_orders, random_state=random_state))

        if score > best_score:
            feat = DriftingFeature(name=str(col), index=int(j), values=x)
            feat.xi = score
            best_feat = feat
            best_score = score

    if best_feat is None:
        raise ValueError(
            "No valid numeric feature columns found to score (all features were non-numeric or empty after NaN filtering)."
        )

    return best_feat


def determine_drifting_feature_by_shapley(
    data,
    target=None,
    *,
    sample_size: int = 512,
    random_state: int | None = 0,
):
    """Return the single feature with the highest SHAP influence vs target by majority vote.

    This function:
      1) Loads data from a DataFrame, CSV, or ARFF.
      2) Chooses classification vs regression based on the target dtype.
      3) Fits 3 different sklearn models.
      4) Computes mean(|SHAP|) feature importance for each model.
      5) Picks the top feature per model, then returns the majority winner.
         If there is a tie, returns the tied feature with the larger aggregated
         SHAP importance (sum over the 3 models).

    Parameters
    ----------
    data : pandas.DataFrame | str | pathlib.Path
        Input data as a DataFrame or a path to a CSV/ARFF file.
    target : str | int | None
        Target column name or column index. If None, uses the last column.
    sample_size : int, default=512
        Maximum number of rows to use for SHAP computation (subsampled for speed).
    random_state : int | None, default=0
        Random seed for subsampling and model training.

    Returns
    -------
    DriftingFeature
        The DriftingFeature selected by majority vote. The returned object has:
          - `.shap_value`: aggregated SHAP importance for that feature
          - `.votes`: number of models that selected it
    """
    from pathlib import Path

    import numpy as np

    try:
        import pandas as pd  # type: ignore
    except Exception as e:
        raise ImportError("pandas is required for determine_drifting_feature_by_shapley") from e

    try:
        import shap  # type: ignore
    except Exception as e:
        raise ImportError("`shap` is required. Install it with: pip install shap") from e

    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
    except Exception as e:
        raise ImportError(
            "scikit-learn is required for determine_drifting_feature_by_shapley. Install with: pip install -U scikit-learn"
        ) from e

    # -----------------------------
    # Load input (same conventions as the Chatterjee version)
    # -----------------------------
    if hasattr(data, "__dataframe__") or isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        path = Path(str(data))
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix == ".arff":
            try:
                from scipy.io import arff  # type: ignore
            except Exception as e:
                raise ImportError(
                    "Reading ARFF requires SciPy. Install it with: pip install -U scipy"
                ) from e

            rec, _meta = arff.loadarff(str(path))
            df = pd.DataFrame(rec)

            # Decode byte strings (common in ARFF)
            for col in df.columns:
                if df[col].dtype == object:
                    try:
                        df[col] = df[col].apply(
                            lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
                        )
                    except Exception:
                        pass
        else:
            raise ValueError(
                f"Unsupported file type: {suffix}. Provide a DataFrame, .csv, or .arff file."
            )

    if df.shape[1] < 2:
        raise ValueError("Data must contain at least one feature column and one target column.")

    # -----------------------------
    # Resolve target column
    # -----------------------------
    if target is None:
        target_col = df.columns[-1]
    elif isinstance(target, int):
        target_col = df.columns[target]
    else:
        target_col = target

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in columns: {list(df.columns)}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # -----------------------------
    # Determine task type
    # -----------------------------
    # Treat object/category/bool as classification. For numeric, treat low-cardinality
    # integers as classification; otherwise regression.
    y_kind = y.dtype.kind
    y_is_boolish = y_kind == "b"
    y_is_obj = y_kind in {"O", "U", "S"} or str(y.dtype).startswith("category")

    if y_is_obj or y_is_boolish:
        task = "classification"
    else:
        # numeric target
        y_non_na = y.dropna()
        nunique = int(y_non_na.nunique()) if len(y_non_na) else 0
        if nunique <= 20 and np.all(np.isclose(y_non_na, np.round(y_non_na))):
            task = "classification"
        else:
            task = "regression"

    # -----------------------------
    # Preprocess: numeric passthrough + categorical one-hot
    # -----------------------------
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    # sklearn 1.2+ renamed `sparse` -> `sparse_output`
    def _make_onehot():
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _make_onehot()),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # Small helper to map transformed feature indices back to original columns
    def _build_feature_to_original(pre: ColumnTransformer) -> list[str]:
        mapping: list[str] = []
        # numeric first
        for c in num_cols:
            mapping.append(str(c))
        # categorical onehot expands
        if cat_cols:
            # access fitted encoder
            cat_pipe = pre.named_transformers_["cat"]
            ohe = cat_pipe.named_steps["onehot"]
            cats = ohe.categories_
            for col_name, col_cats in zip(cat_cols, cats):
                for _ in col_cats:
                    mapping.append(str(col_name))
        return mapping

    # -----------------------------
    # Fit 3 models
    # -----------------------------
    if task == "classification":
        models = [
            ("rf", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)),
            ("gb", GradientBoostingClassifier(random_state=random_state)),
            ("lin", LogisticRegression(max_iter=2000, n_jobs=1)),
        ]
    else:
        models = [
            ("rf", RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)),
            ("gb", GradientBoostingRegressor(random_state=random_state)),
            ("lin", Ridge(random_state=random_state)),
        ]

    # Split to avoid trivial overfitting explanations; SHAP computed on held-out
    X_train, X_eval, y_train, y_eval = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y if task == "classification" else None
    )

    # Subsample eval for SHAP speed
    rng = np.random.default_rng(random_state)
    if len(X_eval) > sample_size:
        idx = rng.choice(len(X_eval), size=sample_size, replace=False)
        X_shap = X_eval.iloc[idx]
        y_shap = y_eval.iloc[idx]
    else:
        X_shap = X_eval
        y_shap = y_eval

    # Fit preprocess once on train and transform
    preprocess.fit(X_train, y_train)
    feature_to_original = _build_feature_to_original(preprocess)

    X_train_t = preprocess.transform(X_train)
    X_shap_t = preprocess.transform(X_shap)

    if X_train_t.shape[1] == 0:
        raise ValueError("No usable features after preprocessing.")

    # -----------------------------
    # Compute per-model SHAP importances (aggregated to original columns)
    # -----------------------------
    per_model_top: list[tuple[str, float]] = []  # (orig_feature, top_importance)
    per_model_importance: list[dict[str, float]] = []  # orig_feature -> importance

    for _name, model in models:
        try:
            model.fit(X_train_t, y_train)
        except Exception as e:
            # Skip failed models and continue with others
            continue

        # Use shap.Explainer for robustness across model types
        try:
            explainer = shap.Explainer(model, X_train_t)
            sv = explainer(X_shap_t)
            values = sv.values
        except Exception:
            # Fallback: use model-agnostic KernelExplainer (slower).
            # Important: for classification, KernelExplainer needs *numeric* outputs
            # (e.g., probabilities), not hard class labels.

            def _to_dense(a):
                try:
                    # scipy sparse
                    return a.toarray()
                except Exception:
                    return np.asarray(a)

            X_train_dense = _to_dense(X_train_t)
            X_shap_dense = _to_dense(X_shap_t)

            # Background must be a small dense numeric matrix
            bg_n = min(100, len(X_train_dense))
            bg_idx = rng.choice(len(X_train_dense), size=bg_n, replace=False)
            background = np.asarray(X_train_dense[bg_idx], dtype=float)

            if task == "classification" and hasattr(model, "predict_proba"):
                f = lambda z: np.asarray(model.predict_proba(np.asarray(z, dtype=float)))
            else:
                f = lambda z: np.asarray(model.predict(np.asarray(z, dtype=float)))

            try:
                explainer = shap.KernelExplainer(f, background)
                values = explainer.shap_values(np.asarray(X_shap_dense, dtype=float), nsamples=100)
            except Exception:
                # If even fallback fails, skip this model
                continue

        vals = np.asarray(values)

        # Normalize shapes:
        # - regression: (n, p)
        # - classification: (n, p) or (n, p, k) or list[k] of (n, p)
        if isinstance(values, list):
            # list of per-class arrays
            vals = np.stack([np.asarray(v) for v in values], axis=-1)  # (n, p, k)

        if vals.ndim == 3:
            # average across outputs/classes
            vals = np.mean(np.abs(vals), axis=2)  # (n, p)
        else:
            vals = np.abs(vals)  # (n, p)

        feat_imp_encoded = np.mean(vals, axis=0)  # (p,)

        # Aggregate one-hot dimensions back to original columns
        agg: dict[str, float] = {}
        for j in range(len(feat_imp_encoded)):
            orig = feature_to_original[j] if j < len(feature_to_original) else "<unknown>"
            agg[orig] = agg.get(orig, 0.0) + float(feat_imp_encoded[j])

        per_model_importance.append(agg)

        # top original feature for this model
        top_feat = max(agg.items(), key=lambda kv: kv[1])[0]
        per_model_top.append((top_feat, agg[top_feat]))

    # -----------------------------
    # Majority vote + tie-break by aggregated SHAP importance
    if len(per_model_top) == 0:
        raise RuntimeError("All models failed during SHAP computation.")
    # -----------------------------
    vote_counts: dict[str, int] = {}
    for feat, _score in per_model_top:
        vote_counts[feat] = vote_counts.get(feat, 0) + 1

    max_votes = max(vote_counts.values())
    tied = [f for f, c in vote_counts.items() if c == max_votes]

    # Aggregate SHAP importance across models for tie-break (and also store final score)
    total_importance: dict[str, float] = {}
    for agg in per_model_importance:
        for k, v in agg.items():
            total_importance[k] = total_importance.get(k, 0.0) + float(v)

    if len(tied) == 1:
        winner = tied[0]
    else:
        winner = max(tied, key=lambda f: total_importance.get(f, 0.0))

    # -----------------------------
    # Build DriftingFeature for the winner
    # -----------------------------
    if winner not in df.columns:
        # Should not happen, but guard anyway
        raise ValueError(f"Selected feature '{winner}' not found in dataframe columns.")

    winner_index = int(list(df.columns).index(winner))
    col_values = df[winner].to_numpy()

    # Ensure numeric stats for DriftingFeature:
    # if non-numeric, use categorical codes for stats
    try:
        values_numeric = pd.to_numeric(df[winner], errors="coerce").to_numpy()
        if np.all(np.isnan(values_numeric)):
            values_numeric = pd.Series(df[winner]).astype("category").cat.codes.to_numpy(dtype=float)
    except Exception:
        values_numeric = np.asarray(col_values)

    feat_obj = DriftingFeature(name=str(winner), index=winner_index, values=values_numeric)
    feat_obj.shap_value = float(total_importance.get(winner, 0.0))
    feat_obj.votes = int(vote_counts.get(winner, 0))

    return feat_obj
