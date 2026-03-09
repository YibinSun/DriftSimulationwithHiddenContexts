from __future__ import annotations

from typing import Any
from data_source import DataSource
from drifting_features import Concept, Drift, DriftingFeature

import math
import random
import pandas as pd

def sample_for_concept(
    source: DataSource = None,
    length: int = 100,
    drifting_feature: DriftingFeature = None,
    concept: Concept = None,
):
    """Sample `length` instances from a DataSource under a concept constraint.

    This function uses the underlying generator's `sample_condition` API to
    generate samples whose `drifting_feature` values fall within
    [concept.min, concept.max].

    Parameters
    ----------
    source:
        A DataSource instance (from data_source.py). It must expose either
        `generator` attribute or `get_generator()`.
    length:
        Number of instances to generate.
    drifting_feature:
        Name of the feature to constrain.
    concept:
        A Concept instance providing `min` and `max` values.

    Returns
    -------
    pandas.DataFrame
        A dataframe of exactly `length` rows.
    """

    try:
        length = int(length)
    except Exception:
        length = 0
    if length <= 0:
        return pd.DataFrame()

    # Resolve bounds
    min_v = getattr(concept, "min", None) if concept is not None else None
    max_v = getattr(concept, "max", None) if concept is not None else None
    if min_v is None or max_v is None:
        return pd.DataFrame()
    if min_v > max_v:
        min_v, max_v = max_v, min_v

    # Resolve generator from DataSource
    gen = getattr(source, "generator", None) if source is not None else None
    if gen is None and hasattr(source, "get_generator"):
        gen = source.get_generator()
    if gen is None:
        return pd.DataFrame()

    # if not hasattr(gen, "sample_condition"):
    #     raise AttributeError("Underlying generator does not implement `sample_condition`.")

    # Helper: call sample_condition with best-effort signature matching.
    def _call_sample_condition(n: int):
        # Common patterns:
        # 1) sample_condition(n, feature, low, high)
        # 2) sample_condition(count=n, feature=..., low=..., high=...)
        # 3) sample_condition(count=n, drifting_feature=..., min_val=..., max_val=...)
        try:
            ddd = []
            for i in range(n):
                ddd.append(source.sample_condition(drifting_feature, random.uniform(min_v, max_v)))
            return pd.DataFrame(pd.concat(ddd))
        except TypeError:
            pass
        except Exception:
            return pd.DataFrame()

        # keyword variations
        for kwargs in (
            {"count": n, "feature": drifting_feature, "low": min_v, "high": max_v},
            {"n": n, "feature": drifting_feature, "low": min_v, "high": max_v},
            {"count": n, "drifting_feature": drifting_feature, "min_val": min_v, "max_val": max_v},
            {"count": n, "drifting_feature": drifting_feature, "min": min_v, "max": max_v},
            {"n": n, "drifting_feature": drifting_feature, "min_val": min_v, "max_val": max_v},
            {"n": n, "drifting_feature": drifting_feature, "min": min_v, "max": max_v},
        ):
            try:
                return gen.sample_condition(**kwargs)
            except TypeError:
                continue
            except Exception:
                continue

        # Last resort: try without count and assume generator returns enough
        try:
            return gen.sample_condition(drifting_feature=drifting_feature, min_val=min_v, max_val=max_v)
        except Exception:
            return pd.DataFrame()

    # Generate, filtering to be safe, with a few attempts.
    # Some generators approximate conditioning; we enforce the constraint here.
    # Special case: for (V)TVAE we do *free sampling* and then keep only rows in range.

    def _is_vtae_like(g: Any) -> bool:
        name = g.__class__.__name__.lower()
        if "tvae" in name or "vtae" in name:
            return True
        # Common wrapper pattern: adapter holds the SDV synthesizer in `.synthesizer`
        if hasattr(g, "synthesizer"):
            n2 = getattr(getattr(g, "synthesizer"), "__class__", type("x", (), {})).__name__.lower()
            if "tvae" in n2 or "vtae" in n2:
                return True
        return False

    def _dedupe_against_seen(df: pd.DataFrame, seen_hashes: set[int]) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return df
        try:
            h = pd.util.hash_pandas_object(df, index=False).astype("uint64")
            mask = ~h.isin(seen_hashes)
            df2 = df.loc[mask].copy()
            for v in h.loc[mask].tolist():
                seen_hashes.add(int(v))
            return df2
        except Exception:
            # Fallback: drop duplicates within df only
            return df.drop_duplicates().copy()

    collected = []
    remaining = length
    attempts = 0
    max_attempts = 50

    # Track duplicates across all attempts
    seen_hashes: set[int] = set()

    # Working range (may expand per attempt for VTAE-like generators)
    cur_low = float(min_v)
    cur_high = float(max_v)

    while remaining > 0 and attempts < max_attempts:
        attempts += 1

        # Oversample a bit to compensate for post-filtering.
        n_req = max(remaining, int(remaining * 2.0))

        # For VTAE/TVAE: freely sample, then filter by range.
        if _is_vtae_like(gen):
            try:
                out = source.sample(n_req)
            except Exception:
                out = pd.DataFrame()
        else:
            out = _call_sample_condition(n_req)

        # Convert to DataFrame if needed
        if isinstance(out, pd.DataFrame):
            df = out
        elif hasattr(out, "dataframe"):
            df = out.dataframe()  # e.g., some loaders expose `.dataframe()`
        elif hasattr(source, "_to_dataframe"):
            df = source._to_dataframe(out)  # type: ignore[attr-defined]
        else:
            try:
                df = pd.DataFrame(out)
            except Exception:
                df = pd.DataFrame()

        if drifting_feature is None or drifting_feature.name not in df.columns:
            df = df.drop_duplicates().copy()
            if len(df) == 0:
                continue
            take = df.iloc[:remaining].copy()
            collected.append(take)
            remaining -= len(take)
            continue

        # Enforce range (use current working range)
        try:
            df = df[(df[drifting_feature.name] >= cur_low) & (df[drifting_feature.name] <= cur_high)]
        except Exception:
            df = df.drop_duplicates().copy()

        # Reject duplicates
        try:
            df = df.drop_duplicates().copy()
            df = _dedupe_against_seen(df, seen_hashes)
        except Exception:
            pass

        if len(df) == 0:
            # If VTAE-like, widen the range by 2% each failed attempt
            if _is_vtae_like(gen):
                span = float(cur_high - cur_low)
                delta = 0.02 * span if span > 0 else max(1e-6, 0.02 * max(1.0, abs(cur_low)))
                cur_low -= delta
                cur_high += delta
            continue

        take = df.iloc[:remaining].copy()
        collected.append(take)
        remaining -= len(take)

        # If still missing and VTAE-like, widen a bit for next attempt
        if remaining > 0 and _is_vtae_like(gen):
            span = float(cur_high - cur_low)
            delta = 0.02 * span if span > 0 else max(1e-6, 0.02 * max(1.0, abs(cur_low)))
            cur_low -= delta
            cur_high += delta

    if remaining > 0:
        if len(collected) == 0:
            return pd.DataFrame()

    try:
        out_df = pd.concat(collected, ignore_index=True)
        out_df = out_df.drop_duplicates().reset_index(drop=True)
    except Exception:
        out_df = pd.DataFrame()
    return out_df

def sample_for_drift(
        drifting_feature: DriftingFeature,
        drift: Drift,
        old_concept: Concept,
        new_concept: Concept,
        source: DataSource,
        length: int = 100
):
    """Sample instances for a drift segment.

    Rules:
      1) Abrupt drift -> return an empty dataframe.
      2) Gradual drift -> mix samples from old/new concept ranges.
         - If uniform (drift.linear==True): choose old/new uniformly at random.
         - Else (drift.linear==False): choose using a sigmoid probability that
           increases over time (later samples are more likely to come from the new concept).
      3) Incremental drift -> sample across the intermediate range between
         max(lower-average concept) and min(higher-average concept) using `length`
         small chunks; sample at each chunk's median (point-conditioning).

    Parameters
    ----------
    drifting_feature:
        Feature to condition on.
    drift:
        Drift object (AbruptDrift / GradualDrift / IncrementalDrift).
    old_concept, new_concept:
        Concepts before and after drift.
    source:
        DataSource providing an underlying generator with `sample_condition`.
    length:
        Number of instances to sample for this drift segment.

    Returns
    -------
    pandas.DataFrame
    """

    try:
        length = int(length)
    except Exception:
        length = 0
    if length <= 0:
        return pd.DataFrame()

    drift_type = drift.__class__.__name__

    # 1) Abrupt drift
    if drift_type == "AbruptDrift" or getattr(drift, "length", None) == 0:
        return pd.DataFrame()

    # Prefer the DataSource wrapper's conditional sampler (it implements native + rejection fallback)
    if source is None:
        return pd.DataFrame()
    if hasattr(source, "sample_condition") and callable(getattr(source, "sample_condition")):
        # Keep `gen` for legacy paths below, but do not require it to implement `sample_condition`.
        gen = getattr(source, "generator", None)
        if gen is None and hasattr(source, "get_generator"):
            gen = source.get_generator()
    else:
        # Backwards-compat: if callers passed a raw generator instead of a DataSource
        gen = getattr(source, "generator", None)
        if gen is None and hasattr(source, "get_generator"):
            gen = source.get_generator()
        if gen is None:
            return pd.DataFrame()
        if not hasattr(gen, "sample_condition"):
            return pd.DataFrame()

    def _to_df(out):
        if isinstance(out, pd.DataFrame):
            return out
        if hasattr(out, "dataframe"):
            return out.dataframe()
        if hasattr(source, "_to_dataframe"):
            return source._to_dataframe(out)  # type: ignore[attr-defined]
        return pd.DataFrame(out)

    def _call_sample_condition(n: int, feature: str, low: float, high: float):
        """Best-effort call to generator.sample_condition across common signatures."""
        # Use wrapper's conditional sampler if available
        if hasattr(source, "sample_condition") and callable(getattr(source, "sample_condition")):
            ddd = []
            for _ in range(n):
                try:
                    ddd.append(source.sample_condition(drifting_feature, random.uniform(low, high)))
                except Exception:
                    continue
            try:
                return pd.DataFrame(pd.concat(ddd))
            except Exception:
                return pd.DataFrame()
        try:
            return gen.sample_condition(n, feature, low, high)
        except TypeError:
            pass
        except Exception:
            pass

        for kwargs in (
            {"count": n, "feature": feature, "low": low, "high": high},
            {"n": n, "feature": feature, "low": low, "high": high},
            {"count": n, "drifting_feature": feature, "min_val": low, "max_val": high},
            {"count": n, "drifting_feature": feature, "min": low, "max": high},
            {"n": n, "drifting_feature": feature, "min_val": low, "max_val": high},
            {"n": n, "drifting_feature": feature, "min": low, "max": high},
        ):
            try:
                return gen.sample_condition(**kwargs)
            except TypeError:
                continue
            except Exception:
                continue

        try:
            return gen.sample_condition(drifting_feature=feature, min_val=low, max_val=high)
        except Exception:
            return pd.DataFrame()

    def _is_vtae_like(g: Any) -> bool:
        name = g.__class__.__name__.lower()
        if "tvae" in name or "vtae" in name:
            return True
        if hasattr(g, "synthesizer"):
            n2 = getattr(getattr(g, "synthesizer"), "__class__", type("x", (), {})).__name__.lower()
            if "tvae" in n2 or "vtae" in n2:
                return True
        return False

    def _dedupe_against_seen(df: pd.DataFrame, seen_hashes: set[int]) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return df
        try:
            h = pd.util.hash_pandas_object(df, index=False).astype("uint64")
            mask = ~h.isin(seen_hashes)
            df2 = df.loc[mask].copy()
            for v in h.loc[mask].tolist():
                seen_hashes.add(int(v))
            return df2
        except Exception:
            return df.drop_duplicates().copy()

    def _sample_in_range(n: int, low: float, high: float) -> pd.DataFrame:
        """Sample n rows with drifting_feature in [low, high] (post-filter enforced).

        - For VTAE/TVAE: freely sample and keep rows in range.
        - Otherwise: use conditional sampler.
        - Each attempt, widen the working range by 2% if still missing.
        - Reject duplicates across attempts.
        """
        attempts = 0
        max_attempts = 50
        remaining = n
        collected = []

        seen_hashes: set[int] = set()

        cur_low = float(low)
        cur_high = float(high)

        while remaining > 0 and attempts < max_attempts:
            attempts += 1

            req = max(remaining, int(remaining * 2.0))

            if _is_vtae_like(gen):
                try:
                    out = source.sample(req)
                except Exception:
                    out = pd.DataFrame()
            else:
                out = _call_sample_condition(req, drifting_feature.name, float(cur_low), float(cur_high))

            try:
                df = _to_df(out)
            except Exception:
                df = pd.DataFrame()

            if drifting_feature is None or drifting_feature.name not in df.columns:
                df = df.drop_duplicates().copy()
                if len(df) == 0:
                    continue
                take = df.iloc[:remaining].copy()
                collected.append(take)
                remaining -= len(take)
                continue

            try:
                df = df[(df[drifting_feature.name] >= cur_low) & (df[drifting_feature.name] <= cur_high)]
            except Exception:
                df = df.drop_duplicates().copy()

            # Reject duplicates
            try:
                df = df.drop_duplicates().copy()
                df = _dedupe_against_seen(df, seen_hashes)
            except Exception:
                pass

            if len(df) == 0:
                # Widen range by 2% for next attempt
                span = float(cur_high - cur_low)
                delta = 0.02 * span if span > 0 else max(1e-6, 0.02 * max(1.0, abs(cur_low)))
                cur_low -= delta
                cur_high += delta
                continue

            take = df.iloc[:remaining].copy()
            collected.append(take)
            remaining -= len(take)

            if remaining > 0:
                span = float(cur_high - cur_low)
                delta = 0.02 * span if span > 0 else max(1e-6, 0.02 * max(1.0, abs(cur_low)))
                cur_low -= delta
                cur_high += delta

        if remaining > 0:
            if len(collected) == 0:
                return pd.DataFrame()

        try:
            out_df = pd.concat(collected, ignore_index=True)
            out_df = out_df.drop_duplicates().reset_index(drop=True)
        except Exception:
            out_df = pd.DataFrame()
        return out_df

    def _concept_center(c: Concept) -> float:
        """Use average if available; otherwise median; otherwise midpoint(min,max)."""
        if getattr(c, "average", None) is not None:
            return float(c.average)
        if getattr(c, "median", None) is not None:
            return float(c.median)
        if getattr(c, "min", None) is None or getattr(c, "max", None) is None:
            return 0.0
        return (float(c.min) + float(c.max)) / 2.0

    # 2) Gradual drift
    if drift_type == "GradualDrift":
        # User asked for "uniform"; our GradualDrift uses `linear`.
        uniform = bool(getattr(drift, "linear", True))

        old_min, old_max = getattr(old_concept, "min", None), getattr(old_concept, "max", None)
        new_min, new_max = getattr(new_concept, "min", None), getattr(new_concept, "max", None)
        if old_min is None or old_max is None or new_min is None or new_max is None:
            return pd.DataFrame()

        rows = []
        # Sigmoid steepness; higher => sharper transition
        k = 8.0
        for t in range(length):
            if uniform:
                use_new = random.random() < 0.5
            else:
                # Probability of NEW increases as t approaches the end.
                # Center transition at midpoint.
                mid = (length - 1) / 2.0
                scale = max(1.0, length / 6.0)
                x = (t - mid) / scale
                p_new = 1.0 / (1.0 + math.exp(-k * x))
                use_new = random.random() < p_new

            if use_new:
                rows.append(_sample_in_range(1, float(new_min), float(new_max)))
            else:
                rows.append(_sample_in_range(1, float(old_min), float(old_max)))

        try:
            return pd.concat(rows, ignore_index=True)
        except Exception:
            return pd.DataFrame()

    # 3) Incremental drift
    if drift_type == "IncrementalDrift":
        # Determine lower/higher concept by center (average preferred)
        old_c = _concept_center(old_concept)
        new_c = _concept_center(new_concept)

        if old_c <= new_c:
            low_cpt, high_cpt = old_concept, new_concept
            ascending = True
        else:
            low_cpt, high_cpt = new_concept, old_concept
            ascending = False

        low_max = getattr(low_cpt, "max", None)
        high_min = getattr(high_cpt, "min", None)
        if low_max is None or high_min is None:
            return pd.DataFrame()

        start = float(low_max)
        end = float(high_min)

        # If concepts overlap (start >= end), collapse to a single point (we will expand with eps later).
        if start >= end:
            mid = (start + end) / 2.0
            start = end = mid

        # Split into `length` chunks and sample within each chunk's range.
        # NOTE: Many conditional samplers cannot reliably hit an *exact* value (low==high),
        # so we avoid point-conditioning and expand degenerate intervals with a small epsilon.
        span = abs(end - start)
        eps = max(1e-6, span * 1e-3)  # 0.1% of span, with a small floor

        def _expand_if_degenerate(low: float, high: float) -> tuple[float, float]:
            if low == high:
                return low - eps, high + eps
            return low, high

        if length == 1:
            low, high = _expand_if_degenerate(float(min(start, end)), float(max(start, end)))
            df = _sample_in_range(1, low, high)
        else:
            step = (end - start) / length
            rows = []
            for i in range(length):
                a = start + i * step
                b = start + (i + 1) * step
                low, high = _expand_if_degenerate(float(min(a, b)), float(max(a, b)))
                rows.append(_sample_in_range(1, low, high))
            try:
                df = pd.concat(rows, ignore_index=True)
            except Exception:
                return pd.DataFrame()

        # Ensure the produced sequence follows old->new direction.
        # If old concept center is greater than new, reverse.
        if not ascending:
            df = df.iloc[::-1].reset_index(drop=True)

        return df

    return pd.DataFrame()
