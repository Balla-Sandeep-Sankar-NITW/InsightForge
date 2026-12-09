"""Leakage-safe preprocessing that lives *inside* the model pipeline (fitted on training data only)."""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from ..tools.profiling import infer_kind

DATE_PARTS = ("year", "month", "day", "dayofweek")


class FrameCleaner(BaseEstimator, TransformerMixin):
    """Coerces raw columns to the types the model expects and expands dates into calendar parts."""

    def __init__(self, num_cols=(), cat_cols=(), date_cols=()):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.date_cols = date_cols

    def _names(self):
        dates = [f"{c}_{p}" for c in self.date_cols for p in DATE_PARTS]
        return list(self.num_cols) + dates + list(self.cat_cols)

    def fit(self, X, y=None):
        self.out_cols_ = self._names()
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self._names(), dtype=object)

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for c in self.num_cols:
            out[c] = pd.to_numeric(X[c].astype(str).str.replace(r"[,$€£%\s]", "", regex=True).where(X[c].notna()), errors="coerce") \
                if c in X and not pd.api.types.is_numeric_dtype(X[c]) else (X[c].astype(float) if c in X else np.nan)
        for c in self.date_cols:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = pd.to_datetime(X[c], errors="coerce").dt if c in X else None
            for p in DATE_PARTS:
                out[f"{c}_{p}"] = getattr(d, p).astype(float) if d is not None else np.nan
        for c in self.cat_cols:
            s = X[c] if c in X else pd.Series(np.nan, index=X.index)
            out[c] = s.where(s.isna(), s.astype(str)).astype(object)
        return pd.DataFrame(out, index=X.index)[self._names()]


def classify_features(df: pd.DataFrame, features: list[str]) -> dict:
    kinds = {"num": [], "cat": [], "date": [], "dropped": []}
    for f in features:
        k = infer_kind(df[f], f)
        if k in ("numeric", "numeric_as_text") or (k == "boolean" and pd.api.types.is_numeric_dtype(df[f])):
            kinds["num"].append(f)
        elif k in ("datetime", "datetime_as_text"):
            kinds["date"].append(f)
        elif k in ("categorical", "boolean"):
            kinds["cat"].append(f)
        elif k == "constant":
            kinds["dropped"].append({"column": f, "reason": "constant column"})
        elif k == "identifier":
            kinds["dropped"].append({"column": f, "reason": "looks like an ID (unique per row)"})
        else:
            kinds["dropped"].append({"column": f, "reason": "free text is not supported by the tabular models"})
    return kinds


def resolve_scaling(scaling: str, needs_scaling: bool) -> str:
    return ("standard" if needs_scaling else "none") if scaling in (None, "", "auto") else scaling


def build_preprocessor(kinds: dict, scaling: str = "standard", reduce: dict | None = None) -> Pipeline:
    num_out = list(kinds["num"]) + [f"{c}_{p}" for c in kinds["date"] for p in DATE_PARTS]
    if reduce and scaling in (None, "none"):
        scaling = "standard"  # PCA is meaningless on unscaled columns
    scaler = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}.get(scaling)
    num_steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scaler:
        num_steps.append(("scale", scaler()))
    transformers = []
    if num_out:
        transformers.append(("num", Pipeline(num_steps), num_out))
    if kinds["cat"]:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False))]),
            list(kinds["cat"])))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    clean = FrameCleaner(num_cols=tuple(kinds["num"]), cat_cols=tuple(kinds["cat"]), date_cols=tuple(kinds["date"]))
    steps = [("clean", clean), ("encode", ct)]
    if reduce and reduce.get("method") == "pca":
        from sklearn.decomposition import PCA
        nc = reduce.get("variance") or reduce.get("n_components") or 0.95
        steps.append(("reduce", PCA(n_components=nc, svd_solver="full" if isinstance(nc, float) else "auto", random_state=42)))
    return Pipeline(steps)


def origin_of(name: str, kinds: dict) -> str:
    """Map a transformed feature name (num__age, cat__city_Paris, num__joined_year) back to the raw column."""
    if name.startswith("num__"):
        base = name[5:]
        for c in kinds["date"]:
            if base.startswith(c + "_"):
                return c
        return base
    if name.startswith("cat__"):
        base = name[5:]
        for c in sorted(kinds["cat"], key=len, reverse=True):
            if base == c or base.startswith(c + "_"):
                return c
    return name


def build_schema(X: pd.DataFrame, kinds: dict) -> list[dict]:
    """Describes each input feature so the UI can render a prediction form."""
    out = []
    for c in kinds["num"]:
        s = pd.to_numeric(X[c], errors="coerce")
        out.append({"name": c, "kind": "numeric", "min": s.min(), "max": s.max(), "mean": s.mean(), "median": s.median(),
                    "default": s.median(), "integer": bool(np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0)) if s.notna().any() else False})
    for c in kinds["cat"]:
        vc = X[c].dropna().astype(str).value_counts()
        out.append({"name": c, "kind": "categorical", "choices": vc.head(50).index.tolist(),
                    "default": vc.index[0] if len(vc) else ""})
    for c in kinds["date"]:
        d = pd.to_datetime(X[c], errors="coerce").dropna()
        out.append({"name": c, "kind": "date", "min": str(d.min().date()) if len(d) else None,
                    "max": str(d.max().date()) if len(d) else None, "default": str(d.median().date()) if len(d) else None})
    return out
