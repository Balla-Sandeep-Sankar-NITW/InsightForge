"""Deterministic data profiling. No LLM involved."""
import re
import warnings

import numpy as np
import pandas as pd

TARGET_HINTS = ("target", "label", "class", "outcome", "churn", "survived", "default", "fraud", "price", "salary",
                "status", "result", "response", "y", "score", "diagnosis", "income", "sales", "revenue", "species")
ID_HINTS = re.compile(r"(^|_)(id|uuid|guid|index|idx|key|no|number)$|^(id|uuid|index)(_|$)|unnamed", re.I)


def _is_int_like(s: pd.Series) -> bool:
    s = s.dropna()
    return len(s) > 0 and bool(np.all(np.mod(s.astype(float), 1) == 0))


def _try_numeric(s: pd.Series) -> float:
    """Share of non-null text values that look numeric (after stripping $, %, commas)."""
    s = s.dropna().astype(str).str.strip()
    if s.empty:
        return 0.0
    cleaned = s.str.replace(r"[,$€£%\s]", "", regex=True)
    return float(pd.to_numeric(cleaned, errors="coerce").notna().mean())


def _try_datetime(s: pd.Series) -> float:
    s = s.dropna().astype(str).str.strip()
    if s.empty:
        return 0.0
    sample = s.sample(min(len(s), 200), random_state=0)
    if not sample.str.contains(r"[-/:.]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", case=False, regex=True).mean() > 0.9:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return float(parsed.notna().mean())


def infer_kind(s: pd.Series, name: str = "") -> str:
    n = len(s)
    nn = s.dropna()
    nunique = int(nn.nunique())
    if nunique <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        if nunique == 2:
            return "boolean" if set(nn.unique()) <= {0, 1} else "numeric"
        if n >= 20 and _is_int_like(s) and nunique / max(len(nn), 1) > 0.98 and (ID_HINTS.search(name) or s.is_monotonic_increasing):
            return "identifier"
        return "numeric"
    # text-like
    if _try_numeric(s) >= 0.95:
        return "numeric_as_text"
    if _try_datetime(s) >= 0.9:
        return "datetime_as_text"
    ratio = nunique / max(len(nn), 1)
    avg_len = float(nn.astype(str).str.len().mean())
    if n >= 20 and ratio > 0.98 and (ID_HINTS.search(name) or avg_len <= 40):
        return "identifier"
    if avg_len > 40 and ratio > 0.5:
        return "text"
    if nunique <= max(50, 0.05 * n) or ratio < 0.5:
        return "categorical"
    return "text" if avg_len > 25 else "categorical"


def _numeric_stats(s: pd.Series) -> dict:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    if x.empty:
        return {}
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = ((x < lo) | (x > hi)).sum() if iqr > 0 else 0
    counts, edges = np.histogram(x, bins=min(20, max(5, int(x.nunique()))))
    return {
        "mean": x.mean(), "std": x.std(), "min": x.min(), "q1": q1, "median": x.median(), "q3": q3, "max": x.max(),
        "skew": float(x.skew()) if len(x) > 2 else 0.0, "zeros": int((x == 0).sum()), "negatives": int((x < 0).sum()),
        "outliers": int(out), "outlier_pct": round(float(out) / len(x) * 100, 2),
        "lower_bound": lo, "upper_bound": hi, "hist": {"counts": counts.tolist(), "edges": edges.tolist()},
    }


def profile_column(s: pd.Series, name: str) -> dict:
    n = len(s)
    kind = infer_kind(s, name)
    nn = s.dropna()
    col = {
        "name": name, "dtype": str(s.dtype), "kind": kind, "missing": int(s.isna().sum()),
        "missing_pct": round(float(s.isna().mean() * 100), 2) if n else 0.0,
        "unique": int(nn.nunique()), "unique_pct": round(float(nn.nunique() / max(len(nn), 1) * 100), 2),
        "sample": [str(v) for v in nn.head(5).tolist()],
    }
    if kind in ("numeric", "boolean") and pd.api.types.is_numeric_dtype(s):
        col.update(_numeric_stats(s))
        col["low_cardinality"] = bool(col["unique"] <= 10 and _is_int_like(s))
    elif kind == "numeric_as_text":
        cleaned = pd.to_numeric(nn.astype(str).str.replace(r"[,$€£%\s]", "", regex=True), errors="coerce")
        col.update(_numeric_stats(cleaned))
    if kind in ("categorical", "boolean", "text", "identifier", "constant") or col.get("low_cardinality"):
        vc = nn.astype(str).value_counts().head(8)
        col["top_values"] = [{"value": k, "count": int(v), "pct": round(v / max(len(nn), 1) * 100, 1)} for k, v in vc.items()]
        col["rare_categories"] = int((nn.astype(str).value_counts() < max(2, 0.005 * n)).sum()) if kind == "categorical" else 0
    if kind in ("text",):
        col["avg_length"] = round(float(nn.astype(str).str.len().mean()), 1)
    if kind in ("datetime", "datetime_as_text"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(nn, errors="coerce").dropna()
        if len(d):
            col.update({"min": str(d.min()), "max": str(d.max()), "span_days": int((d.max() - d.min()).days)})
    return col


def target_candidates(df: pd.DataFrame, cols: list[dict], original: list[str] | None = None) -> list[dict]:
    """`original` = column names of the first upload. Columns added later (dates split into parts, new features) are
    derived, so they are never treated as 'the last column' and are ranked lower."""
    out = []
    kept = [c for c in (original or []) if c in df.columns]
    last = kept[-1] if kept else df.columns[-1]
    for c in cols:
        if c["kind"] in ("identifier", "constant", "datetime", "datetime_as_text", "text"):
            continue
        name = c["name"].lower()
        score, reasons = 0.0, []
        if original and c["name"] not in original:
            score -= 2.5
        if any(name == h or name.endswith("_" + h) or name.startswith(h + "_") for h in TARGET_HINTS):
            score += 3; reasons.append("name suggests an outcome")
        if c["name"] == last:
            score += 2; reasons.append("last column")
        if c["missing_pct"] < 5:
            score += 1
        else:
            score -= 1; reasons.append("many missing values")
        is_cls = c["kind"] in ("categorical", "boolean", "numeric_as_text") and c["kind"] != "numeric_as_text" \
            or (c["kind"] == "numeric" and (c.get("low_cardinality") or c["unique"] <= 10))
        if is_cls and 2 <= c["unique"] <= 20:
            score += 1.5; reasons.append(f"{c['unique']} classes")
            task = "classification"
        elif c["kind"] in ("numeric", "numeric_as_text") and c["unique"] > 10:
            score += 1; reasons.append("continuous numeric")
            task = "regression"
        else:
            continue
        item = {"column": c["name"], "task": task, "score": round(score, 1), "reason": ", ".join(reasons) or "candidate"}
        if task == "classification":
            vc = df[c["name"]].value_counts(normalize=True)
            item["minority_pct"] = round(float(vc.min() * 100), 1)
            item["imbalanced"] = bool(vc.min() < 0.2)
        out.append(item)
    return sorted(out, key=lambda x: -x["score"])[:6]


def profile_dataframe(df: pd.DataFrame, original: list[str] | None = None) -> dict:
    cols = [profile_column(df[c], str(c)) for c in df.columns]
    n = len(df)
    dup = int(df.duplicated().sum())
    num = df.select_dtypes(include="number")
    high_corr = []
    if num.shape[1] >= 2:
        cm = num.iloc[:, :60].corr().abs()
        names = cm.columns
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                v = cm.iloc[i, j]
                if pd.notna(v) and v >= 0.9:
                    high_corr.append({"a": names[i], "b": names[j], "corr": round(float(v), 3)})
    warnings_: list[dict] = []
    if dup:
        warnings_.append({"severity": "medium", "column": None, "message": f"{dup} duplicate rows ({dup / n * 100:.1f}%)"})
    for c in cols:
        if c["missing_pct"] >= 40:
            warnings_.append({"severity": "high", "column": c["name"], "message": f"'{c['name']}' is {c['missing_pct']}% missing"})
        elif c["missing_pct"] >= 5:
            warnings_.append({"severity": "medium", "column": c["name"], "message": f"'{c['name']}' has {c['missing_pct']}% missing values"})
        if c["kind"] == "constant":
            warnings_.append({"severity": "low", "column": c["name"], "message": f"'{c['name']}' has a single value"})
        if c["kind"] == "identifier":
            warnings_.append({"severity": "low", "column": c["name"], "message": f"'{c['name']}' looks like an ID column"})
        if c["kind"] == "numeric_as_text":
            warnings_.append({"severity": "medium", "column": c["name"], "message": f"'{c['name']}' holds numbers stored as text"})
        if c["kind"] == "datetime_as_text":
            warnings_.append({"severity": "low", "column": c["name"], "message": f"'{c['name']}' holds dates stored as text"})
        if c.get("outlier_pct", 0) >= 5 and not c.get("low_cardinality"):
            warnings_.append({"severity": "medium", "column": c["name"], "message": f"'{c['name']}' has {c['outlier_pct']}% outliers"})
        if abs(c.get("skew", 0) or 0) > 2:
            warnings_.append({"severity": "low", "column": c["name"], "message": f"'{c['name']}' is highly skewed ({c['skew']:.1f})"})
    for p in high_corr[:5]:
        warnings_.append({"severity": "low", "column": None, "message": f"'{p['a']}' and '{p['b']}' are almost collinear (r={p['corr']})"})
    kinds = pd.Series([c["kind"] for c in cols]).value_counts().to_dict()
    cands = target_candidates(df, cols, original)
    return {
        "rows": n, "columns": df.shape[1], "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1e6), 2),
        "duplicate_rows": dup, "duplicate_pct": round(dup / n * 100, 2) if n else 0,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": round(float(df.isna().sum().sum() / max(df.size, 1) * 100), 2),
        "kinds": kinds, "column_profiles": cols, "high_correlations": high_corr,
        "warnings": warnings_, "target_candidates": cands,
    }


def compact_summary(profile: dict, max_cols: int = 40) -> str:
    """Short text form of a profile that is cheap to send to an LLM."""
    lines = [f"{profile['rows']} rows, {profile['columns']} columns, {profile['duplicate_rows']} duplicate rows, "
             f"{profile['missing_pct']}% missing cells."]
    for c in profile["column_profiles"][:max_cols]:
        extra = ""
        if "mean" in c:
            extra = f", mean={c['mean']:.3g}, skew={c.get('skew', 0):.2f}, outliers={c.get('outlier_pct', 0)}%"
        lines.append(f"- {c['name']} [{c['kind']}] missing={c['missing_pct']}% unique={c['unique']}{extra}")
    if profile.get("target_candidates"):
        lines.append("Target candidates: " + ", ".join(f"{t['column']} ({t['task']})" for t in profile["target_candidates"][:3]))
    return "\n".join(lines)
