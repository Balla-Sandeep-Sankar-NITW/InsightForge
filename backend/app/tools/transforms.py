"""Operation engine shared by cleaning and feature engineering.

Every operation is a plain dict ({"type", "column", "params", ...}) so it can be stored with the dataset version,
replayed later and shown to the user. Applying the same ops to the same data always gives the same result."""
import re
import warnings

import numpy as np
import pandas as pd

from ..utils.dtypes import is_text

ORDER = ["filter_rows", "find_replace", "split_column", "strip_text", "normalize_case", "convert_numeric", "map_values", "convert_type", "parse_datetime", "drop_duplicates",
         "drop_column", "drop_rows_missing", "impute", "cap_outliers", "drop_outlier_rows", "extract_date_parts", "date_diff",
         "flag", "bin_custom", "group_rare", "formula", "log_transform", "square", "combine", "bin", "encode", "scale",
         "knn_impute", "rename_column", "sort_rows", "sample_rows", "aggregate"]  # renames run last, so every other operation can refer to the original column names


def _cols(df: pd.DataFrame, op: dict) -> list[str]:
    c = op.get("column")
    if c in (None, "*"):
        return list(op.get("params", {}).get("columns") or [])
    return [c] if c in df.columns else []


def _strip_text(df, op):
    cols = _cols(df, op) or [c for c in df.columns if is_text(df[c])]
    changed = 0
    for c in cols:
        s = df[c]
        if not is_text(s):
            continue
        new = s.where(s.isna(), s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True))
        new = new.replace({"": np.nan})
        changed += int((new.fillna("§") != s.fillna("§")).sum())
        df[c] = new
    return df, f"Trimmed whitespace and blanked empty strings in {len(cols)} column(s); {changed} cells changed"


def _normalize_case(df, op):
    mode = op.get("params", {}).get("case", "lower")
    for c in _cols(df, op):
        s = df[c]
        f = {"lower": s.str.lower, "upper": s.str.upper, "title": s.str.title}[mode]
        df[c] = f()
    return df, f"Converted text to {mode} case"


def _convert_numeric(df, op):
    for c in _cols(df, op):
        cleaned = df[c].astype(str).str.replace(r"[,$€£%\s]", "", regex=True)
        df[c] = pd.to_numeric(cleaned.where(df[c].notna()), errors="coerce")
    return df, "Converted text to numbers"


def _parse_datetime(df, op):
    for c in _cols(df, op):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df, "Parsed dates"


def _drop_duplicates(df, op):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, f"Removed {before - len(df)} duplicate rows"


def _drop_column(df, op):
    cols = _cols(df, op)
    return df.drop(columns=cols), f"Dropped column(s): {', '.join(cols)}"


def _drop_rows_missing(df, op):
    cols = _cols(df, op) or None
    before = len(df)
    df = df.dropna(subset=cols).reset_index(drop=True)
    return df, f"Removed {before - len(df)} rows with missing values"


def _impute(df, op):
    p = op.get("params", {})
    strategy = p.get("strategy", "median")
    msgs = []
    for c in _cols(df, op):
        n_missing = int(df[c].isna().sum())
        if n_missing == 0:
            continue
        if p.get("add_indicator"):
            df[f"{c}_was_missing"] = df[c].isna().astype(int)
        if strategy in ("mean", "median") and pd.api.types.is_numeric_dtype(df[c]):
            val = df[c].mean() if strategy == "mean" else df[c].median()
        elif strategy == "constant":
            val = p.get("value", "Unknown")
        elif strategy == "ffill":
            df[c] = df[c].ffill().bfill()
            msgs.append(f"{c}: forward-filled {n_missing}")
            continue
        else:  # mode
            m = df[c].mode(dropna=True)
            val = m.iloc[0] if len(m) else "Unknown"
        df[c] = df[c].fillna(val)
        msgs.append(f"{c}: filled {n_missing} with {strategy} ({val if not isinstance(val, float) else round(val, 4)})")
    return df, "; ".join(msgs) or "No missing values to fill"


def _bounds(s: pd.Series, method: str, k: float):
    if method == "zscore":
        m, sd = s.mean(), s.std()
        return m - k * sd, m + k * sd
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def _cap_outliers(df, op):
    p = op.get("params", {})
    method, k = p.get("method", "iqr"), float(p.get("k", 1.5 if p.get("method", "iqr") == "iqr" else 3))
    msgs = []
    for c in _cols(df, op):
        x = pd.to_numeric(df[c], errors="coerce")
        lo, hi = _bounds(x.dropna(), method, k)
        n = int(((x < lo) | (x > hi)).sum())
        df[c] = x.clip(lo, hi) if df[c].dtype != int else x.clip(lo, hi).round().astype(df[c].dtype)
        msgs.append(f"{c}: capped {n} values to [{lo:.4g}, {hi:.4g}]")
    return df, "; ".join(msgs)


def _drop_outlier_rows(df, op):
    p = op.get("params", {})
    mask = pd.Series(False, index=df.index)
    for c in _cols(df, op):
        x = pd.to_numeric(df[c], errors="coerce")
        lo, hi = _bounds(x.dropna(), p.get("method", "iqr"), float(p.get("k", 1.5)))
        mask |= (x < lo) | (x > hi)
    n = int(mask.sum())
    return df[~mask].reset_index(drop=True), f"Removed {n} outlier rows"


def _extract_date_parts(df, op):
    parts = op.get("params", {}).get("parts") or ["year", "month", "day", "dayofweek"]
    drop = op.get("params", {}).get("drop_original", True)
    for c in _cols(df, op):
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[c] = pd.to_datetime(df[c], errors="coerce")
        d = df[c].dt
        mapping = {"year": d.year, "month": d.month, "day": d.day, "dayofweek": d.dayofweek, "hour": d.hour,
                   "quarter": d.quarter, "is_weekend": (d.dayofweek >= 5).astype(float).where(df[c].notna())}
        for p in parts:
            if p in mapping:
                df[f"{c}_{p}"] = mapping[p]
        if drop:
            df = df.drop(columns=[c])
    return df, f"Extracted date parts ({', '.join(parts)})"


def _log_transform(df, op):
    for c in _cols(df, op):
        x = pd.to_numeric(df[c], errors="coerce")
        shift = -x.min() if x.min() < 0 else 0
        df[f"{c}_log"] = np.log1p(x + shift)
    return df, "Added log1p features"


def _square(df, op):
    for c in _cols(df, op):
        df[f"{c}_sq"] = pd.to_numeric(df[c], errors="coerce") ** 2
    return df, "Added squared features"


def _combine(df, op):
    p = op.get("params", {})
    a, b, how = op.get("column"), p.get("other"), p.get("op", "mul")
    if a not in df.columns or b not in df.columns:
        return df, "Skipped (column missing)"
    x, y = pd.to_numeric(df[a], errors="coerce"), pd.to_numeric(df[b], errors="coerce")
    sym = {"mul": "x", "div": "per", "add": "plus", "sub": "minus"}[how]
    name = p.get("name") or f"{a}_{sym}_{b}"
    res = {"mul": x * y, "add": x + y, "sub": x - y, "div": x / y.replace(0, np.nan)}[how]
    df[name] = res.replace([np.inf, -np.inf], np.nan)
    return df, f"Created '{name}'"


def _bin(df, op):
    q = int(op.get("params", {}).get("bins", 5))
    for c in _cols(df, op):
        df[f"{c}_bin"] = pd.qcut(pd.to_numeric(df[c], errors="coerce"), q=q, labels=False, duplicates="drop")
    return df, f"Binned into {q} quantile groups"


def _encode(df, op):
    method = op.get("params", {}).get("method", "onehot")
    for c in _cols(df, op):
        if method == "onehot":
            d = pd.get_dummies(df[c], prefix=c, dtype=int)
            df = pd.concat([df.drop(columns=[c]), d], axis=1)
        elif method == "frequency":
            df[c] = df[c].map(df[c].value_counts(normalize=True))
        else:  # label
            df[c] = df[c].astype("category").cat.codes.replace(-1, np.nan)
    return df, f"Encoded with {method}"


def _scale(df, op):
    method = op.get("params", {}).get("method", "standard")
    for c in _cols(df, op):
        x = pd.to_numeric(df[c], errors="coerce")
        if method == "minmax":
            rng = x.max() - x.min()
            df[c] = (x - x.min()) / (rng if rng else 1)
        elif method == "robust":
            iqr = x.quantile(.75) - x.quantile(.25)
            df[c] = (x - x.median()) / (iqr if iqr else 1)
        else:
            sd = x.std()
            df[c] = (x - x.mean()) / (sd if sd else 1)
    return df, f"Scaled with {method}"


# --------------------------------------------------------------------------- user edits and richer feature building
TYPE_LABEL = {"numeric": "a number", "integer": "a whole number", "text": "text", "category": "a category",
              "datetime": "a date", "boolean": "yes/no"}
TRUE, FALSE = {"1", "true", "t", "yes", "y", "on"}, {"0", "false", "f", "no", "n", "off"}


def _convert_type(df, op):
    to = op.get("params", {}).get("to")
    if to not in TYPE_LABEL:
        raise ValueError(f"Unknown type '{to}'.")
    msgs = []
    for c in _cols(df, op):
        s = df[c]
        before_na = int(s.isna().sum())
        if to in ("numeric", "integer"):
            x = s.astype(float) if pd.api.types.is_numeric_dtype(s) else pd.to_numeric(
                s.astype(str).str.replace(r"[,$€£%\s]", "", regex=True).where(s.notna()), errors="coerce")
            if to == "integer":
                x = x.round()
                if x.notna().all():
                    x = x.astype("int64")
            df[c] = x
        elif to in ("text", "category"):
            df[c] = s.where(s.isna(), s.astype(str))
        elif to == "datetime":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[c] = pd.to_datetime(s, errors="coerce")
        else:  # boolean
            k = s.astype(str).str.strip().str.lower()
            df[c] = pd.Series(np.where(k.isin(TRUE), True, np.where(k.isin(FALSE), False, None)), index=df.index, dtype=object).where(s.notna())
        lost = int(df[c].isna().sum()) - before_na
        msgs.append(f"'{c}' is now {TYPE_LABEL[to]}" + (f"; {lost} value(s) could not be converted and are now empty" if lost > 0 else ""))
    return df, "; ".join(msgs)


def _map_values(df, op):
    p = op.get("params", {})
    mapping = {str(k): v for k, v in (p.get("mapping") or {}).items()}
    if not mapping:
        raise ValueError("No replacement values were given.")
    unmapped = p.get("unmapped", "keep")
    msgs = []
    for c in _cols(df, op):
        s = df[c]
        res = []
        for o, k, na in zip(s.tolist(), s.astype(str).tolist(), s.isna().tolist()):
            if na:
                res.append(None)
            elif k in mapping:
                v = mapping[k]
                res.append(None if v in ("", None) else v)
            else:
                res.append(o if unmapped == "keep" else None)
        ser = pd.Series(res, index=df.index, dtype=object)
        conv = pd.to_numeric(ser, errors="coerce")
        if conv.notna().sum() == ser.notna().sum():
            ser = conv.astype("int64") if conv.notna().all() and (conv % 1 == 0).all() else conv
        else:
            ser = ser.where(ser.isna(), ser.astype(str))
        target = p.get("new_column") or c
        changed = int((ser.astype(str) != s.astype(str)).sum())
        df[target] = ser
        msgs.append(f"Replaced {len(mapping)} value(s) in '{c}'" + (f" (saved as '{target}')" if target != c else "") + f"; {changed} cells changed")
    return df, "; ".join(msgs)


def _flag(df, op):
    p, c = op.get("params", {}), op.get("column")
    name, how, val = p.get("name") or f"{c}_flag", p.get("op", "=="), p.get("value")
    s = df[c]
    if how == "is_null":
        m = s.isna()
    elif how == "not_null":
        m = s.notna()
    elif how == "contains":
        m = s.astype(str).str.contains(str(val), case=False, na=False, regex=False)
    elif pd.api.types.is_numeric_dtype(s) or how in (">", ">=", "<", "<="):
        try:
            v = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"'{val}' is not a number, but '{c}' is compared with {how}.")
        x = pd.to_numeric(s, errors="coerce")
        m = {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v, "==": x == v, "!=": x != v}[how]
    else:
        m = (s.astype(str) == str(val)) if how == "==" else (s.astype(str) != str(val))
    df[name] = m.fillna(False).astype(int)
    return df, f"Created '{name}' (1 when {c} {how.replace('==', 'is').replace('is_null', 'is empty')} {'' if val is None else val}); {int(m.sum())} rows flagged"


def _bin_custom(df, op):
    p, c = op.get("params", {}), op.get("column")
    edges = sorted(float(e) for e in (p.get("edges") or []))
    if not edges:
        raise ValueError("Give at least one boundary, for example 30, 50.")
    fmt = lambda v: f"{v:g}"
    labels = p.get("labels") or ([f"under {fmt(edges[0])}"] + [f"{fmt(a)} to {fmt(b)}" for a, b in zip(edges, edges[1:])] + [f"{fmt(edges[-1])} and over"])
    if len(labels) != len(edges) + 1:
        raise ValueError("Provide one more label than boundaries.")
    x = pd.to_numeric(df[c], errors="coerce")
    name = p.get("name") or f"{c}_group"
    cut = pd.cut(x, bins=[-np.inf] + edges + [np.inf], labels=labels, right=False)
    df[name] = cut.astype(object).where(x.notna(), None)
    return df, f"Created '{name}' with {len(labels)} groups"


def _group_rare(df, op):
    p = op.get("params", {})
    thr, label = float(p.get("min_pct", 1.0)) / 100, p.get("label", "Other")
    for c in _cols(df, op):
        s = df[c]
        freq = s.value_counts(normalize=True)
        rare = set(freq[freq < thr].index)
        if not rare:
            return df, f"No rare categories in '{c}'"
        target = p.get("new_column") or c
        df[target] = s.where(~s.isin(rare) | s.isna(), label)
        return df, f"Merged {len(rare)} rare categories of '{c}' into '{label}'"
    return df, "Skipped (column missing)"


def _date_diff(df, op):
    p, c = op.get("params", {}), op.get("column")
    other, unit = p.get("other", "today"), p.get("unit", "days")
    a = pd.to_datetime(df[c], errors="coerce")
    b = pd.Timestamp.today().normalize() if other == "today" else pd.to_datetime(df[other], errors="coerce")
    days = (b - a).dt.days if other != "today" else (b - a).dt.days
    out = {"days": days, "months": days / 30.44, "years": days / 365.25}[unit]
    name = p.get("name") or (f"{c}_{unit}_since" if other == "today" else f"{c}_to_{other}_{unit}")
    df[name] = out.astype(float).round(2)
    return df, f"Created '{name}' ({unit} {'since' if other == 'today' else 'between'} {c}{'' if other == 'today' else ' and ' + other})"


def _formula(df, op):
    from .formula import eval_formula
    p = op.get("params", {})
    name = p.get("name") or "new_feature"
    df[name] = eval_formula(df, p.get("expr", ""))
    return df, f"Created '{name}' = {p.get('expr')}"


def _rename_column(df, op):
    new = str(op.get("params", {}).get("new_name", "")).strip()
    c = op.get("column")
    if c not in df.columns:
        return df, "Skipped (column missing)"
    if not new:
        raise ValueError("The new name is empty.")
    return df.rename(columns={c: new}), f"Renamed '{c}' to '{new}'"


# --------------------------------------------------------------------------- wrangling (row / table level)
def _filter_rows(df, op):
    from .querying import filter_frame
    p = op.get("params", {})
    keep = p.get("mode", "keep") == "keep"
    before = len(df)
    sel, steps = filter_frame(df, p.get("conditions") or [], [str(c) for c in df.columns], p.get("combine", "and"))
    out = sel if keep else df.drop(index=sel.index)
    return out.reset_index(drop=True), f"{'Kept' if keep else 'Removed'} rows where {(' ' + p.get('combine', 'and') + ' ').join(steps)}: {before} → {len(out)} rows"


def _sort_rows(df, op):
    p = op.get("params", {})
    by = [c for c in (p.get("by") or []) if c in df.columns]
    if not by:
        raise ValueError("Choose at least one column to sort by.")
    return df.sort_values(by, ascending=bool(p.get("ascending", True)), kind="stable").reset_index(drop=True), f"Sorted by {', '.join(by)} ({'ascending' if p.get('ascending', True) else 'descending'})"


def _sample_rows(df, op):
    p = op.get("params", {})
    n = int(p["n"]) if p.get("n") else None
    frac = float(p["frac"]) if p.get("frac") else None
    if not n and not frac:
        raise ValueError("Give a number of rows or a fraction.")
    out = df.sample(n=min(n, len(df)), random_state=int(p.get("seed", 42))) if n else df.sample(frac=min(frac, 1.0), random_state=int(p.get("seed", 42)))
    return out.reset_index(drop=True), f"Random sample: {len(df)} → {len(out)} rows"


def _find_replace(df, op):
    p = op.get("params", {})
    find, rep = str(p.get("find", "")), str(p.get("replace", ""))
    if find == "":
        raise ValueError("Enter the text to find.")
    changed = 0
    for c in _cols(df, op) or [c for c in df.columns if is_text(df[c])]:
        s = df[c]
        if not is_text(s):
            continue
        new = s.str.replace(find, rep, regex=bool(p.get("regex")), case=bool(p.get("case", False)))
        changed += int((new.fillna("§") != s.fillna("§")).sum())
        df[c] = new
    return df, f"Replaced '{find}' with '{rep}': {changed} cells changed"


def _split_column(df, op):
    p, c = op.get("params", {}), op.get("column")
    sep = p.get("sep", " ")
    parts = df[c].astype(str).str.split(sep, n=max(1, int(p.get("max_parts", 3))) - 1, expand=True, regex=False)
    names = p.get("names") or [f"{c}_{i + 1}" for i in range(parts.shape[1])]
    for i in range(parts.shape[1]):
        df[names[i] if i < len(names) else f"{c}_{i + 1}"] = parts[i].where(df[c].notna())
    if not p.get("keep_original", True):
        df = df.drop(columns=[c])
    return df, f"Split '{c}' on '{sep}' into {parts.shape[1]} columns"


def _knn_impute(df, op):
    from sklearn.impute import KNNImputer
    cols = [c for c in (_cols(df, op) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]) if pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("KNN fill needs numeric columns.")
    n = int(df[cols].isna().sum().sum())
    df[cols] = KNNImputer(n_neighbors=int(op.get("params", {}).get("k", 5))).fit_transform(df[cols])
    return df, f"Filled {n} empty cells using the {op.get('params', {}).get('k', 5)} most similar rows"


def _aggregate(df, op):
    p = op.get("params", {})
    by = [c for c in (p.get("group_by") or []) if c in df.columns]
    aggs = p.get("aggs") or []
    if not aggs:
        raise ValueError("Choose at least one summary, for example the average of income.")
    named = {}
    for a in aggs:
        c, fn = a.get("column"), a.get("fn", "mean")
        if c not in df.columns and c != "*":
            raise ValueError(f"Column '{c}' does not exist.")
        if fn not in ("count", "mean", "sum", "median", "min", "max", "std", "nunique"):
            raise ValueError(f"Unsupported summary '{fn}'.")
        if fn in ("mean", "sum", "median", "std") and c != "*" and not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"Cannot take the {fn} of text column '{c}'.")
        named[f"{fn}_{c if c != '*' else 'rows'}"] = (by[0] if c == "*" and by else c, "size" if c == "*" else fn)
    out = df.groupby(by, dropna=False).agg(**named).reset_index() if by else pd.DataFrame({k: [df[c].agg(f if f != "size" else "count")] for k, (c, f) in named.items()})
    return out, f"Summarised {len(df)} rows into {len(out)} rows ({', '.join(named)}{' per ' + ', '.join(by) if by else ''})"


HANDLERS = {
    "strip_text": _strip_text, "normalize_case": _normalize_case, "convert_numeric": _convert_numeric,
    "parse_datetime": _parse_datetime, "drop_duplicates": _drop_duplicates, "drop_column": _drop_column,
    "drop_rows_missing": _drop_rows_missing, "impute": _impute, "cap_outliers": _cap_outliers,
    "drop_outlier_rows": _drop_outlier_rows, "extract_date_parts": _extract_date_parts,
    "log_transform": _log_transform, "square": _square, "combine": _combine, "bin": _bin, "encode": _encode,
    "scale": _scale, "convert_type": _convert_type, "map_values": _map_values, "flag": _flag, "bin_custom": _bin_custom,
    "group_rare": _group_rare, "date_diff": _date_diff, "formula": _formula, "rename_column": _rename_column,
    "filter_rows": _filter_rows, "sort_rows": _sort_rows, "sample_rows": _sample_rows, "find_replace": _find_replace,
    "split_column": _split_column, "knn_impute": _knn_impute, "aggregate": _aggregate,
}


def apply_ops(df: pd.DataFrame, ops: list[dict], ordered: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    """Apply ops in a safe, fixed order (or exactly as given when ordered=True, for step-by-step wrangling).
    Returns the new frame and a per-op log."""
    df = df.copy()
    log = []
    for op in (ops if ordered else sorted(ops, key=lambda o: (ORDER.index(o["type"]) if o["type"] in ORDER else 99))):
        h = HANDLERS.get(op["type"])
        if not h:
            log.append({"id": op.get("id"), "type": op["type"], "status": "skipped", "detail": "Unknown operation"})
            continue
        rows_before, cols_before = len(df), df.shape[1]
        try:
            df, detail = h(df, op)
            log.append({"id": op.get("id"), "type": op["type"], "column": op.get("column"), "status": "applied",
                        "detail": detail, "rows_delta": len(df) - rows_before, "cols_delta": df.shape[1] - cols_before})
        except Exception as e:
            log.append({"id": op.get("id"), "type": op["type"], "column": op.get("column"), "status": "failed",
                        "detail": f"{type(e).__name__}: {e}"})
    return df, log


def validate_ops(df: pd.DataFrame, ops: list[dict], ordered: bool = False) -> list[str]:
    """Friendly pre-checks plus a dry run on a sample, so a bad request fails with a clear message instead of making a broken version."""
    errors: list[str] = []
    cols = [str(c) for c in df.columns]
    renames: dict[str, str] = {}
    for op in ops:
        t, c = op.get("type"), op.get("column")
        if t not in HANDLERS:
            errors.append(f"Unknown operation '{t}'.")
            continue
        if c not in (None, "*") and c not in cols and not ordered:
            errors.append(f"Column '{c}' does not exist.")
        if t == "combine" and op.get("params", {}).get("other") not in cols:
            errors.append(f"Column '{op.get('params', {}).get('other')}' does not exist.")
        if t == "rename_column":
            new = str(op.get("params", {}).get("new_name", "")).strip()
            if not new:
                errors.append(f"The new name for '{c}' is empty.")
            renames[c] = new
    if renames:
        final = [renames.get(c, c) for c in cols]
        dups = sorted({n for n in final if final.count(n) > 1 and n})
        if dups:
            errors.append(f"Two columns would be called {', '.join(repr(d) for d in dups)}. Column names must be unique.")
    if not errors:
        _, log = apply_ops(df.head(400) if not any(o.get('type') in ('aggregate', 'sample_rows', 'filter_rows') for o in ops) else df.head(5000), ops, ordered)
        errors += [f"{e.get('column') or e['type']}: {e['detail']}" for e in log if e["status"] == "failed"]
    return errors
