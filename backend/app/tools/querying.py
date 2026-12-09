"""Natural-language data querying, made safe: the LLM (or a regex fallback) only produces a structured spec;
pandas executes it. No generated code is ever run."""
import re

import pandas as pd

from .charts import match_column, is_num

OPS = {"==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_in", "is_null", "not_null"}
FNS = {"count", "mean", "sum", "median", "min", "max", "std", "nunique"}


def _coerce(series: pd.Series, value):
    if is_num(series):
        try:
            return [float(v) for v in value] if isinstance(value, list) else float(value)
        except (TypeError, ValueError):
            raise ValueError(f"'{value}' is not a number, but column '{series.name}' is numeric.")
    return [str(v) for v in value] if isinstance(value, list) else str(value)


def filter_frame(d: pd.DataFrame, filters: list, cols: list[str], mode: str = "and"):
    """Apply a list of {column, op, value} conditions. Returns (filtered frame, human-readable steps)."""
    steps = []
    masks = []

    def col(name):
        m = match_column(name, cols)
        if m is None:
            raise ValueError(f"Column '{name}' was not found.")
        return m

    for f in filters:
        c, op, val = col(f.get("column")), f.get("op", "=="), f.get("value")
        op = {"=": "==", "eq": "==", "neq": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}.get(op, op)
        if op not in OPS:
            raise ValueError(f"Unsupported filter operator '{op}'.")
        s = d[c]
        if op == "is_null":
            mask = s.isna()
        elif op == "not_null":
            mask = s.notna()
        elif op == "contains":
            mask = s.astype(str).str.contains(str(val), case=False, na=False, regex=False)
        elif op in ("in", "not_in"):
            vals = _coerce(s, val if isinstance(val, list) else [val])
            mask = s.isin(vals) if op == "in" else ~s.isin(vals)
        else:
            v = _coerce(s, val)
            if not is_num(s) and op in (">", ">=", "<", "<="):
                mask = s.astype(str).map(lambda x: eval_cmp(x, op, v))
            else:
                mask = {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v}[op]
        masks.append(mask.fillna(False))
        steps.append(f"{c} {op} {val if val is not None else ''}".strip())
    if masks:
        m = masks[0]
        for x in masks[1:]:
            m = (m | x) if mode == "or" else (m & x)
        d = d[m]
    return d, steps


def execute_query(df: pd.DataFrame, spec: dict) -> dict:
    cols = [str(c) for c in df.columns]
    d = df
    steps = []

    def col(name):
        m = match_column(name, cols)
        if m is None:
            raise ValueError(f"Column '{name}' was not found.")
        return m

    d, steps = filter_frame(d, spec.get("filters") or [], cols, spec.get('filter_mode', 'and'))

    group = [col(g) for g in spec.get("group_by") or []]
    aggs = spec.get("aggregations") or []
    if aggs:
        named = {}
        for a in aggs:
            fn = str(a.get("fn", "count")).lower()
            if fn not in FNS:
                raise ValueError(f"Unsupported aggregation '{fn}'.")
            c = col(a["column"]) if a.get("column") not in (None, "*") else None
            if c is None:
                c, fn = (group[0] if group else cols[0]), "count"
            if fn in ("mean", "sum", "median", "std") and not is_num(d[c]):
                raise ValueError(f"Cannot compute {fn} of non-numeric column '{c}'.")
            named[f"{fn}_{c}"] = (c, "size" if fn == "count" and c in group else fn)
        out = d.groupby(group, dropna=False).agg(**named).reset_index() if group else \
            pd.DataFrame({k: [d[c].agg(fn if fn != "size" else "count")] for k, (c, fn) in named.items()})
        steps.append(f"{', '.join(named)}" + (f" grouped by {', '.join(group)}" if group else ""))
    else:
        select = [col(c) for c in spec.get("select") or []] or cols
        out = d[select]
    if spec.get("sort_by"):
        sc = spec["sort_by"]
        sc = sc if sc in out.columns else (match_column(sc, list(out.columns)) or out.columns[-1])
        out = out.sort_values(sc, ascending=bool(spec.get("ascending", False)))
        steps.append(f"sorted by {sc}")
    limit = max(1, min(int(spec.get("limit") or 50), 500))
    total = len(out)
    out = out.head(limit)
    return {"columns": [str(c) for c in out.columns],
            "rows": out.astype(object).where(out.notna(), None).values.tolist(), "total_rows": total,
            "matched_rows": len(d), "explanation": " -> ".join(steps) or "All rows", "spec": spec}


def eval_cmp(x, op, v):
    try:
        return {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v}[op]
    except Exception:
        return False


def heuristic_query(question: str, df: pd.DataFrame) -> dict:
    q = question.lower()
    cols = [str(c) for c in df.columns]
    found = [c for c in sorted(cols, key=len, reverse=True) if re.search(rf"(?<![a-z0-9]){re.escape(c.lower().replace('_', ' '))}(?![a-z0-9])", q.replace("_", " "))]
    found.sort(key=lambda c: q.replace("_", " ").find(c.lower().replace("_", " ")))
    if re.search(r"how many (rows|records|entries)|number of rows|row count", q):
        return {"aggregations": [{"column": "*", "fn": "count"}]}
    fn = next((f for w, f in (("average", "mean"), ("mean", "mean"), ("total", "sum"), ("sum", "sum"), ("median", "median"),
                              ("maximum", "max"), ("highest", "max"), ("max", "max"), ("minimum", "min"), ("lowest", "min"),
                              ("min", "min"), ("how many", "count"), ("count", "count"), ("unique", "nunique")) if w in q), None)
    if fn and found:
        by = re.search(r"\b(?:by|per|for each|grouped by|across)\b", q)
        if by and len(found) >= 2:
            return {"group_by": [found[-1]], "aggregations": [{"column": found[0], "fn": fn}], "sort_by": f"{fn}_{found[0]}"}
        return {"aggregations": [{"column": found[0], "fn": fn}]}
    m = re.search(r"top (\d+)", q)
    if m and found:
        return {"select": None, "sort_by": found[0], "ascending": False, "limit": int(m.group(1))}
    raise ValueError("I could not turn that into a query without the language model. Try something like "
                     "'average income by city' or 'how many rows'. Add a Groq API key for free-form questions.")
