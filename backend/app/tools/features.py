"""Automated feature-engineering suggestions (rule based). Applying one creates a new dataset version."""
import numpy as np
import pandas as pd

from .charts import is_num


def suggest_features(df: pd.DataFrame, profile: dict, target: str | None, task: str | None) -> list[dict]:
    cols = {c["name"]: c for c in profile["column_profiles"]}
    nums = [c for c in df.columns if is_num(df[c]) and cols[c]["kind"] == "numeric" and not cols[c].get("low_cardinality") and c != target]
    ops: list[dict] = []

    def add(type_, column, title, reason, params=None):
        ops.append({"id": f"fe_{len(ops) + 1:03d}", "type": type_, "column": column, "params": params or {}, "title": title,
                    "reason": reason, "category": "feature", "important": False, "default_selected": False})

    for c in nums:
        p = cols[c]
        if abs(p.get("skew", 0) or 0) > 1 and p["min"] >= 0:
            add("log_transform", c, f"Add log of '{c}'", f"'{c}' is right-skewed (skew {p['skew']:.1f}); log1p makes it more symmetric, which helps linear and distance based models.")
    ranked = nums
    if target and target in df.columns:
        y = pd.to_numeric(df[target], errors="coerce") if task == "regression" else pd.Series(pd.factorize(df[target].astype(str))[0], index=df.index)
        corr = {c: abs(float(df[c].corr(y))) if df[c].nunique() > 1 and y.nunique() > 1 else 0 for c in nums}
        ranked = sorted(nums, key=lambda c: -(corr.get(c) or 0))
    if len(ranked) >= 2:
        a, b = ranked[0], ranked[1]
        add("combine", a, f"Multiply '{a}' by '{b}'", "Interactions let models capture effects that only appear when two strong features move together.", {"other": b, "op": "mul"})
        if (df[b] > 0).all():
            add("combine", a, f"Ratio of '{a}' to '{b}'", "Ratios often express intensity (for example amount per unit) better than raw values.", {"other": b, "op": "div"})
    if ranked:
        a = ranked[0]
        add("square", a, f"Add '{a}' squared", f"'{a}' is the numeric feature most related to the target; a squared term lets linear models bend.")
        if cols[a]["unique"] > 20:
            add("bin", a, f"Bin '{a}' into 5 quantile groups", "Binning captures non-linear steps (for example age bands) and reduces the effect of outliers.", {"bins": 5})
    for c in df.columns:
        if cols[c]["kind"] == "categorical" and cols[c]["unique"] > 15 and c != target:
            add("encode", c, f"Frequency-encode '{c}' ({cols[c]['unique']} categories)", "One-hot encoding would create many columns; frequency encoding keeps one column.", {"method": "frequency"})
    return ops[:10]


# --------------------------------------------------------------------------- broader suggestions
def more_suggestions(df: pd.DataFrame, profile: dict, existing: list[dict]) -> list[dict]:
    """Extra ideas beyond maths on numbers: missing-value flags, rare-category grouping and date differences."""
    cols = {c["name"]: c for c in profile["column_profiles"]}
    out = []

    def add(type_, column, title, reason, params):
        out.append({"id": f"fe_{len(existing) + len(out) + 1:03d}", "type": type_, "column": column, "params": params, "title": title,
                    "reason": reason, "category": "feature", "important": False, "default_selected": False})
    for c in cols.values():
        if 5 <= c["missing_pct"] <= 70 and c["kind"] not in ("identifier", "constant"):
            add("flag", c["name"], f"Mark rows where '{c['name']}' is empty", "Whether a value is missing is sometimes informative on its own.",
                {"op": "is_null", "name": f"{c['name']}_missing"})
        if c["kind"] == "categorical" and c.get("rare_categories", 0) >= 3:
            add("group_rare", c["name"], f"Merge rare categories of '{c['name']}' into 'Other'", f"{c['rare_categories']} categories are very rare, which makes them hard for a model to learn.",
                {"min_pct": 1.0, "label": "Other", "new_column": f"{c['name']}_grouped"})
    dates = [c["name"] for c in cols.values() if c["kind"] in ("datetime", "datetime_as_text") and c["name"] in df.columns]
    for d in dates[:2]:
        add("date_diff", d, f"How long ago was '{d}' (in years)", "Age or recency is often more useful to a model than a raw date.", {"other": "today", "unit": "years"})
    if len(dates) >= 2:
        add("date_diff", dates[0], f"Days between '{dates[0]}' and '{dates[1]}'", "The time between two events is a common strong feature.", {"other": dates[1], "unit": "days"})
    return out[:6]


OP_CATALOG = """Allowed operations (return them in "operations"; every operation needs a descriptive new column name in params.name unless noted):
- {"type":"formula","params":{"expr":"income / (tenure + 1)","name":"income_per_year"}}   arithmetic on columns; functions: log, log1p, sqrt, abs, exp, round, min, max; wrap names with spaces in backticks
- {"type":"combine","column":"a","params":{"other":"b","op":"add|sub|mul|div","name":"..."}}
- {"type":"log_transform","column":"a"}   {"type":"square","column":"a"}
- {"type":"bin","column":"a","params":{"bins":5}}   equal-size groups
- {"type":"bin_custom","column":"age","params":{"edges":[30,50],"labels":["young","middle","senior"],"name":"age_group"}}
- {"type":"flag","column":"a","params":{"op":">|>=|<|<=|==|!=|contains|is_null|not_null","value":10,"name":"is_high"}}   1/0 column
- {"type":"group_rare","column":"city","params":{"min_pct":2,"label":"Other","new_column":"city_grouped"}}
- {"type":"date_diff","column":"joined","params":{"other":"today|another date column","unit":"days|months|years","name":"..."}}
- {"type":"extract_date_parts","column":"joined","params":{"parts":["year","month","dayofweek"],"drop_original":false}}
- {"type":"encode","column":"city","params":{"method":"onehot|label|frequency"}}"""


def heuristic_interpret(text: str, df: pd.DataFrame) -> tuple[list[dict], str]:
    """Rule-based fallback for the free-text feature request."""
    import re
    from .charts import match_column
    from .formula import quote
    cols = [str(c) for c in df.columns]
    t = text.lower()
    found = []
    for c in sorted(cols, key=len, reverse=True):
        for v in {c.lower(), c.lower().replace("_", " ")}:
            m = re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", t)
            if m:
                found.append((m.start(), c)); t = t[:m.start()] + " " * (m.end() - m.start()) + t[m.end():]; break
    found = [c for _, c in sorted(found)]
    low = text.lower()
    nums = [c for c in found if is_num(df[c])]
    if re.search(r"[+\-*/()]", text) and found and re.fullmatch(r"[\w\s+\-*/().`%,]+", text):
        expr = text
        for c in sorted(found, key=len, reverse=True):
            expr = re.sub(rf"(?<![\w`]){re.escape(c)}(?![\w`])", quote(c), expr)
        return [{"type": "formula", "column": None, "params": {"expr": expr.strip(), "name": "custom_feature"}}], f"Formula: {expr.strip()}"
    two = len(nums) >= 2
    if two and re.search(r"\b(per|divided by|ratio|over)\b", low):
        a, b = found[0], found[1]
        return [{"type": "combine", "column": a, "params": {"other": b, "op": "div", "name": f"{a}_per_{b}"}}], f"{a} divided by {b}"
    if two and re.search(r"\b(times|multiply|multiplied|product)\b", low):
        return [{"type": "combine", "column": found[0], "params": {"other": found[1], "op": "mul", "name": f"{found[0]}_x_{found[1]}"}}], f"{found[0]} times {found[1]}"
    if two and re.search(r"\b(sum|plus|add|total)\b", low):
        return [{"type": "combine", "column": found[0], "params": {"other": found[1], "op": "add", "name": f"{found[0]}_plus_{found[1]}"}}], f"{found[0]} plus {found[1]}"
    if two and re.search(r"\b(difference|minus|subtract)\b", low):
        return [{"type": "combine", "column": found[0], "params": {"other": found[1], "op": "sub", "name": f"{found[0]}_minus_{found[1]}"}}], f"{found[0]} minus {found[1]}"
    if found and re.search(r"\blog\b|logarithm", low):
        return [{"type": "log_transform", "column": found[0]}], f"Logarithm of {found[0]}"
    if found and re.search(r"square root|sqrt", low):
        return [{"type": "formula", "column": None, "params": {"expr": f"sqrt({quote(found[0])})", "name": f"{found[0]}_sqrt"}}], f"Square root of {found[0]}"
    if found and re.search(r"\bsquare", low):
        return [{"type": "square", "column": found[0]}], f"{found[0]} squared"
    m = re.search(r"(\d+)\s*(groups|bins|buckets|bands|categories)", low)
    if found and (m or re.search(r"\b(bin|group|bucket|band)", low)) and nums:
        return [{"type": "bin", "column": nums[0], "params": {"bins": int(m.group(1)) if m else 5}}], f"{nums[0]} split into {int(m.group(1)) if m else 5} equal-size groups"
    if found and re.search(r"missing|empty|blank|null", low):
        return [{"type": "flag", "column": found[0], "params": {"op": "is_null", "name": f"{found[0]}_missing"}}], f"1 where {found[0]} is empty"
    m = re.search(r"(>=|<=|!=|==|>|<|=|greater than|more than|above|over|less than|below|under|equals?)\s*(-?\d+(?:\.\d+)?)", low)
    if found and m:
        sym = {"greater than": ">", "more than": ">", "above": ">", "over": ">", "less than": "<", "below": "<", "under": "<", "=": "==", "equal": "==", "equals": "=="}.get(m.group(1), m.group(1))
        sym = "==" if sym == "=" else sym
        return [{"type": "flag", "column": found[0], "params": {"op": sym, "value": float(m.group(2)), "name": f"{found[0]}_{'high' if '>' in sym else 'low' if '<' in sym else 'flag'}"}}], f"1 when {found[0]} {sym} {m.group(2)}"
    if found and re.search(r"rare|uncommon|infrequent", low):
        return [{"type": "group_rare", "column": found[0], "params": {"min_pct": 2.0, "label": "Other", "new_column": f"{found[0]}_grouped"}}], f"Rare {found[0]} values merged into 'Other'"
    if found and re.search(r"years? (since|ago)|days? since|how long|age of|time since", low):
        unit = "years" if "year" in low else "days"
        return [{"type": "date_diff", "column": found[0], "params": {"other": "today", "unit": unit}}], f"{unit.title()} since {found[0]}"
    raise ValueError("I could not turn that into a new column. Try something like: 'income per tenure', 'flag where age > 60', "
                     "'split age into 4 groups', or write a formula such as income / (tenure + 1).")
