"""Rule-based cleaning proposals. The Cleaning Agent may annotate them but never invents operations."""
import pandas as pd

from ..utils.dtypes import is_text


def propose_cleaning(df: pd.DataFrame, profile: dict) -> dict:
    ops: list[dict] = []
    notes: list[str] = []
    cols = {c["name"]: c for c in profile["column_profiles"]}
    n = profile["rows"]

    def add(type_, column, title, reason, category, important=False, default=True, params=None):
        ops.append({"id": f"op_{len(ops) + 1:03d}", "type": type_, "column": column, "params": params or {},
                    "title": title, "reason": reason, "category": category, "important": important,
                    "default_selected": default})

    if profile["duplicate_rows"]:
        add("drop_duplicates", None, f"Remove {profile['duplicate_rows']} duplicate rows",
            "Exact duplicate rows over-count some records and can leak between train and test sets.",
            "structure", important=profile["duplicate_pct"] > 1)

    text_cols = [c["name"] for c in cols.values() if is_text(df[c["name"]]) and c["kind"] != "identifier"]
    messy = [c for c in text_cols if df[c].dropna().astype(str).ne(df[c].dropna().astype(str).str.strip()).any()
             or df[c].dropna().astype(str).str.strip().eq("").any()]
    if messy:
        add("strip_text", "*", f"Trim whitespace in {len(messy)} text column(s)",
            "Leading/trailing spaces make 'Paris' and 'Paris ' look like different categories.", "text",
            params={"columns": messy})

    for c in cols.values():
        name, kind = c["name"], c["kind"]
        if kind == "numeric_as_text":
            add("convert_numeric", name, f"Convert '{name}' from text to numbers",
                "Values are numeric but stored as text (symbols or commas stripped).", "types", important=True)
        if kind in ("datetime_as_text", "datetime"):
            if kind == "datetime_as_text":
                add("parse_datetime", name, f"Parse '{name}' as dates", "Values look like dates stored as text.", "dates")
            add("extract_date_parts", name, f"Extract year, month, day and weekday from '{name}'",
                "Models cannot use raw dates; calendar parts capture seasonality and trends.", "dates",
                params={"parts": ["year", "month", "day", "dayofweek"], "drop_original": True})
        if kind == "constant":
            add("drop_column", name, f"Drop '{name}' (single value)", "A column with one value carries no information.",
                "structure")
        if kind == "identifier":
            add("drop_column", name, f"Drop '{name}' (looks like an ID)",
                "Unique identifiers have no predictive value and can cause models to memorise rows.", "structure",
                important=True)

    for c in cols.values():
        name, kind, pct = c["name"], c["kind"], c["missing_pct"]
        if c["missing"] == 0 or kind in ("constant", "identifier", "datetime", "datetime_as_text"):
            continue
        if pct > 60:
            add("drop_column", name, f"Drop '{name}' ({pct}% missing)",
                "More than 60% of values are missing; filling them would mostly be guesswork.", "missing", important=True)
        elif kind in ("numeric", "numeric_as_text") or (kind == "boolean" and pd.api.types.is_numeric_dtype(df[name])):
            skewed = abs(c.get("skew", 0) or 0) > 1 or (c.get("outlier_pct", 0) or 0) > 5
            strat = "median" if skewed else "mean"
            why = "the column is skewed or has outliers, so the median is more robust" if skewed else "the distribution is roughly symmetric"
            add("impute", name, f"Fill {c['missing']} missing values in '{name}' with the {strat}",
                f"{pct}% missing; using the {strat} because {why}.", "missing",
                params={"strategy": strat, "add_indicator": pct > 10})
        else:
            if pct <= 20:
                add("impute", name, f"Fill {c['missing']} missing values in '{name}' with the most common value",
                    f"{pct}% missing in a categorical column; the mode keeps the distribution close to the original.",
                    "missing", params={"strategy": "mode"})
            else:
                add("impute", name, f"Fill {c['missing']} missing values in '{name}' with 'Unknown'",
                    f"{pct}% missing; an explicit 'Unknown' group preserves the fact that the value was absent.",
                    "missing", params={"strategy": "constant", "value": "Unknown"})

    for c in cols.values():
        if c["kind"] == "numeric" and not c.get("low_cardinality") and (c.get("outlier_pct") or 0) >= 1:
            pct = c["outlier_pct"]
            add("cap_outliers", c["name"], f"Cap outliers in '{c['name']}' ({c['outliers']} values, {pct}%)",
                f"Values beyond {c['lower_bound']:.4g} to {c['upper_bound']:.4g} (1.5 x IQR) are pulled back to the boundary. "
                + ("Many values qualify, so they may be genuine; this is off by default." if pct > 5 else ""),
                "outliers", important=True, default=pct <= 5, params={"method": "iqr", "k": 1.5})

    for c in [c for c in cols.values() if c["kind"] == "categorical" and 2 <= c["unique"] <= 50][:25]:
        method = "onehot" if c["unique"] <= 10 else "frequency"
        extra = "" if method == "frequency" else ""
        add("encode", c["name"], f"Convert '{c['name']}' to numbers ({c['unique']} categories)",
            "Optional. Models do this automatically while training, so only do it if you want a numeric copy of the data."
            + (" One-hot makes a yes/no column per category." if method == "onehot" else " With this many categories, frequency encoding keeps one column."),
            "encoding", default=False, params={"method": method})
        ops[-1]["meta"] = {"n_categories": c["unique"]}
    for c in [c for c in cols.values() if c["kind"] == "numeric" and not c.get("low_cardinality")][:25]:
        add("scale", c["name"], f"Scale '{c['name']}'", "Optional. Scaling is applied automatically for models that need it.",
            "scaling", default=False, params={"method": "standard"})

    for t in profile.get("target_candidates", [])[:1]:
        if t.get("imbalanced"):
            notes.append(f"'{t['column']}' looks imbalanced (smallest class {t['minority_pct']}%). Imbalance handling "
                         "(class weights, oversampling or SMOTE) is configured in the Train step so it never leaks into test data.")
    return {"operations": ops, "notes": notes}
