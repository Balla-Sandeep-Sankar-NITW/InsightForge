"""Exploratory analysis. Computes numbers and picks which charts are worth drawing; drawing is done by charts.py."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .charts import is_num


def _association(df: pd.DataFrame, target: str, task: str, feats: list[str]) -> list[dict]:
    d = df[feats + [target]].dropna(subset=[target])
    if len(d) > 5000:
        d = d.sample(5000, random_state=0)
    X, discrete = pd.DataFrame(index=d.index), []
    for f in feats:
        s = d[f]
        if is_num(s):
            X[f] = s.fillna(s.median()); discrete.append(False)
        else:
            X[f] = pd.factorize(s.astype(str))[0]; discrete.append(True)
    if X.shape[1] == 0:
        return []
    try:
        if task == "classification":
            y = pd.factorize(d[target].astype(str))[0]
            mi = mutual_info_classif(X, y, discrete_features=discrete, random_state=0)
        else:
            y = pd.to_numeric(d[target], errors="coerce").fillna(0)
            mi = mutual_info_regression(X, y, discrete_features=discrete, random_state=0)
    except Exception:
        return []
    return sorted([{"feature": f, "score": float(m)} for f, m in zip(X.columns, mi)], key=lambda r: -r["score"])


def run_eda(df: pd.DataFrame, profile: dict, target: str | None = None) -> dict:
    cols = {c["name"]: c for c in profile["column_profiles"]}
    usable = [c for c in df.columns if cols[c]["kind"] not in ("identifier", "constant", "text")]
    nums = [c for c in usable if is_num(df[c]) and cols[c]["kind"] in ("numeric", "boolean")]
    cats = [c for c in usable if cols[c]["kind"] in ("categorical", "boolean") and 1 < df[c].nunique() <= 30]
    task = None
    if target is None and profile.get("target_candidates"):
        t = profile["target_candidates"][0]
        target, task = t["column"], t["task"]
    elif target:
        task = "classification" if (cols[target]["kind"] in ("categorical", "boolean") or cols[target]["unique"] <= 10) else "regression"

    findings, out = [], {"target": {"column": target, "task": task} if target else None}
    # correlation
    ncols = [c for c in nums if df[c].nunique() > 2][:30]
    top_corr = []
    if len(ncols) >= 2:
        cm = df[ncols].corr()
        out["correlation"] = {"columns": ncols, "matrix": cm.round(3).values.tolist()}
        st = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack()
        for (a, b), v in st.reindex(st.abs().sort_values(ascending=False).index).head(10).items():
            top_corr.append({"a": a, "b": b, "r": round(float(v), 3)})
        for t in top_corr[:3]:
            if abs(t["r"]) >= 0.7:
                findings.append(f"'{t['a']}' and '{t['b']}' are strongly {'positively' if t['r'] > 0 else 'negatively'} correlated (r = {t['r']:.2f}).")
    out["top_correlations"] = top_corr
    # target analysis
    if target:
        feats = [c for c in usable if c != target][:40]
        assoc = _association(df, target, task, feats)
        out["associations"] = assoc[:15]
        if assoc:
            findings.append(f"The columns most related to '{target}' are " + ", ".join(f"'{a['feature']}'" for a in assoc[:3]) + ".")
        if task == "classification":
            vc = df[target].astype(str).value_counts()
            out["class_distribution"] = [{"label": k, "count": int(v), "pct": round(v / vc.sum() * 100, 1)} for k, v in vc.head(20).items()]
            if len(vc) > 1 and vc.min() / vc.sum() < 0.2:
                findings.append(f"Target '{target}' is imbalanced: the smallest class is {vc.min() / vc.sum() * 100:.1f}% of rows.")
    for c in nums:
        p = cols[c]
        if abs(p.get("skew", 0) or 0) > 1.5 and not p.get("low_cardinality"):
            findings.append(f"'{c}' is skewed (skew {p['skew']:.1f}); a log transform may help linear models.")
        if (p.get("outlier_pct") or 0) >= 5 and not p.get("low_cardinality"):
            findings.append(f"'{c}' has {p['outlier_pct']}% outliers by the IQR rule.")
    miss = [c for c in cols.values() if c["missing_pct"] >= 5]
    if miss:
        findings.append("Missing data is concentrated in " + ", ".join(f"'{m['name']}' ({m['missing_pct']}%)" for m in miss[:4]) + ".")
    out["findings"] = findings[:12]

    # chart plan (specs only)
    specs = []
    if target and task == "classification":
        specs.append({"type": "count", "x": target, "title": f"Class distribution of {target}"})
    elif target and task == "regression" and target in nums:
        specs.append({"type": "histogram", "x": target, "title": f"Distribution of {target}"})
    for c in [n for n in nums if n != target][:5]:
        specs.append({"type": "histogram", "x": c})
    # No correlation heatmap by default: it is dense and rarely the first thing anyone needs. It is still available on request ("show a correlation heatmap").
    if top_corr:
        t = top_corr[0]
        specs.append({"type": "scatter", "x": t["a"], "y": t["b"], "color": target if (target and task == "classification" and cols[target]["unique"] <= 8) else None})
    for c in [x for x in cats if x != target][:3]:
        specs.append({"type": "count", "x": c})
    if target and task == "classification":
        for c in [n for n in (out.get("associations") or []) if n["feature"] in nums][:2]:
            specs.append({"type": "box", "x": target, "y": c["feature"]})
    elif target and task == "regression" and out.get("associations"):
        for a in out["associations"][:2]:
            f = a["feature"]
            specs.append({"type": "scatter", "x": f, "y": target} if f in nums else {"type": "box", "x": f, "y": target})
    if len(nums) >= 3:
        spec = {"type": "pairplot", "columns": ([c["feature"] for c in out.get("associations", []) if c["feature"] in nums][:4] + ([target] if target in nums else []))[:5] or nums[:5]}
        if target and task == "classification" and cols[target]["unique"] <= 8:
            spec["color"] = target
        specs.append(spec)
    out["chart_specs"] = specs[:14]
    return out
