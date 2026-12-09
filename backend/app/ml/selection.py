"""Feature selection: several independent methods vote on which columns are worth keeping."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression

from ..tools.charts import COLORS, fig_json, style
from .preprocessing import build_preprocessor, classify_features, origin_of

warnings.filterwarnings("ignore")
LABELS = {"univariate": "Mutual information", "anova": "Statistical test (F)", "tree": "Random forest importance", "l1": "Lasso (L1 penalty)", "rfe": "Recursive elimination"}
DEFAULT = ["univariate", "anova", "tree", "l1", "rfe"]


def _norm(s: pd.Series) -> pd.Series:
    s = s.astype(float).fillna(0).clip(lower=0)
    return s / s.max() if s.max() > 0 else s


def select_features(df: pd.DataFrame, target: str, task: str, features: list[str], methods: list[str] | None = None, seed: int = 42) -> dict:
    methods = [m for m in (methods or DEFAULT) if m in LABELS]
    feats = [f for f in features if f in df.columns and f != target]
    d = df[feats + [target]].dropna(subset=[target])
    if len(d) > 20000:
        d = d.sample(20000, random_state=seed)
    d = d.reset_index(drop=True)
    if len(d) < 30:
        raise ValueError("Need at least 30 rows with a target value.")
    clf = task == "classification"
    y = pd.factorize(d[target].astype(str))[0] if clf else pd.to_numeric(d[target], errors="coerce").to_numpy(dtype=float)
    if clf and len(set(y)) < 2:
        raise ValueError("The target has only one category.")
    kinds = classify_features(d, feats)
    used = kinds["num"] + kinds["date"] + kinds["cat"]
    if len(used) < 2:
        raise ValueError("Choose at least two usable columns.")
    prep = build_preprocessor(kinds, "standard")
    Xt = np.asarray(prep.fit_transform(d[used]), dtype=float)
    origin = np.array([origin_of(n, kinds) for n in prep.get_feature_names_out()])

    def agg(vals, how="max"):
        s = pd.Series(vals, index=origin)
        return (s.groupby(level=0).max() if how == "max" else s.groupby(level=0).sum()).reindex(used)
    scores = {}
    if "univariate" in methods:
        mi = (mutual_info_classif if clf else mutual_info_regression)(Xt, y, random_state=seed)
        scores["univariate"] = _norm(agg(mi))
    if "anova" in methods:
        f = (f_classif if clf else f_regression)(Xt, y)[0]
        scores["anova"] = _norm(agg(np.nan_to_num(f)))
    if "tree" in methods:
        rf = (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=200, n_jobs=-1, random_state=seed, min_samples_leaf=2).fit(Xt, y)
        scores["tree"] = _norm(agg(rf.feature_importances_, "sum"))
    if "l1" in methods:
        if clf:
            m = LogisticRegression(penalty="l1", solver="liblinear" if len(set(y)) == 2 else "saga", C=0.2, max_iter=300).fit(Xt, y)
            coef = np.abs(m.coef_).max(axis=0)
        else:
            coef = np.abs(Lasso(alpha=0.05, max_iter=3000).fit(Xt, (y - y.mean()) / (y.std() or 1)).coef_)
        scores["l1"] = _norm(agg(coef))
    if "rfe" in methods:
        est = LogisticRegression(max_iter=300) if clf else LinearRegression()
        rfe = RFE(est, n_features_to_select=max(1, Xt.shape[1] // 2), step=max(1, Xt.shape[1] // 10)).fit(Xt, y)
        scores["rfe"] = _norm(agg(1.0 / rfe.ranking_))
    S = pd.DataFrame(scores)
    S["score"] = S.mean(axis=1)
    order = S["score"].rank(ascending=False)
    half = int(np.ceil(len(used) / 2))
    S["votes"] = sum((S[m].rank(ascending=False) <= half).astype(int) for m in scores)
    # unhelpful columns that no method can judge
    reasons = {}
    for c in used:
        s = d[c]
        top = s.value_counts(normalize=True, dropna=False)
        if s.nunique(dropna=True) <= 1 or (len(top) and top.iloc[0] > 0.98):
            reasons[c] = "almost constant: the same value in nearly every row"
    num = [c for c in kinds["num"] if c in d.columns]
    if len(num) >= 2:
        cm = d[num].apply(pd.to_numeric, errors="coerce").corr().abs()
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                if cm.loc[a, b] > 0.9 and a not in reasons and b not in reasons:
                    worse = a if S.loc[a, "score"] < S.loc[b, "score"] else b
                    other = b if worse == a else a
                    reasons[worse] = f"nearly duplicates '{other}' (correlation {cm.loc[a, b]:.2f})"
    need = int(np.ceil(len(scores) / 2))
    rows = []
    for c in S.sort_values("score", ascending=False).index:
        if c in reasons:
            status, why = "drop", reasons[c]
        elif S.loc[c, "votes"] >= need:
            status, why = "keep", f"{int(S.loc[c, 'votes'])} of {len(scores)} methods rank it in the top half"
        elif S.loc[c, "votes"] == need - 1 and need > 1:
            status, why = "maybe", "borderline: only some methods value it"
        else:
            status, why = "drop", "most methods find it adds little"
        rows.append({"feature": c, "score": round(float(S.loc[c, "score"]), 3), **{m: round(float(S.loc[c, m]), 3) for m in scores}, "votes": int(S.loc[c, "votes"]), "status": status, "why": why})
    keep = [r["feature"] for r in rows if r["status"] == "keep"]
    maybe = [r["feature"] for r in rows if r["status"] == "maybe"]
    drop = [r["feature"] for r in rows if r["status"] == "drop"]
    colmap = {"keep": COLORS[2], "maybe": "#d9a441", "drop": "#b9c4d0"}
    top = rows[:25][::-1]
    bar = go.Figure(go.Bar(x=[r["score"] for r in top], y=[r["feature"] for r in top], orientation="h", marker_color=[colmap[r["status"]] for r in top]))
    bar.update_xaxes(title="Average score across methods (1 = most useful)")
    cols = [r["feature"] for r in rows[:30]]
    hm = go.Figure(go.Heatmap(z=[[next(r for r in rows if r["feature"] == c)[m] for c in cols] for m in scores], x=cols, y=[LABELS[m] for m in scores], colorscale="Blues", zmin=0, zmax=1, colorbar={"title": "score"}))
    hm.update_xaxes(tickangle=-45)
    return {"rows": rows, "methods": [{"key": m, "label": LABELS[m]} for m in scores], "keep": keep, "maybe": maybe, "drop": drop, "n_rows_used": len(d),
            "summary": f"Of {len(used)} columns, {len(keep)} are worth keeping, {len(maybe)} are borderline and {len(drop)} add little or duplicate others.",
            "figures": {"scores": fig_json(style(bar, "How useful is each column?", max(320, 24 * len(top) + 120))), "methods": fig_json(style(hm, "What each method thinks", height=max(300, 55 * len(scores) + 220)))}}
