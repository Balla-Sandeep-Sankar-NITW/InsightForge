"""SHAP explanations, computed on demand and cached inside the model record."""
import numpy as np
import pandas as pd

from .preprocessing import origin_of

TREE = ("random_forest", "extra_trees", "decision_tree", "gradient_boosting", "xgboost", "lightgbm")
LINEAR = ("logistic_regression", "linear_regression", "ridge", "lasso", "elastic_net")


def _to_2d(vals, task):
    if isinstance(vals, list):
        vals = np.stack(vals, axis=-1)
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[..., 1] if vals.shape[-1] == 2 else np.abs(vals).mean(-1)
    return vals


def compute_shap(bundle: dict, algo: str, X_sample: pd.DataFrame, max_rows: int = 200) -> dict:
    import shap
    pipe, kinds, task = bundle["pipeline"], bundle["kinds"], bundle["task"]
    X = X_sample.head(max_rows)
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = np.asarray(prep.transform(X), dtype=float)
    names = list(prep.get_feature_names_out())
    bg = Xt[: min(50, len(Xt))]
    if algo in TREE:
        sv = shap.TreeExplainer(model).shap_values(Xt)
    elif algo in LINEAR:
        sv = shap.LinearExplainer(model, bg).shap_values(Xt)
    else:
        small = Xt[: min(40, len(Xt))]
        f = (lambda a: model.predict_proba(a)) if task == "classification" and hasattr(model, "predict_proba") else model.predict
        sv = shap.KernelExplainer(f, shap.kmeans(bg, min(10, len(bg))) if len(bg) > 10 else bg).shap_values(small, nsamples=100, silent=True)
        Xt = small
    sv = _to_2d(sv, task)
    n = min(len(sv), len(Xt))
    sv, Xt = sv[:n], Xt[:n]
    groups: dict[str, list[int]] = {}
    for i, nm in enumerate(names):
        groups.setdefault(origin_of(nm, kinds), []).append(i)
    agg = {g: sv[:, idx].sum(axis=1) for g, idx in groups.items()}
    items = sorted([{"feature": g, "mean_abs": float(np.abs(v).mean())} for g, v in agg.items()], key=lambda r: -r["mean_abs"])
    pts = []
    for it in items[:10]:
        g = it["feature"]
        col = Xt[:, groups[g][0]] if len(groups[g]) == 1 else sv[:, groups[g]].sum(axis=1)
        lo, hi = np.nanmin(col), np.nanmax(col)
        norm = ((col - lo) / (hi - lo)).tolist() if hi > lo else [0.5] * len(col)
        pts.append({"feature": g, "shap": agg[g].round(5).tolist(), "color": norm})
    return {"available": True, "rows_used": int(n), "importance": items, "points": pts}
