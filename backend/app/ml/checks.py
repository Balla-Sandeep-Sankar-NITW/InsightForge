"""Deeper checks on a trained model: decision threshold, calibration, lift and partial dependence.
They are recomputed on the same hold-out rows the model was scored on (same seed, same split)."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from ..tools.charts import COLORS, fig_json, style
from .evaluation import prepare_xy

warnings.filterwarnings("ignore")


def holdout(model: dict, bundle: dict, df: pd.DataFrame):
    X, y = prepare_xy(df, bundle)
    cfg = model["config"]
    task = model["task"]
    strat = None
    if task == "classification":
        counts = np.bincount(y)
        keep = np.isin(y, np.where(counts >= 2)[0])
        X, y = X[keep].reset_index(drop=True), y[keep]
        strat = y if np.bincount(y).min() >= 2 else None
    _, Xte, _, yte = train_test_split(X, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=strat)
    return Xte.reset_index(drop=True), yte


def _tbl(title, df, d=4):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(d)
    return {"title": title, "columns": list(df.columns), "rows": df.astype(object).where(df.notna(), None).values.tolist()}


def threshold(model, bundle, df) -> dict:
    classes = bundle["classes"]
    if model["task"] != "classification" or len(classes) != 2:
        raise ValueError("Threshold tuning applies to models that predict one of two categories.")
    Xte, yte = holdout(model, bundle, df)
    p = bundle["pipeline"].predict_proba(Xte)[:, 1]
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        pred = p >= t
        tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum()); fn = int(((pred == 0) & (yte == 1)).sum()); tn = int(((pred == 0) & (yte == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else 0.0
        rows.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / len(yte), "true_pos": tp, "false_pos": fp, "false_neg": fn, "true_neg": tn})
    T = pd.DataFrame(rows)
    best = T.loc[T["f1"].idxmax()]
    fig = go.Figure([go.Scatter(x=T.threshold.tolist(), y=T[m].tolist(), mode="lines+markers", name=n, line={"color": c}) for m, n, c in (("precision", "Precision", COLORS[0]), ("recall", "Recall", COLORS[1]), ("f1", "F1 score", COLORS[2]), ("accuracy", "Accuracy", "#9aa5b1"))])
    fig.add_vline(x=float(best.threshold), line={"dash": "dash", "color": COLORS[2]}, annotation_text="best F1", annotation_position="top")
    fig.update_xaxes(title=f"Cut-off: predict '{classes[1]}' when its probability is at least this"); fig.update_yaxes(title="Score", range=[0, 1.02])
    return {"title": "Choosing the decision cut-off", "classes": classes, "positive": classes[1], "best_threshold": float(best.threshold),
            "summary": f"The default cut-off of 0.50 is not always best. For this model, {best.threshold:.2f} gives the highest F1 ({best.f1:.2f}): it finds {best.recall * 100:.0f}% of real '{classes[1]}' cases with {best.precision * 100:.0f}% of its alerts being right. Lower the cut-off to catch more cases (at the cost of more false alarms); raise it to be more certain.",
            "tables": [_tbl("Every cut-off", T)], "figures": [{"title": "Precision, recall and F1 as the cut-off moves", "figure": fig_json(style(fig, "", 420))}],
            "curve": {"thresholds": T.threshold.tolist()}}


def calibration(model, bundle, df) -> dict:
    if model["task"] != "classification":
        raise ValueError("Calibration applies to classification models.")
    from sklearn.calibration import calibration_curve
    classes = bundle["classes"]
    Xte, yte = holdout(model, bundle, df)
    proba = bundle["pipeline"].predict_proba(Xte)
    if len(classes) == 2:
        conf, hit = proba[:, 1], (yte == 1).astype(int)
        label = f"probability of '{classes[1]}'"
    else:
        conf, hit = proba.max(1), (proba.argmax(1) == yte).astype(int)
        label = "confidence in the predicted category"
    frac, mean = calibration_curve(hit, conf, n_bins=10, strategy="quantile")
    brier = float(brier_score_loss(hit, conf))
    ece = float(np.mean(np.abs(frac - mean)))
    fig = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#9aa5b1"}, name="perfectly calibrated"),
                     go.Scatter(x=mean.tolist(), y=frac.tolist(), mode="lines+markers", line={"color": COLORS[0]}, name="this model")])
    fig.update_xaxes(title=f"What the model says ({label})", range=[0, 1]); fig.update_yaxes(title="How often it is actually right", range=[0, 1])
    verdict = "well calibrated: when it says 80%, it is right about 80% of the time." if ece < 0.05 else "reasonably calibrated." if ece < 0.1 else "poorly calibrated: its probabilities should not be read as literal chances. Rank by them, but do not quote them."
    return {"title": "Can you trust the probabilities?", "summary": f"The model is {verdict} (average gap {ece * 100:.1f} points, Brier score {brier:.3f}; lower is better.)",
            "tables": [_tbl("Reliability by group of predictions", pd.DataFrame({"model_says": mean, "actually_right": frac, "gap": frac - mean}))], "figures": [{"title": "Reliability diagram: points on the dashed line mean honest probabilities", "figure": fig_json(style(fig, "", 420))}]}


def lift(model, bundle, df) -> dict:
    classes = bundle["classes"]
    if model["task"] != "classification" or len(classes) != 2:
        raise ValueError("Lift and gain charts apply to models that predict one of two categories.")
    Xte, yte = holdout(model, bundle, df)
    p = bundle["pipeline"].predict_proba(Xte)[:, 1]
    o = np.argsort(-p)
    y = (yte[o] == 1).astype(int)
    base = y.mean()
    n = len(y)
    edges = np.linspace(0, n, 11).astype(int)
    rows, cum = [], 0
    for i in range(10):
        seg = y[edges[i]:edges[i + 1]]
        cum += seg.sum()
        rows.append({"decile": i + 1, "rows": len(seg), "actual_positive": int(seg.sum()), "rate": float(seg.mean()), "lift": float(seg.mean() / base) if base else np.nan, "cumulative_gain_%": float(cum / y.sum() * 100) if y.sum() else np.nan})
    T = pd.DataFrame(rows)
    gain = go.Figure([go.Scatter(x=[0] + (T.decile * 10).tolist(), y=[0] + T["cumulative_gain_%"].tolist(), mode="lines+markers", name="this model", line={"color": COLORS[0]}),
                      go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="random order", line={"dash": "dash", "color": "#9aa5b1"})])
    gain.update_xaxes(title="% of rows contacted (highest probability first)"); gain.update_yaxes(title=f"% of all '{classes[1]}' cases found")
    lf = go.Figure(go.Bar(x=T.decile.tolist(), y=T.lift.tolist(), marker_color=COLORS[0]))
    lf.add_hline(y=1, line={"dash": "dash", "color": COLORS[1]}); lf.update_xaxes(title="Decile (1 = rows the model is most sure about)", dtick=1); lf.update_yaxes(title="Times better than random")
    top = T.iloc[0]; top3 = T["cumulative_gain_%"].iloc[2]
    return {"title": "How much better than guessing?", "summary": f"The top 10% of rows by predicted probability contain {top.lift:.1f}× more '{classes[1]}' cases than average. Contacting just the top 30% would reach {top3:.0f}% of all of them.",
            "tables": [_tbl("By decile", T)], "figures": [{"title": "Cumulative gains", "figure": fig_json(style(gain, "", 400))}, {"title": "Lift by decile", "figure": fig_json(style(lf, "", 340))}]}


def pdp(model, bundle, df, features=None, top=4) -> dict:
    task, classes = model["task"], bundle["classes"]
    if task == "clustering":
        raise ValueError("Partial dependence applies to prediction models.")
    Xte, _ = holdout(model, bundle, df)
    sample = Xte.sample(min(len(Xte), 300), random_state=0).reset_index(drop=True)
    imp = model["metrics"].get("importance") or model["metrics"].get("native_importance") or []
    feats = [f for f in (features or [i["feature"] for i in imp]) if f in sample.columns][:top] or list(sample.columns[:top])
    pipe = bundle["pipeline"]
    kinds = bundle["kinds"]
    cls_idx = 1 if len(classes) == 2 else None
    figs, tabs = [], []
    for f in feats:
        s = Xte[f]
        numeric = f in kinds["num"]
        grid = list(np.unique(np.nanquantile(pd.to_numeric(s, errors="coerce"), np.linspace(0.02, 0.98, 18)))) if numeric else s.dropna().astype(str).value_counts().index[:10].tolist()
        means = []
        for g in grid:
            Z = sample.copy(); Z[f] = g
            pr = pipe.predict_proba(Z) if task == "classification" else pipe.predict(Z)
            means.append(pr.mean(axis=0) if task == "classification" else pr.mean())
        fig = go.Figure()
        if task == "classification":
            M = np.array(means)
            for k in ([1] if cls_idx else range(min(len(classes), 5))):
                fig.add_trace(go.Scatter(x=grid, y=M[:, k].tolist(), mode="lines+markers" if numeric else "lines+markers", name=str(classes[k]), line={"color": COLORS[k % len(COLORS)]}))
            fig.update_yaxes(title=f"Average chance of '{classes[1]}'" if cls_idx else "Average predicted probability")
        else:
            fig.add_trace(go.Scatter(x=grid, y=means, mode="lines+markers", line={"color": COLORS[0]}, name="prediction")); fig.update_yaxes(title=f"Average predicted {bundle['target']}")
        fig.update_xaxes(title=f)
        if not numeric:
            fig.update_xaxes(type="category")
        figs.append({"title": f"Effect of {f}", "figure": fig_json(style(fig, "", 340))})
        tabs.append(f"{f}: " + (f"{'rises' if means[-1][cls_idx] > means[0][cls_idx] else 'falls'} overall" if (task == 'classification' and cls_idx and numeric) else ("varies by category" if not numeric else "see chart")))
    return {"title": "What happens when one column changes?", "summary": "Each chart shows the model's average prediction as one column is moved across its range while everything else stays as it is. Steep lines mean the column strongly drives the prediction.", "tables": [], "figures": figs, "features": feats}


KINDS = {"threshold": threshold, "calibration": calibration, "lift": lift, "pdp": pdp}


def predict_frame(bundle: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Score a new table with a trained pipeline. Returns the table with prediction columns and a list of warnings."""
    feats = bundle["all_features"]
    missing = [c for c in feats if c not in df.columns]
    if len(missing) == len(feats):
        raise ValueError(f"None of the model's input columns were found. It needs: {', '.join(feats[:12])}.")
    warn = [f"Missing columns treated as empty: {', '.join(missing)}"] if missing else []
    X = df.copy()
    for c in missing:
        X[c] = np.nan
    pipe, task = bundle["pipeline"], bundle["task"]
    out = df.copy()
    if task == "classification":
        pr = pipe.predict_proba(X[feats])
        out["prediction"] = [bundle["classes"][i] for i in pr.argmax(1)]
        out["confidence"] = pr.max(1).round(4)
        if len(bundle["classes"]) <= 6:
            for i, c in enumerate(bundle["classes"]):
                out[f"probability_{c}"] = pr[:, i].round(4)
    elif task == "regression":
        out["prediction"] = pipe.predict(X[feats])
    else:
        out["cluster"] = pipe.predict(X[feats])
    return out, warn
