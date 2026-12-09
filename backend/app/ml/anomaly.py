"""Anomaly (outlier) detection across several columns at once."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from ..tools.charts import COLORS, fig_json, style
from .preprocessing import build_preprocessor, classify_features

warnings.filterwarnings("ignore")
METHODS = {"isolation_forest": ("Isolation Forest", "Fast and robust. Isolates rows that are easy to separate from the rest."),
           "lof": ("Local Outlier Factor", "Finds rows that are unusual compared with their immediate neighbours. Good for clusters of different density."),
           "elliptic": ("Robust covariance", "Flags rows far from the centre of the data, assuming roughly bell-shaped columns.")}


def score_frame(df, features, method="isolation_forest", contamination=0.02, seed=42):
    kinds = classify_features(df, features)
    used = kinds["num"] + kinds["date"] + kinds["cat"]
    if not used:
        raise ValueError("Choose at least one usable column.")
    prep = build_preprocessor(kinds, "robust")
    X = np.asarray(prep.fit_transform(df[used]), dtype=float)
    c = float(min(max(contamination, 0.001), 0.3))
    if method == "isolation_forest":
        m = IsolationForest(n_estimators=300, contamination=c, random_state=seed, n_jobs=-1).fit(X)
        score = -m.decision_function(X)
    elif method == "lof":
        if len(X) > 30000:
            raise ValueError("Local Outlier Factor is limited to 30,000 rows. Use Isolation Forest.")
        m = LocalOutlierFactor(n_neighbors=min(20, len(X) - 1), contamination=c, n_jobs=-1).fit(X)
        score = -m.negative_outlier_factor_
    else:
        from sklearn.covariance import EllipticEnvelope
        m = EllipticEnvelope(contamination=c, random_state=seed, support_fraction=0.9).fit(X)
        score = m.mahalanobis(X)
    thr = float(np.quantile(score, 1 - c))
    return X, score, thr, kinds, used


def detect(df: pd.DataFrame, features: list[str], method="isolation_forest", contamination=0.02, seed=42) -> dict:
    feats = [f for f in features if f in df.columns]
    if len(df) < 20:
        raise ValueError("Need at least 20 rows.")
    X, score, thr, kinds, used = score_frame(df, feats, method, contamination, seed)
    flag = score >= thr
    idx = np.where(flag)[0]
    num = [c for c in kinds["num"] if c in df.columns]
    reasons = {}
    if num:
        N = df[num].apply(pd.to_numeric, errors="coerce")
        med = N.median(); mad = (N - med).abs().median().replace(0, np.nan)
        Z = ((N - med).abs() / (1.4826 * mad)).fillna(0)
    top_idx = idx[np.argsort(-score[idx])][:50]
    rows = []
    why_count = {}
    for i in top_idx:
        why = []
        if num:
            zs = Z.iloc[i].sort_values(ascending=False)
            why = [f"{c} = {N.iloc[i][c]:.4g} ({'high' if N.iloc[i][c] > med[c] else 'low'}, {zs[c]:.1f}× the typical spread)" for c in zs.index[:3] if zs[c] > 2.5]
            for c in zs.index[:1]:
                if zs[c] > 2.5:
                    why_count[c] = why_count.get(c, 0) + 1
        rows.append({"row": int(i) + 1, "anomaly_score": round(float(score[i]), 4), "why": "; ".join(why) or "unusual combination of values", **{c: (None if pd.isna(df.iloc[i][c]) else (float(df.iloc[i][c]) if pd.api.types.is_numeric_dtype(df[c]) else str(df.iloc[i][c]))) for c in feats[:6]}})
    hist = go.Figure(go.Histogram(x=score.tolist(), nbinsx=50, marker_color=COLORS[0]))
    hist.add_vline(x=thr, line={"color": COLORS[1], "dash": "dash"}, annotation_text="cut-off", annotation_position="top right")
    hist.update_xaxes(title="Anomaly score (higher = more unusual)"); hist.update_yaxes(title="Rows")
    emb = PCA(2, random_state=seed).fit_transform(X)
    take = np.arange(len(emb)) if len(emb) <= 5000 else np.random.default_rng(seed).choice(len(emb), 5000, replace=False)
    take = np.union1d(take, idx[:1500])
    sc = go.Figure([go.Scatter(x=emb[~flag][np.isin(np.where(~flag)[0], take)][:, 0].tolist(), y=emb[~flag][np.isin(np.where(~flag)[0], take)][:, 1].tolist(), mode="markers", name="normal", marker={"size": 4, "opacity": .45, "color": "#9aa5b1"}),
                    go.Scatter(x=emb[flag][:, 0].tolist(), y=emb[flag][:, 1].tolist(), mode="markers", name="anomaly", marker={"size": 7, "color": COLORS[1], "line": {"width": 1, "color": "white"}})])
    sc.update_xaxes(title="Component 1"); sc.update_yaxes(title="Component 2")
    figs = {"scores": fig_json(style(hist, "Where do we draw the line?", 340)), "map": fig_json(style(sc, "Anomalies on a 2D map of your data", 460))}
    if why_count:
        wc = sorted(why_count.items(), key=lambda x: -x[1])[:10][::-1]
        wb = go.Figure(go.Bar(x=[v for _, v in wc], y=[k for k, _ in wc], orientation="h", marker_color=COLORS[1]))
        wb.update_xaxes(title="Anomalies where this column is the main reason")
        figs["reasons"] = fig_json(style(wb, "What makes rows unusual?", max(260, 30 * len(wc) + 120)))
    return {"method": METHODS[method][0], "n_rows": len(df), "n_anomalies": int(flag.sum()), "share": float(flag.mean()), "threshold": thr, "rows": rows,
            "columns": ["row", "anomaly_score", "why"] + feats[:6], "figures": figs,
            "summary": f"{int(flag.sum()):,} of {len(df):,} rows ({flag.mean() * 100:.1f}%) look unusual. The most extreme is row {int(top_idx[0]) + 1}." if len(top_idx) else "No anomalies at this sensitivity."}


def apply(df, features, method, contamination, mode="flag", seed=42):
    X, score, thr, kinds, used = score_frame(df, [f for f in features if f in df.columns], method, contamination, seed)
    flag = score >= thr
    if mode == "remove":
        return df[~flag].reset_index(drop=True), f"Removed {int(flag.sum())} anomalous rows ({METHODS[method][0]})"
    out = df.copy()
    out["is_anomaly"] = flag.astype(int)
    out["anomaly_score"] = np.round(score, 5)
    return out, f"Added 'is_anomaly' and 'anomaly_score' columns; {int(flag.sum())} rows flagged ({METHODS[method][0]})"
