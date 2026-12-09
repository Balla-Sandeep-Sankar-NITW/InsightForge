"""Plotly figures for model evaluation. Built in Python from stored numbers."""
import numpy as np
import plotly.graph_objects as go

from ..tools.charts import COLORS, DIV, SEQ, fig_json, style


def loss_curve(m: dict) -> dict | None:
    h = m.get("history")
    if not h or not h.get("epoch"):
        return None
    fig = go.Figure()
    ep = h["epoch"]
    fig.add_trace(go.Scatter(x=ep, y=h["train_loss"], name="Train loss", mode="lines", line={"color": COLORS[0]}))
    if any(v is not None for v in h["val_loss"]):
        fig.add_trace(go.Scatter(x=ep, y=h["val_loss"], name="Validation loss", mode="lines", line={"color": COLORS[1]}))
    if any(v is not None for v in h.get("val_score", [])):
        fig.add_trace(go.Scatter(x=ep, y=h["val_score"], name=f"Validation {h['score_name']}", mode="lines",
                                 line={"color": COLORS[2], "dash": "dot"}, yaxis="y2"))
        fig.update_layout(yaxis2={"overlaying": "y", "side": "right", "title": h["score_name"], "showgrid": False})
    fig.update_xaxes(title="Epoch / iteration"); fig.update_yaxes(title="Loss")
    return fig_json(style(fig, "Training curves"))


def confusion(m: dict) -> dict | None:
    c = (m.get("curves") or {}).get("confusion")
    if not c:
        return None
    z = np.array(c["matrix"])
    pct = z / np.maximum(z.sum(axis=1, keepdims=True), 1)
    fig = go.Figure(go.Heatmap(z=pct.round(3).tolist(), x=c["labels"], y=c["labels"], colorscale=SEQ, zmin=0, zmax=1,
                               text=[[f"{v}" for v in row] for row in z.tolist()], texttemplate="%{text}", showscale=False))
    fig.update_xaxes(title="Predicted", type="category"); fig.update_yaxes(title="Actual", autorange="reversed", type="category")
    return fig_json(style(fig, "Confusion matrix (counts, shaded by row share)", height=380))


def roc(m: dict) -> dict | None:
    rows = (m.get("curves") or {}).get("roc") or []
    if not rows:
        return None
    fig = go.Figure([go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{r['class']} (AUC {r['auc']:.2f})") for r in rows])
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#9AA1AD"}, name="Chance"))
    fig.update_xaxes(title="False positive rate"); fig.update_yaxes(title="True positive rate")
    return fig_json(style(fig, "ROC curve"))


def pr(m: dict) -> dict | None:
    rows = (m.get("curves") or {}).get("pr") or []
    if not rows:
        return None
    fig = go.Figure([go.Scatter(x=r["recall"], y=r["precision"], mode="lines", name=str(r["class"])) for r in rows])
    fig.update_xaxes(title="Recall"); fig.update_yaxes(title="Precision")
    return fig_json(style(fig, "Precision-recall curve"))


def residuals(m: dict) -> dict | None:
    c = (m.get("curves") or {})
    if "actual" not in c:
        return None
    a, p, r = np.array(c["actual"]), np.array(c["predicted"]), np.array(c["residuals"])
    fig = go.Figure(go.Scatter(x=p.tolist(), y=r.tolist(), mode="markers", marker={"size": 5, "opacity": .6, "color": COLORS[0]}))
    fig.add_hline(y=0, line={"color": COLORS[1], "dash": "dash"})
    fig.update_xaxes(title="Predicted"); fig.update_yaxes(title="Residual (actual - predicted)")
    return fig_json(style(fig, "Residuals"))


def actual_vs_predicted(m: dict) -> dict | None:
    c = (m.get("curves") or {})
    if "actual" not in c:
        return None
    a, p = np.array(c["actual"]), np.array(c["predicted"])
    lo, hi = float(min(a.min(), p.min())), float(max(a.max(), p.max()))
    fig = go.Figure(go.Scatter(x=a.tolist(), y=p.tolist(), mode="markers", marker={"size": 5, "opacity": .6, "color": COLORS[0]}))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={"dash": "dash", "color": COLORS[1]}, name="Perfect"))
    fig.update_xaxes(title="Actual"); fig.update_yaxes(title="Predicted"); fig.update_layout(showlegend=False)
    return fig_json(style(fig, "Actual vs predicted"))


def importance(m: dict) -> dict | None:
    rows = m.get("importance") or []
    title = "How much each column matters (score drop when it is scrambled)"
    if not rows or max(r["importance"] for r in rows) <= 0:
        rows, title = m.get("native_importance") or [], "How much each column matters to the model"
    if not rows:
        return None
    rows = rows[:15][::-1]
    fig = go.Figure(go.Bar(x=[r["importance"] for r in rows], y=[r["feature"] for r in rows], orientation="h", marker_color=COLORS[0],
                           error_x={"type": "data", "array": [r.get("std", 0) or 0 for r in rows], "color": "#9AA1AD"} if "std" in rows[0] else None))
    fig.update_xaxes(title="Importance")
    return fig_json(style(fig, title, height=max(300, 24 * len(rows) + 120)))


def learning_curve(lc: dict) -> dict:
    sizes = lc["sizes"]
    fig = go.Figure()
    for key, name, col in (("train", "Training score", COLORS[0]), ("val", "Cross-validation score", COLORS[1])):
        mean, std = np.array(lc[f"{key}_mean"]), np.array(lc[f"{key}_std"])
        fig.add_trace(go.Scatter(x=sizes + sizes[::-1], y=(mean + std).tolist() + (mean - std).tolist()[::-1], fill="toself",
                                 fillcolor="rgba(120,140,160,0.15)", line={"width": 0}, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=sizes, y=mean.tolist(), mode="lines+markers", name=name, line={"color": col}))
    fig.update_xaxes(title="Training rows"); fig.update_yaxes(title=lc.get("scoring", "score"))
    return fig_json(style(fig, "Learning curve"))


def cluster_scatter(m: dict) -> dict | None:
    c = m.get("cluster")
    if not c:
        return None
    p = c["projection"]
    x, y, lab = np.array(p["x"]), np.array(p["y"]), np.array(p["label"])
    fig = go.Figure([go.Scatter(x=x[lab == k].tolist(), y=y[lab == k].tolist(), mode="markers", name=("Noise" if k == -1 else f"Cluster {k}"),
                                marker={"size": 6, "opacity": .75}) for k in sorted(set(lab.tolist()))])
    ev = c.get("explained_variance") or [0, 0]
    fig.update_xaxes(title=f"PC1 ({ev[0] * 100:.0f}% of variance)"); fig.update_yaxes(title=f"PC2 ({ev[1] * 100:.0f}%)")
    return fig_json(style(fig, "Clusters projected to 2 dimensions (PCA)", height=420))


def cluster_sizes(m: dict) -> dict | None:
    c = m.get("cluster")
    if not c:
        return None
    s = c["sizes"]
    fig = go.Figure(go.Bar(x=[("Noise" if k == "-1" else f"Cluster {k}") for k in s], y=list(s.values()), marker_color=COLORS[0]))
    fig.update_yaxes(title="Rows"); fig.update_layout(showlegend=False)
    return fig_json(style(fig, "Cluster sizes"))


def cluster_sweep(m: dict) -> dict | None:
    sw = (m.get("cluster") or {}).get("sweep")
    if not sw:
        return None
    fig = go.Figure(go.Scatter(x=[r["k"] for r in sw], y=[r["silhouette"] for r in sw], mode="lines+markers", line={"color": COLORS[0]}))
    fig.update_xaxes(title="Number of clusters (k)", dtick=1); fig.update_yaxes(title="Silhouette")
    return fig_json(style(fig, "Choosing the number of clusters"))


def comparison(rows: list[dict], metric: str) -> dict | None:
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: r["test"].get(metric) if r["test"].get(metric) is not None else -1e9)
    names = [r["name"] for r in rows]
    fig = go.Figure([
        go.Bar(y=names, x=[r["train"].get(metric) for r in rows], orientation="h", name="Train", marker_color="#C6CCD5"),
        go.Bar(y=names, x=[r["test"].get(metric) for r in rows], orientation="h", name="Test", marker_color=COLORS[0])])
    fig.update_layout(barmode="group"); fig.update_xaxes(title=metric)
    return fig_json(style(fig, f"Train vs test {metric}", height=max(300, 42 * len(rows) + 120)))


def shap_bar(items: list[dict]) -> dict:
    rows = items[:15][::-1]
    fig = go.Figure(go.Bar(x=[r["mean_abs"] for r in rows], y=[r["feature"] for r in rows], orientation="h", marker_color=COLORS[0]))
    fig.update_xaxes(title="Average impact on the prediction")
    return fig_json(style(fig, "Average impact of each column on predictions", height=max(300, 24 * len(rows) + 120)))


def shap_beeswarm(points: list[dict]) -> dict:
    fig = go.Figure()
    for i, p in enumerate(points[:10][::-1]):
        fig.add_trace(go.Scatter(x=p["shap"], y=[p["feature"]] * len(p["shap"]), mode="markers", showlegend=False,
                                 marker={"size": 5, "opacity": .7, "color": p["color"], "colorscale": DIV, "cmin": 0, "cmax": 1,
                                         "colorbar": {"title": "Feature value", "tickvals": [0, 1], "ticktext": ["low", "high"]} if i == 0 else None,
                                         "showscale": i == 0}))
    fig.update_xaxes(title="Impact on the prediction")
    return fig_json(style(fig, "Impact of each column, row by row", height=max(320, 40 * min(len(points), 10) + 120)))


def model_plots(m: dict) -> dict:
    out = {}
    for name, fn in (("loss", loss_curve), ("confusion", confusion), ("roc", roc), ("pr", pr), ("residuals", residuals),
                     ("actual_vs_predicted", actual_vs_predicted), ("importance", importance),
                     ("cluster_scatter", cluster_scatter), ("cluster_sizes", cluster_sizes), ("cluster_sweep", cluster_sweep)):
        f = fn(m)
        if f:
            out[name] = f
    return out
