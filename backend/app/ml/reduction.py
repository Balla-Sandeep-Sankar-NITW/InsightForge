"""Dimensionality reduction: PCA, Kernel PCA, Truncated SVD, ICA, Factor Analysis, LDA, t-SNE, UMAP, Isomap.
Everything is computed here in Python; the browser only draws the figures."""
import importlib.util
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, KernelPCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import Isomap, TSNE, trustworthiness

from ..tools.charts import COLORS, DIV, SEQ, fig_json, style
from .preprocessing import build_preprocessor, classify_features, origin_of

warnings.filterwarnings("ignore")
PALETTE = COLORS + ["#B0753C", "#3F8FB5", "#8A5CC2", "#4FA06B", "#D1708E", "#7A869A"]
UMAP_OK = importlib.util.find_spec("umap") is not None


def P(name, type_, default, label=None, **kw):
    return {"name": name, "type": type_, "default": default, "label": label or name.replace("_", " ").capitalize(), **kw}


METHODS = {
    "pca": {"label": "PCA", "family": "Linear", "desc": "Finds the directions along which your data varies most. The standard first choice: fast, and every component can be interpreted.", "params": [], "max_rows": 100000, "supervised": False},
    "svd": {"label": "Truncated SVD", "family": "Linear", "desc": "Like PCA but without centring the data. Handy for sparse or count-like data.", "params": [], "max_rows": 100000, "supervised": False},
    "kernel_pca": {"label": "Kernel PCA", "family": "Non-linear", "desc": "PCA that can follow curved structure by comparing rows with a kernel.", "params": [P("kernel", "choice", "rbf", choices=["rbf", "poly", "cosine", "sigmoid"])], "max_rows": 4000, "supervised": False},
    "ica": {"label": "ICA", "family": "Linear", "desc": "Separates the data into statistically independent signals.", "params": [], "max_rows": 100000, "supervised": False},
    "factor": {"label": "Factor analysis", "family": "Linear", "desc": "Explains many columns through a few hidden factors, common in surveys.", "params": [], "max_rows": 100000, "supervised": False},
    "lda": {"label": "LDA (supervised)", "family": "Supervised", "desc": "Finds directions that best separate the categories of a target column.", "params": [], "max_rows": 100000, "supervised": True},
    "tsne": {"label": "t-SNE", "family": "Non-linear", "desc": "A map that keeps similar rows close together. Best for seeing clusters; distances between clusters are not meaningful.", "params": [P("perplexity", "float", 30.0, min=5, max=100, help="Roughly how many neighbours each row considers")], "max_rows": 5000, "supervised": False},
    "umap": {"label": "UMAP", "family": "Non-linear", "desc": "Like t-SNE, but faster and better at keeping the overall structure.", "params": [P("n_neighbors", "int", 15, min=2, max=200), P("min_dist", "float", 0.1, min=0.0, max=0.99)], "max_rows": 30000, "supervised": False, "needs": "umap"},
    "isomap": {"label": "Isomap", "family": "Non-linear", "desc": "Preserves distances measured along the data's own surface.", "params": [P("n_neighbors", "int", 8, min=2, max=60)], "max_rows": 4000, "supervised": False},
}
PREFIX = {"pca": "PC", "svd": "SVD", "kernel_pca": "KPC", "ica": "IC", "factor": "Factor", "lda": "LD", "tsne": "tSNE", "umap": "UMAP", "isomap": "Iso"}


def catalogue() -> list[dict]:
    return [{"key": k, **{kk: vv for kk, vv in v.items() if kk != "needs"}, "available": (k != "umap" or UMAP_OK)} for k, v in METHODS.items()]


def _prepare(df, features, scaling="standard"):
    kinds = classify_features(df, features)
    used = kinds["num"] + kinds["date"] + kinds["cat"]
    if len(used) < 2:
        raise ValueError("Choose at least two usable columns (numbers or categories).")
    prep = build_preprocessor(kinds, scaling)
    X = prep.fit_transform(df[used])
    names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    return np.asarray(X, dtype=float), names, kinds, prep


def _make(method, nc, params, seed, n_samples):
    if method == "pca":
        return PCA(n_components=nc, random_state=seed)
    if method == "svd":
        return TruncatedSVD(n_components=nc, random_state=seed)
    if method == "kernel_pca":
        return KernelPCA(n_components=nc, kernel=params.get("kernel", "rbf"), random_state=seed, n_jobs=-1)
    if method == "ica":
        return FastICA(n_components=nc, random_state=seed, max_iter=500, whiten="unit-variance")
    if method == "factor":
        return FactorAnalysis(n_components=nc, random_state=seed)
    if method == "lda":
        return LinearDiscriminantAnalysis(n_components=nc)
    if method == "tsne":
        return TSNE(n_components=min(nc, 3), perplexity=min(float(params.get("perplexity", 30)), max(5, (n_samples - 1) / 3)), random_state=seed, init="pca", n_jobs=-1)
    if method == "umap":
        import umap
        return umap.UMAP(n_components=nc, n_neighbors=int(params.get("n_neighbors", 15)), min_dist=float(params.get("min_dist", 0.1)), random_state=seed)
    if method == "isomap":
        return Isomap(n_components=nc, n_neighbors=int(params.get("n_neighbors", 8)), n_jobs=-1)
    raise ValueError(f"Unknown method '{method}'.")


def run_reduction(df: pd.DataFrame, features: list[str], method: str, n_components: int = 2, color: str | None = None,
                  target: str | None = None, params: dict | None = None, seed: int = 42) -> dict:
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'.")
    if method == "umap" and not UMAP_OK:
        raise ValueError("UMAP is not installed on this machine. Run: pip install umap-learn")
    params = params or {}
    spec = METHODS[method]
    feats = [f for f in features if f in df.columns and f != target]
    d = df[feats + [c for c in {color, target} if c and c in df.columns and c not in feats]].copy()
    if method == "lda":
        if not target or target not in df.columns:
            raise ValueError("LDA needs a target column with categories.")
        d = d.dropna(subset=[target])
    if len(d) > spec["max_rows"]:
        d = d.sample(spec["max_rows"], random_state=seed)
    d = d.reset_index(drop=True)
    if len(d) < 10:
        raise ValueError("Need at least 10 rows.")
    X, names, kinds, prep = _prepare(d, feats)
    nf = X.shape[1]
    nc = int(max(2, min(n_components, 10, nf)))
    notes, stats = [], {}
    y = None
    if method == "lda":
        y = pd.factorize(d[target].astype(str))[0]
        nc = int(min(nc, len(set(y)) - 1, nf))
        if nc < 1:
            raise ValueError("LDA needs a target with at least two categories.")
    model = _make(method, nc, params, seed, len(X))
    emb = model.fit_transform(X, y) if method == "lda" else model.fit_transform(X)
    emb = np.asarray(emb)
    nc = emb.shape[1]
    # ---- variance explained
    evr = None
    if method == "pca":
        full = PCA(n_components=min(nf, 40), random_state=seed).fit(X)
        evr = full.explained_variance_ratio_
        cum = np.cumsum(evr)
        stats["components_for_variance"] = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.8, 0.9, 0.95, 0.99) if cum[-1] >= t}
        stats["reconstruction_error"] = float(np.mean((X - model.inverse_transform(emb)) ** 2))
    elif method in ("svd", "lda") and hasattr(model, "explained_variance_ratio_"):
        evr = model.explained_variance_ratio_
    elif method in ("ica", "factor", "kernel_pca", "isomap"):
        v = emb.var(axis=0)
        evr = v / v.sum() if v.sum() else None
        notes.append("Shares shown are relative to the components kept, not to the original data.")
    if method == "svd":
        stats["reconstruction_error"] = float(np.mean((X - model.inverse_transform(emb)) ** 2))
    # ---- loadings (how each original column contributes)
    comp = None
    if method == "lda":
        comp = model.scalings_[:, :nc].T
    elif hasattr(model, "components_"):
        comp = np.asarray(model.components_)[:nc]
    loadings = None
    if comp is not None:
        order = np.argsort(-np.abs(comp).max(axis=0))[:30]
        loadings = {"features": [names[i] for i in order], "matrix": comp[:, order].round(4).tolist(), "all_features": names, "components": comp.round(4).tolist()}
    # ---- quality for non-linear maps
    if method in ("tsne", "umap", "isomap", "kernel_pca"):
        k = min(1500, len(X))
        idx = np.random.default_rng(seed).choice(len(X), k, replace=False)
        try:
            stats["trustworthiness"] = float(trustworthiness(X[idx], emb[idx][:, :2], n_neighbors=min(10, k // 3)))
        except Exception:
            pass
    # ---- colouring
    labels, ckind, cname = None, None, color
    if color and color in d.columns:
        s = d[color]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
            labels, ckind = s.astype(float).tolist(), "continuous"
        else:
            labels, ckind = s.astype(str).where(s.notna(), "missing").tolist(), "category"
    sel = np.arange(len(emb))
    if len(sel) > 5000:
        sel = np.random.default_rng(seed).choice(len(emb), 5000, replace=False)
    embedding = emb[sel][:, :5]
    if labels is not None:
        labels = [labels[i] for i in sel]
    notes += plain_notes(method, stats, evr, nc, nf)
    res = {"method": method, "label": spec["label"], "n_components": nc, "n_rows_used": len(d), "n_features": nf, "n_input_columns": len(feats),
           "embedding": embedding.round(5).tolist(), "labels": labels, "color_kind": ckind, "color_name": cname,
           "explained": None if evr is None else [float(x) for x in evr], "loadings": loadings, "stats": stats, "notes": notes,
           "dropped": kinds["dropped"], "sampled": len(d) < len(df)}
    res["figures"] = figures(res)
    return res


def plain_notes(method, stats, evr, nc, nf) -> list[str]:
    n = []
    if method == "pca" and evr is not None:
        cw = stats.get("components_for_variance", {})
        if "90%" in cw:
            n.append(f"{cw['90%']} components keep 90% of the information from your {nf} columns" + (f", and {cw['95%']} keep 95%." if "95%" in cw else "."))
        first = float(np.sum(evr[:2])) if len(evr) >= 2 else float(evr[0])
        n.append(f"The first two components alone capture {first * 100:.0f}% of the variation, so a 2D picture shows {'most' if first > .6 else 'only part'} of the structure.")
    if "trustworthiness" in stats:
        t = stats["trustworthiness"]
        n.append(f"Neighbourhood preservation score {t:.2f} (1 is perfect): " + ("neighbours in the map are real neighbours in your data." if t >= 0.9 else "some neighbours are distorted in the map, so read clusters with care."))
    if method == "tsne":
        n.append("In t-SNE, only the grouping matters. Distances between groups and the size of groups are not meaningful.")
    if method == "lda":
        n.append("LDA uses the target to separate categories, so a clean picture here shows the columns can tell the categories apart.")
    return n


# ------------------------------------------------------------------------------------------------ figures
def _scatter_traces(emb, labels, ckind, cname, dims):
    x = emb[:, 0]
    if labels is None:
        return [dict(x=x, name="rows", color=COLORS[0])], None
    if ckind == "continuous":
        return [dict(x=x, name=cname, color=np.array(labels, dtype=float), continuous=True)], None
    cats = pd.Series(labels)
    top = cats.value_counts().index.tolist()
    shown = top[:12]
    out = []
    for i, c in enumerate(shown):
        out.append(dict(x=None, mask=(cats == c).to_numpy(), name=str(c), color=PALETTE[i % len(PALETTE)]))
    if len(top) > 12:
        out.append(dict(x=None, mask=(~cats.isin(shown)).to_numpy(), name="other", color="#c4cbd4"))
    return out, shown


def figures(res: dict) -> dict:
    emb = np.array(res["embedding"])
    labels, ckind, cname = res["labels"], res["color_kind"], res["color_name"]
    figs = {}
    ev = res["explained"]
    if ev is not None and res["method"] in ("pca", "svd", "lda", "factor", "ica", "kernel_pca", "isomap"):
        ev = np.array(ev)
        fig = go.Figure([go.Bar(x=[f"{PREFIX[res['method']]}{i + 1}" for i in range(len(ev))], y=(ev * 100).round(2).tolist(), name="Each component", marker_color=COLORS[0])])
        fig.add_trace(go.Scatter(x=[f"{PREFIX[res['method']]}{i + 1}" for i in range(len(ev))], y=(np.cumsum(ev) * 100).round(2).tolist(), name="Running total", mode="lines+markers", line={"color": COLORS[1]}))
        if res["method"] == "pca":
            for t in (90, 95):
                fig.add_hline(y=t, line={"dash": "dot", "color": "#9AA1AD", "width": 1}, annotation_text=f"{t}%", annotation_position="right")
        fig.update_yaxes(title="% of variation", range=[0, 102]); fig.update_xaxes(title="Component")
        figs["scree"] = fig_json(style(fig, "How much each component explains"))

    def scatter(dims, title):
        fig = go.Figure()
        is3 = dims == 3
        T = go.Scatter3d if is3 else go.Scatter
        tr, _ = _scatter_traces(emb, labels, ckind, cname, dims)
        for t in tr:
            m = t.get("mask")
            sel = slice(None) if m is None else m
            c = (dict(x=emb[sel, 0], y=emb[sel, 1]) | (dict(z=emb[sel, 2]) if is3 else {}))
            marker = {"size": 3 if is3 else 6, "opacity": .75}
            if t.get("continuous"):
                marker.update(color=t["color"], colorscale=SEQ, showscale=True, colorbar={"title": cname})
            else:
                marker["color"] = t["color"]
            fig.add_trace(T(mode="markers", name=t["name"], marker=marker, showlegend=labels is not None and not t.get("continuous"), **{k: v.tolist() for k, v in c.items()}))
        p = PREFIX[res["method"]]
        if is3:
            fig.update_layout(scene={"xaxis_title": f"{p}1", "yaxis_title": f"{p}2", "zaxis_title": f"{p}3"})
        else:
            fig.update_xaxes(title=f"{p}1"); fig.update_yaxes(title=f"{p}2")
        return fig_json(style(fig, title, height=520 if not is3 else 560))
    if emb.shape[1] == 1:
        fig = go.Figure()
        tr, _ = _scatter_traces(emb, labels, ckind, cname, 1)
        for t_ in tr:
            m = t_.get("mask")
            fig.add_trace(go.Histogram(x=emb[(slice(None) if m is None else m), 0].tolist(), name=t_["name"], marker_color=t_["color"] if not t_.get("continuous") else COLORS[0], opacity=.65, nbinsx=40))
        fig.update_layout(barmode="overlay"); fig.update_xaxes(title=f"{PREFIX[res['method']]}1")
        figs["distribution"] = fig_json(style(fig, f"{res['label']}: how the groups separate along the single component"))
    if emb.shape[1] >= 2:
        figs["scatter2d"] = scatter(2, f"{res['label']}: your rows in 2 dimensions")
    if emb.shape[1] >= 3:
        figs["scatter3d"] = scatter(3, f"{res['label']}: your rows in 3 dimensions")
    if emb.shape[1] >= 3 and res["method"] not in ("tsne",):
        k = min(emb.shape[1], 4)
        tr, _ = _scatter_traces(emb, labels, ckind, cname, 2)
        spl = []
        for t in tr:
            m = t.get("mask")
            sel = slice(None) if m is None else m
            spl.append(go.Splom(dimensions=[{"label": f"{PREFIX[res['method']]}{i + 1}", "values": emb[sel, i].tolist()} for i in range(k)], name=t["name"], showlegend=labels is not None and not t.get("continuous"),
                                marker={"size": 4, "opacity": .6, "color": (t["color"].tolist() if t.get("continuous") else t["color"])}, diagonal={"visible": False}, showupperhalf=False))
        figs["matrix"] = fig_json(style(go.Figure(spl), "First components against each other", height=620))
    L = res["loadings"]
    if L:
        z = np.array(L["matrix"])
        fig = go.Figure(go.Heatmap(z=z.tolist(), x=L["features"], y=[f"{PREFIX[res['method']]}{i + 1}" for i in range(z.shape[0])], colorscale=DIV, zmid=0, colorbar={"title": "weight"}))
        fig.update_xaxes(tickangle=-45)
        figs["loadings"] = fig_json(style(fig, "Which columns shape each component (loadings)", height=max(300, 70 * z.shape[0] + 200)))
        bars = go.Figure()
        comps = np.array(L["components"])
        for i in range(min(2, comps.shape[0])):
            top = np.argsort(-np.abs(comps[i]))[:10][::-1]
            bars.add_trace(go.Bar(y=[L["all_features"][j] for j in top], x=comps[i][top].round(4).tolist(), orientation="h", name=f"{PREFIX[res['method']]}{i + 1}", marker_color=COLORS[i]))
        bars.update_layout(barmode="group"); bars.update_xaxes(title="Weight")
        figs["top_loadings"] = fig_json(style(bars, "Strongest columns in the first components", height=480))
        if res["method"] in ("pca", "svd", "factor", "ica") and comps.shape[0] >= 2:
            top = np.argsort(-np.sqrt(comps[0] ** 2 + comps[1] ** 2))[:8]
            sc = float(np.abs(emb[:, :2]).max() / (np.abs(comps[:2]).max() + 1e-9)) * 0.8
            bi = go.Figure(go.Scatter(x=emb[:, 0].tolist(), y=emb[:, 1].tolist(), mode="markers", marker={"size": 4, "opacity": .35, "color": "#9AA1AD"}, name="rows", hoverinfo="skip"))
            for j in top:
                bi.add_trace(go.Scatter(x=[0, comps[0][j] * sc], y=[0, comps[1][j] * sc], mode="lines+text", line={"color": COLORS[1], "width": 2}, text=["", L["all_features"][j]], textposition="top center", showlegend=False, name=L["all_features"][j]))
            bi.update_xaxes(title=f"{PREFIX[res['method']]}1"); bi.update_yaxes(title=f"{PREFIX[res['method']]}2")
            figs["biplot"] = fig_json(style(bi, "Biplot: rows and the columns that pull them", height=520))
    return figs


def apply_reduction(df: pd.DataFrame, features: list[str], method: str, n_components: int, params: dict | None = None,
                    target: str | None = None, keep_originals: bool = True, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Fit on all rows and add the components as new columns."""
    if method in ("tsne",):
        raise ValueError("t-SNE cannot be applied to new rows. Use PCA, Kernel PCA, SVD, ICA, Factor analysis, LDA, UMAP or Isomap.")
    feats = [f for f in features if f in df.columns and f != target]
    X, names, kinds, prep = _prepare(df, feats)
    nc = int(max(1, min(n_components, 20, X.shape[1])))
    y = None
    if method == "lda":
        ok = df[target].notna().to_numpy()
        y = pd.factorize(df[target].astype(str))[0]
        nc = int(min(nc, len(set(y)) - 1))
    model = _make(method, nc, params or {}, seed, len(X))
    emb = model.fit_transform(X, y) if method == "lda" else model.fit_transform(X)
    emb = np.asarray(emb)
    out = df.copy()
    pre = PREFIX[method]
    cols = [f"{pre}{i + 1}" for i in range(emb.shape[1])]
    for i, c in enumerate(cols):
        out[c] = emb[:, i]
    if not keep_originals:
        out = out.drop(columns=[c for c in (kinds["num"] + kinds["cat"] + kinds["date"]) if c in out.columns])
    return out, f"{METHODS[method]['label']}: added {len(cols)} component columns ({', '.join(cols[:4])}{'…' if len(cols) > 4 else ''}) from {len(kinds['num']) + len(kinds['cat']) + len(kinds['date'])} columns" + ("" if keep_originals else "; removed the original columns")
