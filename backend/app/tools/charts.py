"""Deterministic chart builder.

The LLM (or the rule-based parser) only produces a small *spec* such as {"type": "scatter", "x": "x1", "y": "x2"}.
This module validates the spec against the real columns and builds the Plotly figure with Python from the data."""
import difflib
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..utils.dtypes import is_text

# Orange-led palette: orange, steel blue, gold, violet, green, pink, slate, bronze. Matches the interface (frontend/src/components/Plot.jsx).
COLORS = ["#F0541E", "#3F8FB5", "#E3B02B", "#8A5CC2", "#4FA06B", "#D1708E", "#7A869A", "#B0753C"]
SEQ = [[0, "#FFF3EC"], [0.5, "#F7A47C"], [1, "#8F2208"]]                  # one-hue ramp for counts, density, percentages
DIV = [[0, "#2F77A8"], [0.5, "#F4F4F2"], [1, "#D4401A"]]                  # blue - neutral - orange, for correlations and signed values
CHART_TYPES = ["histogram", "box", "violin", "scatter", "line", "bar", "count", "pie", "heatmap", "pairplot"]
AGGS = ["mean", "sum", "median", "min", "max", "count"]
MAX_POINTS = 4000


def style(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 14}}, height=height,
        colorway=COLORS, margin={"l": 55, "r": 20, "t": 45 if title else 20, "b": 50},
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "size": 12, "color": "#1f2933"},
        paper_bgcolor="white", plot_bgcolor="white", legend={"orientation": "h", "y": -0.2},
    )
    fig.update_xaxes(gridcolor="#E6E8EC", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E6E8EC", zeroline=False, automargin=True)
    return fig


def fig_json(fig: go.Figure) -> dict:
    j = json.loads(fig.to_json())
    j.get("layout", {}).pop("template", None)  # styling is set explicitly; keeps payloads small
    return j


def is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def match_column(name, columns: list[str]) -> str | None:
    if name is None:
        return None
    name = str(name).strip()
    if name in columns:
        return name
    low = {c.lower(): c for c in columns}
    if name.lower() in low:
        return low[name.lower()]
    norm = {re.sub(r"[\s_\-]+", "", c.lower()): c for c in columns}
    key = re.sub(r"[\s_\-]+", "", name.lower())
    if key in norm:
        return norm[key]
    close = difflib.get_close_matches(name.lower(), list(low), n=1, cutoff=0.8)
    return low[close[0]] if close else None


def validate_spec(spec: dict, df: pd.DataFrame) -> dict:
    """Return a cleaned spec. Raises ValueError with a helpful message when a column does not exist."""
    cols = [str(c) for c in df.columns]
    out = {"type": str(spec.get("type", "")).lower()}
    if out["type"] in ("hist", "distribution"):
        out["type"] = "histogram"
    if out["type"] in ("correlation", "corr"):
        out["type"] = "heatmap"
    if out["type"] in ("countplot",):
        out["type"] = "count"
    if out["type"] not in CHART_TYPES:
        raise ValueError(f"Unknown chart type '{spec.get('type')}'. Choose from: {', '.join(CHART_TYPES)}.")
    for key in ("x", "y", "color"):
        v = spec.get(key)
        if v in (None, "", "none"):
            out[key] = None
            continue
        m = match_column(v, cols)
        if m is None:
            raise ValueError(f"Column '{v}' was not found. Available columns: {', '.join(cols[:25])}.")
        out[key] = m
    cols_list = spec.get("columns") or []
    out["columns"] = [m for m in (match_column(c, cols) for c in cols_list) if m]
    agg = str(spec.get("agg") or "mean").lower()
    out["agg"] = agg if agg in AGGS else "mean"
    out["bins"] = int(spec.get("bins") or 30)
    out["top_n"] = int(spec.get("top_n") or 15)
    out["title"] = spec.get("title") or ""
    return out


def _sample(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    return df.sample(n, random_state=0) if len(df) > n else df


def _clean(series: pd.Series) -> list:
    return [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in series]


def _histogram(df, spec):
    x = spec["x"] or next((c for c in df.columns if is_num(df[c])), None)
    if x is None:
        raise ValueError("A histogram needs a numeric column.")
    if not is_num(df[x]):
        return _count(df, {**spec, "x": x})
    v = df[x].dropna().astype(float)
    counts, edges = np.histogram(v, bins=min(spec["bins"], max(5, int(v.nunique()))))
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=centers.tolist(), y=counts.tolist(), width=(edges[1] - edges[0]) * 0.95, marker_color=COLORS[0]))
    fig.update_xaxes(title=x); fig.update_yaxes(title="Count")
    return style(fig, spec["title"] or f"Distribution of {x}"), f"Histogram of {x}: {len(v):,} values, mean {v.mean():.4g}, median {v.median():.4g}."


def _count(df, spec):
    x = spec["x"]
    if x is None:
        raise ValueError("A count chart needs a column.")
    if spec["color"]:
        ct = df.groupby([x, spec["color"]], dropna=False).size().unstack(fill_value=0)
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).head(spec["top_n"]).index]
        fig = go.Figure([go.Bar(name=str(c), x=[str(i) for i in ct.index], y=ct[c].tolist()) for c in ct.columns])
        fig.update_layout(barmode="group")
    else:
        vc = df[x].astype(str).where(df[x].notna(), "Missing").value_counts().head(spec["top_n"])
        fig = go.Figure(go.Bar(x=vc.index.tolist(), y=vc.values.tolist(), marker_color=COLORS[0]))
    fig.update_xaxes(title=x); fig.update_yaxes(title="Count")
    return style(fig, spec["title"] or f"Count of {x}"), f"Counts of {x} (top {spec['top_n']})."


def _box(df, spec, violin=False):
    y = spec["y"] or spec["x"]
    cat = spec["x"] if spec["y"] else spec["color"]
    if y is None or not is_num(df[y]):
        raise ValueError("A box plot needs a numeric column (y).")
    d = _sample(df)
    Trace = go.Violin if violin else go.Box
    if cat and cat != y:
        top = df[cat].astype(str).value_counts().head(spec["top_n"]).index
        d = d[d[cat].astype(str).isin(top)]
        fig = go.Figure([Trace(y=_clean(g[y]), name=str(k), marker_color=COLORS[i % len(COLORS)])
                         for i, (k, g) in enumerate(d.groupby(d[cat].astype(str)))])
        fig.update_xaxes(title=cat)
    else:
        fig = go.Figure(Trace(y=_clean(d[y]), name=y, marker_color=COLORS[0]))
    fig.update_yaxes(title=y); fig.update_layout(showlegend=False)
    return style(fig, spec["title"] or f"{y}" + (f" by {cat}" if cat else "")), f"{'Violin' if violin else 'Box'} plot of {y}" + (f" grouped by {cat}." if cat else ".")


def _scatter(df, spec):
    x, y = spec["x"], spec["y"]
    if not x or not y:
        raise ValueError("A scatter plot needs two columns (x and y).")
    if not (is_num(df[x]) and is_num(df[y])):
        return _box(df, {**spec, "x": x if not is_num(df[x]) else y, "y": y if is_num(df[y]) else x})
    d = _sample(df[[c for c in {x, y, spec["color"]} if c]].dropna(subset=[x, y]))
    r = float(d[x].corr(d[y])) if len(d) > 2 else float("nan")
    if spec["color"] and spec["color"] in d:
        c = spec["color"]
        if is_num(d[c]) and d[c].nunique() > 12:
            fig = go.Figure(go.Scatter(x=_clean(d[x]), y=_clean(d[y]), mode="markers",
                                       marker={"color": _clean(d[c]), "colorscale": SEQ, "size": 6, "opacity": .75,
                                               "colorbar": {"title": c}}))
        else:
            fig = go.Figure([go.Scatter(x=_clean(g[x]), y=_clean(g[y]), mode="markers", name=str(k),
                                        marker={"size": 6, "opacity": .75}) for k, g in d.groupby(d[c].astype(str))])
    else:
        fig = go.Figure(go.Scatter(x=_clean(d[x]), y=_clean(d[y]), mode="markers", marker={"size": 6, "opacity": .65, "color": COLORS[0]}))
        if len(d) > 2 and d[x].nunique() > 1:
            k, b = np.polyfit(d[x].astype(float), d[y].astype(float), 1)
            xs = np.array([d[x].min(), d[x].max()], dtype=float)
            fig.add_trace(go.Scatter(x=xs.tolist(), y=(k * xs + b).tolist(), mode="lines", name="trend",
                                     line={"color": COLORS[1], "width": 2}))
        fig.update_layout(showlegend=False)
    fig.update_xaxes(title=x); fig.update_yaxes(title=y)
    note = f"Scatter of {y} against {x} ({len(d):,} points)."
    if not np.isnan(r):
        note += f" Pearson correlation r = {r:.2f}."
    return style(fig, spec["title"] or f"{y} vs {x}"), note


def _line(df, spec):
    x, y = spec["x"], spec["y"]
    if not x:
        raise ValueError("A line chart needs an x column.")
    d = df.copy()
    if not is_num(d[x]):
        d[x] = pd.to_datetime(d[x], errors="coerce")
    d = d.dropna(subset=[x]).sort_values(x)
    if y and is_num(d[y]):
        if len(d) > 1500 or d[x].duplicated().any():
            g = d.groupby(x)[y].agg(spec["agg"] if spec["agg"] != "count" else "size").reset_index()
            if len(g) > 800 and np.issubdtype(g[x].dtype, np.datetime64):
                g = g.set_index(x)[y].resample("W").agg("mean").dropna().reset_index()
            d = g
        fig = go.Figure(go.Scatter(x=_clean(d[x]), y=_clean(d[y]), mode="lines", line={"color": COLORS[0]}))
        fig.update_yaxes(title=y)
    else:
        g = d.groupby(x).size()
        fig = go.Figure(go.Scatter(x=_clean(pd.Series(g.index)), y=g.values.tolist(), mode="lines", line={"color": COLORS[0]}))
        fig.update_yaxes(title="Count")
    fig.update_xaxes(title=x)
    return style(fig, spec["title"] or (f"{y} over {x}" if y else f"Records by {x}")), f"Line chart over {x}."


def _bar(df, spec):
    x, y, agg = spec["x"], spec["y"], spec["agg"]
    if not x:
        raise ValueError("A bar chart needs a category column (x).")
    if not y or agg == "count":
        return _count(df, spec)
    g = df.groupby(x, dropna=False)[y].agg(agg).sort_values(ascending=False).head(spec["top_n"])
    fig = go.Figure(go.Bar(x=g.index.astype(str).tolist(), y=_clean(g), marker_color=COLORS[0]))
    fig.update_xaxes(title=x); fig.update_yaxes(title=f"{agg} of {y}")
    return style(fig, spec["title"] or f"{agg.title()} of {y} by {x}"), f"{agg.title()} of {y} for each {x} (top {spec['top_n']})."


def _pie(df, spec):
    x = spec["x"]
    if not x:
        raise ValueError("A pie chart needs a category column.")
    vc = df[x].astype(str).value_counts()
    if len(vc) > 8:
        vc = pd.concat([vc.head(7), pd.Series({"Other": vc.iloc[7:].sum()})])
    fig = go.Figure(go.Pie(labels=vc.index.tolist(), values=vc.values.tolist(), hole=0.35, marker={"colors": COLORS * 2}))
    return style(fig, spec["title"] or f"Share of {x}"), f"Share of each {x} value."


def _heatmap(df, spec):
    cols = spec["columns"] or [c for c in df.columns if is_num(df[c])][:25]
    cols = [c for c in cols if is_num(df[c])]
    if len(cols) < 2:
        raise ValueError("A correlation heatmap needs at least two numeric columns.")
    cm = df[cols].corr()
    fig = go.Figure(go.Heatmap(z=cm.values.round(2).tolist(), x=cols, y=cols, zmin=-1, zmax=1, colorscale=DIV,
                               text=cm.values.round(2).tolist(), texttemplate="%{text}" if len(cols) <= 12 else None,
                               colorbar={"title": "r"}))
    fig.update_yaxes(autorange="reversed")
    stacked = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack().sort_values(key=abs, ascending=False)
    note = "Correlation matrix of numeric columns."
    if len(stacked):
        (a, b), v = stacked.index[0], stacked.iloc[0]
        note += f" Strongest pair: {a} and {b} (r = {v:.2f})."
    return style(fig, spec["title"] or "Correlation heatmap", height=max(360, 22 * len(cols) + 140)), note


def _pairplot(df, spec):
    cols = [c for c in (spec["columns"] or [c for c in df.columns if is_num(df[c])]) if c in df.columns and is_num(df[c])][:5]
    if len(cols) < 2:
        raise ValueError("A pair plot needs at least two numeric columns.")
    color = spec["color"] if spec["color"] in df.columns and spec["color"] not in cols else None
    d = _sample(df[cols + ([color] if color else [])], 1500)
    groups = [(None, d)]
    if color and d[color].nunique() <= 8:
        groups = [(str(k), g) for k, g in d.groupby(d[color].astype(str))]
    k = len(cols)
    fig = go.Figure([go.Splom(dimensions=[{"label": c, "values": _clean(g[c])} for c in cols], name=name or "rows", showlegend=name is not None,
                              marker={"size": 4, "opacity": .65, "color": COLORS[i % len(COLORS)]}, diagonal={"visible": False}, showupperhalf=False)
                     for i, (name, g) in enumerate(groups)])
    fig.update_layout(hovermode="closest", dragmode="zoom")
    return style(fig, spec["title"] or "How every pair of columns relates", height=max(560, 175 * k + 140)), \
        f"Each panel plots two columns against each other{f', coloured by {color}' if color and len(groups) > 1 else ''} ({len(d):,} rows shown). Panels below the diagonal show every pair once."


BUILDERS = {"histogram": _histogram, "count": _count, "box": _box, "violin": lambda d, s: _box(d, s, True),
            "scatter": _scatter, "line": _line, "bar": _bar, "pie": _pie, "heatmap": _heatmap, "pairplot": _pairplot}


def build_chart(df: pd.DataFrame, spec: dict) -> dict:
    spec = validate_spec(spec, df)
    fig, description = BUILDERS[spec["type"]](df, spec)
    return {"spec": spec, "title": (fig.layout.title.text or ""), "description": description, "figure": fig_json(fig)}


# --------------------------------------------------------------------------- rule-based parser (LLM fallback)
def heuristic_spec(prompt: str, df: pd.DataFrame) -> dict:
    p = prompt.lower()
    cols = [str(c) for c in df.columns]
    found = []
    for c in sorted(cols, key=len, reverse=True):
        variants = {c.lower(), c.lower().replace("_", " ")}
        for v in variants:
            m = re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", p)
            if m:
                found.append((m.start(), c))
                p = p[:m.start()] + " " * (m.end() - m.start()) + p[m.end():]
                break
    found = [c for _, c in sorted(found)]
    kw = prompt.lower()
    t = None
    for words, typ in (("pair", "pairplot"), (("correlation", "heatmap", "correlat"), "heatmap"), (("pie", "share of", "proportion"), "pie"),
                       (("violin",), "violin"), (("box", "outlier"), "box"), (("histogram", "distribution", "hist "), "histogram"),
                       (("trend", "over time", "line chart", "line plot"), "line"), (("scatter", "vs", "versus", "against", "relationship"), "scatter"),
                       (("count", "how many", "frequency"), "count"), (("average", "mean", "total", "sum", "bar"), "bar")):
        ws = (words,) if isinstance(words, str) else words
        if any(w in kw for w in ws):
            t = typ
            break
    agg = next((a for w, a in (("average", "mean"), ("mean", "mean"), ("total", "sum"), ("sum", "sum"), ("median", "median"),
                                ("max", "max"), ("min", "min")) if w in kw), "mean")
    spec = {"type": t, "agg": agg}
    nums = [c for c in found if is_num(df[c])]
    cats = [c for c in found if not is_num(df[c])]
    if t is None:
        if len(found) == 0:
            raise ValueError("I could not tell which columns you meant. Try naming them, for example 'scatter plot of age vs income'.")
        if len(found) == 1:
            t = "histogram" if nums else "count"
        elif len(nums) >= 2:
            t = "scatter"
        elif nums and cats:
            t = "box"
        else:
            t = "count"
        spec["type"] = t
    if t in ("heatmap", "pairplot"):
        spec["columns"] = found
    elif t in ("scatter", "line") and len(found) >= 2:
        spec["x"], spec["y"] = (found[0], found[1])
        if t == "line" and found[1] and not is_num(df[found[1]]) and is_num(df[found[0]]):
            spec["x"], spec["y"] = found[1], found[0]
    elif t in ("box", "violin", "bar") and nums and cats:
        spec["x"], spec["y"] = cats[0], nums[0]
    elif found:
        spec["x"] = found[0]
        if len(found) > 1:
            spec["color"] = found[1]
    return spec
