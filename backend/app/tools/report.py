"""PDF report builder (ReportLab + matplotlib). Produces a full document: contents page, summary, data, preparation,
exploration, modelling setup, results for every model, experiment history, agent activity and a technical appendix."""
import datetime as dt
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, Spacer, Table, TableStyle
from reportlab.platypus.doctemplate import SimpleDocTemplate
from reportlab.platypus.tableofcontents import TableOfContents

INK, MUTED, ACCENT, LINE, WARM = "#15171C", "#687180", "#E0491A", "#DCDFE5", "#3F8FB5"
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
_SEQ = LinearSegmentedColormap.from_list("if_seq", ["#FFF3EC", "#F7A47C", "#8F2208"])
_DIV = LinearSegmentedColormap.from_list("if_div", ["#2F77A8", "#F4F4F2", "#D4401A"])
GLOSSARY = [
    ("Accuracy", "Share of all predictions that were correct."), ("Precision", "When the model says yes, how often it is right."),
    ("Recall", "Of all real yes cases, how many the model found."), ("F1 score", "One number balancing precision and recall (higher is better)."),
    ("ROC-AUC", "How well the model ranks positives above negatives (0.5 is chance, 1 is perfect)."),
    ("R²", "Share of the variation in the target that the model explains (1 is perfect)."), ("MAE", "Average size of the error, in the target's own units."),
    ("RMSE", "Typical error size; punishes large misses more than MAE."), ("Silhouette", "How well separated groups are (-1 to 1, higher is better)."),
    ("Cross-validation", "Repeating the test on several different splits of the training data to check the score is stable."),
    ("Over-fitting", "The model memorised the training data and does worse on new data."), ("Under-fitting", "The model is too simple to find the pattern."),
    ("Data leakage", "A column that secretly contains the answer, making results look better than they are."),
    ("Class imbalance", "One category is much rarer than the others."), ("Baseline", "The score of a trivial model, such as always guessing the most common answer."),
]
METRIC_NAME = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1 score", "f1_macro": "F1 (macro)",
               "roc_auc": "ROC-AUC", "log_loss": "Log loss", "mcc": "MCC", "r2": "R²", "mae": "MAE", "mse": "MSE", "rmse": "RMSE", "median_ae": "Median error",
               "explained_variance": "Explained variance", "mape": "MAPE %", "silhouette": "Silhouette", "davies_bouldin": "Davies-Bouldin",
               "calinski_harabasz": "Calinski-Harabasz", "n_clusters": "Groups found", "noise_pct": "Noise %"}
FIT = {"good": "Healthy fit", "mild_overfitting": "Slightly over-fitted", "overfitting": "Over-fitted", "underfitting": "Under-fitted", "unstable": "Unstable", "weak": "Weak groups"}


# ------------------------------------------------------------------------------------------------ styles and helpers
def _styles():
    s = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=s["Title"], fontSize=26, leading=31, textColor=colors.HexColor(INK), alignment=0, spaceAfter=8),
        "H1": ParagraphStyle("H1", parent=s["Heading1"], fontSize=16, leading=20, textColor=colors.HexColor(INK), spaceBefore=6, spaceAfter=8),
        "H2": ParagraphStyle("H2", parent=s["Heading2"], fontSize=12, leading=15, textColor=colors.HexColor(ACCENT), spaceBefore=12, spaceAfter=4),
        "H3": ParagraphStyle("H3", parent=s["Heading3"], fontSize=10, leading=13, textColor=colors.HexColor(INK), spaceBefore=8, spaceAfter=2),
        "body": ParagraphStyle("b", parent=s["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor(INK), spaceAfter=4),
        "small": ParagraphStyle("sm", parent=s["BodyText"], fontSize=8, leading=10.5, textColor=colors.HexColor(INK)),
        "muted": ParagraphStyle("m", parent=s["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor(MUTED)),
        "bullet": ParagraphStyle("bl", parent=s["BodyText"], fontSize=9.5, leading=13.5, leftIndent=12, bulletIndent=2, textColor=colors.HexColor(INK)),
        "big": ParagraphStyle("big", parent=s["BodyText"], fontSize=17, leading=21, textColor=colors.HexColor(ACCENT)),
        "code": ParagraphStyle("code", parent=s["Code"], fontSize=7.5, leading=9.5, textColor=colors.HexColor(INK), backColor=colors.HexColor("#f4f6f9"), borderPadding=5),
    }


S = _styles()


def esc(t) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def P(t, style="body"):
    """Callers escape dynamic text with esc(); static markup such as <b> passes through."""
    return Paragraph(str(t), S[style])


def bullets(items, limit=None):
    return [Paragraph(esc(x), S["bullet"], bulletText="\u2022") for x in (items[:limit] if limit else items)]


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{d}g}" if abs(v) >= 1e5 or (0 < abs(v) < 1e-3) else f"{v:.{d}f}".rstrip("0").rstrip(".")
    return str(v)


def table(rows, widths=None, header=True, align_right=()):
    data = [[Paragraph(esc(c) if not isinstance(c, Paragraph) else "", S["small"]) if not isinstance(c, Paragraph) else c for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor(LINE)),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f4f8")), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(LINE))]
    for c in align_right:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def kv(rows, w=(4.2, 12.8)):
    return table([[f"<b>{esc(k)}</b>", esc(v)] for k, v in rows] if False else [[Paragraph(f"<b>{esc(k)}</b>", S["small"]), Paragraph(esc(v), S["small"])] for k, v in rows], list(w), header=False)


def img(fig, width=16.5):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    w, h = fig.get_size_inches()
    return Image(buf, width=width * cm, height=width * cm * h / w)


def pair(a, b):
    cells = [[x for x in (a, b) if x is not None]]
    if not cells[0]:
        return Spacer(1, 1)
    t = Table(cells, colWidths=[8.4 * cm] * len(cells[0]))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def ax_style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="y", color="#E6E8EC", linewidth=0.7)
    ax.set_axisbelow(True)


def title_ax(ax, t):
    ax.set_title(t, fontsize=9, loc="left", color=INK)


# ------------------------------------------------------------------------------------------------ chart helpers
def c_hist(series, name, w=8.2):
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.hist(series.dropna(), bins=24, color=ACCENT, edgecolor="white"); title_ax(ax, f"Distribution of {name}"); ax_style(ax)
    return img(fig, w)


def c_bar(labels, values, title, w=8.2, horizontal=True, color=ACCENT):
    labels = [str(l)[:28] for l in labels]
    fig, ax = plt.subplots(figsize=(4.4, max(2.0, 0.28 * len(labels) + 0.8)) if horizontal else (4.4, 2.6))
    (ax.barh(labels[::-1], values[::-1], color=color) if horizontal else ax.bar(labels, values, color=color))
    if not horizontal:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    title_ax(ax, title); ax_style(ax)
    return img(fig, w)


def c_corr(df_num, w=13):
    cm = df_num.corr(); n = len(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(cm.values, cmap=_DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(cm.columns, rotation=60, ha="right", fontsize=6.5)
    ax.set_yticks(range(n)); ax.set_yticklabels(cm.columns, fontsize=6.5)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8); title_ax(ax, "Correlation between numeric columns")
    return img(fig, w)


def c_scatter(df, x, y, w=8.2):
    d = df[[x, y]].dropna()
    d = d.sample(min(len(d), 1500), random_state=0)
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.scatter(d[x], d[y], s=6, alpha=.5, color=ACCENT); ax.set_xlabel(x, fontsize=7); ax.set_ylabel(y, fontsize=7)
    title_ax(ax, f"{y} vs {x}"); ax_style(ax)
    return img(fig, w)


def c_compare(rows, metric, w=14):
    rows = rows[:12][::-1]
    fig, ax = plt.subplots(figsize=(6, max(2.2, 0.5 * len(rows) + 0.9)))
    y = np.arange(len(rows))
    ax.barh(y + 0.18, [r["train"].get(metric, 0) or 0 for r in rows], 0.34, color="#C6CCD5", label="Training data")
    ax.barh(y - 0.18, [r["test"].get(metric, 0) or 0 for r in rows], 0.34, color=ACCENT, label="Unseen data")
    ax.set_yticks(y); ax.set_yticklabels([r["name"][:30] for r in rows], fontsize=7); ax.legend(fontsize=7, frameon=False)
    title_ax(ax, f"Training vs unseen-data {METRIC_NAME.get(metric, metric)}"); ax_style(ax)
    return img(fig, w)


def c_confusion(conf, w=8.2):
    z = np.array(conf["matrix"]); lab = [str(l)[:14] for l in conf["labels"]]
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    ax.imshow(z / np.maximum(z.sum(1, keepdims=True), 1), cmap=_SEQ, vmin=0, vmax=1)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, int(z[i, j]), ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, fontsize=7); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("Actual", fontsize=7); title_ax(ax, "Confusion matrix")
    return img(fig, w)


def c_curves(rows, xk, yk, xl, yl, title, diag=False, w=8.2):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for r in rows[:6]:
        ax.plot(r[xk], r[yk], label=str(r["class"])[:14] + (f" (AUC {r['auc']:.2f})" if "auc" in r else ""), linewidth=1.4)
    if diag:
        ax.plot([0, 1], [0, 1], "--", color="#9AA1AD", linewidth=1)
    ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7); ax.legend(fontsize=6.5, frameon=False); title_ax(ax, title); ax_style(ax)
    return img(fig, w)


def c_actual_pred(cv, w=8.2):
    a, p = np.array(cv["actual"]), np.array(cv["predicted"])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.scatter(a, p, s=7, alpha=.5, color=ACCENT); lo, hi = min(a.min(), p.min()), max(a.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "--", color=WARM, linewidth=1); ax.set_xlabel("Actual", fontsize=7); ax.set_ylabel("Predicted", fontsize=7)
    title_ax(ax, "Actual vs predicted"); ax_style(ax)
    return img(fig, w)


def c_resid(cv, w=8.2):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.hist(cv["residuals"], bins=28, color=ACCENT, edgecolor="white"); ax.axvline(0, color=WARM, linewidth=1)
    title_ax(ax, "How far off the predictions were (actual - predicted)"); ax_style(ax)
    return img(fig, w)


def c_loss(h, w=8.2):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(h["epoch"], h["train_loss"], label="Training", color=ACCENT)
    if any(v is not None for v in h["val_loss"]):
        ax.plot(h["epoch"], [np.nan if v is None else v for v in h["val_loss"]], label="Validation", color=WARM)
    ax.legend(fontsize=7, frameon=False); ax.set_xlabel("Training step", fontsize=7); title_ax(ax, "Learning during training"); ax_style(ax)
    return img(fig, w)


def c_learning(lc, w=8.2):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for k, n, c in (("train", "Training score", ACCENT), ("val", "Cross-validation score", WARM)):
        m, s = np.array(lc[f"{k}_mean"]), np.array(lc[f"{k}_std"])
        ax.plot(lc["sizes"], m, "-o", color=c, label=n, markersize=3); ax.fill_between(lc["sizes"], m - s, m + s, alpha=.12, color=c)
    ax.legend(fontsize=7, frameon=False); ax.set_xlabel("Training rows", fontsize=7); title_ax(ax, "Would more data help? (learning curve)"); ax_style(ax)
    return img(fig, w)


def c_trials(trials, w=8.2):
    v = [t["value"] for t in trials]; b = [t["best"] for t in trials]
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.scatter(range(1, len(v) + 1), v, s=10, color="#C6CCD5"); ax.plot(range(1, len(b) + 1), b, color=ACCENT)
    ax.set_xlabel("Trial", fontsize=7); title_ax(ax, "Fine-tuning: score per trial (line = best so far)"); ax_style(ax)
    return img(fig, w)


def c_cluster(proj, w=8.2):
    x, y, l = np.array(proj["x"]), np.array(proj["y"]), np.array(proj["label"])
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for k in sorted(set(l.tolist())):
        ax.scatter(x[l == k], y[l == k], s=7, alpha=.7, label="Noise" if k == -1 else f"Group {k}")
    ax.legend(fontsize=6.5, frameon=False); title_ax(ax, "Groups projected to 2 dimensions"); ax_style(ax)
    return img(fig, w)


# ------------------------------------------------------------------------------------------------ document
class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            self.notify("TOCEntry", (0 if f.style.name == "H1" else 1, f.getPlainText(), self.page))


def verdict(m) -> str:
    t, task = m["metrics"].get("test", {}), m["task"]
    if task == "classification":
        return f"It gets about {round((t.get('accuracy') or 0) * 100)}% of cases right on data it has never seen."
    if task == "regression":
        return f"It explains about {round(max(0, t.get('r2') or 0) * 100)}% of the variation in the target; a typical miss is {fmt(t.get('mae'), 3)}."
    return f"It found {t.get('n_clusters', '?')} groups."


def section(title, flow):
    return [PageBreak(), P(title, "H1")] + flow


def build_pdf(path, ctx: dict) -> None:
    sec = ctx["sections"]
    story = [Spacer(1, 3.2 * cm), P(esc(ctx["title"]), "title"),
             P(f"Dataset: {esc(ctx['dataset_name'])} &nbsp;|&nbsp; Current data version: {esc(ctx['version_label'])} &nbsp;|&nbsp; Generated {dt.datetime.now():%d %B %Y, %H:%M}", "muted"),
             Spacer(1, 0.6 * cm)]
    ins = ctx.get("insights") or {}
    if ins.get("headline"):
        story += [P(esc(ins["headline"]), "big"), Spacer(1, 0.4 * cm)]
    story.append(P("What is in this report", "H3"))
    story += bullets(["Summary and the key numbers", "The data and its quality, before and after preparation", "Every cleaning decision and column edit",
                      "Exploratory analysis and findings", "How the models were set up, and results for every model",
                      "Deep dive on the best model, with explanations", "Experiment history and what the agents did", "The settings behind the best model, plus a glossary"])
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t0", fontSize=10, leading=15, leftIndent=0, spaceBefore=3, textColor=colors.HexColor(INK)),
                       ParagraphStyle("t1", fontSize=8.5, leading=12, leftIndent=14, textColor=colors.HexColor(MUTED))]
    story += [PageBreak(), P("Contents", "H3"), toc]
    for name, fn in (("summary", summary), ("data", data_section), ("prep", prep_section), ("explore", explore_section), ("setup", setup_section),
                     ("results", results_section), ("next", next_section), ("history", history_section), ("activity", activity_section), ("appendix", appendix_section)):
        if name in sec:
            try:
                story += fn(ctx)
            except Exception as e:  # one failing section must never sink the whole report
                story += [PageBreak(), P(f"Section '{name}' could not be generated ({esc(type(e).__name__)}: {esc(str(e)[:120])}).", "muted")]

    # keep every sub-heading together with the content that follows it
    spaced = []
    for item in story:
        if isinstance(item, Paragraph) and item.style.name in ("H2", "H3"):
            spaced.append(CondPageBreak(5 * cm))
        spaced.append(item)
    story = spaced

    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(2 * cm, 1.1 * cm, ctx["title"][:90]); canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()
    doc = Doc(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.9 * cm, title=ctx["title"], author="InsightForge")
    doc.multiBuild(story, onFirstPage=lambda c, d: None, onLaterPages=footer)


# ------------------------------------------------------------------------------------------------ sections
def summary(ctx):
    ins, p0, p1 = ctx.get("insights") or {}, ctx["profile_first"], ctx["profile"]
    f = []
    stats = [["Rows", fmt(p1["rows"]), "Columns", fmt(p1["columns"])], ["Data versions", fmt(len(ctx["versions"])), "Models trained", fmt(len(ctx["models"]))]]
    f += [table(stats, [3.5, 4.5, 3.5, 4.5], header=False)]
    b = ctx.get("best")
    if b:
        f += [Spacer(1, 6), P(f"<b>Best model:</b> {esc(b['name'])}. {esc(verdict(b))}"),
              P(f"Fit: {esc(FIT.get((b['metrics'].get('diagnosis') or {}).get('status'), '-'))}. " + esc(' '.join((b['metrics'].get('diagnosis') or {}).get('notes', [])[:2])))]
    if ins.get("summary"):
        f.append(P(esc(ins["summary"])))
    for key, title in (("findings", "Key findings"), ("recommendations", "Recommendations"), ("risks", "Things to keep in mind")):
        if ins.get(key):
            f += [P(title, "H2")] + bullets(ins[key])
    if p0 and p1 and p0 is not p1:
        f += [P("Data quality, before and after preparation", "H2"), table([["", "Original upload", "Current version"],
              ["Rows", fmt(p0["rows"]), fmt(p1["rows"])], ["Columns", fmt(p0["columns"]), fmt(p1["columns"])], ["Empty cells", f"{p0['missing_cells']:,} ({p0['missing_pct']}%)", f"{p1['missing_cells']:,} ({p1['missing_pct']}%)"],
              ["Duplicate rows", fmt(p0["duplicate_rows"]), fmt(p1["duplicate_rows"])], ["Warnings", fmt(len(p0["warnings"])), fmt(len(p1["warnings"]))]], [5, 5.5, 5.5])]
    return section("1. Summary", f)


def data_section(ctx):
    p = ctx["profile"]; f = [P(esc(p.get("summary", "")))]
    f += [kv([("Original file", ctx["filename"]), ("Size now", f"{p['rows']:,} rows x {p['columns']} columns"), ("Memory", f"{p['memory_mb']} MB"),
              ("Empty cells", f"{p['missing_cells']:,} ({p['missing_pct']}%)"), ("Duplicate rows", f"{p['duplicate_rows']} ({p['duplicate_pct']}%)")])]
    kinds = [["Kind of column", "Count"]] + [[k.replace("_", " "), v] for k, v in p["kinds"].items()]
    f += [Spacer(1, 6), table(kinds, [6, 3])]
    if p["warnings"]:
        f += [P("Data quality warnings", "H2")] + bullets([f"[{w['severity']}] {w['message']}" for w in p["warnings"]], 30)
    rows = [["Column", "Kind", "Empty %", "Distinct", "Average", "Min", "Max", "Outliers %"]]
    for c in p["column_profiles"]:
        rows.append([c["name"], c["kind"].replace("_", " "), c["missing_pct"], c["unique"], fmt(c.get("mean")), fmt(c.get("min")) if "mean" in c else "-", fmt(c.get("max")) if "mean" in c else "-", c.get("outlier_pct", "-")])
    f += [P("Every column", "H2"), table(rows, [4.4, 2.6, 1.6, 1.6, 2.2, 1.7, 1.7, 1.6], align_right=(2, 3, 4, 5, 6, 7))]
    if p.get("target_candidates"):
        f += [P("Columns the agent considered as prediction targets", "H2"),
              table([["Column", "Task", "Why"]] + [[t["column"], t["task"], t["reason"]] for t in p["target_candidates"]], [4, 3, 10])]
    return section("2. The data", f)


def prep_section(ctx):
    f = [P("Every change to your data creates a new version; the original upload is never overwritten.")]
    vs = ctx["versions"]
    f.append(table([["Version", "Created by", "Rows", "Columns", "What happened"]] + [[v["label"], v["kind"], fmt(v["rows"]), fmt(v["cols"]), v["note"]] for v in vs], [1.8, 2.6, 2, 2, 8.6]))
    edits = [(v, o) for v in vs if v["kind"] == "edit" for o in v["operations"] if isinstance(o, dict) and o.get("status") == "applied"]
    if edits:
        f += [P("Column edits you made", "H2")] + bullets([f"{v['label']}: {o['detail']}" for v, o in edits])
    plans = [pl for pl in ctx["plans"] if pl["status"] in ("applied", "rejected", "pending")]
    for pl in plans[-2:]:
        applied = set(pl.get("applied_ops") or [])
        f += [P(f"Cleaning proposal reviewed by you ({pl['status']})", "H2")]
        if pl.get("summary"):
            f.append(P(esc(pl["summary"])))
        rows = [["Proposed fix", "Why", "Your decision"]]
        for o in pl["operations"]:
            dec = "Approved" if o["id"] in applied else ("Skipped" if pl["status"] == "rejected" else ("Awaiting" if pl["status"] == "pending" else "Not applied"))
            rows.append([o["title"], o["reason"], dec])
        f.append(table(rows, [6, 8.4, 2.6]))
        if pl.get("log"):
            f += [P("What was changed", "H3")] + bullets([f"{e['detail']}" for e in pl["log"] if e["status"] == "applied"], 30)
    feats = [(v, o) for v in vs if v["kind"] == "feature" for o in v["operations"] if isinstance(o, dict) and o.get("status") == "applied"]
    if feats:
        f += [P("New columns you added", "H2")] + bullets([f"{v['label']}: {o['detail']}" for v, o in feats])
    return section("3. Preparing the data", f)


def explore_section(ctx):
    e, df, f = ctx.get("eda") or {}, ctx["df"], []
    if e.get("target"):
        f.append(P(f"Target analysed: <b>{esc(e['target']['column'])}</b> ({esc(e['target']['task'])})."))
    f += bullets(e.get("findings", [])) or [P("No unusual patterns were flagged.")]
    import re as _re
    derived = _re.compile(r"_(year|month|day|dayofweek|hour|quarter|is_weekend|was_missing|missing)$")
    nums = [c for c in df.columns if df[c].dtype.kind in "fi" and df[c].nunique() > 5 and not derived.search(c)]
    if len(nums) >= 2:
        f += [P("Relationships between numbers", "H2"), c_corr(df[nums[:14]])]
    if e.get("top_correlations"):
        f.append(table([["Column A", "Column B", "Correlation"]] + [[t["a"], t["b"], t["r"]] for t in e["top_correlations"][:8]], [6, 6, 3], align_right=(2,)))
        t0 = e["top_correlations"][0]
        f.append(c_scatter(df, t0["a"], t0["b"]))
    if e.get("class_distribution"):
        cd = e["class_distribution"][:12]
        f += [P("Target categories", "H2"), pair(c_bar([c["label"] for c in cd], [c["count"] for c in cd], "Rows per category", horizontal=False),
              table([["Category", "Rows", "Share %"]] + [[c["label"], c["count"], c["pct"]] for c in cd], [3, 2.2, 2.2]))]
    if e.get("associations"):
        a = e["associations"][:10]
        f += [P("Columns most related to the target", "H2"), c_bar([x["feature"] for x in a], [x["score"] for x in a], "Strength of relationship", w=11)]
    if nums:
        f.append(P("How the numbers are distributed", "H2"))
        hs = [c_hist(df[c], c) for c in nums[:8]]
        for i in range(0, len(hs), 2):
            f.append(pair(hs[i], hs[i + 1] if i + 1 < len(hs) else None))
    p = ctx["profile"]
    miss = sorted([c for c in p["column_profiles"] if c["missing_pct"] > 0], key=lambda c: -c["missing_pct"])[:12]
    if miss:
        f += [P("Empty values by column (current version)", "H2"), c_bar([c["name"] for c in miss], [c["missing_pct"] for c in miss], "Empty %", w=11)]
    qa = ctx.get("chat_qa") or []
    if qa:
        f += [P("Questions you asked the agents", "H2")]
        for q in qa[:15]:
            f += [P(f"<b>Q:</b> {esc(q['q'])}", "small"), P(f"<b>A:</b> {esc(q['a'][:600])}", "small"), Spacer(1, 3)]
    return section("4. Exploring the data", f)


def setup_section(ctx):
    jobs, f = ctx["jobs"], []
    if not jobs:
        return section("5. How the models were set up", [P("No models were trained.")])
    f.append(P("Each training run is listed with the exact choices that were made, so any result can be reproduced."))
    for j in jobs[-6:]:
        c = j["config"]
        f += [P(f"Run {j['id'][-6:]}: {esc(c['task'])}" + (f" of {esc(c['target'])}" if c.get("target") else ""), "H2")]
        rows = [("Algorithm", "Several algorithms compared automatically" if c["algorithm"] == "auto" else c["algorithm"].replace("_", " ")),
                ("Columns used", f"{len(c['features'])}: " + ", ".join(c["features"][:30]) + (" ..." if len(c["features"]) > 30 else "")),
                ("Held back for testing", f"{round(c['test_size'] * 100)}% of rows" if c["task"] != "clustering" else "n/a"),
                ("Cross-validation", f"{c['cv_folds']} folds" if c.get("cv_folds") else "off"), ("Scaling", c.get("scaling")),
                ("Uneven classes", c.get("imbalance")), ("Automatic fine-tuning", f"yes, {c['tuning']['n_trials']} trials" if c.get("tuning", {}).get("enabled") else "no"),
                ("Random seed", c.get("seed")), ("Data version", c["version_id"].split("-")[-1]), ("Outcome", f"{j['status']}: {j['message']}")]
        f.append(kv(rows))
        ms = [m for m in ctx["models"] if m["job_id"] == j["id"]]
        skipped = {d["column"]: d["reason"] for m in ms[:1] for d in m["metrics"].get("dropped_features", [])}
        if skipped:
            f += [P("Columns left out automatically", "H3")] + bullets([f"{k}: {v}" for k, v in skipped.items()])
        leaks = ctx["leakage"].get(j["id"])
        if leaks is not None:
            f += [P("Leakage check", "H3")] + (bullets([f"{x['column']}: {x['reason']}" for x in leaks]) if leaks else [P("No columns that secretly contain the answer were found.", "small")])
        for m in ms[:1]:
            for w in m["metrics"].get("warnings", [])[:4]:
                f.append(P(esc(w), "muted"))
    return section("5. How the models were set up", f)


def results_section(ctx):
    rows, f = ctx["comparison"], []
    if not rows:
        return section("6. Model results", [P("No models to report.")])
    key = rows[0]["primary"]
    f.append(P(f"Models are ranked on data they never saw during training, using {METRIC_NAME.get(key, key)}." + (f" This report includes the {len(rows)} model(s) you selected." if ctx.get("selected_only") else "")))
    tab = [["#", "Model", "Unseen data", "Training data", "Cross-validation", "Fit", "Time (s)"]]
    for i, r in enumerate(rows, 1):
        tab.append([i, r["name"] + (" (best)" if r["id"] == ctx.get("best_id") else ""), fmt(r["score"], 3), fmt(r["train"].get(key), 3),
                    f"{fmt(r['cv']['mean'], 3)} ± {fmt(r['cv']['std'], 3)}" if r.get("cv") else "-", FIT.get(r["status"], "-"), fmt(r.get("fit_seconds"), 2)])
    f += [table(tab, [0.8, 5, 2.2, 2.2, 3, 2.8, 1.4], align_right=(2, 3, 6))]
    if ctx["comparison"][0]["task"] != "clustering" and len(rows) > 1:
        f.append(c_compare(rows, key))
    f.append(P("Is each model a healthy fit?", "H2"))
    diag = [["Model", "Verdict", "What it means"]]
    for m in ctx["models_ranked"][:12]:
        d = m["metrics"].get("diagnosis") or {}
        diag.append([m["name"], FIT.get(d.get("status"), "-"), " ".join(d.get("notes", [])[:2])])
    f.append(table(diag, [4, 3, 10]))
    ranked = ctx["models_ranked"] if ctx.get("selected_only") else ctx["models_ranked"][:1]
    for m in ranked[:8]:
        f += best_model(ctx, m, rank=ctx["models_ranked"].index(m) + 1, best=(m["id"] == ctx.get("best_id")))
    return section("6. Model results", f)


def best_model(ctx, b, rank=1, best=True):
    m, f, task = b["metrics"], [], b["task"]
    f += [PageBreak() if rank > 1 or not best else Spacer(1, 1), P(f"{'Best model' if best else f'Model #{rank}'}: {esc(b['name'])}", "H2"), P(esc(verdict(b)), "big")]
    t, tr = m.get("test", {}), m.get("train", {})
    gloss = {k: v for k, v in GLOSSARY}
    rows = [["Measure", "Unseen data", "Training data"]] + [[METRIC_NAME.get(k, k), fmt(v, 4), fmt(tr.get(k), 4)] for k, v in t.items()]
    f.append(table(rows, [6, 3.5, 3.5], align_right=(1, 2)))
    if m.get("cv"):
        f.append(P(f"Cross-validation ({m['cv']['folds']} folds): {fmt(m['cv']['mean'], 4)} ± {fmt(m['cv']['std'], 4)}. Baseline: {fmt(m.get('baseline'), 3)}.", "muted"))
    d = m.get("diagnosis") or {}
    if d:
        f += [P(f"Fit check: {FIT.get(d.get('status'), '-')}", "H3")] + bullets(d.get("notes", [])) + ([P("What you could try", "H3")] + bullets(d["suggestions"]) if d.get("suggestions") else [])
    cv = m.get("curves") or {}
    imgs = []
    if task == "classification":
        if cv.get("confusion"):
            imgs.append(c_confusion(cv["confusion"]))
        if cv.get("roc"):
            imgs.append(c_curves(cv["roc"], "fpr", "tpr", "False positive rate", "True positive rate", "ROC curve", diag=True))
        if cv.get("pr"):
            imgs.append(c_curves(cv["pr"], "recall", "precision", "Recall", "Precision", "Precision-recall curve"))
    elif task == "regression" and "actual" in cv:
        imgs += [c_actual_pred(cv), c_resid(cv)]
    for i in range(0, len(imgs), 2):
        f.append(pair(imgs[i], imgs[i + 1] if i + 1 < len(imgs) else None))
    imp = (m.get("importance") or [])[:12]
    nat = (m.get("native_importance") or [])[:12]
    if imp and max(x["importance"] for x in imp) > 0:
        f += [P("What the model relies on", "H2"), c_bar([x["feature"] for x in imp], [max(x["importance"], 0) for x in imp], "Score drop when the column is scrambled", w=11)]
    elif nat:
        f += [P("What the model relies on", "H2"), c_bar([x["feature"] for x in nat], [x["importance"] for x in nat], "Share of model importance", w=11)]
    if m.get("shap"):
        s = m["shap"]["importance"][:12]
        f += [P("Average impact of each column on predictions (SHAP)", "H3"), c_bar([x["feature"] for x in s], [x["mean_abs"] for x in s], "Mean absolute impact", w=11)]
    more = []
    if m.get("history") and m["history"].get("epoch"):
        more.append(c_loss(m["history"]))
    if m.get("learning_curve"):
        more.append(c_learning(m["learning_curve"]))
    if m.get("tuning") and m["tuning"].get("trials"):
        more.append(c_trials(m["tuning"]["trials"]))
    for i in range(0, len(more), 2):
        f.append(pair(more[i], more[i + 1] if i + 1 < len(more) else None))
    if m.get("tuning"):
        f.append(P(f"Fine-tuning tried {len(m['tuning']['trials'])} settings and found a cross-validated score of {fmt(m['tuning']['best_value'], 4)}. Best settings: {esc(m['tuning']['best_params'])}", "muted"))
    if task == "clustering" and m.get("cluster"):
        c = m["cluster"]
        f += [pair(c_cluster(c["projection"]), c_bar([("Noise" if k == "-1" else f"Group {k}") for k in c["sizes"]], list(c["sizes"].values()), "Rows per group", horizontal=False))]
        if c.get("profile"):
            keys = list(c["profile"][0].keys())
            f += [P("Average of each column per group", "H3"), table([["Group" if k == "__cluster__" else k for k in keys[:8]]] + [[fmt(r[k], 3) for k in keys[:8]] for r in c["profile"]])]
    f.append(P(f"Settings used: {esc(m.get('params'))}", "muted"))
    return f


def next_section(ctx):
    ins = ctx.get("insights") or {}
    f = [P("A short checklist based on what was found:")]
    items = list(ins.get("recommendations", []))
    b = ctx.get("best")
    if b:
        items.append("Try the model on a few realistic examples in the Prediction playground before relying on it.")
        if (b["metrics"].get("diagnosis") or {}).get("status") in ("overfitting", "mild_overfitting"):
            items.append("Collect more data, or choose a simpler model, to reduce over-fitting.")
    items.append("Re-run the analysis whenever new data arrives, and compare it with this report.")
    f += bullets(list(dict.fromkeys(items)))
    if ins.get("risks"):
        f += [P("Keep in mind", "H2")] + bullets(ins["risks"])
    return section("7. What to do next", f)


def history_section(ctx):
    rows = [["When", "Model", "Task", "Data", "Seed", "Score", "Settings"]]
    for m in ctx["models"]:
        k = (m["metrics"].get("primary_metric") or "f1")
        rows.append([dt.datetime.fromtimestamp(m["created_at"]).strftime("%d %b %H:%M"), m["name"], m["task"], m["version_id"].split("-")[-1],
                     m["config"].get("seed"), f"{METRIC_NAME.get(k, k)} {fmt((m['metrics'].get('test') or {}).get(k), 3)}",
                     ", ".join(f"{a}={fmt(b, 3) if isinstance(b, float) else b}" for a, b in list((m["metrics"].get("params") or {}).items())[:4])])
    return section("8. Experiment history", [P("Every model trained on this dataset, oldest first."), table(rows, [2.2, 3.6, 2.2, 1.3, 1.1, 3.1, 3.5])])


def activity_section(ctx):
    ev = ctx.get("events") or []
    rows = [["Time", "Agent", "What happened"]] + [[dt.datetime.fromtimestamp(e["ts"]).strftime("%d %b %H:%M"), e["agent"].replace("_", " "), e["message"]] for e in ev[-70:]]
    return section("9. What the agents did", [P("Key decisions, results and warnings recorded while working on this dataset."), table(rows, [2.4, 3, 11.6])])


def appendix_section(ctx):
    f = [P("Everything needed to reproduce these results.")]
    f.append(kv([("Dataset", ctx["dataset_name"]), ("Original file", ctx["filename"]), ("Current data version", ctx["version_label"]),
                 ("Libraries", ", ".join(f"{k} {v}" for k, v in ctx["libs"].items()))]))
    b = ctx.get("best")
    if b:
        c = b["config"]
        rows = [("Model", b.get("name") or c.get("algorithm")), ("Data version", b["version_id"].split("-")[-1]), ("Random seed", c.get("seed"))]
        if c.get("target"):
            rows.insert(1, ("Predicts", c["target"]))
        params = {k: v for k, v in (c.get("params") or {}).items()}
        if params:
            rows.append(("Algorithm settings", "; ".join(f"{str(k).replace('_', ' ')} = {v}" for k, v in params.items())))
        f += [P("Best model: how it was set up", "H2"), kv(rows),
              P("The trained model can be downloaded from the Results step and used to score new files there.", "muted")]
    f += [P("Glossary", "H2"), table([["Term", "Meaning"]] + [[a, b2] for a, b2 in GLOSSARY], [4, 13])]
    return section("10. Appendix: settings and glossary", f)
