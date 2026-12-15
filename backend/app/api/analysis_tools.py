"""Analysis workbench: dimensionality reduction, statistics, feature selection, time series, anomalies, combining tables."""
import json

import pandas as pd
from fastapi import APIRouter, Body, HTTPException

from ..agents.cleaning import apply_user_ops  # noqa: F401
from ..ml import anomaly, reduction, selection, timeseries
from ..services import datasets, events
from ..tools import stats
from ..utils import rcache
from .analysis import after_new_version
from .common import SafeRoute, need_dataset, need_version

router = APIRouter(route_class=SafeRoute, prefix="/api/datasets/{dataset_id}/analysis", tags=["analysis tools"])


def _df(dataset_id, body):
    vid = need_version(dataset_id, body.get("version"))
    return vid, datasets.load_version(dataset_id, vid)


def _run(fn, *a, **k):
    try:
        return fn(*a, **k)
    except HTTPException:
        raise
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # statistical libraries raise many kinds of errors on odd data
        raise HTTPException(400, f"This analysis could not be completed with the chosen columns: {type(e).__name__}: {str(e)[:160]}")


def _memo(name, vid, body, compute):
    """Read-only analyses depend only on the (immutable) data version and the request, so repeating one returns the stored answer."""
    return rcache.cached((name, vid, json.dumps(body, sort_keys=True, default=str)), compute)


def _save(dataset_id, vid, out, kind, note, detail):
    ver = datasets.save_version(dataset_id, out, vid, kind, [{"type": kind, "status": "applied", "detail": detail}], note)
    events.emit(dataset_id, "cleaning", detail, kind="tool")
    after_new_version(dataset_id, ver["id"])
    return ver


# --------------------------------------------------------------------------------------- dimensionality reduction
@router.get("/reduction/methods")
def reduction_methods(dataset_id: str):
    need_dataset(dataset_id)
    return {"methods": reduction.catalogue(), "umap_available": reduction.UMAP_OK}


@router.post("/reduction/run")
def reduction_run(dataset_id: str, body: dict = Body(...)):
    vid = need_version(dataset_id, body.get("version"))

    def compute():
        df = datasets.load_version(dataset_id, vid)
        res = _run(reduction.run_reduction, df, body.get("features") or [c for c in df.columns], body.get("method", "pca"), int(body.get("n_components", 3)),
                   body.get("color") or None, body.get("target") or None, body.get("params") or {}, int(body.get("seed", 42)))
        events.emit(dataset_id, "eda", f"Reduced {res['n_features']} columns with {res['label']}", kind="tool")
        return res
    return _memo("reduction", vid, body, compute)


@router.post("/reduction/apply")
def reduction_apply(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    out, detail = _run(reduction.apply_reduction, df, body.get("features") or list(df.columns), body.get("method", "pca"), int(body.get("n_components", 3)),
                       body.get("params") or {}, body.get("target") or None, bool(body.get("keep_originals", True)), int(body.get("seed", 42)))
    return {"version": _save(dataset_id, vid, out, "reduce", f"Dimensionality reduction ({body.get('method', 'pca')})", detail), "detail": detail}


# --------------------------------------------------------------------------------------- statistics
@router.post("/stats")
def stats_run(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    kind = body.get("kind")
    alpha = float(body.get("alpha", 0.05))
    for c in [body.get(k) for k in ("value", "group", "a", "b", "column", "target")] + list(body.get("features") or []):
        if c and c not in df.columns:
            raise HTTPException(400, f"Column '{c}' was not found.")
    runners = {"compare": lambda: _run(stats.compare_groups, df, body.get("value"), body.get("group"), alpha),
               "associate": lambda: _run(stats.associate, df, body.get("a"), body.get("b"), alpha),
               "normality": lambda: _run(stats.normality, df, body.get("column"), alpha),
               "regression": lambda: _run(stats.regression, df, body.get("target"), body.get("features") or [], alpha)}
    if kind not in runners:
        raise HTTPException(400, "Unknown test.")
    return _memo("stats", vid, body, runners[kind])


# --------------------------------------------------------------------------------------- feature selection
@router.post("/select-features")
def select_features(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    target, task = body.get("target"), body.get("task", "classification")
    if not target or target not in df.columns:
        raise HTTPException(400, "Choose a target column.")
    return _memo("select", vid, body, lambda: _run(selection.select_features, df, target, task, body.get("features") or [c for c in df.columns if c != target], body.get("methods")))


# --------------------------------------------------------------------------------------- time series
@router.post("/timeseries")
def timeseries_run(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    for k in ("date", "value"):
        if body.get(k) not in df.columns:
            raise HTTPException(400, f"Choose the {k} column.")
    return _memo("timeseries", vid, body, lambda: _run(timeseries.analyze, df, body["date"], body["value"], body.get("agg", "mean"), body.get("freq", "auto"), int(body.get("horizon", 12))))


# --------------------------------------------------------------------------------------- anomalies
@router.get("/anomalies/methods")
def anomaly_methods(dataset_id: str):
    need_dataset(dataset_id)
    return [{"key": k, "label": v[0], "desc": v[1]} for k, v in anomaly.METHODS.items()]


@router.post("/anomalies")
def anomalies_run(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    return _memo("anomalies", vid, body, lambda: _run(anomaly.detect, df, body.get("features") or list(df.columns), body.get("method", "isolation_forest"), float(body.get("contamination", 0.02))))


@router.post("/anomalies/apply")
def anomalies_apply(dataset_id: str, body: dict = Body(...)):
    vid, df = _df(dataset_id, body)
    out, detail = _run(anomaly.apply, df, body.get("features") or list(df.columns), body.get("method", "isolation_forest"), float(body.get("contamination", 0.02)), body.get("mode", "flag"))
    return {"version": _save(dataset_id, vid, out, "edit", "Anomaly detection", detail), "detail": detail}


# --------------------------------------------------------------------------------------- combine tables
@router.post("/combine")
def combine(dataset_id: str, body: dict = Body(...)):
    """Join (match rows by key columns) or append (stack rows) another dataset of yours onto this one."""
    vid, df = _df(dataset_id, body)
    other_id = body.get("other_id")
    if not other_id or other_id == dataset_id:
        raise HTTPException(400, "Choose a different dataset to combine with.")
    need_dataset(other_id)
    other = datasets.load_version(other_id)
    mode = body.get("mode", "join")
    if mode == "append":
        out = pd.concat([df, other], ignore_index=True, sort=False)
        detail = f"Appended {len(other):,} rows from '{datasets.get_dataset(other_id)['name']}' ({len(df):,} → {len(out):,} rows; {len(set(other.columns) - set(df.columns))} new columns)"
    else:
        lo, ro = body.get("left_on") or [], body.get("right_on") or body.get("left_on") or []
        lo, ro = ([lo] if isinstance(lo, str) else lo), ([ro] if isinstance(ro, str) else ro)
        if not lo or len(lo) != len(ro) or any(c not in df.columns for c in lo) or any(c not in other.columns for c in ro):
            raise HTTPException(400, "Choose matching key columns that exist in both tables.")
        how = body.get("how", "left")
        if how not in ("left", "inner", "outer", "right"):
            raise HTTPException(400, "Unknown join type.")
        if other.duplicated(subset=ro).any() and how in ("left", "inner"):
            dup = int(other.duplicated(subset=ro).sum())
            if len(df) * 3 < len(df.merge(other.head(5000), left_on=lo, right_on=ro, how=how)):
                raise HTTPException(400, f"The key {', '.join(ro)} is not unique in the other table ({dup} repeated values), so rows would be multiplied. Choose a unique key or clean it first.")
        out = df.merge(other, how=how, left_on=lo, right_on=ro, suffixes=("", "_other"))
        matched = int(out[[c for c in other.columns if c not in ro]].notna().any(axis=1).sum()) if len(out) else 0
        detail = f"{how.title()} join with '{datasets.get_dataset(other_id)['name']}' on {', '.join(lo)}: {len(df):,} → {len(out):,} rows; {matched:,} rows found a match"
    if len(out) > 5_000_000:
        raise HTTPException(400, "The result would be too large.")
    return {"version": _save(dataset_id, vid, out, "combine", f"Combined with {datasets.get_dataset(other_id)['name']}", detail), "detail": detail}
