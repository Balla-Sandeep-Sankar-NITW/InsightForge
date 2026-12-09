import io

import pandas as pd
from ..config import settings
from fastapi import APIRouter, Body, File, HTTPException, Response, UploadFile

from .. import db
from ..agents.runner import run_async
from ..ml import checks, explain, plots, predict, store, trainer
from ..ml.evaluation import comparison_rows, compute_learning_curve, prepare_xy
from ..ml.metrics import PRIMARY
from ..services import artifacts, datasets
from .common import need_dataset, SafeRoute

router = APIRouter(route_class=SafeRoute, prefix="/api", tags=["models"])


def need_model(model_id: str) -> dict:
    m = store.get_model(model_id)
    if not m:
        raise HTTPException(404, "Model not found")
    need_dataset(m["dataset_id"])
    return m


@router.get("/datasets/{dataset_id}/models")
def models(dataset_id: str):
    need_dataset(dataset_id)
    ms = store.list_models(dataset_id)
    rows = comparison_rows(ms)
    from ..ml.plots import comparison
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    figs = {t: comparison(rs[:10], PRIMARY[t]) for t, rs in groups.items() if t != "clustering"}
    _, ev = artifacts.latest(dataset_id, "evaluation")
    return {"models": rows, "comparison_figures": figs, "evaluation": ev}


@router.get("/datasets/{dataset_id}/experiments")
def experiments(dataset_id: str):
    need_dataset(dataset_id)
    out = []
    for m in reversed(store.list_models(dataset_id)):
        mt = m["metrics"]
        out.append({"id": m["id"], "name": m["name"], "algorithm": m["algorithm"], "task": m["task"], "job_id": m["job_id"],
                    "version_id": m["version_id"], "created_at": m["created_at"], "mlflow_run_id": m["mlflow_run_id"],
                    "seed": m["config"].get("seed"), "params": mt.get("params"), "test": mt.get("test"), "cv": mt.get("cv"),
                    "config": m["config"], "is_best": bool(m["is_best"]), "tuned": bool(mt.get("tuning"))})
    return {"experiments": out, "mlflow_hint": "mlflow ui --backend-store-uri <your DATABASE_URL>" if settings.database_url else "mlflow ui --backend-store-uri sqlite:///<DATA_DIR>/insightforge.sqlite3"}


@router.post("/datasets/{dataset_id}/evaluate")
def evaluate(dataset_id: str, body: dict = Body(default={})):
    need_dataset(dataset_id)
    ms = store.list_models(dataset_id)
    if not ms:
        raise HTTPException(400, "Train a model first")
    ids = body.get("model_ids") or [ms[-1]["id"]]
    run_async(dataset_id, "evaluate", {"refs": {"model_ids": ids}})
    return {"started": True}


@router.get("/models/{model_id}")
def get_model(model_id: str):
    m = need_model(model_id)
    m["metrics"] = {k: v for k, v in m["metrics"].items() if k not in ("shap",)}
    return m


@router.get("/models/{model_id}/plots")
def model_plots(model_id: str):
    m = need_model(model_id)
    out = plots.model_plots(m["metrics"])
    if m["metrics"].get("learning_curve"):
        out["learning_curve"] = plots.learning_curve(m["metrics"]["learning_curve"])
    return out


@router.post("/models/{model_id}/learning-curve")
def learning(model_id: str):
    m = need_model(model_id)
    if m["task"] == "clustering":
        raise HTTPException(400, "Learning curves apply to supervised models")
    df = datasets.load_version(m["dataset_id"], m["version_id"])
    lc = compute_learning_curve(m, store.load_bundle(model_id), df)
    m["metrics"]["learning_curve"] = lc
    store.update_metrics(model_id, m["metrics"])
    return {"figure": plots.learning_curve(lc), "data": lc}


@router.get("/models/{model_id}/shap")
def shap_values(model_id: str):
    m = need_model(model_id)
    if m["task"] == "clustering":
        return {"available": False, "error": "SHAP is available for classification and regression models."}
    cached = m["metrics"].get("shap")
    if not cached:
        try:
            bundle = store.load_bundle(model_id)
            X, _ = prepare_xy(datasets.load_version(m["dataset_id"], m["version_id"]), bundle)
            cached = explain.compute_shap(bundle, m["algorithm"], X.sample(min(len(X), 200), random_state=0))
            m["metrics"]["shap"] = cached
            store.update_metrics(model_id, m["metrics"])
        except Exception as e:
            return {"available": False, "error": f"SHAP could not be computed for this model: {type(e).__name__}: {str(e)[:160]}"}
    return {"available": True, "rows_used": cached["rows_used"], "bar": plots.shap_bar(cached["importance"]),
            "beeswarm": plots.shap_beeswarm(cached["points"]), "importance": cached["importance"][:20]}


@router.get("/models/{model_id}/schema")
def schema(model_id: str):
    m = need_model(model_id)
    b = store.load_bundle(model_id)
    return {"schema": b["schema"], "task": b["task"], "classes": b["classes"], "target": b["target"], "name": m["name"]}


@router.post("/models/{model_id}/predict")
def do_predict(model_id: str, body: dict = Body(...)):
    need_model(model_id)
    try:
        return predict.predict_one(store.load_bundle(model_id), body.get("values") or {})
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"Prediction failed: {e}")


@router.get("/models/{model_id}/download")
def download(model_id: str, format: str = "joblib"):
    m = need_model(model_id)
    if format not in ("joblib", "pkl"):
        raise HTTPException(400, "format must be joblib or pkl")
    name = f"{m['algorithm']}_{model_id}.{format}"
    return Response(store.export_bytes(model_id, format), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/models/{model_id}/rerun")
def rerun(model_id: str):
    """Reproduce a run: same dataset version, seed, algorithm and the exact hyper-parameters it used."""
    m = need_model(model_id)
    cfg = {**m["config"], "algorithm": m["algorithm"], "params": m["metrics"].get("params") or {}, "tuning": {"enabled": False},
           "automl_algorithms": None}
    df = datasets.load_version(m["dataset_id"], m["version_id"])
    try:
        cfg = trainer.validate_config(df, cfg, m["dataset_id"], m["version_id"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    from ..agents.runner import run_sync
    state = run_sync(m["dataset_id"], "train", {"version_id": m["version_id"], "training_config": cfg})
    return trainer.get_job((state.get("refs") or {}).get("job_id"))


@router.delete("/models/{model_id}")
def delete(model_id: str):
    m = need_model(model_id)
    db.execute("DELETE FROM models WHERE id=?", (model_id,))
    if m.get("path"):
        from pathlib import Path
        Path(m["path"]).unlink(missing_ok=True)
    return {"ok": True}


@router.get("/models/{model_id}/checks/{kind}")
def model_checks(model_id: str, kind: str, features: str | None = None):
    """Threshold tuning, calibration, lift and partial dependence on the model's own hold-out rows."""
    m = need_model(model_id)
    if kind not in checks.KINDS:
        raise HTTPException(404, "Unknown check")
    try:
        df = datasets.load_version(m["dataset_id"], m["version_id"])
        bundle = store.load_bundle(model_id)
        return checks.pdp(m, bundle, df, [f for f in (features or "").split(",") if f] or None) if kind == "pdp" else checks.KINDS[kind](m, bundle, df)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"This check could not be computed: {type(e).__name__}: {str(e)[:160]}")


@router.post("/models/{model_id}/predict-batch")
async def predict_batch(model_id: str, file: UploadFile = File(...), preview: bool = False):
    """Score a new file with a trained model. Returns the table with prediction columns as CSV (or a preview as JSON)."""
    m = need_model(model_id)
    try:
        df = datasets.read_upload(file.filename or "new.csv", await file.read())
        out, warn = checks.predict_frame(store.load_bundle(model_id), df)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not score this file: {type(e).__name__}: {str(e)[:160]}")
    if preview:
        return {**datasets.preview(out, 1, 10), "warnings": warn}
    return Response(out.to_csv(index=False).encode("utf-8"), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="scored_{m["algorithm"]}.csv"'})
