import json

from fastapi import APIRouter, Body, HTTPException

from .. import db
from ..agents.runner import run_sync
from ..ml import trainer
from ..ml.advisor import detect_leakage, recommend_models
from ..ml.algorithms import catalogue
from ..ml.preprocessing import classify_features
from ..services import artifacts, datasets, events
from ..tools.profiling import profile_dataframe
from .common import need_dataset, need_version, sse, SafeRoute

router = APIRouter(route_class=SafeRoute, prefix="/api", tags=["training"])


@router.get("/training/algorithms")
def algorithms(task: str | None = None):
    return catalogue(task)


@router.get("/datasets/{dataset_id}/training/advice")
def advice(dataset_id: str, task: str, target: str | None = None, features: str | None = None, version: str | None = None):
    vid = need_version(dataset_id, version)
    df = datasets.load_version(dataset_id, vid)
    feats = [f for f in (features or "").split(",") if f and f in df.columns and f != target] or [c for c in df.columns if c != target]
    if task != "clustering" and (not target or target not in df.columns):
        raise HTTPException(400, "Choose a target first")
    out = {"recommendations": recommend_models(df, target, feats, task), "leakage": [], "excluded": [], "class_distribution": None}
    if task != "clustering":
        out["leakage"] = detect_leakage(df, target, feats, task)
        if task == "classification":
            vc = df[target].astype(str).value_counts()
            out["class_distribution"] = [{"label": k, "count": int(v), "pct": round(v / vc.sum() * 100, 1)} for k, v in vc.head(15).items()]
            out["imbalanced"] = bool(vc.min() / vc.sum() < 0.2)
            out["n_classes"] = int(len(vc))
    out["excluded"] = classify_features(df, feats)["dropped"]
    # optional natural-language rationale from the LLM
    from ..llm.client import get_llm
    llm = get_llm()
    if llm.available and out["recommendations"]:
        out["note"] = llm.chat("Explain in at most three plain sentences why these algorithms fit this dataset. No markdown.",
                               f"Task: {task}, rows: {len(df)}, features: {len(feats)}\n" + "\n".join(f"{r['algorithm']}: {r['reason']}" for r in out["recommendations"]), fast=True)
    return out


@router.post("/datasets/{dataset_id}/training/jobs")
def start_job(dataset_id: str, body: dict = Body(...)):
    vid = need_version(dataset_id, body.get("version"))
    df = datasets.load_version(dataset_id, vid)
    try:
        trainer.validate_config(df, body, dataset_id, vid)
    except ValueError as e:
        raise HTTPException(400, str(e))
    state = run_sync(dataset_id, "train", {"version_id": vid, "training_config": body})
    if state.get("errors"):
        raise HTTPException(400, state["errors"][-1])
    job_id = (state.get("refs") or {}).get("job_id")
    return trainer.get_job(job_id)


@router.get("/datasets/{dataset_id}/training/jobs")
def jobs(dataset_id: str):
    need_dataset(dataset_id)
    return trainer.list_jobs(dataset_id)


@router.get("/jobs/{job_id}")
def job(job_id: str):
    j = trainer.get_job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    need_dataset(j["dataset_id"])
    return j


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str):
    j = trainer.get_job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    need_dataset(j["dataset_id"])
    trainer.cancel(job_id)
    return {"ok": True}


@router.get("/jobs/{job_id}/events")
def job_events(job_id: str, after: int = 0):
    j = trainer.get_job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    need_dataset(j["dataset_id"])
    return {"events": events.events_since(j["dataset_id"], after, job_id=job_id, limit=1000), "job": j}


@router.get("/jobs/{job_id}/stream")
def job_stream(job_id: str, after: int = 0):
    j = trainer.get_job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    need_dataset(j["dataset_id"])

    def fetch(last):
        if last is None:
            return (after, [])
        return events.events_since(j["dataset_id"], last, job_id=job_id, limit=300)

    def done():
        row = db.one("SELECT status FROM jobs WHERE id=?", (job_id,))
        return bool(row) and row["status"] in ("completed", "failed", "cancelled")
    return sse(fetch, done, interval=0.5)
