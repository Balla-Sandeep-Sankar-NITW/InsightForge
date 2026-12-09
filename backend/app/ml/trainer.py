"""Training jobs run in a background thread pool (not inside the agent graph)."""
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .. import db
from ..config import settings
from ..services import datasets, events
from .algorithms import ALGOS
from .clustering import run_clustering
from .metrics import PRIMARY, plain
from .runtime import CANCEL, JobCancelled, JobContext
from .supervised import run_supervised

_pool = ThreadPoolExecutor(max_workers=settings.train_workers, thread_name_prefix="train")


def validate_config(df, cfg: dict, dataset_id: str, version_id: str) -> dict:
    """Normalise a user supplied config and raise ValueError with a clear message when it cannot work."""
    task = cfg.get("task")
    if task not in ("classification", "regression", "clustering"):
        raise ValueError("Task must be classification, regression or clustering.")
    algo = cfg.get("algorithm") or "auto"
    if algo != "auto" and (algo not in ALGOS or task not in ALGOS[algo]["tasks"]):
        raise ValueError(f"'{algo}' does not support {task}.")
    target = cfg.get("target")
    if task != "clustering":
        if not target or target not in df.columns:
            raise ValueError("Choose a target column (Y).")
    feats = [f for f in (cfg.get("features") or []) if f in df.columns and f != target]
    if not feats and task != "clustering" and not cfg.get("features"):
        feats = [c for c in df.columns if c != target]
    if not feats:
        raise ValueError("Choose at least one feature column (X).")
    ts = float(cfg.get("test_size", 0.2))
    if not 0.05 <= ts <= 0.5:
        raise ValueError("Test size must be between 0.05 and 0.5.")
    tune = cfg.get("tuning") or {}
    return {
        "dataset_id": dataset_id, "version_id": version_id, "task": task, "target": target if task != "clustering" else None,
        "features": feats, "algorithm": algo, "params": cfg.get("params") or {}, "test_size": ts,
        "cv_folds": int(cfg.get("cv_folds", 5) or 0), "scaling": cfg.get("scaling") or "auto",
        "imbalance": cfg.get("imbalance") or "none", "seed": int(cfg.get("seed", 42)),
        "tuning": {"enabled": bool(tune.get("enabled")), "n_trials": max(3, min(int(tune.get("n_trials", 20)), 200)),
                   "timeout": max(10, min(int(tune.get("timeout", 120)), 1800))},
        "reduction": ({"method": "pca", "variance": min(max(float((cfg.get("reduction") or {}).get("variance", 0.95)), 0.5), 0.999)}
                      if (cfg.get("reduction") or {}).get("method") == "pca" and task != "clustering" else None),
        "live_curves": bool(cfg.get("live_curves", True)), "automl_algorithms": cfg.get("automl_algorithms"),
        "name": cfg.get("name") or "",
    }


def create_job(dataset_id: str, version_id: str, cfg: dict) -> str:
    job_id = db.new_id("job")
    db.execute("INSERT INTO jobs(id, dataset_id, version_id, config, status, progress, message, created_at) VALUES(?,?,?,?,?,?,?,?)",
               (job_id, dataset_id, version_id, db.dumps(cfg), "queued", 0, "Queued", db.now()))
    CANCEL.setdefault(job_id, __import__("threading").Event())
    return job_id


def submit(job_id: str) -> None:
    _pool.submit(_run, job_id)


def get_job(job_id: str) -> dict | None:
    j = db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if j:
        j["config"] = db.loads(j["config"], {})
        j["model_ids"] = db.loads(j["model_ids"], [])
    return j


def list_jobs(dataset_id: str) -> list[dict]:
    return [get_job(r["id"]) for r in db.query("SELECT id FROM jobs WHERE dataset_id=? ORDER BY created_at DESC", (dataset_id,))]


def cancel(job_id: str) -> None:
    if job_id in CANCEL:
        CANCEL[job_id].set()
    j = get_job(job_id)
    if j and j["status"] == "queued":
        db.execute("UPDATE jobs SET status='cancelled', message='Cancelled', finished_at=? WHERE id=?", (db.now(), job_id))


def _run(job_id: str) -> None:
    job = get_job(job_id)
    did, cfg = job["dataset_id"], job["config"]
    if job["status"] == "cancelled":
        return
    ctx = JobContext(job_id, did)
    db.execute("UPDATE jobs SET status='running', started_at=?, message='Starting' WHERE id=?", (db.now(), job_id))
    events.set_status(did, "ml_training", "running", "Training models in the background")
    try:
        df = datasets.load_version(did, cfg["version_id"])
        ctx.log(f"Training job started: {cfg['task']} / {cfg['algorithm']}")
        records = run_clustering(ctx, df, cfg) if cfg["task"] == "clustering" else run_supervised(ctx, df, cfg)
        key = PRIMARY[cfg["task"]]
        best = max(records, key=lambda r: r["metrics"]["test"].get(key, float("-inf")))
        db.execute("UPDATE jobs SET status='completed', progress=100, message=?, model_ids=?, finished_at=? WHERE id=?",
                   (f"Trained {len(records)} model(s). Best: {best['name']}", db.dumps([r["id"] for r in records]), db.now(), job_id))
        ctx.log(f"Training finished. Best model: {best['name']} ({plain(key)} {best['metrics']['test'].get(key, float('nan')):.2f} on unseen data)", kind="result",
                data={"done": True, "best_model_id": best["id"]})
        events.set_status(did, "ml_training", "completed", f"Trained {len(records)} model{'s' if len(records) != 1 else ''}; best: {best['name']}")
        try:
            from ..agents.runner import run_async
            run_async(did, "post_training", {"job_id": job_id, "model_ids": [r["id"] for r in records]})
        except Exception as e:  # never fail the job because of the follow-up pipeline
            ctx.log(f"Could not start evaluation: {e}", level="warning")
    except JobCancelled:
        db.execute("UPDATE jobs SET status='cancelled', message='Cancelled by user', finished_at=? WHERE id=?", (db.now(), job_id))
        ctx.log("Training cancelled", level="warning", data={"done": True})
        events.set_status(did, "ml_training", "waiting", "Last training run was cancelled")
    except Exception as e:
        tb = traceback.format_exc()
        db.execute("UPDATE jobs SET status='failed', error=?, message=?, finished_at=? WHERE id=?",
                   (str(e)[:500], f"Failed: {str(e)[:200]}", db.now(), job_id))
        ctx.log(f"Training failed: {e}", level="error", kind="error", data={"done": True, "trace": tb[-1500:]})
        events.set_status(did, "ml_training", "failed", str(e)[:200])
