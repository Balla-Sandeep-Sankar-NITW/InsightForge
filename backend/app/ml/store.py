"""Persist trained model bundles (joblib) and their records."""
import pickle
import platform

import joblib
import sklearn

from .. import db
from ..config import settings


def save_model(dataset_id: str, version_id: str, job_id: str, name: str, algo: str, task: str, cfg: dict,
               metrics: dict, bundle: dict, mlflow_run_id: str | None = None) -> dict:
    mid = db.new_id("mdl")
    folder = settings.models_dir / mid
    folder.mkdir(parents=True, exist_ok=True)
    bundle["meta"] = {"versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
                      "seed": cfg.get("seed"), "model_id": mid}
    joblib.dump(bundle, folder / "model.joblib")
    db.execute("INSERT INTO models(id, dataset_id, version_id, job_id, name, algorithm, task, config, metrics, path, "
               "mlflow_run_id, is_best, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (mid, dataset_id, version_id, job_id, name, algo, task, db.dumps(cfg), db.dumps(metrics),
                str(folder / "model.joblib"), mlflow_run_id, 0, db.now()))
    return get_model(mid)


def get_model(model_id: str) -> dict | None:
    m = db.one("SELECT * FROM models WHERE id=?", (model_id,))
    if not m:
        return None
    m["config"] = db.loads(m["config"], {})
    m["metrics"] = db.loads(m["metrics"], {})
    return m


def list_models(dataset_id: str, job_id: str | None = None) -> list[dict]:
    if job_id:
        rows = db.query("SELECT id FROM models WHERE dataset_id=? AND job_id=? ORDER BY created_at", (dataset_id, job_id))
    else:
        rows = db.query("SELECT id FROM models WHERE dataset_id=? ORDER BY created_at", (dataset_id,))
    return [get_model(r["id"]) for r in rows]


def update_metrics(model_id: str, metrics: dict) -> None:
    db.execute("UPDATE models SET metrics=? WHERE id=?", (db.dumps(metrics), model_id))


def load_bundle(model_id: str) -> dict:
    m = db.one("SELECT path FROM models WHERE id=?", (model_id,))
    if not m:
        raise KeyError("Model not found")
    return joblib.load(m["path"])


def export_bytes(model_id: str, fmt: str) -> bytes:
    bundle = load_bundle(model_id)
    if fmt == "pkl":
        return pickle.dumps(bundle)
    import io
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()
