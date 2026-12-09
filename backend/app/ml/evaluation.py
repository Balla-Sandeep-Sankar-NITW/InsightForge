"""Model comparison and learning-curve helpers used by the Evaluation agent and API."""
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve

from .metrics import CV_SCORING, PRIMARY
from .tuning import make_cv, make_cv_pipeline

warnings.filterwarnings("ignore")


def comparison_rows(models: list[dict]) -> list[dict]:
    rows = []
    for m in models:
        mt = m["metrics"]
        key = mt.get("primary_metric", PRIMARY.get(m["task"], "f1"))
        rows.append({"id": m["id"], "name": m["name"], "algorithm": m["algorithm"], "task": m["task"], "is_best": bool(m["is_best"]),
                     "train": mt.get("train", {}), "test": mt.get("test", {}), "cv": mt.get("cv"), "primary": key,
                     "score": (mt.get("test") or {}).get(key), "status": (mt.get("diagnosis") or {}).get("status"),
                     "fit_seconds": mt.get("fit_seconds"), "created_at": m["created_at"], "job_id": m["job_id"],
                     "tuned": bool(mt.get("tuning"))})
    return sorted(rows, key=lambda r: -(r["score"] if r["score"] is not None else -1e9))


def prepare_xy(df: pd.DataFrame, bundle: dict):
    feats, target, task = bundle["all_features"], bundle["target"], bundle["task"]
    d = df[feats + ([target] if target else [])].copy()
    if target:
        d = d.dropna(subset=[target])
    X = d[feats].reset_index(drop=True)
    if task == "classification":
        y = bundle["label_encoder"].transform(d[target].astype(str))
    elif task == "regression":
        y = pd.to_numeric(d[target], errors="coerce").to_numpy(dtype=float)
    else:
        y = None
    return X, y


def compute_learning_curve(model: dict, bundle: dict, df: pd.DataFrame) -> dict:
    cfg, task = model["config"], model["task"]
    X, y = prepare_xy(df, bundle)
    if len(X) > 4000:
        idx = np.random.default_rng(cfg["seed"]).choice(len(X), 4000, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    pipe = make_cv_pipeline(bundle["kinds"], model["algorithm"], task, model["metrics"]["params"], cfg, y, len(X))
    sizes, tr, va = learning_curve(pipe, X, y, train_sizes=np.linspace(0.2, 1.0, 5), cv=make_cv(task, y, 3, cfg["seed"]),
                                   scoring=CV_SCORING[task], n_jobs=1, shuffle=True, random_state=cfg["seed"])
    return {"sizes": sizes.tolist(), "train_mean": tr.mean(1).tolist(), "train_std": tr.std(1).tolist(),
            "val_mean": va.mean(1).tolist(), "val_std": va.std(1).tolist(), "scoring": CV_SCORING[task]}
