"""Unsupervised training: K-Means, Agglomerative, Gaussian Mixture, DBSCAN."""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from . import tracking
from .algorithms import ALGOS, clean_params, make_estimator
from .metrics import clustering_metrics
from .preprocessing import build_preprocessor, build_schema, classify_features, resolve_scaling
from .store import save_model

warnings.filterwarnings("ignore")


class ClusterAssigner(BaseEstimator):
    """Assigns new rows to the nearest cluster centre (works for every clustering algorithm)."""

    def fit(self, X, labels):
        X, labels = np.asarray(X), np.asarray(labels)
        ids = sorted(set(labels) - {-1})
        self.ids_ = np.array(ids)
        self.centers_ = np.vstack([X[labels == i].mean(axis=0) for i in ids]) if ids else np.zeros((1, X.shape[1]))
        return self

    def predict(self, X):
        X = np.asarray(X)
        d = ((X[:, None, :] - self.centers_[None, :, :]) ** 2).sum(-1)
        return self.ids_[d.argmin(1)] if len(self.ids_) else np.zeros(len(X), dtype=int)


def _fit_labels(algo, task, params, Xt, seed):
    est = make_estimator(algo, task, params, seed, False, len(Xt))
    labels = est.fit_predict(Xt) if hasattr(est, "fit_predict") else est.fit(Xt).predict(Xt)
    return np.asarray(labels)


def run_clustering(ctx, df: pd.DataFrame, cfg: dict) -> list[dict]:
    features = [f for f in cfg["features"] if f in df.columns]
    X = df[features].reset_index(drop=True)
    kinds = classify_features(X, features)
    used = kinds["num"] + kinds["date"] + kinds["cat"]
    warns = [f"Excluded '{d['column']}': {d['reason']}." for d in kinds["dropped"]]
    if not used:
        raise ValueError("None of the selected features can be used for clustering.")
    if len(X) < 10:
        raise ValueError("Clustering needs at least 10 rows.")
    algos = [cfg["algorithm"]] if cfg["algorithm"] != "auto" else ["kmeans", "gmm", "agglomerative" if len(X) <= 8000 else "dbscan"]
    records = []
    for i, algo in enumerate(algos):
        ctx.check()
        ctx.progress(100 * i / len(algos), f"Clustering with {ALGOS[algo]['label']}")
        params = clean_params(algo, cfg.get("params") if cfg["algorithm"] != "auto" else {})
        prep = build_preprocessor(kinds, resolve_scaling(cfg.get("scaling"), True))
        Xt = prep.fit_transform(X)
        sweep = None
        if "n_clusters" in params and params["n_clusters"] < 2:
            sweep = []
            rng = np.random.default_rng(cfg["seed"])
            idx = rng.choice(len(Xt), min(len(Xt), 3000), replace=False)
            Xs = Xt[idx]
            best_k, best_s = 2, -1
            for kk in range(2, min(10, len(Xs) - 1) + 1):
                ctx.check()
                lab = _fit_labels(algo, "clustering", {**params, "n_clusters": kk}, Xs, cfg["seed"])
                m = clustering_metrics(Xs, lab)
                inertia = float(KMeans(kk, n_init=3, random_state=cfg["seed"]).fit(Xs).inertia_) if algo == "kmeans" else None
                sweep.append({"k": kk, "silhouette": m.get("silhouette"), "inertia": inertia})
                ctx.metric(model=ALGOS[algo]["label"], epoch=kk, train_loss=inertia, val_loss=None, val_score=m.get("silhouette"), score_name="silhouette")
                if m.get("silhouette", -1) > best_s:
                    best_s, best_k = m["silhouette"], kk
            params["n_clusters"] = best_k
            ctx.log(f"{ALGOS[algo]['label']}: chose {best_k} groups because they were the most clearly separated", kind="decision")
        labels = _fit_labels(algo, "clustering", params, Xt, cfg["seed"])
        m = clustering_metrics(Xt, labels)
        sizes = pd.Series(labels).value_counts().sort_index()
        assigner = ClusterAssigner().fit(Xt, labels)
        pipe = Pipeline([("prep", prep), ("model", assigner)])
        proj = PCA(2, random_state=cfg["seed"]).fit(Xt)
        pi = np.random.default_rng(0).choice(len(Xt), min(len(Xt), 2000), replace=False)
        pts = proj.transform(Xt[pi])
        d = X.copy(); d["__cluster__"] = labels
        num_cols = [c for c in kinds["num"]]
        profile = d.groupby("__cluster__")[num_cols].mean().round(4).reset_index().to_dict("records") if num_cols else []
        metrics = {
            "primary_metric": "silhouette", "test": m, "train": m, "cv": None, "baseline": None, "curves": {},
            "cluster": {"sizes": {str(k_): int(v) for k_, v in sizes.items()}, "projection": {"x": pts[:, 0].tolist(), "y": pts[:, 1].tolist(), "label": labels[pi].tolist()},
                        "explained_variance": proj.explained_variance_ratio_.tolist(), "profile": profile, "sweep": sweep},
            "diagnosis": {"status": "good" if m.get("silhouette", 0) >= 0.25 else "weak", "gap": 0, "suggestions": [],
                          "notes": [f"Silhouette {m.get('silhouette', float('nan')):.2f}: " + (
                              "clusters are reasonably well separated." if m.get("silhouette", 0) >= 0.5 else
                              "clusters overlap somewhat." if m.get("silhouette", 0) >= 0.25 else
                              "clusters are weakly separated; the data may not have natural groups.")]},
            "params": params, "n_train": len(X), "n_features": len(used), "dropped_features": kinds["dropped"],
            "warnings": warns, "history": None, "importance": [], "native_importance": [], "tuning": None,
            "schema": build_schema(X, kinds), "classes": [],
        }
        bundle = {"pipeline": pipe, "label_encoder": None, "classes": [], "task": "clustering", "features": used,
                  "all_features": features, "target": None, "kinds": kinds, "schema": metrics["schema"]}
        label = ALGOS[algo]["label"]
        run_id = tracking.log_run(cfg["dataset_id"], label, {"algorithm": algo, **params}, {"test": m}, None,
                                  {"task": "clustering", "dataset_version": cfg["version_id"], "job_id": ctx.job_id})
        records.append(save_model(cfg["dataset_id"], cfg["version_id"], ctx.job_id, label, algo, "clustering", cfg, metrics, bundle, run_id))
        ctx.log(f"{label}: found {m.get('n_clusters')} groups (separation score {m.get('silhouette', float('nan')):.2f})", kind="result",
                data={"model_id": records[-1]["id"], "algorithm": algo})
    return records
