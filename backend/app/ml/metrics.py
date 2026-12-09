"""Metric computation. All pure functions."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, explained_variance_score, f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error, median_absolute_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve, silhouette_score)

PRIMARY = {"classification": "f1", "regression": "r2", "clustering": "silhouette"}
CV_SCORING = {"classification": "f1_weighted", "regression": "r2"}
HIGHER_IS_BETTER = {"accuracy": True, "f1": True, "r2": True, "silhouette": True, "rmse": False, "mae": False}


def classification_metrics(y, pred, proba=None, k=2) -> dict:
    m = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "precision": precision_score(y, pred, average="weighted", zero_division=0),
         "recall": recall_score(y, pred, average="weighted", zero_division=0),
         "f1": f1_score(y, pred, average="weighted", zero_division=0),
         "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        m["mcc"] = matthews_corrcoef(y, pred)
    except Exception:
        pass
    if proba is not None:
        try:
            if k == 2:
                m["roc_auc"] = roc_auc_score(y, proba[:, 1])
            elif len(np.unique(y)) == k:
                m["roc_auc"] = roc_auc_score(y, proba, multi_class="ovr", average="weighted", labels=list(range(k)))
            m["log_loss"] = log_loss(y, proba, labels=list(range(k)))
        except Exception:
            pass
    return {k_: float(v) for k_, v in m.items()}


def regression_metrics(y, pred) -> dict:
    mse = mean_squared_error(y, pred)
    m = {"r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred), "mse": mse, "rmse": float(np.sqrt(mse)),
         "median_ae": median_absolute_error(y, pred), "explained_variance": explained_variance_score(y, pred)}
    nz = np.abs(y) > 1e-9
    if nz.any():
        m["mape"] = float(np.mean(np.abs((y[nz] - pred[nz]) / y[nz])) * 100)
    return {k: float(v) for k, v in m.items()}


def _thin(a, n=150):
    a = np.asarray(a)
    if len(a) <= n:
        return a
    return a[np.linspace(0, len(a) - 1, n).astype(int)]


def classification_curves(y, proba, class_names: list[str]) -> dict:
    k = len(class_names)
    out = {"confusion": None, "roc": [], "pr": []}
    pred = proba.argmax(1)
    out["confusion"] = {"labels": class_names, "matrix": confusion_matrix(y, pred, labels=list(range(k))).tolist()}
    targets = [1] if k == 2 else list(range(min(k, 8)))
    for c in targets:
        yt = (y == c).astype(int)
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        fpr, tpr, _ = roc_curve(yt, proba[:, c])
        pr, rc, _ = precision_recall_curve(yt, proba[:, c])
        name = class_names[c]
        out["roc"].append({"class": name, "fpr": _thin(fpr).tolist(), "tpr": _thin(tpr).tolist(),
                           "auc": float(roc_auc_score(yt, proba[:, c]))})
        out["pr"].append({"class": name, "precision": _thin(pr).tolist(), "recall": _thin(rc).tolist()})
    return out


def regression_curves(y, pred, n=800) -> dict:
    idx = np.random.default_rng(0).choice(len(y), min(n, len(y)), replace=False)
    return {"actual": y[idx].tolist(), "predicted": pred[idx].tolist(), "residuals": (y - pred)[idx].tolist()}


def clustering_metrics(X, labels, sample=3000) -> dict:
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    out = {"n_clusters": n_clusters, "noise_pct": float((~mask).mean() * 100)}
    if n_clusters >= 2 and mask.sum() > n_clusters:
        Xm, lm = X[mask], labels[mask]
        if len(Xm) > sample:
            idx = np.random.default_rng(0).choice(len(Xm), sample, replace=False)
            Xs, ls = Xm[idx], lm[idx]
        else:
            Xs, ls = Xm, lm
        if len(set(ls)) >= 2:
            out["silhouette"] = float(silhouette_score(Xs, ls))
            out["davies_bouldin"] = float(davies_bouldin_score(Xs, ls))
            out["calinski_harabasz"] = float(calinski_harabasz_score(Xs, ls))
    return out


PLAIN = {"f1": "F1 score", "r2": "R²", "silhouette": "group separation", "accuracy": "accuracy"}


def plain(key: str) -> str:
    return PLAIN.get(key, key)
