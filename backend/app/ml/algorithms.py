"""Algorithm registry: labels, hyper-parameter specs (used to render the UI form and the Optuna search space)
and estimator factories."""
import os

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor


def P(name, type_, default, label=None, min=None, max=None, log=False, choices=None, tune=True, help=""):
    return {"name": name, "type": type_, "default": default, "label": label or name.replace("_", " ").capitalize(),
            "min": min, "max": max, "log": log, "choices": choices, "tune": tune, "help": help}


TREE = [P("n_estimators", "int", 200, min=20, max=800, help="Number of trees"),
        P("max_depth", "int", 0, min=0, max=40, help="0 means unlimited depth"),
        P("min_samples_split", "int", 2, min=2, max=30), P("min_samples_leaf", "int", 1, min=1, max=20),
        P("max_features", "choice", "sqrt", choices=["sqrt", "log2", "all"], tune=False)]
BOOST = [P("n_estimators", "int", 200, min=50, max=800), P("learning_rate", "float", 0.1, min=0.01, max=0.5, log=True),
         P("max_depth", "int", 4, min=2, max=10), P("subsample", "float", 0.8, min=0.5, max=1.0)]

ALGOS = {
    "logistic_regression": {"label": "Logistic Regression", "tasks": ["classification"], "scale": True, "iterative": False,
        "weights": True, "speed": 1, "desc": "Fast, interpretable linear baseline.",
        "params": [P("C", "float", 1.0, min=0.001, max=100, log=True, help="Inverse regularisation strength"),
                   P("max_iter", "int", 1000, min=100, max=5000, tune=False)]},
    "linear_regression": {"label": "Linear Regression", "tasks": ["regression"], "scale": True, "iterative": False,
        "speed": 1, "desc": "Simple, interpretable baseline.", "params": []},
    "ridge": {"label": "Ridge Regression", "tasks": ["regression"], "scale": True, "iterative": False, "speed": 1,
        "desc": "Linear model with L2 regularisation; good when features are correlated.",
        "params": [P("alpha", "float", 1.0, min=0.001, max=100, log=True)]},
    "lasso": {"label": "Lasso Regression", "tasks": ["regression"], "scale": True, "iterative": False, "speed": 1,
        "desc": "Linear model with L1 regularisation; drives weak features to zero.",
        "params": [P("alpha", "float", 0.1, min=0.0001, max=10, log=True)]},
    "elastic_net": {"label": "Elastic Net", "tasks": ["regression"], "scale": True, "iterative": False, "speed": 1,
        "desc": "Blend of L1 and L2 regularisation.",
        "params": [P("alpha", "float", 0.1, min=0.0001, max=10, log=True), P("l1_ratio", "float", 0.5, min=0.05, max=0.95)]},
    "decision_tree": {"label": "Decision Tree", "tasks": ["classification", "regression"], "scale": False, "iterative": False,
        "weights": True, "speed": 1, "desc": "Easy to read rules; prone to overfitting when deep.",
        "params": [P("max_depth", "int", 6, min=1, max=30), P("min_samples_split", "int", 2, min=2, max=30),
                   P("min_samples_leaf", "int", 1, min=1, max=20)]},
    "random_forest": {"label": "Random Forest", "tasks": ["classification", "regression"], "scale": False, "iterative": False,
        "weights": True, "speed": 2, "desc": "Robust ensemble of trees; strong default for tabular data.", "params": TREE},
    "extra_trees": {"label": "Extra Trees", "tasks": ["classification", "regression"], "scale": False, "iterative": False,
        "weights": True, "speed": 2, "desc": "Like Random Forest with extra randomness; often faster.", "params": TREE},
    "gradient_boosting": {"label": "Gradient Boosting", "tasks": ["classification", "regression"], "scale": False,
        "iterative": True, "sample_weight": True, "speed": 3, "desc": "Sequential trees that correct earlier errors.",
        "params": [P("n_estimators", "int", 150, min=50, max=600), P("learning_rate", "float", 0.1, min=0.01, max=0.5, log=True),
                   P("max_depth", "int", 3, min=2, max=8), P("subsample", "float", 1.0, min=0.5, max=1.0)]},
    "xgboost": {"label": "XGBoost", "tasks": ["classification", "regression"], "scale": False, "iterative": True,
        "sample_weight": True, "speed": 2, "desc": "Fast, accurate gradient boosting.",
        "params": BOOST + [P("colsample_bytree", "float", 0.8, min=0.4, max=1.0)]},
    "lightgbm": {"label": "LightGBM", "tasks": ["classification", "regression"], "scale": False, "iterative": True,
        "weights": True, "speed": 2, "desc": "Very fast gradient boosting for larger tables.",
        "params": [P("n_estimators", "int", 200, min=50, max=800), P("learning_rate", "float", 0.1, min=0.01, max=0.5, log=True),
                   P("num_leaves", "int", 31, min=8, max=128), P("subsample", "float", 0.8, min=0.5, max=1.0),
                   P("colsample_bytree", "float", 0.8, min=0.4, max=1.0)]},
    "knn": {"label": "K-Nearest Neighbours", "tasks": ["classification", "regression"], "scale": True, "iterative": False,
        "speed": 2, "desc": "Predicts from the most similar rows; needs scaled features.",
        "params": [P("n_neighbors", "int", 5, min=1, max=50), P("weights", "choice", "uniform", choices=["uniform", "distance"], tune=False)]},
    "svm": {"label": "Support Vector Machine", "tasks": ["classification", "regression"], "scale": True, "iterative": False,
        "weights": True, "speed": 4, "desc": "Powerful on small/medium data; slow on large tables.",
        "params": [P("C", "float", 1.0, min=0.01, max=100, log=True),
                   P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly"], tune=False)]},
    "naive_bayes": {"label": "Gaussian Naive Bayes", "tasks": ["classification"], "scale": False, "iterative": False,
        "speed": 1, "desc": "Very fast probabilistic baseline.",
        "params": [P("var_smoothing", "float", 1e-9, min=1e-12, max=1e-3, log=True)]},
    "mlp": {"label": "Neural Network (MLP)", "tasks": ["classification", "regression"], "scale": True, "iterative": True,
        "speed": 3, "desc": "Small feed-forward network trained epoch by epoch with live loss curves.",
        "params": [P("hidden_layers", "text", "64,32", tune=False, help="Comma separated layer sizes"),
                   P("learning_rate_init", "float", 0.001, min=0.0001, max=0.05, log=True),
                   P("alpha", "float", 0.0001, min=0.000001, max=0.1, log=True, help="L2 penalty"),
                   P("epochs", "int", 60, min=5, max=400, tune=False)]},
    # clustering
    "kmeans": {"label": "K-Means", "tasks": ["clustering"], "scale": True, "iterative": False, "speed": 1,
        "desc": "Groups rows around k centres. Set clusters to 0 to choose k automatically.",
        "params": [P("n_clusters", "int", 0, min=0, max=30, tune=False, help="0 = pick automatically (silhouette)")]},
    "agglomerative": {"label": "Hierarchical (Agglomerative)", "tasks": ["clustering"], "scale": True, "iterative": False,
        "speed": 3, "desc": "Merges the closest rows step by step; slower on large data.",
        "params": [P("n_clusters", "int", 0, min=0, max=30, tune=False, help="0 = pick automatically"),
                   P("linkage", "choice", "ward", choices=["ward", "average", "complete"], tune=False)]},
    "gmm": {"label": "Gaussian Mixture", "tasks": ["clustering"], "scale": True, "iterative": False, "speed": 2,
        "desc": "Soft clusters modelled as Gaussians.",
        "params": [P("n_clusters", "int", 0, min=0, max=30, tune=False, help="0 = pick automatically"),
                   P("covariance_type", "choice", "full", choices=["full", "diag", "spherical", "tied"], tune=False)]},
    "dbscan": {"label": "DBSCAN", "tasks": ["clustering"], "scale": True, "iterative": False, "speed": 2,
        "desc": "Density based; finds irregular clusters and flags noise points.",
        "params": [P("eps", "float", 0.8, min=0.05, max=10, tune=False), P("min_samples", "int", 5, min=2, max=50, tune=False)]},
}

AUTOML_ORDER = {
    "classification": ["logistic_regression", "naive_bayes", "decision_tree", "random_forest", "extra_trees",
                       "gradient_boosting", "xgboost", "lightgbm", "knn", "svm", "mlp"],
    "regression": ["linear_regression", "ridge", "decision_tree", "random_forest", "extra_trees", "gradient_boosting",
                   "xgboost", "lightgbm", "knn", "svm", "mlp"],
}


def catalogue(task: str | None = None) -> list[dict]:
    return [{"key": k, **{kk: vv for kk, vv in v.items()}} for k, v in ALGOS.items() if not task or task in v["tasks"]]


def clean_params(algo: str, params: dict | None) -> dict:
    """Coerce and clamp user supplied hyper-parameters; fill defaults."""
    out = {}
    params = params or {}
    for s in ALGOS[algo]["params"]:
        v = params.get(s["name"], s["default"])
        try:
            if s["type"] == "int":
                v = int(float(v))
            elif s["type"] == "float":
                v = float(v)
            elif s["type"] == "choice":
                v = v if v in s["choices"] else s["default"]
            else:
                v = str(v)
        except (TypeError, ValueError):
            v = s["default"]
        if s["type"] in ("int", "float"):
            if s["min"] is not None:
                v = max(s["min"], v)
            if s["max"] is not None:
                v = min(s["max"], v)
        out[s["name"]] = v
    return out


def make_estimator(algo: str, task: str, p: dict, seed: int = 42, balanced: bool = False, n_rows: int = 1000):
    clf = task == "classification"
    cw = "balanced" if balanced else None
    nj = max(2, min(os.cpu_count() or 2, 16))
    depth = (p.get("max_depth") or None) if "max_depth" in p else None
    if algo == "logistic_regression":
        return LogisticRegression(C=p["C"], max_iter=p["max_iter"], class_weight=cw, random_state=seed)
    if algo == "linear_regression":
        return LinearRegression()
    if algo == "ridge":
        return Ridge(alpha=p["alpha"], random_state=seed)
    if algo == "lasso":
        return Lasso(alpha=p["alpha"], random_state=seed, max_iter=5000)
    if algo == "elastic_net":
        return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], random_state=seed, max_iter=5000)
    if algo == "decision_tree":
        kw = dict(max_depth=depth, min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"], random_state=seed)
        return DecisionTreeClassifier(class_weight=cw, **kw) if clf else DecisionTreeRegressor(**kw)
    if algo in ("random_forest", "extra_trees"):
        mf = None if p["max_features"] == "all" else p["max_features"]
        if not clf and mf == "sqrt":
            mf = 1.0 if algo == "random_forest" else mf
        kw = dict(n_estimators=p["n_estimators"], max_depth=depth, min_samples_split=p["min_samples_split"],
                  min_samples_leaf=p["min_samples_leaf"], max_features=mf, random_state=seed, n_jobs=nj)
        cls = {("random_forest", True): RandomForestClassifier, ("random_forest", False): RandomForestRegressor,
               ("extra_trees", True): ExtraTreesClassifier, ("extra_trees", False): ExtraTreesRegressor}[(algo, clf)]
        return cls(class_weight=cw, **kw) if clf else cls(**kw)
    if algo == "gradient_boosting":
        kw = dict(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                  subsample=p["subsample"], random_state=seed)
        return GradientBoostingClassifier(**kw) if clf else GradientBoostingRegressor(**kw)
    if algo == "xgboost":
        kw = dict(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                  subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], random_state=seed, n_jobs=nj,
                  tree_method="hist", verbosity=0)
        return XGBClassifier(**kw) if clf else XGBRegressor(**kw)
    if algo == "lightgbm":
        kw = dict(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                  subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"], random_state=seed,
                  n_jobs=nj, verbose=-1)
        return LGBMClassifier(class_weight=cw, **kw) if clf else LGBMRegressor(**kw)
    if algo == "knn":
        kw = dict(n_neighbors=p["n_neighbors"], weights=p["weights"], n_jobs=nj)
        return KNeighborsClassifier(**kw) if clf else KNeighborsRegressor(**kw)
    if algo == "svm":
        return SVC(C=p["C"], kernel=p["kernel"], probability=True, class_weight=cw, random_state=seed) if clf \
            else SVR(C=p["C"], kernel=p["kernel"])
    if algo == "naive_bayes":
        return GaussianNB(var_smoothing=p["var_smoothing"])
    if algo == "mlp":
        layers = tuple(int(x) for x in str(p["hidden_layers"]).replace(" ", "").split(",") if x.isdigit()) or (64, 32)
        kw = dict(hidden_layer_sizes=layers, learning_rate_init=p["learning_rate_init"], alpha=p["alpha"],
                  batch_size=int(min(256, max(16, n_rows // 10))), max_iter=int(p["epochs"]), random_state=seed)
        return MLPClassifier(**kw) if clf else MLPRegressor(**kw)
    if algo == "kmeans":
        return KMeans(n_clusters=max(2, p["n_clusters"]), n_init=10, random_state=seed)
    if algo == "agglomerative":
        return AgglomerativeClustering(n_clusters=max(2, p["n_clusters"]), linkage=p["linkage"])
    if algo == "gmm":
        return GaussianMixture(n_components=max(2, p["n_clusters"]), covariance_type=p["covariance_type"], random_state=seed)
    if algo == "dbscan":
        return DBSCAN(eps=p["eps"], min_samples=p["min_samples"])
    raise ValueError(f"Unknown algorithm '{algo}'")


def suggest_params(trial, algo: str) -> dict:
    """Optuna search space built from the same specs the UI uses."""
    out = {}
    for s in ALGOS[algo]["params"]:
        if not s["tune"] or s["type"] not in ("int", "float", "choice"):
            continue
        if s["type"] == "int":
            lo = max(1, s["min"]) if s["name"] == "max_depth" and s["min"] == 0 else s["min"]
            out[s["name"]] = trial.suggest_int(s["name"], lo, s["max"])
        elif s["type"] == "float":
            out[s["name"]] = trial.suggest_float(s["name"], s["min"], s["max"], log=s["log"])
        else:
            out[s["name"]] = trial.suggest_categorical(s["name"], s["choices"])
    return out
