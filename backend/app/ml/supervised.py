"""Classification and regression training."""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from . import tracking
from .algorithms import ALGOS, AUTOML_ORDER, clean_params, make_estimator
from .diagnose import diagnose
from .metrics import CV_SCORING, PRIMARY, plain, classification_curves, classification_metrics, regression_curves, regression_metrics
from .preprocessing import build_preprocessor, build_schema, classify_features, origin_of, resolve_scaling
from .store import save_model
from .tuning import make_cv, make_cv_pipeline, make_sampler, tune

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- iterative fitting with live curves
def fit_estimator(ctx, algo, est, Xt, y, task, k, params, val, sw, label):
    """Fit one estimator. Iterative models stream per-epoch loss to the UI. Returns (estimator, history)."""
    clf = task == "classification"
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_score": [],
            "loss_name": "loss" if clf else "loss", "score_name": "accuracy" if clf else "r2"}
    Xv, yv = val if val is not None else (None, None)

    def push(epoch, tl, vl=None, vs=None):
        for key, v in (("epoch", epoch), ("train_loss", tl), ("val_loss", vl), ("val_score", vs)):
            hist[key].append(None if v is None else float(v))
        ctx.metric(model=label, epoch=int(epoch), train_loss=tl, val_loss=vl, val_score=vs, score_name=hist["score_name"])

    if algo == "mlp":
        epochs = int(params["epochs"])
        best, patience, wait = np.inf, 12, 0
        classes = np.arange(k) if clf else None
        for ep in range(1, epochs + 1):
            ctx.check()
            if clf:
                est.partial_fit(Xt, y, classes=classes)
            else:
                est.partial_fit(Xt, y)
            vl = vs = None
            if Xv is not None:
                if clf:
                    vl = log_loss(yv, est.predict_proba(Xv), labels=list(range(k)))
                    vs = float((est.predict(Xv) == yv).mean())
                else:
                    pv = est.predict(Xv)
                    vl, vs = mean_squared_error(yv, pv), r2_score(yv, pv)
            push(ep, est.loss_, vl, vs)
            if ep % 5 == 0 or ep == epochs:
                ctx.progress_hint(f"{label}: epoch {ep}/{epochs}")
            if vl is not None:
                if vl < best - 1e-4:
                    best, wait = vl, 0
                else:
                    wait += 1
                    if wait >= patience and ep > 20:
                        ctx.log(f"{label}: early stopping at epoch {ep} (validation loss stopped improving)")
                        break
        return est, hist

    if algo == "xgboost":
        import xgboost as xgb

        class Live(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                ctx.check()
                names = list(evals_log)
                metric = list(evals_log[names[0]])[0]
                tl = evals_log[names[0]][metric][-1]
                vl = evals_log[names[1]][metric][-1] if len(names) > 1 else None
                if epoch % max(1, int(params["n_estimators"]) // 60) == 0:
                    push(epoch + 1, tl, vl)
                return False

        est.set_params(callbacks=[Live()])
        eval_set = [(Xt, y)] + ([(Xv, yv)] if Xv is not None else [])
        est.fit(Xt, y, sample_weight=sw, eval_set=eval_set, verbose=False)
        est.set_params(callbacks=None)
        return est, hist

    if algo == "lightgbm":
        def cb(env):
            ctx.check()
            res = {n: v for n, _, v, _ in [(r[0], r[1], r[2], r[3]) for r in env.evaluation_result_list]}
            if env.iteration % max(1, int(params["n_estimators"]) // 60) == 0:
                push(env.iteration + 1, res.get("train"), res.get("valid"))

        names = ["train"] + (["valid"] if Xv is not None else [])
        est.fit(Xt, y, sample_weight=sw, eval_set=[(Xt, y)] + ([(Xv, yv)] if Xv is not None else []),
                eval_names=names, callbacks=[cb])
        return est, hist

    if algo == "gradient_boosting":
        n = int(params["n_estimators"])
        every = max(1, n // 40)

        def monitor(i, est_, _locals):
            ctx.check()
            if i % every == 0:
                push(i + 1, est_.train_score_[i])
            return False

        est.fit(Xt, y, sample_weight=sw, monitor=monitor)
        if Xv is not None:  # add the validation curve afterwards from staged predictions
            if clf:
                vl = [log_loss(yv, p, labels=list(range(k))) for p in est.staged_predict_proba(Xv)]
            else:
                vl = [mean_squared_error(yv, p) for p in est.staged_predict(Xv)]
            hist["val_loss"] = [vl[int(e) - 1] if e is not None and int(e) - 1 < len(vl) else None for e in hist["epoch"]]
        return est, hist

    kw = {"sample_weight": sw} if (sw is not None and ALGOS[algo].get("sample_weight")) else {}
    est.fit(Xt, y, **kw)
    return est, hist


# --------------------------------------------------------------------------- helpers
def _native_importance(pipe, kinds):
    try:
        names = list(pipe.named_steps["prep"].get_feature_names_out())
        model = pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            vals = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            vals = np.abs(np.asarray(model.coef_, dtype=float))
            vals = vals.mean(axis=0) if vals.ndim > 1 else vals
        else:
            return []
        agg: dict = {}
        for n, v in zip(names, vals):
            agg[origin_of(n, kinds)] = agg.get(origin_of(n, kinds), 0.0) + float(v)
        tot = sum(agg.values()) or 1.0
        return sorted([{"feature": k, "importance": v / tot} for k, v in agg.items()], key=lambda r: -r["importance"])[:30]
    except Exception:
        return []


def _perm_importance(ctx, pipe, Xte, yte, task, seed):
    try:
        ctx.check()
        n = min(len(Xte), 800)
        idx = np.random.default_rng(seed).choice(len(Xte), n, replace=False)
        r = permutation_importance(pipe, Xte.iloc[idx], yte[idx], scoring=CV_SCORING[task], n_repeats=3,
                                   random_state=seed, n_jobs=1)
        out = [{"feature": c, "importance": float(m), "std": float(s)} for c, m, s in zip(Xte.columns, r.importances_mean, r.importances_std)]
        return sorted(out, key=lambda x: -x["importance"])[:30]
    except Exception as e:
        if e.__class__.__name__ == "JobCancelled":
            raise
        return []


def _sample_rows(X, y, n=5000):
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(0).choice(len(X), n, replace=False)
    return X.iloc[idx], y[idx]


def _evaluate(pipe, X, y, task, k, class_names):
    if task == "classification":
        proba = pipe.predict_proba(X)
        pred = proba.argmax(1)
        return classification_metrics(y, pred, proba, k), classification_curves(y, proba, class_names), proba
    pred = pipe.predict(X)
    return regression_metrics(y, pred), regression_curves(y, pred), pred


# --------------------------------------------------------------------------- main entry
def run_supervised(ctx, df: pd.DataFrame, cfg: dict) -> list[dict]:
    task, target = cfg["task"], cfg["target"]
    features = [f for f in cfg["features"] if f in df.columns and f != target]
    d = df[features + [target]].copy()
    warnings_ = []
    n0 = len(d)
    d = d.dropna(subset=[target]).reset_index(drop=True)
    if len(d) < n0:
        warnings_.append(f"Dropped {n0 - len(d)} rows with a missing target.")
    if task == "classification":
        le = LabelEncoder().fit(d[target].astype(str))
        y = le.transform(d[target].astype(str))
        classes = [str(c) for c in le.classes_]
        k = len(classes)
        if k < 2:
            raise ValueError("The target has only one class.")
        if k > 50:
            raise ValueError(f"The target has {k} distinct values; choose regression or a different target.")
        counts = np.bincount(y)
        if counts.min() < 2:
            keep = np.isin(y, np.where(counts >= 2)[0])
            warnings_.append(f"Removed {int((~keep).sum())} rows whose class appears only once.")
            d, y = d[keep].reset_index(drop=True), y[keep]
            le = LabelEncoder().fit(d[target].astype(str)); y = le.transform(d[target].astype(str))
            classes = [str(c) for c in le.classes_]; k = len(classes)
    else:
        yy = pd.to_numeric(d[target], errors="coerce")
        keep = yy.notna()
        if (~keep).any():
            warnings_.append(f"Dropped {int((~keep).sum())} rows with a non-numeric target.")
        d, y = d[keep].reset_index(drop=True), yy[keep].to_numpy(dtype=float)
        le, classes, k = None, [], 0
    X = d[features].reset_index(drop=True)
    kinds = classify_features(X, features)
    for dr in kinds["dropped"]:
        warnings_.append(f"Excluded '{dr['column']}': {dr['reason']}.")
    if not (kinds["num"] or kinds["cat"] or kinds["date"]):
        raise ValueError("None of the selected features can be used by the models.")
    if len(X) < 30:
        raise ValueError(f"Only {len(X)} usable rows; at least 30 are needed.")
    used = kinds["num"] + kinds["date"] + kinds["cat"]
    stratify = y if task == "classification" and np.bincount(y).min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=stratify)
    Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
    ctx.log(f"Split data: {len(Xtr):,} train rows, {len(Xte):,} test rows, {len(used)} features "
            f"({len(kinds['num'])} numeric, {len(kinds['cat'])} categorical, {len(kinds['date'])} date)")

    # baseline for diagnosing under-fitting
    if task == "classification":
        base_pred = DummyClassifier(strategy="most_frequent").fit(Xtr[used[:1]], ytr).predict(Xte[used[:1]])
        baseline = classification_metrics(yte, base_pred)["f1"]
    else:
        base_pred = DummyRegressor().fit(Xtr[used[:1]], ytr).predict(Xte[used[:1]])
        baseline = r2_score(yte, base_pred)
    ctx.log(f"Baseline ({'most frequent class' if task == 'classification' else 'mean predictor'}) "
            f"{PRIMARY[task]} = {baseline:.3f}")

    algo = cfg["algorithm"]
    if algo == "auto":
        cands = [a for a in (cfg.get("automl_algorithms") or AUTOML_ORDER[task]) if task in ALGOS[a]["tasks"]]
        if len(Xtr) > 20000:
            cands = [a for a in cands if a not in ("svm",)]
        if len(Xtr) > 60000:
            cands = [a for a in cands if a not in ("mlp", "knn")]
    else:
        cands = [algo]
    tuning_on = bool(cfg.get("tuning", {}).get("enabled"))
    total_steps = len(cands) + (1 if (algo == "auto" and tuning_on) else 0)
    records, step = [], 0
    shared = dict(task=task, k=k, classes=classes, le=le, kinds=kinds, used=used, features=features, Xtr=Xtr, Xte=Xte,
                  ytr=ytr, yte=yte, baseline=baseline, warnings=warnings_, X=X)

    def run_one(a, params, tuned=None):
        nonlocal step
        label = ALGOS[a]["label"] + (" (tuned)" if tuned else "")
        base = 100 * step / total_steps
        ctx.progress(base, f"Training {label} ({step + 1}/{total_steps})")
        try:
            rec = train_one(ctx, a, params, cfg, shared, label, tuned)
            records.append(rec)
            ctx.log(f"{label}: scored {rec['metrics']['test'][PRIMARY[task]]:.3f} ({plain(PRIMARY[task])}) on unseen data", kind="result",
                    data={"model_id": rec["id"], "algorithm": a})
        except Exception as e:
            if e.__class__.__name__ == "JobCancelled":
                raise
            ctx.log(f"{label} failed: {type(e).__name__}: {str(e)[:200]}", level="error", kind="error")
            if algo != "auto":
                raise
        step += 1

    for a in cands:
        ctx.check()
        if algo == "auto":
            run_one(a, clean_params(a, {}))
        else:
            params = clean_params(a, cfg.get("params"))
            tuned = None
            if tuning_on:
                ctx.progress(0, f"Tuning {ALGOS[a]['label']} with Optuna")
                tuned = tune(ctx, a, task, kinds, Xtr, ytr, cfg, ALGOS[a]["label"])
                params = tuned["best_params"]
                ctx.log(f"Best params found: {params}", kind="decision")
            run_one(a, params, tuned)
    if not records:
        raise ValueError("No model could be trained with this configuration.")
    if algo == "auto" and tuning_on:
        best = max(records, key=lambda r: r["metrics"]["test"][PRIMARY[task]])
        a = best["algorithm"]
        ctx.progress(100 * step / total_steps, f"Tuning best model ({ALGOS[a]['label']}) with Optuna")
        tuned = tune(ctx, a, task, kinds, Xtr, ytr, cfg, ALGOS[a]["label"])
        ctx.log(f"Tuned {ALGOS[a]['label']}: {tuned['best_params']}", kind="decision")
        run_one(a, tuned["best_params"], tuned)
    return records


def train_one(ctx, algo, params, cfg, S, label, tuned) -> dict:
    t0 = time.time()
    task, k, classes, kinds = S["task"], S["k"], S["classes"], S["kinds"]
    Xtr, Xte, ytr, yte = S["Xtr"], S["Xte"], S["ytr"], S["yte"]
    spec = ALGOS[algo]
    scaling = resolve_scaling(cfg.get("scaling"), spec["scale"])
    imb = cfg.get("imbalance", "none") if task == "classification" else "none"
    balanced = imb == "class_weight"
    est = make_estimator(algo, task, params, cfg["seed"], balanced, len(Xtr))
    primary = PRIMARY[task]

    # cross validation (sampler runs inside each fold only)
    cv_info = None
    folds = int(cfg.get("cv_folds") or 0)
    if folds >= 2:
        if cfg["algorithm"] == "auto" and len(Xtr) > 10000:
            folds = min(folds, 3)
        ctx.log(f"{label}: {folds}-fold cross-validation")
        pipe_cv = make_cv_pipeline(kinds, algo, task, params, cfg, ytr, len(Xtr))
        try:
            cv = cross_validate(pipe_cv, Xtr, ytr, cv=make_cv(task, ytr, folds, cfg["seed"]), scoring=CV_SCORING[task],
                                return_train_score=True, n_jobs=1, error_score="raise")
            cv_info = {"folds": folds, "scoring": CV_SCORING[task], "mean": float(cv["test_score"].mean()),
                       "std": float(cv["test_score"].std()), "scores": cv["test_score"].tolist(),
                       "train_mean": float(cv["train_score"].mean())}
        except Exception as e:
            ctx.log(f"{label}: cross-validation skipped ({type(e).__name__}: {str(e)[:120]})", level="warning")
    ctx.check()

    # final fit
    live = bool(cfg.get("live_curves", True)) and spec["iterative"] and len(Xtr) >= 100
    if live:
        s_ = np.bincount(ytr).min() >= 2 if task == "classification" else True
        Xfit, Xva, yfit, yva = train_test_split(Xtr, ytr, test_size=0.15, random_state=cfg["seed"],
                                                stratify=ytr if task == "classification" and s_ else None)
    else:
        Xfit, yfit, Xva, yva = Xtr, ytr, None, None
    prep = build_preprocessor(kinds, scaling, cfg.get("reduction"))
    Xt = prep.fit_transform(Xfit)
    Xv = prep.transform(Xva) if Xva is not None else None
    sw = None
    if task == "classification":
        sampler = make_sampler(imb, yfit, cfg["seed"])
        if sampler is not None:
            n_before = len(yfit)
            Xt, yfit = sampler.fit_resample(Xt, yfit)
            ctx.log(f"{label}: {imb} grew the training set from {n_before:,} to {len(yfit):,} rows")
        if balanced and spec.get("sample_weight"):
            sw = compute_sample_weight("balanced", yfit)
    ctx.check()
    est, hist = fit_estimator(ctx, algo, est, Xt, yfit, task, k, params, (Xv, yva) if Xv is not None else None, sw, label)
    pipe = Pipeline([("prep", prep), ("model", est)])
    fit_seconds = time.time() - t0

    # evaluation
    Xs, ys = _sample_rows(Xtr, ytr)
    train_m, _, _ = _evaluate(pipe, Xs, ys, task, k, classes)
    test_m, curves, _ = _evaluate(pipe, Xte, yte, task, k, classes)
    diag = diagnose(task, train_m[primary], test_m[primary], cv_info["mean"] if cv_info else None,
                    cv_info["std"] if cv_info else None, S["baseline"])
    ctx.check()
    perm = _perm_importance(ctx, pipe, Xte, yte, task, cfg["seed"])
    metrics = {
        "primary_metric": primary, "train": train_m, "test": test_m, "cv": cv_info, "baseline": S["baseline"],
        "diagnosis": diag, "curves": curves, "importance": perm, "native_importance": _native_importance(pipe, kinds),
        "history": hist if hist["epoch"] else None,
        "tuning": ({"best_value": tuned["best_value"], "scoring": tuned.get("scoring"), "trials": tuned["trials"],
                    "best_params": tuned["best_params"]} if tuned else None),
        "params": params, "scaling": scaling, "imbalance": imb, "classes": classes,
        "n_train": len(Xtr), "n_test": len(Xte), "n_features": len(S["used"]),
        "dropped_features": kinds["dropped"], "warnings": S["warnings"], "fit_seconds": round(fit_seconds, 2),
        "holdout_for_curves": bool(live), "reduction": cfg.get("reduction"), "schema": build_schema(S["X"], kinds),
    }
    bundle = {"pipeline": pipe, "label_encoder": S["le"], "classes": classes, "task": task, "features": S["used"],
              "all_features": S["features"], "target": cfg["target"], "kinds": kinds, "schema": metrics["schema"]}
    run_name = f"{label}"
    tmp = None
    run_id = tracking.log_run(cfg["dataset_id"], run_name, {"algorithm": algo, **params, "scaling": scaling, "imbalance": imb,
                              "test_size": cfg["test_size"], "seed": cfg["seed"], "target": cfg["target"]},
                              {"train": train_m, "test": test_m, **({"cv": {"mean": cv_info["mean"], "std": cv_info["std"]}} if cv_info else {})},
                              tmp, {"task": task, "dataset_version": cfg["version_id"], "job_id": ctx.job_id})
    return save_model(cfg["dataset_id"], cfg["version_id"], ctx.job_id, label, algo, task, cfg, metrics, bundle, run_id)
