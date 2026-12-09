"""Optuna hyper-parameter search on cross-validated score."""
import numpy as np
import optuna
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from .algorithms import ALGOS, clean_params, make_estimator, suggest_params
from .metrics import CV_SCORING
from .preprocessing import build_preprocessor, resolve_scaling

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_sampler(method: str, y, seed: int):
    if method not in ("oversample", "smote"):
        return None
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    min_count = int(np.bincount(y).min())
    if method == "smote" and min_count >= 3:
        return SMOTE(k_neighbors=min(5, min_count - 1), random_state=seed)
    return RandomOverSampler(random_state=seed)


def make_cv_pipeline(kinds, algo, task, params, cfg, y, n_rows):
    scaling = resolve_scaling(cfg.get("scaling"), ALGOS[algo]["scale"])
    balanced = cfg.get("imbalance") == "class_weight" and task == "classification"
    est = make_estimator(algo, task, params, cfg["seed"], balanced, n_rows)
    prep = build_preprocessor(kinds, scaling, cfg.get("reduction"))  # flattened: imblearn forbids nested Pipelines as intermediate steps
    steps = list(prep.steps)
    sampler = make_sampler(cfg.get("imbalance", "none"), y, cfg["seed"]) if task == "classification" else None
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", est))
    return ImbPipeline(steps)


def make_cv(task, y, folds, seed):
    if task == "classification" and np.bincount(y).min() >= folds:
        return StratifiedKFold(folds, shuffle=True, random_state=seed)
    return KFold(folds, shuffle=True, random_state=seed)


def tune(ctx, algo, task, kinds, Xtr, ytr, cfg, label) -> dict:
    t = cfg.get("tuning", {})
    n_trials, timeout = int(t.get("n_trials", 20)), float(t.get("timeout", 120))
    folds = max(2, min(int(cfg.get("cv_folds") or 3), 5))
    if len(Xtr) > 6000:  # keep the search quick: tune on a sample
        idx = np.random.default_rng(cfg["seed"]).choice(len(Xtr), 6000, replace=False)
        Xs, ys = Xtr.iloc[idx].reset_index(drop=True), ytr[idx]
    else:
        Xs, ys = Xtr, ytr
    cv = make_cv(task, ys, folds, cfg["seed"])
    base = clean_params(algo, {})
    trials = []

    def objective(trial):
        ctx.check()
        p = clean_params(algo, {**base, **suggest_params(trial, algo)})
        pipe = make_cv_pipeline(kinds, algo, task, p, cfg, ys, len(Xs))
        score = float(np.mean(cross_val_score(pipe, Xs, ys, cv=cv, scoring=CV_SCORING[task], n_jobs=1)))
        return score

    def cb(study, trial):
        ctx.check()
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        rec = {"model": label, "number": trial.number + 1, "value": trial.value, "best": study.best_value,
               "params": trial.params, "of": n_trials}
        trials.append(rec)
        ctx.trial(**rec)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[cb], catch=(ValueError, FloatingPointError))
    if not trials:
        return {"best_params": base, "best_value": None, "trials": []}
    return {"best_params": clean_params(algo, {**base, **study.best_params}), "best_value": study.best_value,
            "trials": trials, "scoring": CV_SCORING[task]}
