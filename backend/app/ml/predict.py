"""Prediction playground: single-row predictions with a model-agnostic 'what moved the prediction' breakdown."""
import numpy as np
import pandas as pd


def _row(bundle: dict, values: dict) -> pd.DataFrame:
    row = {}
    for s in bundle["schema"]:
        v = values.get(s["name"])
        if v in (None, ""):
            row[s["name"]] = np.nan
        elif s["kind"] == "numeric":
            try:
                row[s["name"]] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"'{s['name']}' must be a number.")
        else:
            row[s["name"]] = v
    return pd.DataFrame([row])


def _score(bundle, X: pd.DataFrame):
    pipe, task = bundle["pipeline"], bundle["task"]
    if task == "classification":
        proba = pipe.predict_proba(X)[0]
        return proba
    return pipe.predict(X)[0]


def predict_one(bundle: dict, values: dict) -> dict:
    X = _row(bundle, values)
    pipe, task = bundle["pipeline"], bundle["task"]
    out = {"task": task}
    if task == "classification":
        proba = pipe.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        classes = bundle["classes"]
        out.update({"prediction": classes[idx], "confidence": float(proba[idx]),
                    "probabilities": [{"class": c, "probability": float(p)} for c, p in zip(classes, proba)]})
        base = lambda Xv: float(pipe.predict_proba(Xv)[0][idx])
    elif task == "regression":
        out["prediction"] = float(pipe.predict(X)[0])
        base = lambda Xv: float(pipe.predict(Xv)[0])
    else:
        out["prediction"] = f"Cluster {int(pipe.predict(X)[0])}"
        return out
    # what-if: replace each input by a typical value and see how the score moves
    ref = base(X)
    effects = []
    for s in bundle["schema"]:
        Xb = X.copy()
        Xb[s["name"]] = s.get("default") if s["kind"] != "numeric" else s["median"]
        try:
            effects.append({"feature": s["name"], "effect": ref - base(Xb)})
        except Exception:
            continue
    out["effects"] = sorted(effects, key=lambda e: -abs(e["effect"]))[:10]
    out["effects_note"] = ("Change in the predicted probability of the chosen class compared with a typical value of each input."
                           if task == "classification" else "Change in the prediction compared with a typical value of each input.")
    return out
