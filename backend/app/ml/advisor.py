"""Data leakage detection and model recommendations. Rule based; the Insights agent can add a narrative on top."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .preprocessing import classify_features


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def detect_leakage(df: pd.DataFrame, target: str, features: list[str], task: str) -> list[dict]:
    issues = []
    y = df[target]
    y_num = pd.to_numeric(y, errors="coerce") if task == "regression" else pd.Series(pd.factorize(y.astype(str))[0], index=y.index).where(y.notna())
    for f in features:
        if f == target:
            issues.append({"column": f, "severity": "high", "reason": "The target column is selected as a feature."})
            continue
        s = df[f]
        reason, sev = None, "medium"
        if _norm(target) in _norm(f) and len(_norm(f)) > len(_norm(target)) - 1:
            reason, sev = f"Name contains the target name ('{target}'), so it may be derived from it.", "medium"
        if pd.api.types.is_numeric_dtype(s) and y_num.notna().sum() > 10:
            m = s.notna() & y_num.notna()
            if m.sum() > 10 and s[m].nunique() > 1 and y_num[m].nunique() > 1:
                r = abs(float(np.corrcoef(s[m].astype(float), y_num[m].astype(float))[0, 1]))
                if r >= 0.97:
                    reason, sev = f"Almost perfectly correlated with the target (|r| = {r:.3f}).", "high"
        if reason is None and task == "classification" and not pd.api.types.is_numeric_dtype(s) and s.nunique() <= 50:
            m = s.notna() & y.notna()
            if m.sum() > 20:
                purity = pd.crosstab(s[m].astype(str), y[m].astype(str)).max(axis=1).sum() / m.sum()
                if purity >= 0.995 and s[m].nunique() < 0.5 * m.sum():
                    reason, sev = "Each category maps to a single target class (purity 100%).", "high"
        if reason is None and s.astype(str).equals(y.astype(str)):
            reason, sev = "Identical to the target.", "high"
        if reason:
            issues.append({"column": f, "severity": sev, "reason": reason})
    return issues


def recommend_models(df: pd.DataFrame, target: str | None, features: list[str], task: str) -> list[dict]:
    n, p = len(df), len(features)
    kinds = classify_features(df, features) if features else {"num": [], "cat": [], "date": []}
    cat_share = len(kinds["cat"]) / max(p, 1)
    recs = []

    def add(key, why):
        recs.append({"algorithm": key, "reason": why})

    if task == "clustering":
        add("kmeans", "Fast and easy to interpret; leave clusters at 0 to pick k automatically.")
        if n <= 10000:
            add("gmm", "Handles clusters with different shapes and sizes.")
        add("dbscan", "Useful when clusters are irregular or you expect outliers.")
        return recs
    imbalanced = False
    if task == "classification" and target:
        vc = df[target].value_counts(normalize=True)
        imbalanced = len(vc) > 0 and vc.min() < 0.2
    if n < 1000:
        add("logistic_regression" if task == "classification" else "ridge", f"Only {n} rows: simple models generalise better and are less prone to overfitting.")
        add("random_forest", "Robust to noise and needs little tuning on small data.")
    else:
        add("lightgbm", f"{n:,} rows: gradient boosting is usually the most accurate on tabular data and trains quickly.")
        add("random_forest", "A strong, stable ensemble to compare against.")
        add("logistic_regression" if task == "classification" else "ridge", "A linear baseline tells you whether complex models are needed.")
    if cat_share > 0.5:
        recs.insert(0, {"algorithm": "random_forest", "reason": "Many categorical features; tree ensembles handle one-hot encoded categories well."})
    if imbalanced:
        recs.append({"algorithm": "xgboost", "reason": "Class imbalance detected: pair a boosting model with class weights or SMOTE and judge by F1/ROC-AUC, not accuracy."})
    if p > 50:
        recs.append({"algorithm": "lasso" if task == "regression" else "logistic_regression", "reason": "Many features: regularised linear models can select the useful ones."})
    seen, out = set(), []
    for r in recs:
        if r["algorithm"] in seen:
            continue
        seen.add(r["algorithm"]); out.append(r)
    return out[:5]
