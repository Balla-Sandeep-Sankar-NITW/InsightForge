"""Overfitting / underfitting diagnosis with plain-language explanations."""


def diagnose(task: str, train: float, test: float, cv_mean: float | None, cv_std: float | None, baseline: float | None) -> dict:
    gap = train - test
    notes, suggestions = [], []
    status = "good"
    weak_floor = (baseline + 0.05) if baseline is not None else 0.0
    if task == "regression":
        weak = test < 0.3
    else:
        weak = test < max(weak_floor, 0.0)
    if weak and train < (0.5 if task == "regression" else weak_floor + 0.1):
        status = "underfitting"
        notes.append("Both training and test scores are low, so the model is not capturing the pattern in the data.")
        suggestions += ["Try a more flexible model (gradient boosting, random forest).",
                        "Add informative features or engineer new ones.", "Check that the target can actually be predicted from these features."]
    elif gap > 0.15:
        status = "overfitting"
        notes.append(f"Training score ({train:.2f}) is much higher than test score ({test:.2f}); the model memorises training data.")
        suggestions += ["Reduce model complexity (lower max depth, fewer trees or leaves).",
                        "Increase regularisation (C, alpha) or use cross-validation based tuning.",
                        "Collect more data or remove noisy features."]
    elif gap > 0.07:
        status = "mild_overfitting"
        notes.append(f"There is a moderate gap between training ({train:.2f}) and test ({test:.2f}) scores.")
        suggestions += ["Consider slightly stronger regularisation or hyper-parameter tuning."]
    else:
        notes.append(f"Training ({train:.2f}) and test ({test:.2f}) scores are close, which indicates a healthy fit.")
    if cv_std is not None and cv_std > 0.08:
        notes.append(f"Cross-validation scores vary a lot (std {cv_std:.2f}), so results may be unstable on new data.")
        if status == "good":
            status = "unstable"
        suggestions.append("Use more data or more folds to get a reliable estimate.")
    if cv_mean is not None and abs(cv_mean - test) > 0.1:
        notes.append(f"Cross-validation ({cv_mean:.2f}) disagrees with the test score ({test:.2f}); the split may be unrepresentative.")
    if baseline is not None:
        notes.append(f"A trivial baseline scores {baseline:.2f}; the model {'beats' if test > baseline else 'does not beat'} it.")
    return {"status": status, "gap": round(gap, 4), "notes": notes, "suggestions": suggestions}
