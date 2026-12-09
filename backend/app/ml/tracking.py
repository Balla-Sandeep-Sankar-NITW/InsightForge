"""Optional MLflow experiment tracking (stored in the app's own database, no tracking server needed)."""
from pathlib import Path

from ..config import settings


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def log_run(dataset_id: str, run_name: str, params: dict, metrics: dict, artifact: Path | None, tags: dict) -> str | None:
    if not settings.mlflow_enabled:
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_uri)
        exp_name = f"insightforge-{dataset_id}"
        exp = mlflow.get_experiment_by_name(exp_name)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(
            exp_name, artifact_location=(settings.root / "mlartifacts" / dataset_id).as_uri())
        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            for k, v in _flat(metrics).items():
                mlflow.log_metric(k.replace(" ", "_")[:240], v)
            mlflow.set_tags({k: str(v)[:250] for k, v in tags.items()})
            if artifact and artifact.exists():
                mlflow.log_artifact(str(artifact))
            return run.info.run_id
    except Exception:
        return None
