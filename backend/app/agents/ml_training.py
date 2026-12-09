from ..ml import trainer
from ..ml.advisor import detect_leakage
from ..services import datasets
from .base import BaseAgent


class MLTrainingAgent(BaseAgent):
    name = "ml_training"
    running_message = "Validating the experiment and starting the training worker"

    def execute(self, state):
        did, vid = state["dataset_id"], state["version_id"]
        raw = state.get("training_config")
        if not raw:
            return {"status": "waiting", "message": "Waiting for you to configure an experiment"}
        df = datasets.load_version(did, vid)
        cfg = trainer.validate_config(df, raw, did, vid)
        self.tool(state, "validate_config", f"{cfg['task']} / {cfg['algorithm']} / {len(cfg['features'])} features")
        if cfg["task"] != "clustering":
            leaks = detect_leakage(df, cfg["target"], cfg["features"], cfg["task"])
            for lk in leaks:
                self.say(state, f"Possible leakage in '{lk['column']}': {lk['reason']}", level="warning")
        job_id = trainer.create_job(did, vid, cfg)
        trainer.submit(job_id)
        self.decide(state, "Training started in the background. You can keep working while it runs.")
        return {"status": "running", "message": "Training in the background", "refs": {"job_id": job_id}}
