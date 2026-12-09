from .. import db
from ..ml import plots, store
from ..ml.metrics import plain
from ..ml.evaluation import comparison_rows, compute_learning_curve
from ..services import artifacts, datasets
from .base import BaseAgent


class EvaluationAgent(BaseAgent):
    name = "evaluation"
    running_message = "Comparing models and checking for over/underfitting"

    def execute(self, state):
        did = state["dataset_id"]
        refs = state.get("refs") or {}
        ids = refs.get("model_ids") or []
        all_models = store.list_models(did)
        if not all_models:
            raise ValueError("There are no trained models to evaluate yet.")
        latest = [m for m in all_models if m["id"] in ids] or all_models[-1:]
        task, target = latest[0]["task"], latest[0]["config"].get("target")
        group = [m for m in all_models if m["task"] == task and m["config"].get("target") == target]
        rows = comparison_rows(group)
        best = rows[0]
        db.execute("UPDATE models SET is_best=0 WHERE dataset_id=?", (did,))
        for r in rows[:1]:
            db.execute("UPDATE models SET is_best=1 WHERE id=?", (r["id"],))
        self.tool(state, f"compare_models(task={task}, target={target})", f"{len(rows)} models; best = {best['name']}")
        self.decide(state, f"Best model: {best['name']}, scoring {best['score']:.2f} ({plain(best['primary'])}) on unseen data")
        warnings = []
        for r in rows[:6]:
            if r["status"] in ("overfitting", "underfitting", "unstable"):
                msg = f"{r['name']}: " + {"overfitting": "memorised its training data (over-fitted)", "underfitting": "too simple for the data (under-fitted)", "unstable": "scores vary a lot between checks"}.get(r["status"], r["status"])
                warnings.append(msg)
                self.say(state, msg, level="warning", kind="decision")
        bm = store.get_model(best["id"])
        if task != "clustering":
            try:
                bundle = store.load_bundle(bm["id"])
                df = datasets.load_version(did, bm["version_id"])
                lc = compute_learning_curve(bm, bundle, df)
                bm["metrics"]["learning_curve"] = lc
                store.update_metrics(bm["id"], bm["metrics"])
                self.tool(state, "learning_curve(best_model)", f"{len(lc['sizes'])} training sizes")
                gap = lc["train_mean"][-1] - lc["val_mean"][-1]
                if lc["val_mean"][-1] - lc["val_mean"][-2] > 0.01:
                    self.say(state, "Validation score is still rising with more data; collecting more rows would likely help.", kind="decision")
                elif gap > 0.15:
                    self.say(state, "Large train/validation gap persists as data grows; regularise or simplify the model.", kind="decision")
            except Exception as e:
                self.say(state, f"Learning curve skipped: {type(e).__name__}: {str(e)[:120]}", level="warning")
        doc = {"task": task, "target": target, "best_model_id": best["id"], "comparison": rows, "warnings": warnings}
        aid = artifacts.save(did, bm["version_id"], "evaluation", doc)
        return {"refs": {"evaluation": aid, "best_model_id": best["id"]},
                "message": f"Compared {len(rows)} model{'s' if len(rows) != 1 else ''}; best is {best['name']}"}
