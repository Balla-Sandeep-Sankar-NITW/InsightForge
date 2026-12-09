import platform

from .. import db
from ..config import settings
from ..ml import store, trainer
from ..ml.advisor import detect_leakage
from ..ml.evaluation import comparison_rows
from ..services import artifacts, context, datasets, events
from ..tools import report as pdf
from ..tools.profiling import profile_dataframe
from .base import BaseAgent
from .insights import rule_insights

ALL_SECTIONS = ["summary", "data", "prep", "explore", "setup", "results", "next", "history", "activity", "appendix"]


def suggest_report_title(did: str) -> str:
    ds = datasets.get_dataset(did)
    models = store.list_models(did)
    if not models:
        return f"{ds['name']}: data analysis report"
    best = next((m for m in models if m["is_best"]), models[-1])
    if best["task"] == "clustering":
        return f"{ds['name']}: finding natural groups"
    return f"{ds['name']}: predicting {best['config'].get('target')}"


def _libs() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("pandas", "numpy", "sklearn", "xgboost", "lightgbm", "optuna", "shap"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


class ReportAgent(BaseAgent):
    name = "report"
    running_message = "Writing your report"

    def execute(self, state):
        did = state["dataset_id"]
        refs = state.get("refs") or {}
        ds = datasets.get_dataset(did)
        vid = ds["current"]["id"]
        df = datasets.load_version(did, vid)
        versions = datasets.list_versions(did)
        _, profile = artifacts.latest(did, "profile", vid)
        profile = profile or datasets.profile_for(did, df)
        _, first = artifacts.latest(did, "profile", versions[0]["id"])
        first = first or profile_dataframe(datasets.load_version(did, versions[0]["id"]))
        _, eda = artifacts.latest(did, "eda", vid)
        eda = eda or artifacts.latest(did, "eda")[1]
        _, ins = artifacts.latest(did, "insights")
        ev_id, ev = artifacts.latest(did, "evaluation")
        plans = [artifacts.get(r["id"]) for r in db.query("SELECT id FROM artifacts WHERE dataset_id=? AND kind='cleaning_plan' ORDER BY created_at", (did,))]
        models = store.list_models(did)
        chosen = refs.get("report_models")
        if chosen:  # the user picked exactly which models belong in the report
            picked = [m for m in models if m["id"] in set(chosen)]
            models = picked or models
        group, rows, best, best_id = models, [], None, None
        if models:
            if ev and not chosen:
                group = [m for m in models if m["task"] == ev["task"] and m["config"].get("target") == ev["target"]] or models
            rows = comparison_rows(group)
            by_id = {m["id"]: m for m in group}
            ranked = [by_id[r["id"]] for r in rows]
            best = ranked[0]; best_id = best["id"]
        else:
            ranked = []
        used_jobs = {m["job_id"] for m in models}
        jobs = [j for j in reversed(trainer.list_jobs(did)) if j["status"] == "completed" and j["id"] in used_jobs]
        leakage = {}
        for j in jobs[-6:]:
            c = j["config"]
            if c.get("target"):
                try:
                    leakage[j["id"]] = detect_leakage(datasets.load_version(did, c["version_id"]), c["target"], c["features"], c["task"])
                except Exception:
                    pass
        chat = context.get_chat(did, 200)
        qa = [{"q": a["content"], "a": b["content"]} for a, b in zip(chat, chat[1:]) if a["role"] == "user" and b["role"] == "assistant" and b["data"].get("kind") != "error"]
        routine = ("Next in the plan", "All steps in this plan", "Your request has been handled", "Waiting for you", "Training runs in the background")
        evs = [e for e in events.recent_events(did, 600) if (e["kind"] in ("decision", "result", "error") or e["level"] in ("warning", "error"))
               and not e["message"].startswith(routine)]
        ins = ins or rule_insights(did)
        sections = [s for s in (refs.get("report_sections") or ALL_SECTIONS) if s in ALL_SECTIONS]
        title = (refs.get("report_title") or "").strip() or suggest_report_title(did)
        rid = db.new_id("rep")
        path = settings.reports_dir / f"{rid}.pdf"
        self.tool(state, "build_pdf", f"{len(sections)} sections, {len(models)} models, {len(versions)} data versions")
        pdf.build_pdf(path, {
            "title": title, "dataset_name": ds["name"], "filename": ds["filename"], "version_label": ds["current"]["label"], "sections": set(sections),
            "insights": ins, "profile": profile, "profile_first": first, "versions": versions, "plans": plans, "eda": eda, "df": df,
            "jobs": jobs, "models": models, "models_ranked": ranked, "selected_only": bool(chosen), "comparison": rows, "best": best, "best_id": best_id,
            "leakage": leakage, "chat_qa": qa, "events": evs, "libs": _libs()})
        db.execute("INSERT INTO reports(id, dataset_id, title, path, summary, created_at) VALUES(?,?,?,?,?,?)",
                   (rid, did, title, str(path), ins.get("headline", ""), db.now()))
        return {"refs": {"report": rid}, "message": f"Report ready ({path.stat().st_size // 1024} KB)"}
