"""Compact text context about a dataset for LLM prompts (kept small to respect free-tier token limits)."""
from .. import db
from ..ml import store
from ..ml.evaluation import comparison_rows
from ..tools.profiling import compact_summary
from . import artifacts, datasets


def build_context(dataset_id: str, max_chars: int = 5500) -> str:
    ds = datasets.get_dataset(dataset_id)
    parts = [f"Dataset: {ds['name']} (version {ds['current']['label']})."]
    _, prof = artifacts.latest(dataset_id, "profile", ds["current"]["id"])
    if prof:
        parts.append(compact_summary(prof, 30))
    vs = datasets.list_versions(dataset_id)
    ops = [o for v in vs for o in v["operations"] if isinstance(o, dict) and o.get("status") == "applied"]
    if ops:
        parts.append("Cleaning applied: " + "; ".join(o["detail"][:80] for o in ops[:8]))
    _, eda = artifacts.latest(dataset_id, "eda")
    if eda and eda.get("findings"):
        parts.append("EDA findings: " + " ".join(eda["findings"][:6]))
    models = store.list_models(dataset_id)
    if models:
        rows = comparison_rows(models)[:5]
        parts.append("Models (best first): " + "; ".join(
            f"{r['name']} [{r['task']}] {r['primary']}={r['score']:.3f} status={r['status']}" for r in rows if r["score"] is not None))
        best = next((m for m in models if m["id"] == rows[0]["id"]), None)
        if best:
            m = best["metrics"]
            imp = (m.get("importance") or m.get("native_importance") or [])[:6]
            if imp:
                parts.append(f"Top features of {best['name']}: " + ", ".join(i["feature"] for i in imp))
            if m.get("diagnosis"):
                parts.append("Diagnosis: " + " ".join(m["diagnosis"]["notes"][:2]))
            parts.append(f"Target: {best['config'].get('target')}, test metrics: " +
                         ", ".join(f"{k}={v:.3f}" for k, v in list(m.get("test", {}).items())[:6]))
    _, ins = artifacts.latest(dataset_id, "insights")
    if ins and ins.get("headline"):
        parts.append("Earlier insight: " + ins["headline"])
    return "\n".join(parts)[:max_chars]


def add_chat(dataset_id: str, role: str, content: str, data: dict | None = None) -> int:
    return db.insert("chat", dict(dataset_id=dataset_id, role=role, content=content, data=db.dumps(data or {}), ts=db.now()))


def get_chat(dataset_id: str, limit: int = 100) -> list[dict]:
    rows = db.query("SELECT * FROM chat WHERE dataset_id=? ORDER BY id DESC LIMIT ?", (dataset_id, limit))
    return [{"id": r["id"], "role": r["role"], "content": r["content"], "data": db.loads(r["data"], {}), "ts": r["ts"]} for r in reversed(rows)]


def get_chat_message(message_id: int) -> dict | None:
    r = db.one("SELECT * FROM chat WHERE id=?", (message_id,))
    return {"id": r["id"], "role": r["role"], "content": r["content"], "data": db.loads(r["data"], {}), "ts": r["ts"]} if r else None
