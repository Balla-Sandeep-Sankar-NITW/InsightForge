from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from .. import db
from ..agents.runner import run_async
from ..services import artifacts, events
from .common import need_dataset, SafeRoute

router = APIRouter(route_class=SafeRoute, prefix="/api", tags=["insights"])


@router.post("/datasets/{dataset_id}/insights")
def make_insights(dataset_id: str):
    need_dataset(dataset_id)
    run_async(dataset_id, "evaluate")
    return {"started": True}


@router.get("/datasets/{dataset_id}/insights")
def get_insights(dataset_id: str):
    need_dataset(dataset_id)
    _, ins = artifacts.latest(dataset_id, "insights")
    return {"insights": ins}


@router.get("/datasets/{dataset_id}/report/suggest-title")
def suggest_title(dataset_id: str):
    need_dataset(dataset_id)
    from ..agents.report import ALL_SECTIONS, suggest_report_title
    return {"title": suggest_report_title(dataset_id), "sections": ALL_SECTIONS}


@router.post("/datasets/{dataset_id}/report")
def make_report(dataset_id: str, body: dict = Body(default={})):
    need_dataset(dataset_id)
    title = (body.get("title") or "").strip()[:120]
    run_async(dataset_id, "report", {"refs": {"report_title": title, "report_sections": body.get("sections"), "report_models": body.get("model_ids")}})
    return {"started": True}


@router.patch("/reports/{report_id}")
def rename_report(report_id: str, body: dict = Body(...)):
    title = (body.get("title") or "").strip()[:120]
    if not title:
        raise HTTPException(400, "The report name cannot be empty.")
    r = db.one("SELECT dataset_id FROM reports WHERE id=?", (report_id,))
    if not r:
        raise HTTPException(404, "Report not found")
    need_dataset(r["dataset_id"])
    db.execute("UPDATE reports SET title=? WHERE id=?", (title, report_id))
    return {"id": report_id, "title": title}


@router.get("/datasets/{dataset_id}/reports")
def reports(dataset_id: str):
    need_dataset(dataset_id)
    return db.query("SELECT id, title, summary, created_at FROM reports WHERE dataset_id=? ORDER BY created_at DESC", (dataset_id,))


@router.get("/reports/{report_id}/download")
def download(report_id: str):
    r = db.one("SELECT * FROM reports WHERE id=?", (report_id,))
    if not r:
        raise HTTPException(404, "Report not found")
    need_dataset(r["dataset_id"])
    import re
    safe = re.sub(r"[^\w\-. ]+", "", r["title"]).strip().replace(" ", "_") or "report"
    return FileResponse(r["path"], media_type="application/pdf", filename=f"{safe}.pdf")


# ------------------------------------------------------------------------------------------- agent monitor
@router.get("/datasets/{dataset_id}/monitor")
def monitor(dataset_id: str, limit: int = 300):
    need_dataset(dataset_id)
    from ..agents.supervisor import get_graph
    from ..llm.client import get_llm
    state = {}
    try:
        snap = get_graph().get_state({"configurable": {"thread_id": dataset_id}})
        v = snap.values or {}
        state = {k: v.get(k) for k in ("goal", "version_id", "plan", "completed", "refs", "approvals", "awaiting", "next", "halt", "errors")}
    except Exception:
        pass
    return {"agents": events.get_statuses(dataset_id), "events": events.recent_events(dataset_id, limit),
            "state": state, "llm": get_llm().status(), "last_event_id": events.last_event_id(dataset_id)}


@router.get("/datasets/{dataset_id}/monitor/stream")
def monitor_stream(dataset_id: str, after: int = 0):
    need_dataset(dataset_id)
    from .common import sse

    def fetch(last):
        if last is None:
            return (after, [])
        return events.events_since(dataset_id, last, limit=300)
    return sse(fetch, None, interval=0.7)


@router.get("/system")
def system():
    from ..llm.client import get_llm
    from ..config import settings
    from ..ml import reduction
    return {"max_upload_mb": settings.max_upload_mb, "ai_assistant": get_llm().available, "umap": reduction.UMAP_OK}
