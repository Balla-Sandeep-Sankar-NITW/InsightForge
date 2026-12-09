"""Event bus + agent status board. Stored in the database so API threads, background jobs and SSE all see the same data."""
from .. import db

AGENTS = [
    ("supervisor", "Supervisor"),
    ("profiling", "Profiling Agent"),
    ("cleaning", "Cleaning Agent"),
    ("eda", "EDA Agent"),
    ("visualization", "Visualization Agent"),
    ("ml_training", "ML Training Agent"),
    ("evaluation", "Evaluation Agent"),
    ("insights", "Insights Agent"),
    ("report", "Report Agent"),
]
LABELS = dict(AGENTS)
STATUSES = ("not_started", "waiting", "running", "completed", "awaiting_approval", "failed")


def emit(dataset_id: str, agent: str, message: str, level: str = "info", kind: str = "log",
         data: dict | None = None, job_id: str | None = None) -> int:
    return db.insert("events", dict(dataset_id=dataset_id, job_id=job_id, ts=db.now(), agent=agent, level=level, kind=kind,
                                    message=message, data=db.dumps(data or {})))


def set_status(dataset_id: str, agent: str, status: str, message: str = "") -> None:
    assert status in STATUSES, status
    db.execute(
        "INSERT INTO agent_status(dataset_id, agent, status, message, updated_at) VALUES(?,?,?,?,?) "
        "ON CONFLICT(dataset_id, agent) DO UPDATE SET status=excluded.status, message=excluded.message, "
        "updated_at=excluded.updated_at",
        (dataset_id, agent, status, message, db.now()),
    )
    emit(dataset_id, agent, message or status, kind="status", data={"status": status})


def get_statuses(dataset_id: str) -> list[dict]:
    rows = {r["agent"]: r for r in db.query("SELECT * FROM agent_status WHERE dataset_id=?", (dataset_id,))}
    out = []
    for name, label in AGENTS:
        r = rows.get(name)
        out.append({
            "agent": name, "label": label,
            "status": r["status"] if r else "not_started",
            "message": r["message"] if r else "",
            "updated_at": r["updated_at"] if r else None,
        })
    return out


def reset_statuses(dataset_id: str, waiting: list[str] | None = None) -> None:
    """Agents in `waiting` are queued behind another agent; everything else is not started."""
    waiting = waiting or []
    for name, _ in AGENTS:
        if name == "supervisor":
            continue
        status = "waiting" if name in waiting else "not_started"
        db.execute(
            "INSERT INTO agent_status(dataset_id, agent, status, message, updated_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(dataset_id, agent) DO UPDATE SET status=excluded.status, message='', "
            "updated_at=excluded.updated_at",
            (dataset_id, name, status, "", db.now()),
        )


def mark_waiting(dataset_id: str, agents: list[str]) -> None:
    current = {s["agent"]: s["status"] for s in get_statuses(dataset_id)}
    for a in agents:
        if current.get(a) in ("not_started", "completed", "failed"):
            set_status(dataset_id, a, "waiting", "Queued")


def _row(r: dict) -> dict:
    return {"id": r["id"], "ts": r["ts"], "agent": r["agent"], "level": r["level"], "kind": r["kind"],
            "message": r["message"], "data": db.loads(r["data"], {}), "job_id": r["job_id"]}


def events_since(dataset_id: str | None, after_id: int, job_id: str | None = None, limit: int = 300) -> list[dict]:
    if job_id:
        rows = db.query("SELECT * FROM events WHERE job_id=? AND id>? ORDER BY id LIMIT ?", (job_id, after_id, limit))
    else:
        rows = db.query("SELECT * FROM events WHERE dataset_id=? AND id>? ORDER BY id LIMIT ?",
                        (dataset_id, after_id, limit))
    return [_row(r) for r in rows]


def recent_events(dataset_id: str, limit: int = 300) -> list[dict]:
    rows = db.query("SELECT * FROM events WHERE dataset_id=? ORDER BY id DESC LIMIT ?", (dataset_id, limit))
    return [_row(r) for r in reversed(rows)]


def last_event_id(dataset_id: str) -> int:
    r = db.one("SELECT MAX(id) AS m FROM events WHERE dataset_id=?", (dataset_id,))
    return (r or {}).get("m") or 0
