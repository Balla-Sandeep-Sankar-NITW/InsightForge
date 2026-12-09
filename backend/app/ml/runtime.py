"""Job plumbing: cancellation, progress and live metric events."""
import threading

from .. import db
from ..services import events

CANCEL: dict[str, threading.Event] = {}


class JobCancelled(Exception):
    pass


class JobContext:
    def __init__(self, job_id: str, dataset_id: str):
        self.job_id, self.dataset_id = job_id, dataset_id
        CANCEL.setdefault(job_id, threading.Event())

    def check(self) -> None:
        if CANCEL[self.job_id].is_set():
            raise JobCancelled()

    def log(self, message: str, level: str = "info", kind: str = "log", data: dict | None = None) -> None:
        events.emit(self.dataset_id, "ml_training", message, level, kind, data, self.job_id)

    def progress(self, pct: float, message: str) -> None:
        db.execute("UPDATE jobs SET progress=?, message=? WHERE id=?", (round(pct, 1), message, self.job_id))
        self.log(message, kind="progress", data={"pct": round(pct, 1)})

    def metric(self, **data) -> None:
        self.log("metric", kind="metric", data=data)

    def trial(self, **data) -> None:
        self.log("trial", kind="trial", data=data)

    def progress_hint(self, message: str) -> None:
        self.log(message, kind="progress_hint")
