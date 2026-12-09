"""Starts supervisor runs in background threads (one pipeline run per dataset at a time)."""
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from ..services import artifacts, events
from .supervisor import run_graph

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="graph")
_locks: dict[str, threading.Lock] = {}


def _lock(did: str) -> threading.Lock:
    return _locks.setdefault(did, threading.Lock())


def run_sync(dataset_id: str, goal: str, extra: dict | None = None) -> dict:
    if goal == "chat":
        return run_graph(dataset_id, goal, extra)
    with _lock(dataset_id):
        return run_graph(dataset_id, goal, extra)


def run_async(dataset_id: str, goal: str, extra: dict | None = None) -> None:
    def job():
        try:
            run_sync(dataset_id, goal, extra)
        except Exception as e:
            events.emit(dataset_id, "supervisor", f"Run '{goal}' crashed: {e}", level="error", kind="error",
                        data={"trace": traceback.format_exc()[-1500:]})
    _pool.submit(job)


def pending_plan(dataset_id: str):
    """Latest cleaning plan that still needs a decision (or None)."""
    aid, plan = artifacts.latest(dataset_id, "cleaning_plan")
    return (aid, plan) if plan else (None, None)
