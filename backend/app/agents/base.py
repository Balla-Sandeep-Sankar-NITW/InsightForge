import time
import traceback

from ..llm.client import LLM
from ..services import events


class BaseAgent:
    name = "base"
    running_message = "Working"

    def __init__(self, llm: LLM):
        self.llm = llm

    # ---- visible activity -------------------------------------------------------------
    def say(self, state, message, level="info", kind="log", data=None):
        events.emit(state["dataset_id"], self.name, message, level, kind, data)

    def tool(self, state, call: str, result: str = ""):
        events.emit(state["dataset_id"], self.name, f"{call}" + (f"  ->  {result}" if result else ""), kind="tool")

    def decide(self, state, message, data=None):
        events.emit(state["dataset_id"], self.name, message, kind="decision", data=data)

    def llm_note(self, state, ok: bool, what: str):
        if not ok:
            events.emit(state["dataset_id"], self.name, f"Used built-in rules for {what}", kind="tool")

    # ---- lifecycle -------------------------------------------------------------------
    def execute(self, state: dict) -> dict:
        raise NotImplementedError

    def __call__(self, state: dict) -> dict:
        did = state["dataset_id"]
        events.set_status(did, self.name, "running", self.running_message)
        t0 = time.time()
        try:
            update = dict(self.execute(state) or {})
        except Exception as e:
            events.emit(did, self.name, f"{type(e).__name__}: {e}", level="error", kind="error",
                        data={"trace": traceback.format_exc()[-1500:]})
            events.set_status(did, self.name, "failed", str(e)[:200])
            return {"halt": True, "errors": list(state.get("errors", [])) + [f"{self.name}: {e}"],
                    "trace": list(state.get("trace", [])) + [{"agent": self.name, "status": "failed", "message": str(e)[:200]}]}
        status = update.pop("status", "completed")
        message = update.pop("message", "Done")
        events.set_status(did, self.name, status, message)
        if status == "completed":
            self.say(state, f"{message} ({time.time() - t0:.1f}s)")
        out = {"refs": {**state.get("refs", {}), **update.pop("refs", {})},
               "trace": list(state.get("trace", [])) + [{"agent": self.name, "status": status, "message": message}]}
        if status == "completed":
            out["completed"] = list(state.get("completed", [])) + [self.name]
        elif status == "awaiting_approval":
            out["awaiting"] = "approval"
        elif status == "running":
            out["awaiting"] = "background_job"
        out.update(update)
        return out
