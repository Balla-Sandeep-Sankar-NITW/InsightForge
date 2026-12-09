"""LangGraph supervisor. Agents never call each other; they read/write shared state (references only) and return to the supervisor."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from ..config import settings
from ..llm.client import get_llm
from ..services import artifacts, datasets, events
from ..services.events import LABELS
from .cleaning import CleaningAgent
from .eda import EDAAgent
from .evaluation import EvaluationAgent
from .insights import InsightsAgent
from .ml_training import MLTrainingAgent
from .profiling import ProfilingAgent
from .report import ReportAgent
from .router import route
from .state import AgentState
from .visualization import VisualizationAgent

PLANS = {
    "analyze": ["profiling", "cleaning", "eda", "visualization"],
    "after_cleaning": ["cleaning", "eda", "visualization"],
    "refresh": ["profiling", "eda", "visualization"],
    "train": ["ml_training"],
    "post_training": ["evaluation", "insights"],
    "evaluate": ["evaluation", "insights"],
    "insights": ["insights"],
    "report": ["report"],
    "chat": [],
}
AGENT_NAMES = ["profiling", "cleaning", "eda", "visualization", "ml_training", "evaluation", "insights", "report"]


def _plain(names) -> str:
    return " → ".join(LABELS.get(n, n).replace(" Agent", "") for n in names)


def supervisor_node(state: AgentState) -> dict:
    did = state["dataset_id"]
    nxt, reason = "__end__", ""
    if state.get("halt"):
        reason = "An agent hit a problem, so the run stopped."
    elif state.get("awaiting") == "approval":
        reason = "Waiting for you to approve or reject the cleaning plan."
    elif state.get("awaiting") == "background_job":
        reason = "Training runs in the background. Evaluation starts automatically when it finishes."
    elif state.get("goal") == "chat":
        if state.get("completed"):
            reason = "Your request has been handled."
        else:
            intent, agent, how = route(get_llm(), state.get("user_message", ""), state.get("intent"))
            what = {"chart": "a chart request", "query": "a question about the data", "insight": "a question about the results", "report": "a report request"}.get(intent, intent)
            nxt, reason = agent, f"Your message looks like {what}, so it went to the {LABELS[agent].replace(' Agent', '')} agent."
    else:
        pending = [a for a in state.get("plan", []) if a not in state.get("completed", [])]
        if pending:
            nxt, reason = pending[0], f"Next in the plan: {LABELS[pending[0]].replace(' Agent', '')}."
        else:
            reason = "All steps in this plan are done."
    routine = reason.startswith(("Next in the plan", "All steps in this plan", "Your request has been handled", "Waiting for you", "Training runs in the background"))
    events.emit(did, "supervisor", reason, kind="tool" if routine else "decision")
    return {"next": nxt, "trace": list(state.get("trace", [])) + [{"agent": "supervisor", "next": nxt, "reason": reason}]}


def _checkpointer():
    """Agent checkpoints live in the same database as everything else: Postgres (Neon) when DATABASE_URL is set, else the app's SQLite file."""
    if settings.libpq_url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        # prepare_threshold=0 keeps this working through Neon's pooled (pgbouncer) endpoint; the check drops connections Neon closed while idle
        pool = ConnectionPool(conninfo=settings.libpq_url, min_size=1, max_size=4, open=True, check=ConnectionPool.check_connection,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    return SqliteSaver(sqlite3.connect(str(settings.checkpoint_path), check_same_thread=False))


def build_graph():
    llm = get_llm()
    agents = {"profiling": ProfilingAgent(llm), "cleaning": CleaningAgent(llm), "eda": EDAAgent(llm),
              "visualization": VisualizationAgent(llm), "ml_training": MLTrainingAgent(llm),
              "evaluation": EvaluationAgent(llm), "insights": InsightsAgent(llm), "report": ReportAgent(llm)}
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    for name, agent in agents.items():
        g.add_node(name, agent)
        g.add_edge(name, "supervisor")
    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {**{n: n for n in AGENT_NAMES}, "__end__": END})
    return g.compile(checkpointer=_checkpointer())


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_graph(dataset_id: str, goal: str, extra: dict | None = None) -> dict:
    """Run the supervisor graph for one goal and return the final state."""
    extra = dict(extra or {})
    d = datasets.get_dataset(dataset_id)
    if not d:
        raise KeyError("Dataset not found")
    plan = list(PLANS.get(goal, []))
    if goal == "report":
        if not artifacts.latest(dataset_id, "evaluation")[0] and artifacts.latest(dataset_id, "insights")[0] is None:
            plan = ["evaluation", "insights", "report"] if _has_models(dataset_id) else ["report"]
        elif not artifacts.latest(dataset_id, "insights")[0]:
            plan = ["insights", "report"]
    state = {"dataset_id": dataset_id, "version_id": extra.pop("version_id", None) or d["current_version"], "goal": goal,
             "plan": plan, "completed": [], "refs": extra.pop("refs", {}), "approvals": extra.pop("approvals", {}),
             "user_message": extra.pop("user_message", ""), "intent": extra.pop("intent", ""), "next": "", "awaiting": "",
             "halt": False, "errors": [], "trace": []}
    if "training_config" in extra:
        state["training_config"] = extra.pop("training_config")
    state["refs"] = {**state["refs"], **{k: v for k, v in extra.items() if k in ("job_id", "model_ids", "target", "cleaning_plan", "report_title", "report_sections", "report_models")}}
    if goal != "chat":
        events.emit(dataset_id, "supervisor", f"Starting: {_plain(plan)}", kind="decision")
        events.mark_waiting(dataset_id, plan[1:])
    thread = f"{dataset_id}:chat" if goal == "chat" else dataset_id
    if goal != "chat":
        events.set_status(dataset_id, "supervisor", "running", "Working")
    final = get_graph().invoke(state, {"configurable": {"thread_id": thread}, "recursion_limit": 40})
    if goal != "chat":
        aw = final.get("awaiting")
        events.set_status(dataset_id, "supervisor", "awaiting_approval" if aw == "approval" else ("failed" if final.get("halt") else "completed"),
                          {"approval": "Waiting for your approval", "background_job": "Training in the background"}.get(aw, "Finished" if not final.get("halt") else "Stopped after a problem"))
    return final
