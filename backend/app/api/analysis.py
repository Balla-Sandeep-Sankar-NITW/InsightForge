import json

from fastapi import APIRouter, Body, HTTPException

from .. import db
from ..utils import rcache

from ..agents.cleaning import apply_user_ops
from ..agents.runner import run_async, run_sync
from ..services import artifacts, context, datasets
from ..tools import charts as chart_tools
from ..tools.features import OP_CATALOG, heuristic_interpret, more_suggestions, suggest_features
from ..tools.profiling import profile_dataframe
from ..tools.transforms import apply_ops, validate_ops
import pandas as pd
from .common import need_dataset, need_version, SafeRoute

router = APIRouter(route_class=SafeRoute, prefix="/api/datasets/{dataset_id}", tags=["analysis"])


@router.post("/pipeline/run")
def run_pipeline(dataset_id: str, body: dict = Body(default={})):
    need_dataset(dataset_id)
    goal = body.get("goal", "refresh")
    if goal not in ("analyze", "refresh", "evaluate", "insights", "report"):
        raise HTTPException(400, "Unknown goal")
    run_async(dataset_id, goal, {"refs": {"target": body["target"]}} if body.get("target") else None)
    return {"started": goal}


@router.get("/profile")
def profile(dataset_id: str, version: str | None = None):
    vid = need_version(dataset_id, version)

    def compute():
        aid, p = artifacts.latest(dataset_id, "profile", vid)
        if not p:
            p = datasets.profile_for(dataset_id, datasets.load_version(dataset_id, vid))
        return {"version": datasets.get_version(vid), "profile": p, "ready": aid is not None}
    return rcache.cached(("profile", dataset_id, vid, db.generation("artifacts", "versions")), compute, ttl=db.CACHE_TTL)


# ---------------------------------------------------------------------------------------- cleaning (human in the loop)
@router.get("/cleaning/plan")
def cleaning_plan(dataset_id: str):
    need_dataset(dataset_id)
    aid, plan = artifacts.latest(dataset_id, "cleaning_plan")
    return {"plan_id": aid, "plan": plan}


@router.post("/cleaning/approve")
def cleaning_approve(dataset_id: str, body: dict = Body(...)):
    need_dataset(dataset_id)
    plan_id = body.get("plan_id")
    plan = artifacts.get(plan_id) if plan_id else None
    if not plan or plan["dataset_id"] != dataset_id:
        raise HTTPException(404, "Cleaning plan not found")
    if plan["status"] != "pending":
        raise HTTPException(409, f"This plan was already {plan['status']}.")
    if plan["version_id"] != datasets.get_dataset(dataset_id)["current_version"]:
        raise HTTPException(409, "Your data changed after this plan was made. Re-run the analysis to get a fresh plan.")
    valid = {o["id"] for o in plan["operations"]}
    approved = [i for i in body.get("approved_ops", []) if i in valid]
    run_async(dataset_id, "after_cleaning", {"version_id": plan["version_id"], "refs": {"cleaning_plan": plan_id},
              "approvals": {"cleaning": "approved", "approved_ops": approved, "overrides": body.get("overrides") or {}}})
    return {"started": True, "approved": len(approved)}


@router.post("/cleaning/reject")
def cleaning_reject(dataset_id: str, body: dict = Body(...)):
    need_dataset(dataset_id)
    plan_id = body.get("plan_id")
    plan = artifacts.get(plan_id) if plan_id else None
    if not plan:
        raise HTTPException(404, "Cleaning plan not found")
    if plan["status"] != "pending":
        raise HTTPException(409, f"This plan was already {plan['status']}.")
    plan["status"] = "rejected"
    artifacts.update(plan_id, plan)
    run_async(dataset_id, "after_cleaning", {"version_id": plan["version_id"], "refs": {"cleaning_plan": plan_id},
              "approvals": {"cleaning": "rejected"}})
    return {"started": True}


# ---------------------------------------------------------------------------------------- EDA & charts
@router.get("/eda")
def eda(dataset_id: str, version: str | None = None):
    vid = need_version(dataset_id, version)
    return rcache.cached(("eda", dataset_id, vid, db.generation("artifacts")), lambda: {"eda": artifacts.latest(dataset_id, "eda", vid)[1]}, ttl=db.CACHE_TTL)


@router.get("/eda/charts")
def eda_charts(dataset_id: str, version: str | None = None):
    vid = need_version(dataset_id, version)
    return rcache.cached(("charts", dataset_id, vid, db.generation("artifacts")), lambda: {"charts": artifacts.latest(dataset_id, "charts", vid)[1]}, ttl=db.CACHE_TTL)


@router.post("/charts/build")
def build_chart(dataset_id: str, body: dict = Body(...)):
    """Deterministic chart from explicit dropdown choices (no LLM)."""
    vid = need_version(dataset_id, body.get("version"))

    def compute():
        try:
            return chart_tools.build_chart(datasets.load_version(dataset_id, vid), body.get("spec") or {})
        except ValueError as e:
            raise HTTPException(400, str(e))
    return rcache.cached(("chart", vid, json.dumps(body.get("spec") or {}, sort_keys=True, default=str)), compute)


@router.post("/chat")
def chat(dataset_id: str, body: dict = Body(...)):
    need_dataset(dataset_id)
    msg = (body.get("message") or "").strip()
    if not msg:
        raise HTTPException(400, "Message is empty")
    context.add_chat(dataset_id, "user", msg)
    state = run_sync(dataset_id, "chat", {"user_message": msg, "intent": body.get("intent") or "", "version_id": body.get("version")})
    if state.get("errors"):
        reply = context.add_chat(dataset_id, "assistant", "Something went wrong while handling that: " + state["errors"][-1], {"kind": "error"})
        return context.get_chat_message(reply)
    if state.get("next") == "report" or "report" in (state.get("completed") or []):
        pass
    ref = state.get("response_ref")
    if not ref:
        ref = context.add_chat(dataset_id, "assistant", "Done.", {"kind": "text"})
    return context.get_chat_message(ref)


@router.get("/chat")
def chat_history(dataset_id: str):
    need_dataset(dataset_id)
    return context.get_chat(dataset_id)


@router.delete("/chat")
def chat_clear(dataset_id: str):
    need_dataset(dataset_id)
    from .. import db
    db.execute("DELETE FROM chat WHERE dataset_id=?", (dataset_id,))
    return {"ok": True}


# ---------------------------------------------------------------------------------------- feature engineering
def after_new_version(dataset_id: str, new_version_id: str) -> None:
    """A cleaning plan made for the old version is now stale: retire it and propose a fresh one for the new data."""
    from ..services import events
    plan_id, plan = artifacts.latest(dataset_id, "cleaning_plan")
    if plan and plan["status"] == "pending":
        plan["status"] = "superseded"
        artifacts.update(plan_id, plan)
        events.emit(dataset_id, "cleaning", "Your edit changed the data, so the earlier cleaning proposal was retired and a new one is being prepared", kind="decision")
        run_async(dataset_id, "analyze", {"version_id": new_version_id})
    else:
        run_async(dataset_id, "refresh", {"version_id": new_version_id})


@router.get("/features/suggestions")
def feature_suggestions(dataset_id: str, target: str | None = None, task: str | None = None, version: str | None = None):
    vid = need_version(dataset_id, version)
    df = datasets.load_version(dataset_id, vid)
    _, prof = artifacts.latest(dataset_id, "profile", vid)
    prof = prof or datasets.profile_for(dataset_id, df)
    if target and not task:
        task = "classification" if next((c for c in prof["column_profiles"] if c["name"] == target), {}).get("unique", 99) <= 10 else "regression"
    ops = suggest_features(df, prof, target, task)
    ops += more_suggestions(df, prof, ops)
    note = None
    from ..llm.client import get_llm
    llm = get_llm()
    if llm.available and ops:
        note = llm.chat("In two plain sentences, say which of these feature-engineering ideas is most likely to help and why. No markdown.",
                        "\n".join(f"{o['id']}: {o['title']} - {o['reason']}" for o in ops) + f"\nTarget: {target}", fast=True)
    return {"suggestions": ops, "note": note, "version": vid}


@router.post("/features/interpret")
def interpret_feature(dataset_id: str, body: dict = Body(...)):
    """Turn a plain-English request into validated operations. The language model (or a rule-based parser) only proposes a spec."""
    vid = need_version(dataset_id, body.get("version"))
    text = (body.get("request") or "").strip()
    if not text:
        raise HTTPException(400, "Describe the column you want.")
    df = datasets.load_version(dataset_id, vid)
    from ..llm.client import get_llm
    from ..agents.eda import columns_brief
    llm, ops, why, source = get_llm(), None, "", "rules"
    if llm.available:
        res = llm.json("You turn a user's request for a new dataset column into operations. Use ONLY the operations below and ONLY the listed columns. "
                       'Return JSON: {"operations": [...], "explanation": "one plain sentence"}\n' + OP_CATALOG,
                       f"Columns:\n{columns_brief(df)}\n\nRequest: {text}")
        if res and isinstance(res.get("operations"), list) and res["operations"]:
            cand = [o for o in res["operations"] if isinstance(o, dict)][:3]
            if cand and not validate_ops(df, cand):
                ops, why, source = cand, str(res.get("explanation") or ""), "agent"
    if ops is None:
        try:
            ops, why = heuristic_interpret(text, df)
        except ValueError as e:
            raise HTTPException(400, str(e))
    errs = validate_ops(df, ops)
    if errs:
        raise HTTPException(400, errs[0])
    for i, o in enumerate(ops):
        o.setdefault("params", {}); o["id"] = f"me_{i + 1:03d}"; o["category"] = "feature"
        o["title"] = why or o["type"]
    return {"operations": ops, "explanation": why, "source": source}


@router.post("/transform/preview")
def transform_preview(dataset_id: str, body: dict = Body(...)):
    """What would these operations do? Runs on a sample and changes nothing."""
    vid = need_version(dataset_id, body.get("version"))
    ops = body.get("operations") or []
    df = datasets.load_version(dataset_id, vid)
    errors = validate_ops(df, ops, bool(body.get("ordered")))
    if errors:
        return {"errors": errors, "columns": []}
    sample = df.head(300) if not any(o.get("type") in ("aggregate", "sample_rows", "filter_rows") for o in ops) else df.head(5000)
    out, log = apply_ops(sample, ops, bool(body.get("ordered")))
    cols = []
    for c in out.columns:
        if c not in sample.columns:
            cols.append({"name": c, "status": "new", "after": out[c].head(6).tolist()})
        elif not out[c].astype(str).equals(sample[c].astype(str)):
            cols.append({"name": c, "status": "changed", "before": sample[c].head(6).tolist(), "after": out[c].head(6).tolist()})
    cols += [{"name": c, "status": "removed"} for c in sample.columns if c not in out.columns and not any(o.get("params", {}).get("new_name") == c for o in ops)]
    renamed = {o["column"]: o["params"]["new_name"] for o in ops if o["type"] == "rename_column"}
    cols = [{**c, "name": renamed.get(c["name"], c["name"])} if c["status"] == "removed" and c["name"] in renamed else c for c in cols]
    return {"errors": [], "columns": cols, "details": [e["detail"] for e in log]}


@router.post("/transform")
def transform(dataset_id: str, body: dict = Body(...)):
    """Apply user-approved operations (column edits or new features) and create a new dataset version."""
    vid = need_version(dataset_id, body.get("version"))
    ops = body.get("operations") or []
    if not ops:
        raise HTTPException(400, "No changes selected")
    df = datasets.load_version(dataset_id, vid)
    errors = validate_ops(df, ops, bool(body.get("ordered")))
    if errors:
        raise HTTPException(400, errors[0])
    res = apply_user_ops(dataset_id, vid, ops, body.get("note") or f"{len(ops)} user-approved changes", kind=body.get("kind", "feature"), ordered=bool(body.get("ordered")))
    from ..services import events
    for e in res["log"]:
        events.emit(dataset_id, "cleaning", f"{e['type']}({e.get('column') or '*'}): {e['detail']}", kind="tool")
    after_new_version(dataset_id, res["version"]["id"])
    return res
