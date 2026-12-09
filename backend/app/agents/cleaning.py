import copy

from .. import db
from ..services import artifacts, datasets
from ..tools.cleaning import propose_cleaning
from ..tools.profiling import profile_dataframe
from ..tools.transforms import apply_ops
from .base import BaseAgent


def apply_user_ops(did: str, version_id: str, ops: list[dict], note: str, kind: str = "cleaning", ordered: bool = False) -> dict:
    """Apply operations to a version and store the result as a new version (shared by cleaning and feature engineering)."""
    df = datasets.load_version(did, version_id)
    out, log = apply_ops(df, ops, ordered)
    ver = datasets.save_version(did, out, version_id, kind, log, note)
    return {"version": ver, "log": log}


class CleaningAgent(BaseAgent):
    name = "cleaning"
    running_message = "Inspecting the data for cleaning opportunities"

    def execute(self, state):
        decision = (state.get("approvals") or {}).get("cleaning")
        if decision == "approved":
            return self.apply(state)
        if decision == "rejected":
            self.say(state, "Cleaning proposal rejected by the user; continuing with the data as it is")
            return {"message": "Skipped by user"}
        return self.propose(state)

    # --------------------------------------------------------------------------------- propose
    def propose(self, state):
        did, vid = state["dataset_id"], state["version_id"]
        df = datasets.load_version(did, vid)
        _, profile = artifacts.latest(did, "profile", vid)
        if not profile:
            profile = datasets.profile_for(did, df)
        plan = propose_cleaning(df, profile)
        ops = plan["operations"]
        self.tool(state, "propose_cleaning(profile)", f"{len(ops)} proposed operations")
        if not ops:
            return {"message": "The data looks clean; nothing to change", "refs": {"cleaning_plan": None}}
        summary, source = None, "rules"
        if self.llm.available:
            brief = "\n".join(f"{o['id']} | {o['type']} | {o['column']} | default={o['default_selected']} | {o['title']}" for o in ops[:40])
            res = self.llm.json(
                "You review a proposed data-cleaning plan for a data scientist. Decide whether each operation should be "
                "pre-selected (recommended) for approval. Only change an operation when you have a clear reason.\n"
                'Return JSON: {"summary": "2 plain sentences about the plan", "adjustments": [{"op_id": "op_001", '
                '"recommended": true, "note": "short reason"}]}', brief + "\n" + "\n".join(plan["notes"]))
            self.llm_note(state, bool(res), "reviewing the plan")
            if res:
                summary, source = str(res.get("summary") or "")[:500] or None, "llm"
                by_id = {o["id"]: o for o in ops}
                for adj in (res.get("adjustments") or [])[:40]:
                    op = by_id.get(adj.get("op_id")) if isinstance(adj, dict) else None
                    if op and isinstance(adj.get("recommended"), bool) and adj["recommended"] != op["default_selected"]:
                        op["default_selected"] = adj["recommended"]
                        op["llm_note"] = str(adj.get("note", ""))[:200]
                        self.decide(state, f"Adjusted the recommendation for '{op['title']}': "
                                           f"{'select' if adj['recommended'] else 'deselect'}. {op['llm_note']}")
        if not summary:
            n_important = sum(1 for o in ops if o["important"])
            summary = (f"{len(ops)} operations proposed; {n_important} change data in ways worth a closer look "
                       f"(dropped columns, capped outliers or converted types). Review each one before applying.")
        plan_doc = {"dataset_id": did, "version_id": vid, "operations": ops, "notes": plan["notes"], "summary": summary,
                    "summary_source": source, "status": "pending", "created_at": db.now()}
        aid = artifacts.save(did, vid, "cleaning_plan", plan_doc)
        self.decide(state, f"Proposed {len(ops)} operations; waiting for the user to approve or reject them")
        return {"status": "awaiting_approval", "message": f"{len(ops)} proposed changes need your approval",
                "refs": {"cleaning_plan": aid}}

    # --------------------------------------------------------------------------------- apply
    def apply(self, state):
        did, vid = state["dataset_id"], state["version_id"]
        appr = state.get("approvals") or {}
        plan_id = (state.get("refs") or {}).get("cleaning_plan")
        plan = artifacts.get(plan_id) if plan_id else None
        if not plan:
            raise ValueError("No cleaning plan found to apply.")
        chosen_ids = set(appr.get("approved_ops") or [])
        overrides = appr.get("overrides") or {}
        chosen = []
        for op in plan["operations"]:
            if op["id"] in chosen_ids:
                op = copy.deepcopy(op)
                if isinstance(overrides.get(op["id"]), dict):
                    op["params"] = {**op.get("params", {}), **overrides[op["id"]]}
                chosen.append(op)
        rejected = [o["id"] for o in plan["operations"] if o["id"] not in chosen_ids]
        self.say(state, f"User approved {len(chosen)} operations and rejected {len(rejected)}", kind="decision")
        if not chosen:
            plan["status"] = "rejected"
            artifacts.update(plan_id, plan)
            return {"message": "No operations approved; data unchanged"}
        res = apply_user_ops(did, vid, chosen, f"Cleaning: {len(chosen)} approved operations")
        for entry in res["log"]:
            self.tool(state, f"{entry['type']}({entry.get('column') or '*'})", f"{entry['status']}: {entry['detail']}")
        ver = res["version"]
        plan.update({"status": "applied", "result_version_id": ver["id"], "applied_ops": [o["id"] for o in chosen], "log": res["log"]})
        artifacts.update(plan_id, plan)
        df = datasets.load_version(did, ver["id"])
        aid = artifacts.save(did, ver["id"], "profile", datasets.profile_for(did, df))
        return {"version_id": ver["id"], "refs": {"profile": aid},
                "message": f"Created {ver['label']} ({ver['rows']:,} rows x {ver['cols']} columns) from {len(chosen)} approved operations"}
