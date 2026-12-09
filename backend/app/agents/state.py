"""Shared graph state. It holds *references only* (ids, small flags). Data frames, profiles, charts and models
live on disk / in SQLite and are looked up through those references."""
from typing import TypedDict


class AgentState(TypedDict, total=False):
    dataset_id: str
    version_id: str        # dataset version the agents are working on
    goal: str              # analyze | after_cleaning | refresh | train | post_training | report | chat | ...
    plan: list             # ordered agent names for this run
    completed: list        # agents finished during this run
    refs: dict             # {"profile": artifact_id, "cleaning_plan": artifact_id, "job_id": ..., "model_ids": [...]}
    approvals: dict        # {"cleaning": "approved" | "rejected", "approved_ops": [...], "overrides": {...}}
    user_message: str
    intent: str            # optional forced intent for chat goals (chart | query | insight)
    training_config: dict
    next: str              # supervisor decision
    awaiting: str          # approval | background_job
    halt: bool
    errors: list
    trace: list            # supervisor / agent decisions (small dicts)
    response_ref: int      # chat message id produced by an agent
