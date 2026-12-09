from ..services import artifacts, datasets
from ..tools.profiling import compact_summary, profile_dataframe
from .base import BaseAgent


def rule_summary(p: dict) -> str:
    issues = [w["message"] for w in p["warnings"] if w["severity"] in ("high", "medium")][:3]
    t = p["target_candidates"][0] if p["target_candidates"] else None
    s = f"{p['rows']:,} rows and {p['columns']} columns; {p['missing_pct']}% of cells are missing and {p['duplicate_rows']} rows are duplicated."
    if issues:
        s += " Main issues: " + "; ".join(issues) + "."
    if t:
        s += f" The most likely prediction target is '{t['column']}' ({t['task']})."
    return s


class ProfilingAgent(BaseAgent):
    name = "profiling"
    running_message = "Profiling columns, missing values and outliers"

    def execute(self, state):
        did, vid = state["dataset_id"], state["version_id"]
        df = datasets.load_version(did, vid)
        profile = datasets.profile_for(did, df)
        self.tool(state, f"profile_dataframe(version={datasets.get_version(vid)['label']})",
                  f"{profile['columns']} columns, {len(profile['warnings'])} warnings")
        for t in profile["target_candidates"][:3]:
            self.decide(state, f"Target candidate '{t['column']}' ({t['task']}): {t['reason']}")
        text = None
        if self.llm.available:
            text = self.llm.chat("You are a data profiling assistant. In 3 short sentences, summarise the data quality of this "
                                 "dataset and the most important thing to fix first. Plain language, no markdown.",
                                 compact_summary(profile), fast=True)
            self.llm_note(state, bool(text), "the profile summary")
        profile["summary"] = (text or rule_summary(profile)).strip()
        profile["summary_source"] = "llm" if text else "rules"
        aid = artifacts.save(did, vid, "profile", profile)
        return {"refs": {"profile": aid}, "message": f"Profiled {profile['columns']} columns; {len(profile['warnings'])} data-quality warnings"}
