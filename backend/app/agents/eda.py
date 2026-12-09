from ..services import artifacts, context, datasets
from ..tools.charts import is_num
from ..tools.eda import run_eda
from ..tools.profiling import profile_dataframe
from ..tools.querying import execute_query, heuristic_query
from .base import BaseAgent


def columns_brief(df, profile: dict | None = None, limit: int = 40) -> str:
    kinds = {c["name"]: c["kind"] for c in (profile or {}).get("column_profiles", [])}
    lines = []
    for c in list(df.columns)[:limit]:
        s = df[c]
        ex = ", ".join(str(v) for v in s.dropna().unique()[:4])
        lines.append(f"- {c} ({'number' if is_num(s) else kinds.get(c, 'text')}) e.g. {ex}")
    return "\n".join(lines)


class EDAAgent(BaseAgent):
    name = "eda"
    running_message = "Exploring distributions, correlations and the target"

    def execute(self, state):
        if state.get("goal") == "chat" or state.get("goal") == "query":
            return self.answer_query(state)
        did, vid = state["dataset_id"], state["version_id"]
        df = datasets.load_version(did, vid)
        _, profile = artifacts.latest(did, "profile", vid)
        if not profile:
            profile = datasets.profile_for(did, df)
        target = (state.get("refs") or {}).get("target")
        eda = run_eda(df, profile, target)
        self.tool(state, f"run_eda(target={eda['target']['column'] if eda['target'] else None})",
                  f"{len(eda['findings'])} findings, {len(eda['chart_specs'])} charts planned")
        for f in eda["findings"][:5]:
            self.decide(state, f)
        aid = artifacts.save(did, vid, "eda", eda)
        return {"refs": {"eda": aid}, "message": f"Analysed {df.shape[1]} columns; planned {len(eda['chart_specs'])} charts"}

    def answer_query(self, state):
        did, vid = state["dataset_id"], state["version_id"]
        question = state.get("user_message", "")
        df = datasets.load_version(did, vid)
        _, profile = artifacts.latest(did, "profile", vid)
        spec, source = None, "rules"
        if self.llm.available:
            spec = self.llm.json(
                "Translate the user's question into a structured pandas query spec. Use only the listed columns.\n"
                'JSON schema: {"filters":[{"column":str,"op":"==|!=|>|>=|<|<=|contains|in|not_in|is_null|not_null","value":any}],'
                '"group_by":[str],"aggregations":[{"column":str,"fn":"count|mean|sum|median|min|max|std|nunique"}],'
                '"select":[str],"sort_by":str,"ascending":bool,"limit":int}\n'
                "Use aggregations only when the user asks for a statistic. Omit unused keys. For counting rows use "
                '{"column":"*","fn":"count"}.', f"Columns:\n{columns_brief(df, profile)}\n\nQuestion: {question}")
            source = "llm" if spec else "rules"
            self.llm_note(state, bool(spec), "interpreting the question")
        try:
            if not spec:
                spec = heuristic_query(question, df)
            res = execute_query(df, spec)
        except Exception as e:
            msg = f"I could not run that query: {e}"
            mid = context.add_chat(did, "assistant", msg, {"kind": "error", "agent": self.name})
            return {"response_ref": mid, "message": "Query failed", "status": "completed"}
        self.tool(state, f"execute_query ({source} spec)", f"{res['total_rows']} rows: {res['explanation']}")
        answer = f"Query: {res['explanation']}. {res['total_rows']} row(s) returned."
        if self.llm.available and res["total_rows"]:
            small = res["rows"][:12]
            text = self.llm.chat("Answer the user's question in one or two plain sentences using only this result table. "
                                 "Do not mention SQL or code.", f"Question: {question}\nColumns: {res['columns']}\nRows: {small}", fast=True)
            if text:
                answer = text.strip() + f"\n\n({res['explanation']})"
        mid = context.add_chat(did, "assistant", answer, {"kind": "table", "agent": self.name, "table": res})
        return {"response_ref": mid, "message": "Answered a data question"}
