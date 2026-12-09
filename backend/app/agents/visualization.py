from ..services import artifacts, context, datasets
from ..tools.charts import CHART_TYPES, build_chart, heuristic_spec
from ..tools.profiling import profile_dataframe
from .base import BaseAgent
from .eda import columns_brief


class VisualizationAgent(BaseAgent):
    name = "visualization"
    running_message = "Drawing charts with deterministic plotting code"

    def execute(self, state):
        if state.get("goal") in ("chat", "chart"):
            return self.answer_chart(state)
        did, vid = state["dataset_id"], state["version_id"]
        df = datasets.load_version(did, vid)
        _, eda = artifacts.latest(did, "eda", vid)
        if not eda:
            raise ValueError("The EDA agent has not produced a chart plan yet.")
        charts = []
        for spec in eda["chart_specs"]:
            try:
                c = build_chart(df, spec)
                c["title"] = spec.get("title") or c["title"]
                charts.append(c)
                self.tool(state, f"build_chart({c['spec']['type']}, x={c['spec']['x']}, y={c['spec']['y']})", "ok")
            except Exception as e:
                self.say(state, f"Skipped chart {spec}: {e}", level="warning")
        aid = artifacts.save(did, vid, "charts", charts)
        return {"refs": {"charts": aid}, "message": f"Drew {len(charts)} charts"}

    def answer_chart(self, state):
        """The LLM only proposes a small spec. Python validates it against the real columns and draws the figure."""
        did, vid = state["dataset_id"], state["version_id"]
        prompt = state.get("user_message", "")
        df = datasets.load_version(did, vid)
        _, profile = artifacts.latest(did, "profile", vid)
        spec, source = None, "rules"
        if self.llm.available:
            spec = self.llm.json(
                "Convert the user's chart request into a chart spec. Do NOT write code or data. Use exact column names from the list.\n"
                f'JSON: {{"type": one of {CHART_TYPES}, "x": column|null, "y": column|null, "color": column|null, '
                '"agg": "mean|sum|median|min|max|count", "columns": [column,...] (for heatmap/pairplot only), "title": str}\n'
                "scatter needs numeric x and y; box/violin: x is a category and y numeric; bar: x category, y numeric with agg; "
                "histogram/count/pie: only x.", f"Columns:\n{columns_brief(df, profile)}\n\nRequest: {prompt}")
            source = "llm" if spec else "rules"
            self.llm_note(state, bool(spec), "interpreting the chart request")
        try:
            if spec:
                self.decide(state, f"LLM proposed spec: {spec}")
            else:
                spec = heuristic_spec(prompt, df)
                self.decide(state, f"Rule-based parser proposed spec: {spec}")
            try:
                chart = build_chart(df, spec)
            except ValueError:
                if source == "llm":  # LLM named something invalid; retry with the rule-based parser
                    chart = build_chart(df, heuristic_spec(prompt, df))
                else:
                    raise
        except Exception as e:
            mid = context.add_chat(did, "assistant", f"I could not draw that chart: {e}", {"kind": "error", "agent": self.name})
            return {"response_ref": mid, "message": "Chart request failed"}
        self.tool(state, f"build_chart({chart['spec']['type']}, x={chart['spec']['x']}, y={chart['spec']['y']})", "python drew the figure")
        mid = context.add_chat(did, "assistant", chart["description"], {"kind": "chart", "agent": self.name, "chart": chart})
        return {"response_ref": mid, "message": f"Drew a {chart['spec']['type']} chart on request"}
