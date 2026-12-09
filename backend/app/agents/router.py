"""Intent routing for free-form chat. The LLM picks an agent; rules are the fallback and the safety net."""
import re

AGENT_FOR_INTENT = {"chart": "visualization", "query": "eda", "insight": "insights", "report": "report"}
CHART_WORDS = r"\b(plot|chart|graph|histogram|scatter|heatmap|boxplot|box plot|pie|visuali[sz]e|draw|pair plot|pairplot|correlation matrix|show .* vs|distribution of)\b"
QUERY_WORDS = r"\b(average|mean|median|sum|total|count|how many|maximum|minimum|highest|lowest|top \d+|list|filter|rows where|group|per|by)\b"


def heuristic_intent(text: str) -> str:
    t = text.lower()
    if re.search(r"\b(generate|create|make|build|download)\b.*\breport\b", t):
        return "report"
    if re.search(CHART_WORDS, t):
        return "chart"
    if re.search(r"\b(model|accuracy|feature importance|overfit|shap|why|recommend|insight|explain|improve|best algorithm)\b", t):
        return "insight"
    if re.search(QUERY_WORDS, t):
        return "query"
    return "insight"


def route(llm, text: str, forced: str | None = None) -> tuple[str, str, str]:
    """Returns (intent, agent_name, how) where how is 'forced' | 'llm' | 'rules'."""
    if forced in AGENT_FOR_INTENT:
        return forced, AGENT_FOR_INTENT[forced], "forced"
    if llm.available:
        res = llm.json(
            "You are the supervisor of a team of data-science agents. Pick the one agent that should handle the user's message.\n"
            "- chart: the user wants a plot or visualisation of the data\n"
            "- query: a question answered by computing from the table (counts, averages, filters, top N)\n"
            "- insight: questions about models, results, why something happens, recommendations, or general data-science advice\n"
            "- report: the user asks to generate the PDF report\n"
            'Return JSON: {"intent": "chart|query|insight|report"}', text, fast=True)
        if res and res.get("intent") in AGENT_FOR_INTENT:
            return res["intent"], AGENT_FOR_INTENT[res["intent"]], "llm"
    i = heuristic_intent(text)
    return i, AGENT_FOR_INTENT[i], "rules"
