from ..ml import store
from ..ml.evaluation import comparison_rows
from ..services import artifacts, context
from .base import BaseAgent

SYSTEM = ("You are a careful senior data scientist explaining results to a business reader. Use only the facts provided. "
          "Never invent numbers. Be concrete and plain.")


NAMES = {"f1": "F1 score", "accuracy": "accuracy", "r2": "R²", "silhouette": "group separation score", "roc_auc": "ROC-AUC"}


def rule_insights(did: str) -> dict:
    models = store.list_models(did)
    if not models:
        return {"headline": "No models have been trained yet.", "findings": [], "recommendations": ["Train a model on the Build step."], "risks": []}
    rows = comparison_rows(models)
    best = next(m for m in models if m["id"] == rows[0]["id"])
    mt, r = best["metrics"], rows[0]
    metric = NAMES.get(r["primary"], r["primary"])
    findings, recs, risks = [], [], []
    line = f"{best['name']} is the best model, with an {metric} of {r['score']:.2f} on data it had never seen" if metric != "R²" else f"{best['name']} is the best model, with an R² of {r['score']:.2f} on data it had never seen"
    if mt.get("cv"):
        line += f". Repeated checks on different splits agree ({mt['cv']['mean']:.2f}, give or take {mt['cv']['std']:.2f})"
    findings.append(line + ".")
    if mt.get("baseline") is not None:
        gain = r["score"] - mt["baseline"]
        findings.append(f"A trivial model that always guesses the most common answer scores {mt['baseline']:.2f}, so this model " + (f"adds {gain:.2f}." if gain > 0 else "does not beat it."))
    imp = (mt.get("importance") or mt.get("native_importance") or [])[:3]
    if imp:
        findings.append("The columns that matter most are " + ", ".join(f"'{i['feature']}'" for i in imp) + ".")
    notes = [n for n in (mt.get("diagnosis") or {}).get("notes", []) if not n.startswith("A trivial baseline")]
    findings += notes[:2]
    recs += (mt.get("diagnosis") or {}).get("suggestions", [])[:3]
    if len(rows) > 1:
        recs.append("Compare the top two models on the Results step. A simpler model that scores nearly as well is easier to trust and maintain.")
    recs.append("Try the model on a few realistic examples in the prediction playground before relying on it.")
    if (mt.get("diagnosis") or {}).get("status") in ("overfitting", "unstable"):
        risks.append("The model may not hold up on new data as well as the test score suggests.")
    for w in (mt.get("warnings") or [])[:2]:
        risks.append(w)
    if best["task"] == "classification" and mt.get("test", {}).get("accuracy", 0) - mt.get("test", {}).get("balanced_accuracy", 0) > 0.1:
        risks.append("Overall accuracy is much higher than accuracy averaged per category, which means one category is rare and the model may miss it. Check how it does on each category.")
    return {"headline": f"{best['name']} reaches an {metric} of {r['score']:.2f} on unseen data." if metric != "R²" else f"{best['name']} reaches an R² of {r['score']:.2f} on unseen data.",
            "findings": findings, "recommendations": recs, "risks": risks}


class InsightsAgent(BaseAgent):
    name = "insights"
    running_message = "Interpreting results"

    def execute(self, state):
        if state.get("goal") in ("chat", "insight"):
            return self.answer(state)
        did = state["dataset_id"]
        ctx = context.build_context(did)
        doc, source = None, "rules"
        if self.llm.available:
            res = self.llm.json(
                SYSTEM + ' Return JSON: {"headline": "one sentence", "findings": ["3-5 short bullets"], '
                '"recommendations": ["3-5 actionable bullets"], "risks": ["0-3 short bullets"], "summary": "one paragraph"}', ctx)
            self.llm_note(state, bool(res), "writing insights")
            if res and res.get("headline"):
                doc = {k: res.get(k) for k in ("headline", "findings", "recommendations", "risks", "summary")}
                for k in ("findings", "recommendations", "risks"):
                    doc[k] = [str(x) for x in (doc[k] or [])][:6]
                source = "llm"
        if not doc:
            doc = rule_insights(did)
        doc["source"] = source
        self.tool(state, "build_context + interpret", f"source={source}")
        aid = artifacts.save(did, state["version_id"], "insights", doc)
        return {"refs": {"insights": aid}, "message": doc["headline"][:140]}

    def answer(self, state):
        did = state["dataset_id"]
        q = state.get("user_message", "")
        history = context.get_chat(did, 8)
        convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-6:])
        text = None
        if self.llm.available:
            text = self.llm.chat(SYSTEM + " Answer the user's question about their dataset, charts or models using the context. "
                                 "If the context does not contain the answer, say what is missing and suggest which tab to use. "
                                 "Keep it under 150 words.", f"Context:\n{context.build_context(did)}\n\nConversation:\n{convo}\n\nQuestion: {q}")
            self.llm_note(state, bool(text), "answering")
        if not text:
            ins = rule_insights(did)
            text = ("I cannot give a detailed answer to open-ended questions right now, but here is what the results show.\n\n"
                    + ins["headline"] + "\n- " + "\n- ".join(ins["findings"][:4])
                    + "\n\nYou can still ask data questions such as 'average income by city' or request charts such as 'scatter plot of age vs income'.")
        mid = context.add_chat(did, "assistant", text.strip(), {"kind": "text", "agent": self.name})
        self.tool(state, "answer_question", f"{len(text)} chars")
        return {"response_ref": mid, "message": "Answered a question"}
