# InsightForge UX design

Goal: someone who has never done data science can get from a raw file to a trustworthy model without having to remember anything.

## Principles

1. **One job per screen.** A screen has one headline, one sentence of purpose, one primary action.
2. **Always say what is next.** The header has a single *Next* button, the Overview page lists every step, and toasts announce when an agent needs you or finishes. Nothing relies on memory.
3. **Good defaults, folded details.** Anything optional or advanced sits inside a *Disclose* section (collapsed). Defaults are chosen by the agents, so a user can accept them.
4. **Surface risk, hide routine.** In Clean, fixes that change data are shown first; safe routine fixes are collapsed and pre-selected.
5. **Plain language first, numbers second.** Results lead with "Gets about 78% of cases right on data it has never seen", then the metrics, each with a one-line explanation.
6. **Never a dead end.** Every screen has Back and Next. Every capability is reachable from a visible card, not only from a tab.
7. **Developer detail stays out of sight.** No model names, job ids, graph state, library terms or log noise in the default views. Technical steps are one toggle away on the Agent monitor, and the report's appendix holds reproducibility details.
8. **Help is global.** *Ask* (floating button) and *Agents* (header pill) are available everywhere.

## The journey

`Data → Understand → Clean → Explore → Analyze → Build → Results → Share`

| Step | The one job | Hidden until asked |
|---|---|---|
| Data | Look at the table | Versions and comparison |
| Understand | See what is wrong and what could be predicted; optionally rename, retype or recode columns | Full column list, per-column charts, value mapping |
| Clean | Approve or reject the agent's fixes | Routine fixes; encoding and scaling, chosen per column |
| Explore | Read key findings, ask for charts in plain English | Manual chart builder, extra charts |
| Analyze | Pick a question: statistics, dimensionality reduction, feature selection, time series, anomalies | Every tool is optional and explains its answer in plain language |
| Build | 4-step wizard (Goal, Inputs, Model, Review) or one-click Quick start | Algorithm settings, split/CV/scaling/imbalance, Optuna |
| Results | See the best model in plain language; choose what to do with it | Full ranking chart, all scores |
| Share | Read insights, generate the PDF | Experiment history |

Optional side step after Clean: **Feature ideas** (agent suggestions, a plain-English box, and a manual builder, all previewed before applying).

Secondary tools (More menu): Guide, Agent monitor, Experiment history, Download CSV.

## How users are guided

- **Stepper** shows done / working / needs-you for each step.
- **Next button** is computed from agent status (`src/lib/guide.js`): profile -> approve cleaning -> explore -> build -> results -> report.
- **Overview** (`/d/:id`) lists all steps plus every "any time" tool, so no feature is hidden.
- **Toasts** appear when cleaning needs approval, training finishes or fails, or a report is ready.
- **Results** offers Explain / Try it / Charts / Download as four large cards, so features are not buried in tabs.

## Coverage

`python api_audit.py` compares every backend endpoint (method + path, read from the FastAPI OpenAPI schema) with the calls found in `frontend/src`, and exits non-zero if one is not used.
