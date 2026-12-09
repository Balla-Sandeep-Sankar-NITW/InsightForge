# Setup and operations

How to run, configure and deploy InsightForge. (The main [README](../README.md) describes what the project is and how it works.)

---

Autonomous multi-agent data science platform. Upload a CSV or Excel file and a team of agents profiles it, proposes cleaning for your approval, explores it, trains and evaluates models, explains the results and writes a PDF report. Free-tier friendly stack: Groq for the LLM, Neon PostgreSQL (or local SQLite) through SQLAlchemy, local files, scikit-learn, Optuna, SHAP and MLflow.

## Quick start (runs locally)

```bash
# 1. backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000

# 2. frontend (new terminal)
cd frontend
npm install
npm run dev                                            # http://localhost:5173
```

Or run `./run_dev.sh` for both.

### Database (Neon PostgreSQL)

All app data (datasets, versions, jobs, models, events, accounts) is stored through SQLAlchemy. Set `DATABASE_URL` in `backend/.env` to your Neon connection string, for example `postgresql://user:password@ep-xxxx.region.aws.neon.tech/neondb?sslmode=require`. Tables are created automatically on first start. With `DATABASE_URL` empty the app uses a local SQLite file, so nothing has to be set up to try it.

Dataset files (parquet), trained models and report PDFs are still files under `DATA_DIR`, not rows in the database, so on a host with a temporary disk mount a persistent volume there. The agent checkpoint file and MLflow tracking also stay local.

### Signing in

People create an account with an **email and password** and confirm the address once with an emailed 6-digit code (the account is only created when the code is entered, so nobody can claim an address that is not theirs). After that, **signing in with the password sends no email**, so ongoing sign-ins cost nothing. Passwords are stored only as salted scrypt hashes, failed attempts are rate limited, and changing a password signs out the other devices.

Email (Brevo, see `.env.example`) is therefore used for three things only: the one-time sign-up confirmation, **Forgot password**, and the optional "Email me a sign-in code" button. Set `AUTH_EMAIL_CODE_LOGIN=false` to remove that button, or `SIGNUP_VERIFY_EMAIL=false` to skip the sign-up confirmation (not recommended for a public site). Without a Brevo key, development mode shows the code on screen instead of emailing it. Accounts made earlier with an emailed code keep working, and their owners can add a password from the Account page.

The page never polls the server in the background: it learns the server is down from a real request that fails, and shows a banner with a "Try again" button.

The Guide (`/guide`) and Terms and conditions (`/terms`) pages are readable without signing in. The terms are a sensible starting point; whoever runs a deployment should review them, ideally with a lawyer, and adapt them.

## How the agents work

| Agent | Does | LLM is used for |
|---|---|---|
| Supervisor (LangGraph) | Plans each run, routes chat to the right agent, pauses for approvals | Routing free-form messages |
| Profiling | Types, missing values, duplicates, outliers, target candidates | A short plain-language summary |
| Cleaning | Proposes operations with reasons; applies only what you approve | Reviewing the plan, adjusting recommendations |
| EDA | Correlations, target analysis, natural-language data queries | Turning a question into a query *spec* |
| Visualization | Draws charts | Turning a request into a chart *spec* |
| ML Training | Validates the experiment, starts a background worker | Nothing |
| Evaluation | Compares models, flags over/underfitting, learning curves | Nothing |
| Insights | Findings, recommendations, Q&A over results | Writing and answering |
| Report | Builds the PDF | Nothing |

**The LLM never draws a chart or computes a number.** For "scatter plot of x1 vs x2" it returns `{"type":"scatter","x":"x1","y":"x2"}`. `tools/charts.py` validates the columns against the real data (rejecting or fuzzy-matching invented ones) and builds the Plotly figure from the DataFrame; the browser renders it. Data questions work the same way: the LLM produces a filter/group/aggregate spec and pandas executes it. If the LLM is down, a rule-based parser produces the same specs.

Design rules: shared graph state holds references only (ids, flags); deterministic Python tools do all work; every cleaning change needs your approval and creates a new dataset version; training runs in a background thread pool, never inside the graph; progress streams to the browser over Server-Sent Events.

## What is new in this version

- **Analyze step:** statistics, nine dimensionality-reduction methods (PCA, Kernel PCA, SVD, ICA, Factor analysis, LDA, t-SNE, UMAP, Isomap) with scree, 2D/3D, loadings and biplot graphs, feature selection, time series with backtested forecasts, anomaly detection
- **Wrangle:** filter, sort, sample, find/replace, split, group and summarise, KNN fill, join and append
- **Deeper model checks:** decision threshold, calibration, lift and gains, partial dependence; score a new file with a trained model
- **Reports:** choose which models and which sections go into the PDF
- **Accounts:** email sign-in with Brevo, per-user data
- **A scatter-matrix pair plot** that uses the full width

See `docs/ML_WORKFLOW_COVERAGE.md` for an honest step-by-step check of what the app covers and what it does not.

## Feature map

- Upload CSV/TSV/XLSX, preview, automatic versioning, version comparison, CSV download
- Profiling: column kinds, missing, duplicates, outliers, skew, collinearity, target suggestions
- Rename the dataset (one friendly suggestion is offered once; rename any time) and rename any report before or after generating it
- Column editor on the Understand step: rename a column, change its type (number, whole number, text, category, date, yes/no) and replace values (for example male / female → 1 / 0), reviewed together and applied as a new version
- Cleaning with approve/reject per operation: duplicates, whitespace, text→number, text→date, ID/constant/high-missing columns, imputation, outlier capping, date features. Encoding and scaling are optional and chosen column by column, with a method per column
- Feature ideas: agent suggestions, a free-text box ("income per tenure", "flag where age > 60", or a formula), and a manual builder (formulas, combine two columns, custom ranges, yes/no flags, merge rare categories, time since a date, log, square). Every request is validated and previewed on real values before anything changes; formulas are parsed with a strict whitelist, never executed as code
- Editing the data after a cleaning plan was made retires the old plan and prepares a new one, so an edit can never be silently undone
- EDA: univariate, bivariate, correlation, target and class distribution, pair plots; natural-language charts; natural-language data queries
- ML Experiment Studio: choose X, Y, task, algorithm and hyper-parameters; split, CV folds, scaling, class weights / oversampling / SMOTE, seed
- Classification, regression and clustering (K-Means, Hierarchical, Gaussian Mixture, DBSCAN with automatic k)
- Leakage detection and model recommendations with reasons
- Optuna tuning; AutoML mode compares up to 11 algorithms
- Live training: progress, per-epoch / per-iteration loss and accuracy curves, Optuna trials, cancel
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, MAE, MSE, RMSE, R², silhouette and more; confusion matrix, ROC, PR, residuals, learning curves; overfitting/underfitting diagnosis; comparison dashboard
- Explainability: permutation importance and SHAP (bar and beeswarm)
- Prediction Playground with a "what moved this prediction" breakdown; export `.joblib` / `.pkl`
- Insights agent and a chat that routes to the right agent
- Experiment history in SQLite and MLflow; reproducible reruns (stored seed, config, dataset version)
- A full PDF report (about 15–25 pages): contents page, summary and before/after data quality, every column, every cleaning decision and column edit, exploration with charts, how each model was set up and leakage checks, results for every model, deep dive on the best one, next steps, experiment history, what the agents did, a reproducibility appendix and a glossary. Choose the name and which sections to include
- Agent monitor with live status per agent and an activity log (highlights, problems, or every step)

## Project layout

```
backend/app/
  main.py  config.py  db.py
  llm/        client.py            one wrapper around Groq (swap provider in .env)
  agents/     supervisor.py (LangGraph), state.py, base.py, one file per agent, router.py, runner.py
  tools/      profiling, cleaning, transforms, eda, charts, querying, features, report   (deterministic)
  ml/         algorithms, preprocessing, supervised, clustering, tuning, trainer, metrics,
              diagnose, advisor, explain, predict, plots, evaluation, store, tracking
  services/   datasets (versioning), artifacts, events (monitor bus), context
  api/        one router per area
backend/tests/                     end-to-end API tests and mocked-LLM tests
frontend/src/
  api.js  hooks.js  styles.css
  lib/guide.js      journey steps, per-step status, "what next?", plain-language metric help
  components/       Workspace (header, stepper, Next button, Ask and Agents drawers, toasts), ui, Plot, AskPanel, AgentPanel
  pages/            Home, Overview, Data, Understand, Clean, Features, Explore, Build (wizard + live run),
                    Results, Model (summary / charts / explain / try it / download), Share, Agents, Experiments
frontend/UX.md      design rationale
api_audit.py        checks every backend endpoint is used by the frontend
```

## UX in one paragraph

The app is a guided seven-step journey (Data, Understand, Clean, Explore, Build, Results, Share). Each screen has one job, advanced options are folded away, a single *Next* button always shows what to do, and the Ask assistant and Agents panel are available everywhere. See `frontend/UX.md`.

## Tests

```bash
cd backend && pytest -q          # API lifecycle + mocked-LLM tests
python api_audit.py              # every backend endpoint must be used by the frontend (77/77)
```

## Notes

- Groq free tier is about 30 requests/minute; `LLM_MIN_INTERVAL` spaces calls and a rate-limited call falls back to the small model, then to rules.
- MLflow runs are written to `data/mlflow.sqlite3`: `mlflow ui --backend-store-uri sqlite:///backend/data/mlflow.sqlite3`
- Set `LLM_PROVIDER=ollama` (and `pip install langchain-ollama`) to use a local model instead.
- Iterative models (MLP, boosting) hold out 15% of training rows to draw validation curves; untick this on the Train page to use all rows.
