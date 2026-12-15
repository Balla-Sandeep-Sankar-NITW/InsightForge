<div align="center">

# InsightForge

### Think deeper. Discover more.

**A multi-agent data science workbench.** Bring a CSV or Excel file. A team of AI agents profiles it, proposes cleaning for your approval, explores it, trains and compares models, explains them, and writes the report, so your time goes into *understanding the data*, not into writing code.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon-4169E1?logo=postgresql&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost%20%C2%B7%20LightGBM-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)

<img width="1440" height="900" alt="InsightForge workspace overview" src="https://github.com/user-attachments/assets/3c8112c7-b652-4c88-b76a-a8c424f71a58" width="900" />

</div>

---

## Contents

1. [What InsightForge is](#what-insightforge-is)
2. [Principles](#principles)
3. [The workflow at a glance](#the-workflow-at-a-glance)
4. [How the multi-agent system works](#how-the-multi-agent-system-works)
5. [System architecture](#system-architecture)
6. [Data, versions and artifacts](#data-versions-and-artifacts)
7. [The analysis toolbox](#the-analysis-toolbox)
8. [The machine learning engine](#the-machine-learning-engine)
9. [Explaining and checking models](#explaining-and-checking-models)
10. [Reports](#reports)
11. [The role of the language model](#the-role-of-the-language-model)
12. [Real-time activity](#real-time-activity)
13. [Accounts, security and privacy](#accounts-security-and-privacy)
14. [Database design](#database-design)
15. [The interface](#the-interface)
16. [API overview](#api-overview)
17. [Project structure](#project-structure)
18. [Quality and testing](#quality-and-testing)
19. [Design trade-offs and limits](#design-trade-offs-and-limits)

---

## What InsightForge is

InsightForge takes a table of data from raw file to reviewed model and written report. It is built around one idea: **the analyst should concentrate on analysing data, not on coding.**

Eight specialised agents do the repetitive and error-prone work (profiling, spotting problems, proposing fixes, drawing charts, training and comparing models, interpreting results, writing the report). A **supervisor** coordinates them. The person stays in charge: *nothing that changes your data happens until you approve it*, and your original upload is never overwritten.

| | |
|---|---|
| **For** | Analysts, students, domain experts and small teams who have a table and a question, and want rigorous results without writing pipelines. |
| **Input** | CSV, TSV or Excel (`.xlsx`) files. |
| **Output** | Cleaned data versions, charts, statistical tests, trained and compared models with explanations, and a downloadable PDF report. |
| **Tasks** | Classification, regression, clustering, time-series forecasting, anomaly detection, dimensionality reduction, statistical testing. |


---

## Principles

| Principle | What it means in practice |
|---|---|
| **You approve every change** | The Cleaning Agent *proposes*; the run pauses until you decide. Each fix comes with a reason and a risk label. |
| **The original is sacred** | Every change creates a new **version** of the data. v1 is never modified and cannot be deleted. |
| **Numbers come from code, words come from the model** | Statistics, models and charts are computed by deterministic tools. A language model, when present, only writes explanations, picks a route or drafts a chart spec, using the facts it is given. |
| **Works without an LLM** | Every place that can use a language model has a rule-based fallback, and the activity log says when it was used. |
| **Honest evaluation** | Models are always scored on rows they did not train on, checked against a baseline, and diagnosed for over-fitting, under-fitting and instability. |
| **Reproducible** | Each model stores its dataset version, configuration and random seed, and can be re-run. |
| **Everything is visible** | Every agent decision, tool call and warning is streamed to an activity log you can open at any time. |

---

## The workflow at a glance

The interface is organised as eight steps. Some steps are automatic, some need you.

```mermaid
flowchart LR
    U([Upload CSV / Excel]) --> S1["01 Data<br/>preview, versions"]
    S1 --> S2["02 Understand<br/>profile and problems"]
    S2 --> S3["03 Clean<br/>review proposed fixes"]
    S3 --> S4["04 Explore<br/>findings and charts"]
    S4 --> S5["05 Analyze<br/>stats, PCA, time series"]
    S5 --> S6["06 Build<br/>choose target, train"]
    S6 --> S7["07 Results<br/>compare, explain"]
    S7 --> S8["08 Share<br/>insights and PDF report"]

    S3 -. "YOU approve or skip" .-> G1{{"Human gate"}}
    S6 -. "YOU pick the target" .-> G2{{"Human choice"}}

    classDef auto fill:#eef2f0,stroke:#9aa5a1,color:#15171c
    classDef you fill:#fdece5,stroke:#f0541e,color:#15171c
    class S1,S2,S4,S5,S7,S8 auto
    class S3,S6,G1,G2 you
```

> Orange steps are decision points that belong to the person. Step 05 is optional.

<table>
<tr>
<td width="50%"><img width="1440" height="900" alt="Understand" src="https://github.com/user-attachments/assets/e86e8836-3c9d-49aa-b2fd-20a15d706edf" /> <br><sub><b>02 Understand</b>: a plain-language profile, problems that need attention, and suggested things to predict.</sub></td>
<td width="50%"><img width="1440" height="900" alt="Clean Approval" src="https://github.com/user-attachments/assets/b91d9073-04ec-4623-b669-0cdf0c276c19" /> <br><sub><b>03 Clean</b>: every proposed fix has a reason; nothing is applied until you approve.</sub></td>
</tr>
<tr>
<td width="50%"><img width="1440" height="900" alt="ExploreStep" src="https://github.com/user-attachments/assets/a80020f4-8bf6-4b3b-a7bd-9fb775065965" /> <br><sub><b>04 Explore</b>: key findings, charts, and a box to ask for anything in plain English.</sub></td>
<td width="50%"><img width="1440" height="896" alt="BuildStep" src="https://github.com/user-attachments/assets/781803b2-7acb-4e10-8cc2-a622f2586802" /> <br><sub><b>06 Build</b>: you choose the column to predict; the agents handle the rest.</sub></td>
</tr>
</table>

---

## How the multi-agent system works

This is the heart of the project. The agents are orchestrated with **[LangGraph](https://langchain-ai.github.io/langgraph/)** as a *hub-and-spoke graph*.

### The graph

```mermaid
flowchart TB
    START(["Run starts<br/>(goal + plan + shared state)"]) --> SUP

    SUP{{"SUPERVISOR<br/>decides who works next"}}

    SUP -- "next = profiling" --> PRO["Profiling Agent"]
    SUP -- "next = cleaning" --> CLN["Cleaning Agent"]
    SUP -- "next = eda" --> EDA["EDA Agent"]
    SUP -- "next = visualization" --> VIZ["Visualization Agent"]
    SUP -- "next = ml_training" --> MLT["ML Training Agent"]
    SUP -- "next = evaluation" --> EVA["Evaluation Agent"]
    SUP -- "next = insights" --> INS["Insights Agent"]
    SUP -- "next = report" --> REP["Report Agent"]

    PRO --> SUP
    CLN --> SUP
    EDA --> SUP
    VIZ --> SUP
    MLT --> SUP
    EVA --> SUP
    INS --> SUP
    REP --> SUP

    SUP -- "plan finished<br/>or waiting for approval<br/>or training in background<br/>or an agent halted" --> FINISH(["END"])

    style SUP fill:#15171c,color:#ffffff,stroke:#15171c
    style FINISH fill:#fdece5,stroke:#f0541e
    style START fill:#eef2f0,stroke:#9aa5a1
```

Three rules define the design:

1. **Agents never call each other.** After finishing, every agent returns to the supervisor. This keeps each agent small, testable and replaceable.
2. **The supervisor is the only decision-maker.** It looks at the *plan* for the current goal (or, for a chat message, asks the router) and picks the next agent. Every decision is written to the activity log.
3. **Agents communicate through shared state, by reference.** The graph state holds ids and flags, never data frames or models. The heavy objects live on disk and in the database, and agents look them up by id.

### Shared state (the "blackboard")

```mermaid
classDiagram
    class AgentState {
        +str dataset_id
        +str version_id
        +str goal
        +list plan
        +list completed
        +dict refs
        +dict approvals
        +str user_message
        +str intent
        +dict training_config
        +str next
        +str awaiting
        +bool halt
        +list errors
        +list trace
    }
```

`refs` holds **ids only** (profile, cleaning plan, job, models, target). `awaiting` is `approval` or `background_job` and tells the supervisor to end the run. `halt` stops everything after a failure. `trace` collects every decision.

### Goals and plans

A run starts with a **goal**. Each goal maps to an ordered **plan**: the list of agents the supervisor will call, in order.

| Goal | Plan (agents in order) | When it is used |
|---|---|---|
| `analyze` | Profiling → Cleaning → EDA → Visualization | A dataset was just uploaded |
| `after_cleaning` | Cleaning → EDA → Visualization | You approved the cleaning plan |
| `refresh` | Profiling → EDA → Visualization | The data changed (new version, deleted version, re-check) |
| `train` | ML Training | You started a training run |
| `post_training` | Evaluation → Insights | A training job finished (started automatically) |
| `evaluate` | Evaluation → Insights | Re-evaluate existing models |
| `insights` | Insights | Re-write the plain-language interpretation |
| `report` | (Evaluation → Insights →) Report | You asked for the PDF report |
| `chat` | *chosen per message by the router* | You asked a question or requested a chart |

```mermaid
flowchart LR
    subgraph analyze["goal: analyze"]
        direction LR
        a1[Profiling] --> a2[Cleaning] --> a3[EDA] --> a4[Visualization]
    end
    subgraph train["goal: train"]
        direction LR
        t1[ML Training]
    end
    subgraph post["goal: post_training"]
        direction LR
        p1[Evaluation] --> p2[Insights]
    end
    subgraph report["goal: report"]
        direction LR
        r1[Report]
    end
    a2 -. "pauses for approval,<br/>resumes as after_cleaning" .-> a3
    t1 -. "job finishes,<br/>starts automatically" .-> p1
```

### The eight agents

| Agent | Responsibility | Writes | Uses the LLM for | Deterministic tools |
|---|---|---|---|---|
| **Profiling** | Understands the table: types, missing values, duplicates, ID-like and date-like columns, outliers, likely targets | `profile` | A 3-sentence data-quality summary | `profile_dataframe`, `compact_summary` |
| **Cleaning** | Proposes fixes, each with a reason, a risk label and a recommendation; **pauses for approval**; applies the approved ones as a new version | `cleaning_plan`, a new data version | Adjusting which fixes it recommends and how it words them | `propose_cleaning`, the transform engine |
| **EDA** | Finds the likely target, ranks associations, writes key findings, answers questions that can be computed from the table | `eda` | Turning a question into a query spec | `run_eda`, `execute_query` |
| **Visualization** | Draws the default charts, and builds any chart you ask for | `charts` | Turning a request into a chart spec | `build_chart` and 10 chart types |
| **ML Training** | Validates the configuration, checks for target leakage, starts a background training job | job record, models | Nothing (fully deterministic) | `validate_config`, `detect_leakage`, the trainer |
| **Evaluation** | Compares models on unseen data, diagnoses over/under-fitting and instability, draws a learning curve | `evaluation` | Nothing | `comparison_rows`, `diagnose`, `compute_learning_curve` |
| **Insights** | Explains the results in plain language and answers questions about models and data | `insights` | Writing the explanation from the facts given | `build_context` |
| **Report** | Assembles the PDF from the sections you selected | report record and PDF | Nothing | the PDF builder |

### Run 1: upload, analysis and the approval gate

The longest-running human-in-the-loop path. The graph run *ends* while it waits for you; approving starts a **new** run that continues from the saved state.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as React app
    participant API as FastAPI
    participant SUP as Supervisor
    participant PRO as Profiling
    participant CLN as Cleaning
    participant EDA as EDA
    participant VIZ as Visualization
    participant DB as Database and files

    User->>UI: Upload customers.csv
    UI->>API: POST /api/datasets
    API->>DB: store file, create version v1
    API-->>SUP: start goal "analyze" (background thread)
    SUP->>PRO: next = profiling
    PRO->>DB: save profile
    PRO-->>SUP: completed
    SUP->>CLN: next = cleaning
    CLN->>DB: save cleaning plan (11 proposed fixes)
    CLN-->>SUP: status = awaiting_approval
    SUP-->>API: awaiting = approval, run ends
    API-->>UI: live event: "Needs your approval"
    User->>UI: Review fixes, untick one, click Apply
    UI->>API: POST /cleaning/approve (approved ids)
    API-->>SUP: start goal "after_cleaning"
    SUP->>CLN: apply approved fixes
    CLN->>DB: create version v2 (cleaned)
    SUP->>EDA: next = eda
    EDA->>DB: save findings
    SUP->>VIZ: next = visualization
    VIZ->>DB: save charts
    SUP-->>API: plan complete
    API-->>UI: live events update every step
```

### Run 2: training in the background, then automatic evaluation

Training can take minutes, so it never blocks the graph.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as React app
    participant API as FastAPI
    participant SUP as Supervisor
    participant MLT as ML Training
    participant W as Worker thread
    participant EVA as Evaluation
    participant INS as Insights
    participant DB as Database and files

    User->>UI: Choose target "churned", press Quick start
    UI->>API: POST /training/jobs
    API->>MLT: validate configuration
    MLT->>MLT: leakage check on the chosen columns
    MLT->>DB: create job (queued)
    MLT->>W: submit job
    MLT-->>SUP: status = running (background job)
    SUP-->>API: awaiting = background_job, run ends
    loop while training
        W->>DB: progress, learning-curve points, log lines
        DB-->>UI: streamed to the live panel
    end
    W->>DB: save models, metrics, MLflow run
    W-->>SUP: start goal "post_training" automatically
    SUP->>EVA: compare models, diagnose, learning curve
    EVA->>DB: save evaluation
    SUP->>INS: write plain-language insights
    INS->>DB: save insights
    DB-->>UI: "Results are ready"
```

### Run 3: free-form questions are routed to the right agent

When you type in the **Ask the agents** box, the supervisor first classifies the message, using the language model when one is available and plain rules otherwise.

```mermaid
flowchart TD
    M["User message:<br/>“average monthly charge by plan”"] --> R{"Router"}
    R -->|LLM available| L["LLM returns JSON:<br/>intent = chart | query | insight | report"]
    R -->|no LLM, or LLM unsure| K["Rules: keyword and pattern matching"]
    L --> I{"intent"}
    K --> I
    I -- chart --> V["Visualization Agent<br/>builds the chart"]
    I -- "query" --> E["EDA Agent<br/>computes the answer from the table"]
    I -- insight --> N["Insights Agent<br/>explains models and results"]
    I -- report --> P["Report Agent<br/>generates the PDF"]
    V --> OUT(["Answer saved to the chat and shown in the app"])
    E --> OUT
    N --> OUT
    P --> OUT
```

Chat runs use their own checkpoint thread (`<dataset id>:chat`) and do not take the dataset's pipeline lock, so you can ask questions while the pipeline is busy.

### Agent lifecycle

Every agent reports a status that drives the step strip, the agents indicator and the toasts in the interface.

```mermaid
stateDiagram-v2
    [*] --> not_started
    not_started --> waiting: planned in a run
    waiting --> running: supervisor calls it
    running --> completed: finished
    running --> awaiting_approval: Cleaning Agent only
    awaiting_approval --> running: you approve (new run)
    running --> running: background job in progress
    running --> failed: exception
    failed --> waiting: re-run
    completed --> waiting: planned again
    completed --> [*]
```

### Reliability of the orchestration

| Concern | How it is handled |
|---|---|
| **A run needs to wait for a person** | The agent returns `awaiting_approval`; the supervisor ends the run. The approval starts a new goal that carries the decisions in `approvals`. |
| **Long jobs** | Training runs on a worker thread and chains `post_training` when done, so the graph is never blocked. |
| **Two runs on one dataset at once** | A per-dataset lock serialises pipeline runs. Chat runs are exempt. |
| **Concurrency** | A pool of 4 graph workers; the database connection pool is shared. |
| **An agent crashes** | The base class catches it, writes an `error` event with the traceback, marks the agent `failed`, sets `halt`, and the supervisor stops cleanly. |
| **Runaway loops** | LangGraph `recursion_limit = 40`. |
| **Resuming and auditing** | LangGraph checkpoints per thread are stored in the same database as everything else. |
| **No LLM available** | Each agent falls back to rules and logs "Used built-in rules for ...". |

---

## System architecture

```mermaid
flowchart TB
    subgraph Browser["Browser"]
        SPA["React single-page app<br/>router · step strip · command palette · Plotly charts"]
    end

    subgraph Server["FastAPI service"]
        direction TB
        API["REST API<br/>auth · datasets · analysis · training · models · insights"]
        SSE["Server-Sent Events<br/>live agent activity and training logs"]
        subgraph Orch["Agent layer (LangGraph)"]
            SUP2["Supervisor"] --- AG["8 agents"]
        end
        subgraph Eng["Engines (deterministic)"]
            T1["Profiling and cleaning"]
            T2["Transform engine<br/>32 operations"]
            T3["Statistics"]
            T4["ML trainer, tuning,<br/>explainability"]
            T5["Time series,<br/>anomaly, reduction"]
            T6["PDF report builder"]
        end
        WORK["Training worker threads"]
    end

    subgraph Store["Storage"]
        PG[("PostgreSQL (Neon)<br/>or SQLite<br/>app tables · LangGraph checkpoints · MLflow")]
        FS[("File store<br/>versions .parquet · artifacts .json<br/>models .joblib · reports .pdf")]
    end

    LLM["Language model<br/>Groq or Ollama (optional)"]

    SPA <-->|"JSON over HTTPS<br/>+ bearer token"| API
    SPA <-.->|"event stream"| SSE
    API --> Orch
    API --> Eng
    Orch --> Eng
    Orch -.->|"explanations, routing, chart specs"| LLM
    API --> WORK
    WORK --> T4
    Orch --> PG
    Eng --> FS
    API --> PG
    SSE --> PG
    WORK --> PG
```

**One database for everything.** The application tables, the agents' LangGraph checkpoints and the MLflow experiment tracking all live in the same database (PostgreSQL on Neon, or a single SQLite file). The application's own tables carry an `if_` prefix so they can never collide with MLflow's or LangGraph's tables.

---

## Data, versions and artifacts

### Versions never overwrite

Every change to a table (cleaning, new columns, edits, reshaping, combining) produces a **new version**. Versions form a lineage, and any version can be viewed, compared with another, downloaded, or used for modelling.

```mermaid
flowchart LR
    v1["v1<br/>upload<br/>(original, protected)"] --> v2["v2<br/>cleaning"]
    v2 --> v3["v3<br/>new columns"]
    v3 --> v4["v4<br/>edit"]
    v2 --> v5["v5<br/>aggregate / reshape"]

    style v1 fill:#15171c,color:#fff
```

Deleting a version is safe by design:

| Rule | Reason |
|---|---|
| The **original upload cannot be deleted** | Every other version descends from it |
| A version **with trained models** cannot be deleted | The models would lose the data they were trained on |
| A version **used by a running job** cannot be deleted | Training would fail mid-way |
| Child versions are **re-parented** to the deleted version's parent | The lineage stays connected |
| Deleting the *current* version makes the **newest remaining** one current, and the analysis refreshes | The app never points at missing data |
| Numbers are **never reused** | v2 is v2 forever, even after deleting it |

<div align="center">
<img src="docs/screenshots/08-versions.png" alt="Versions and history" width="820">
</div>

### What is stored where

| Thing | Where | Format |
|---|---|---|
| Table data per version | File store | Parquet |
| Profile, cleaning plan, EDA, charts, evaluation, insights | File store, indexed in the database as *artifacts* | JSON |
| Trained models | File store | joblib bundle (pipeline, schema, metadata) |
| Reports | File store | PDF |
| Users, sessions, datasets, versions, jobs, models, events, chat, reports | Database | Relational tables |

---

## The analysis toolbox

```mermaid
mindmap
  root((InsightForge))
    Understand
      Profiling
      Data quality problems
      Target suggestions
      Column edits
    Prepare
      Cleaning proposals
      32 transform operations
      New column ideas
      Join and aggregate
    Explore
      Key findings
      10 chart types
      Natural language questions
    Statistics
      Group comparison
      Association
      Normality
      Regression
    Structure
      Dimensionality reduction
      Feature selection
      Anomaly detection
      Time series
    Predict
      Classification
      Regression
      Clustering
      Tuning
    Explain
      SHAP
      Learning curves
      Calibration and lift
      Partial dependence
    Share
      Plain-language insights
      PDF report
```

<div align="center">
  <img  alt="Dimensionality reduction" width="820" src="https://github.com/user-attachments/assets/7c3af8ac-cef8-45bb-81d9-d69ce7cfdb5b" />
</div>

### Cleaning and transformation

The Cleaning Agent proposes from this vocabulary: drop columns, drop duplicates, trim text, convert text to numbers, parse dates, cap outliers, drop outlier rows, impute missing values, drop rows with missing values and change types. Beyond cleaning, the transform engine offers **32 operations**: filter, sort, sample, split a column, bin (equal-width or custom), encode, scale, log and square transforms, date parts and date differences, flags, find-and-replace, map values, group rare categories, KNN imputation, formulas, combine columns, rename, and aggregate.

### Statistics

Written in plain language first, with the numbers behind it:

- **Compare groups**: does a value differ across groups? (t-test or ANOVA with post-hoc comparisons, effect sizes and confidence intervals)
- **Association**: are two columns related? (correlation for numbers, cross-tabulation tests for categories)
- **Normality**: is a column normally distributed? (Shapiro-Wilk, skewness, kurtosis, Q-Q plot)
- **Regression**: which factors drive an outcome? (linear or logistic, with coefficients, fit statistics and multicollinearity checks)

### Structure in the data

| Tool | Methods |
|---|---|
| **Dimensionality reduction** | PCA, SVD, Kernel PCA, ICA, Factor analysis, LDA, t-SNE, UMAP, Isomap |
| **Feature selection** | Mutual information, ANOVA F-test, random-forest importance, L1 (lasso), recursive feature elimination, combined into one ranking |
| **Anomaly detection** | Isolation Forest, Local Outlier Factor, robust covariance; flag or remove rows, with an anomaly score per row |
| **Time series** | Trend and seasonality decomposition, stationarity and autocorrelation checks, back-tested exponential-smoothing forecasts |

---

## The machine learning engine

### Training pipeline

```mermaid
flowchart TD
    A["Configuration from the Build step<br/>goal · target · features · method · settings"] --> B["validate_config"]
    B --> C{"Leakage check"}
    C -- "suspicious column" --> W["Warning in the activity log"]
    C --> D["Create job and submit to worker"]
    W --> D
    D --> E["Load the chosen data version"]
    E --> F["Hold-out split<br/>(test share you choose)"]
    F --> G["Preprocessing pipeline<br/>impute · encode · scale · optional reduction"]
    G --> H{"Tune settings?"}
    H -- yes --> I["Optuna search with cross-validation"]
    H -- no --> J
    I --> J["Fit model(s)"]
    J --> K["Cross-validation scores"]
    K --> L["Score on the hold-out rows"]
    L --> M["Diagnose against a baseline<br/>over-fit · under-fit · unstable"]
    M --> N["Save model bundle + metrics"]
    N --> O["Log run to MLflow"]
    O --> P(["post_training: Evaluation then Insights"])
```

### Algorithms

| Task | Algorithms |
|---|---|
| **Classification** | Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, K-Nearest Neighbours, Support Vector Machine, Gaussian Naive Bayes, Neural Network (MLP) |
| **Regression** | Linear, Ridge, Lasso and Elastic Net regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, K-Nearest Neighbours, SVM, MLP |
| **Clustering** | K-Means, Hierarchical (Agglomerative), Gaussian Mixture, DBSCAN |

With the method set to **Let the agents decide**, a suite of suitable algorithms is trained and ranked. Otherwise you pick one and may adjust its settings.

### Metrics and honest scoring

| Task | Primary score | Also reported |
|---|---|---|
| Classification | F1 | accuracy, balanced accuracy, and probability-based measures when available |
| Regression | R² | RMSE, MAE |
| Clustering | Silhouette | cluster sizes and profiles |

Scores are computed on **rows the model never saw** (the hold-out set) and on **cross-validation folds**. Class imbalance can be handled with class weights, and a **baseline** model gives the score to beat.

### Experiment tracking and reproducibility

Every model stores its data version, full configuration, random seed and metrics, and is logged to **MLflow** (in the same database). A model can be **re-run** from its stored configuration, and the **Experiment history** page lists every run side by side.

---

## Explaining and checking models

| Capability | What it tells you |
|---|---|
| **Feature importance and SHAP** | Which columns drive predictions, and in which direction |
| **Learning curve** | Whether more data would help, or the model is too complex |
| **Diagnosis** | Plain-language flags for over-fitting, under-fitting, or unstable scores |
| **Threshold tuning** | How precision and recall trade off as the decision threshold moves |
| **Calibration** | Whether predicted probabilities can be trusted as probabilities |
| **Lift** | How much better than random the model is at the top of its ranking |
| **Partial dependence** | How the prediction changes as one column changes |
| **Try it** | Predict for one row, or score a whole new file and download the result |
| **Target leakage detection** | Warns before training when a column gives the answer away |

---

## Reports

The **Share** step turns the work into a PDF. You choose the title and which sections to include:

summary and key numbers · the data and its quality · cleaning decisions and column edits · exploring the data · how the models were set up · results for every model · what to do next · experiment history · what the agents did · settings of the best model and a glossary.

Charts are drawn into the PDF with the same palette as the app, and the text is generated from the same facts you see on screen. Reports are listed, renamed and downloaded from the Share page.

---

## The role of the language model

The language model is **optional** and **never does the maths**.

```mermaid
flowchart LR
    subgraph Deterministic["Always deterministic code"]
        D1["Statistics and tests"]
        D2["Model training and scoring"]
        D3["Charts and tables"]
        D4["Data transformations"]
    end
    subgraph Language["Language model, when available"]
        L1["Choose which agent handles a message"]
        L2["Draft a chart or query spec from a sentence"]
        L3["Write plain-language explanations<br/>from supplied facts"]
        L4["Word and order cleaning recommendations"]
    end
    subgraph Fallback["Rules, when it is not"]
        F1["Keyword routing"]
        F2["Heuristic chart and query specs"]
        F3["Template explanations"]
    end
    Language -. "unavailable or fails" .-> Fallback
```

- **Providers:** Groq (default, with a large model for writing and a small fast model for routing) or a local **Ollama** model. Setting the provider to none uses rules only.
- **What is sent:** summaries of the data (dataset name, column names, statistics, findings, model results) and the text you type into the Ask box. The full table is not sent.
- **Instruction discipline:** explanations are generated with the instruction to use only the supplied facts.

---

## Real-time activity

Everything the agents do is recorded as an **event** and streamed to the browser, so nothing happens in the dark.

```mermaid
flowchart LR
    AG["Agents and<br/>training worker"] -->|emit| EV[("events table")]
    AG -->|set status| ST[("agent_status table")]
    EV --> POLL["SSE endpoint<br/>polls fast while busy,<br/>slows down when quiet"]
    POLL -->|"id-based resume"| UI["Browser"]
    UI --> A1["Agents indicator"]
    UI --> A2["Step strip dots"]
    UI --> A3["Activity log drawer"]
    UI --> A4["Toasts: ready / needs you"]
```

Event kinds: `log`, `tool` (a call to a deterministic tool), `decision` (a choice worth noticing), `status`, `result`, `warning` and `error`. The stream resumes from the last event id after a drop. It is **closed while the tab is hidden** and reopened on return, and the server **backs off** while nothing is happening, so an idle page costs the database almost nothing.

<div align="center">
  <img alt="Command palette" width="820" src="https://github.com/user-attachments/assets/22214203-151d-47a6-a8ba-e059102a9472" />

<img src="docs/screenshots/09-command-palette.png" >
</div>

---

## Accounts, security and privacy

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as React app
    participant API as FastAPI
    participant Mail as Email provider
    participant DB as Database

    Note over User,DB: Sign up (once)
    User->>UI: email, password, name
    UI->>API: POST /auth/register
    API->>DB: hold the code hash and the password hash (no account yet)
    API->>Mail: send a 6-digit code
    User->>UI: enter the code
    UI->>API: POST /auth/register/verify
    API->>DB: create the account, start a session
    API-->>UI: session token

    Note over User,DB: Every later sign-in (no email is sent)
    User->>UI: email and password
    UI->>API: POST /auth/login
    API->>DB: verify the salted hash
    API-->>UI: session token
```

| Area | How it works |
|---|---|
| **Passwords** | Stored only as salted scrypt hashes; constant-time comparison; unknown emails take the same time as known ones |
| **Sign-up** | The account exists only after the emailed code is entered, so nobody can claim an address that is not theirs |
| **Forgot password** | A one-time code proves the address, sets the new password and signs out other devices |
| **Sessions** | Random tokens, stored only as hashes, with an expiry; changing the password ends other sessions |
| **Rate limits** | Sign-up, sign-in, code requests and password changes are limited per address and per network |
| **Codes** | Keyed hashes, short expiry, limited attempts, single use |
| **Isolation** | Every dataset belongs to one account, and every API call checks ownership |
| **Privacy** | Data is private to the account; deleting a dataset or the account removes its versions, models and reports |
| **Optional email sign-in** | An emailed sign-in code can be offered, or switched off so email is used only for confirmation and resets |

The [Guide](frontend/src/pages/Guide.jsx) and [Terms and conditions](frontend/src/pages/Terms.jsx) are built into the app and readable without signing in.

---

## Database design

All persistent state, apart from files, is in one relational database. Tables are declared once with **SQLAlchemy** and run on PostgreSQL (Neon) or SQLite.

```mermaid
erDiagram
    USERS ||--o{ DATASETS : owns
    USERS ||--o{ SESSIONS : has
    DATASETS ||--|{ VERSIONS : "has versions"
    VERSIONS ||--o{ VERSIONS : "derived from"
    DATASETS ||--o{ ARTIFACTS : "analysis results"
    VERSIONS ||--o{ ARTIFACTS : "computed on"
    DATASETS ||--o{ JOBS : "training runs"
    JOBS ||--o{ MODELS : produces
    VERSIONS ||--o{ MODELS : "trained on"
    DATASETS ||--o{ EVENTS : "activity log"
    DATASETS ||--o{ AGENT_STATUS : "who is doing what"
    DATASETS ||--o{ CHAT : conversation
    DATASETS ||--o{ REPORTS : "PDF reports"

    USERS {
        string id PK
        string email
        string name
        text password_hash
        float created_at
    }
    DATASETS {
        string id PK
        string user_id FK
        string name
        string current_version FK
        text meta
    }
    VERSIONS {
        string id PK
        string dataset_id FK
        int number
        string parent_id FK
        string kind
        int rows
        int cols
        text operations
    }
    ARTIFACTS {
        string id PK
        string dataset_id FK
        string version_id FK
        string kind
        text path
    }
    JOBS {
        string id PK
        string dataset_id FK
        string version_id FK
        string status
        float progress
        text config
    }
    MODELS {
        string id PK
        string job_id FK
        string version_id FK
        string algorithm
        string task
        text metrics
        int is_best
    }
    EVENTS {
        int id PK
        string dataset_id FK
        string agent
        string kind
        text message
    }
    AGENT_STATUS {
        string dataset_id PK
        string agent PK
        string status
    }
```

Not drawn: `login_codes` (pending sign-ins and sign-ups), `chat`, `reports` and `sessions` details. The same database also holds LangGraph's checkpoint tables and MLflow's tracking tables.

---

## The interface

The interface is designed like an instrument panel for data work: ink and paper do the talking, and one orange accent marks *where you are* and *what needs you*. Type is Schibsted Grotesk for text and JetBrains Mono for anything that is data.

```mermaid
flowchart TB
    subgraph Public["Without signing in"]
        L["Sign in / Create account"]
        GU["Guide"]
        TE["Terms and conditions"]
    end
    subgraph App["Signed in"]
        H["Datasets<br/>upload · samples · filter · delete"]
        AC["Account<br/>password · delete account"]
        subgraph WS["Dataset workspace"]
            direction LR
            OV["Overview"] --- ST1["01 Data"] --- ST2["02 Understand"] --- ST3["03 Clean<br/>+ new columns<br/>+ edit and combine"]
            ST3 --- ST4["04 Explore"] --- ST5["05 Analyze<br/>stats · dimensions<br/>features · time series<br/>anomalies"]
            ST5 --- ST6["06 Build"] --- ST7["07 Results<br/>+ model detail"] --- ST8["08 Share"]
        end
        EXP["Experiment history"]
        AGP["Agent activity"]
    end
    L --> H --> WS
```

| Feature | Notes |
|---|---|
| **Step strip** | Eight numbered steps with progress, a dot for "needs you" and a spinner for "working" |
| **Command palette** (`Ctrl/Cmd + K`) | Search steps, tools, versions, datasets and actions; shows what each does before you open it; remembers recent items |
| **Ask the agents** | A chat drawer that answers questions and draws charts on request |
| **Agents indicator** | Who is working right now, with the full decision log one click away |
| **Version selector** | Every page can show any saved version of the data |
| **Chart expand** | Any chart opens large for reading or screenshots |
| **Light and dark themes** | Charts follow the theme |
| **Keyboard** | `[` and `]` move between steps, `/` opens search, `?` lists shortcuts |
| **Responsive** | Works from phone to wide desktop |
| **Resilience** | No background polling; a banner appears only when a real request fails; an error boundary replaces a blank page if something crashes |

<table>
<tr>
<td width="50%"><img alt="Datasets" src="https://github.com/user-attachments/assets/fc82266c-b894-40ce-aba9-2ee70d25906e" /> <br><sub>Datasets: upload, filter and open; start from a sample.</sub></td>
<td width="50%"><img alt="Dark theme" src="https://github.com/user-attachments/assets/093c75da-1d72-4a09-b3ac-b89c2a2c787c" /> <br><sub>Dark theme, with the same layout and chart colours adapted.</sub></td>
</tr>
</table>

---

## API overview

The backend exposes a JSON REST API (FastAPI, with automatic OpenAPI documentation) and two event streams.

| Group | Examples | Purpose |
|---|---|---|
| **Auth** | register, register/verify, login, request-code, verify, reset-password, change-password, me, logout | Accounts and sessions |
| **Datasets** | upload, samples, list, preview, versions (list, delete), compare, transform, download | Data and versions |
| **Analysis** | pipeline/run, profile, cleaning plan, approve / reject, eda, charts, chat | The agent pipeline and conversation |
| **Analysis tools** | statistics, dimensionality reduction, feature selection, time series, anomalies | The analysis toolbox |
| **Training** | training/jobs (create, get, cancel, stream), algorithm catalogue, advice | Building models |
| **Models** | list, evaluate, predict, predict-batch, rerun, learning-curve, checks, explain, delete | Results and model use |
| **Insights and reports** | insights, monitor, monitor/stream, reports (list, create, rename, download), system | Understanding and sharing |

---

## Project structure

```text
insightforge/
├── backend/
│   ├── app/
│   │   ├── agents/        supervisor graph, router, the 8 agents, shared state, background runner
│   │   ├── api/           FastAPI routers (auth, datasets, analysis, training, models, insights)
│   │   ├── services/      datasets and versions, artifacts, events, chat context, auth, samples
│   │   ├── tools/         profiling, cleaning, transforms, charts, EDA, statistics, queries, report
│   │   ├── ml/            algorithms, trainer, tuning, evaluation, explainability, checks,
│   │   │                  reduction, anomaly, time series, clustering, selection, MLflow tracking
│   │   ├── llm/           provider client (Groq, Ollama, none) with JSON mode
│   │   ├── db.py          SQLAlchemy schema and helpers (PostgreSQL or SQLite)
│   │   └── config.py      settings
│   └── tests/             API, editing, LLM-path and platform tests
├── frontend/
│   └── src/
│       ├── pages/         one file per screen (steps, tools, account, guide, terms)
│       ├── components/    workspace shell, command palette, charts, tables, drawers
│       ├── lib/           guide content, icons, theme
│       ├── api.js         API client, streaming, downloads
│       └── auth.jsx       sign-in and account flows
├── docs/                  screenshots, setup guide, ML workflow coverage notes
└── docker-compose.yml
```

Related documents: [Setup and operations](docs/SETUP.md) · [ML workflow coverage](docs/ML_WORKFLOW_COVERAGE.md)

---

## Quality and testing

- An automated suite covers the API end to end (upload, versions, cleaning approval, transforms, training, evaluation, reports), editing operations, the LLM fallback paths, and the account system (sign-up verification, password sign-in, reset, rate limits).
- The suite runs against **both SQLite and PostgreSQL**.
- The interface was reviewed page by page at desktop and phone widths for errors, overflow, labels and tap targets.

---

## Design trade-offs and limits

An honest list of where the current design makes deliberate choices.

| Area | Trade-off |
|---|---|
| **Single-service orchestration** | Agents run in background threads inside the API process (pool of 4). That is simple and observable, but it is not a distributed job queue. |
| **Files on local disk** | Parquet versions, models and PDFs are files. Hosting needs a persistent volume; object storage is not built in. |
| **Tabular data only** | Text, image and audio modelling are out of scope. |
| **Size** | Upload size is limited, and some methods (for example Local Outlier Factor) have row caps for speed. |
| **LLM is advisory** | Language-model output is used for wording and routing, not for computing results; with no model, explanations are templated rather than free-form. |
| **Unverified-address risk is closed, not impossible to abuse** | Sign-up needs a working email address; rate limits slow abuse but a public deployment should still add its own network protections. |
| **Terms are a template** | The built-in terms are a sensible starting point and should be reviewed for each deployment. |


## Deploying on Render (read this)

- **Attach a persistent disk** (mounted at `/data`) or move storage elsewhere. Render's free web services erase local files every time they
  sleep or redeploy. The database (Neon) keeps the dataset list, but the data files, models and reports live in `DATA_DIR`, so without a
  disk they vanish and old datasets cannot be opened (the app now says so clearly instead of failing).
- Set `SECRET_KEY` explicitly. If it is empty the app derives one from `DATABASE_URL`, which keeps people signed in across restarts.
- Free services sleep after about 15 minutes without traffic and need up to a minute to start. The app now waits and retries by itself.
  To avoid the sleep entirely, use a paid instance or ping `/api/health` every 10 minutes from an uptime monitor.
- Keep `MAX_UPLOAD_MB` low on small instances; a 512 MB instance cannot hold a very large file in memory.


## Performance and caching

What is cached, and why it is safe:

| Layer | What | Kept for | Cleared when |
|---|---|---|---|
| Database reads (`db.py`) | datasets, versions, sessions, users, artifacts, models, reports | up to 60 s | any write to those tables (generation counters) |
| Loaded data frames | the parquet file of a version | until evicted (`DF_CACHE_MB`) | the version is deleted |
| Computed responses (`utils/rcache.py`) | profile, EDA charts, previews, statistics, projections, anomaly runs | up to 30 min (60 s when it depends on database state) | the data version or request differs; database state changes |
| Browser (`api.js`) | the same reads, shared between screens | 30 s | any change you make, an agent finishing, sign-out |

Also: list endpoints use a fixed number of queries (they used to need one or three per dataset), JSON is gzip-compressed, event streams only
touch the database when something was written, and the server warms its database connection and heavy libraries at start-up.

The in-memory caches belong to one process, so run **one uvicorn worker** (the Dockerfile does). With several workers, invalidation would not
reach the others and reads could be up to a minute old.

`python benchmarks/page_load.py` measures the page-load calls against a simulated remote database (`RTT=0.08 python ...` for a slower one).
