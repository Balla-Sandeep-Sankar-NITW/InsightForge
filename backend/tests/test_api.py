"""End-to-end test of the whole lifecycle through the HTTP API (no LLM key needed)."""
import io
import time

import numpy as np
import pandas as pd


def wait(fn, timeout=120, every=0.4):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(every)
    raise AssertionError("timed out")


def make_csv(n=600):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "customer_id": range(1000, 1000 + n), "age": rng.normal(40, 12, n).round(1),
        "city": rng.choice(["Paris", "Berlin ", "Rome"], n), "income": rng.lognormal(10, .6, n).round(0),
        "tenure": rng.integers(0, 30, n), "signup": pd.date_range("2021-01-01", periods=n, freq="D").astype(str),
        "spend": [f"${v:,.0f}" for v in rng.normal(500, 150, n)]})
    df["churn"] = ((df.age < 35).astype(int) + (df.tenure < 6).astype(int) + rng.normal(0, .6, n) > 1).astype(int)
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "city"] = None
    df = pd.concat([df, df.head(8)])
    return df.to_csv(index=False).encode()


def test_full_lifecycle(client):
    # ---- upload, profile, clean (human approval)
    r = client.post("/api/datasets", files={"file": ("customers.csv", make_csv(), "text/csv")})
    assert r.status_code == 200, r.text
    did = r.json()["id"]
    plan = wait(lambda: (client.get(f"/api/datasets/{did}/cleaning/plan").json() or {}).get("plan"))
    prof = client.get(f"/api/datasets/{did}/profile").json()["profile"]
    kinds = {c["name"]: c["kind"] for c in prof["column_profiles"]}
    assert kinds["customer_id"] == "identifier" and kinds["spend"] == "numeric_as_text" and kinds["signup"] == "datetime_as_text"
    assert prof["target_candidates"][0]["column"] == "churn"
    st = {a["agent"]: a["status"] for a in client.get(f"/api/datasets/{did}/monitor").json()["agents"]}
    assert st["profiling"] == "completed" and st["cleaning"] == "awaiting_approval"

    ids = [o["id"] for o in plan["operations"] if o["default_selected"]]
    r = client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"], "approved_ops": ids})
    assert r.status_code == 200
    wait(lambda: len(client.get(f"/api/datasets/{did}/versions").json()) >= 2 and client.get(f"/api/datasets/{did}/eda/charts").json()["charts"])
    vers = client.get(f"/api/datasets/{did}/versions").json()
    assert vers[1]["rows"] == 600 and vers[1]["cols"] < vers[0]["cols"] + 6
    cmp_ = client.get(f"/api/datasets/{did}/compare", params={"a": vers[0]["id"], "b": vers[1]["id"]}).json()
    assert "customer_id" in cmp_["columns_removed"]
    # second approval of the same plan is refused
    assert client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"], "approved_ops": ids}).status_code == 409

    # ---- EDA, NL chart (python draws it), NL query, direct chart builder
    eda = client.get(f"/api/datasets/{did}/eda").json()["eda"]
    assert eda["target"]["column"] == "churn" and eda["chart_specs"]
    m = client.post(f"/api/datasets/{did}/chat", json={"message": "scatter plot between age and income", "intent": "chart"}).json()
    assert m["data"]["kind"] == "chart" and m["data"]["chart"]["figure"]["data"][0]["type"] == "scatter"
    q = client.post(f"/api/datasets/{did}/chat", json={"message": "average income by city", "intent": "query"}).json()
    assert q["data"]["kind"] == "table" and q["data"]["table"]["total_rows"] >= 3
    bad = client.post(f"/api/datasets/{did}/charts/build", json={"spec": {"type": "scatter", "x": "nope", "y": "age"}})
    assert bad.status_code == 400
    assert client.post(f"/api/datasets/{did}/charts/build", json={"spec": {"type": "box", "x": "city", "y": "income"}}).status_code == 200
    fe = client.get(f"/api/datasets/{did}/features/suggestions", params={"target": "churn"}).json()["suggestions"]
    assert fe

    # ---- training advice + AutoML job with live events
    adv = client.get(f"/api/datasets/{did}/training/advice", params={"task": "classification", "target": "churn"}).json()
    assert adv["recommendations"]
    cfg = {"task": "classification", "target": "churn", "algorithm": "auto", "cv_folds": 3, "imbalance": "class_weight",
           "automl_algorithms": ["logistic_regression", "random_forest", "xgboost", "mlp"], "features": [c for c in eda["target"] and prof["column_profiles"] and []] }
    cfg.pop("features")
    r = client.post(f"/api/datasets/{did}/training/jobs", json=cfg)
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    job = wait(lambda: (lambda j: j if j["status"] in ("completed", "failed") else None)(client.get(f"/api/jobs/{jid}").json()), timeout=240)
    assert job["status"] == "completed", job
    ev = client.get(f"/api/jobs/{jid}/events").json()["events"]
    assert any(e["kind"] == "metric" for e in ev) and any(e["kind"] == "progress" for e in ev)

    # ---- evaluation + insights run automatically after training
    wait(lambda: client.get(f"/api/datasets/{did}/insights").json()["insights"], timeout=120)
    ml = client.get(f"/api/datasets/{did}/models").json()
    assert len(ml["models"]) == 4 and ml["models"][0]["is_best"]
    best = ml["models"][0]["id"]
    plots = client.get(f"/api/models/{best}/plots").json()
    assert "confusion" in plots and "roc" in plots and "learning_curve" in plots
    shap = client.get(f"/api/models/{best}/shap").json()
    assert shap["available"], shap
    sch = client.get(f"/api/models/{best}/schema").json()
    values = {s["name"]: s["default"] for s in sch["schema"]}
    p = client.post(f"/api/models/{best}/predict", json={"values": values}).json()
    assert p["prediction"] in sch["classes"] and p["effects"]
    assert client.get(f"/api/models/{best}/download", params={"format": "pkl"}).status_code == 200
    assert client.get(f"/api/models/{best}/download", params={"format": "joblib"}).content[:2] != b""

    # ---- reproducibility: rerun gives the same test score
    mdl = client.get(f"/api/models/{best}").json()
    r = client.post(f"/api/models/{best}/rerun").json()
    wait(lambda: client.get(f"/api/jobs/{r['id']}").json()["status"] == "completed", timeout=120)
    new = client.get(f"/api/jobs/{r['id']}").json()["model_ids"][0]
    assert abs(client.get(f"/api/models/{new}").json()["metrics"]["test"]["f1"] - mdl["metrics"]["test"]["f1"]) < 1e-9

    # ---- regression, clustering, tuning
    for body in ({"task": "regression", "target": "income", "algorithm": "ridge", "cv_folds": 3},
                 {"task": "clustering", "algorithm": "kmeans", "features": ["age", "income", "tenure"]},
                 {"task": "classification", "target": "churn", "algorithm": "lightgbm", "tuning": {"enabled": True, "n_trials": 3}, "cv_folds": 3}):
        j = client.post(f"/api/datasets/{did}/training/jobs", json=body)
        assert j.status_code == 200, j.text
        wait(lambda: client.get(f"/api/jobs/{j.json()['id']}").json()["status"] == "completed", timeout=120)
    assert client.get(f"/api/datasets/{did}/experiments").json()["experiments"]

    # ---- validation errors are friendly
    assert client.post(f"/api/datasets/{did}/training/jobs", json={"task": "classification", "algorithm": "ridge", "target": "churn"}).status_code == 400
    assert client.post(f"/api/datasets/{did}/training/jobs", json={"task": "classification", "algorithm": "auto"}).status_code == 400

    # ---- report
    client.post(f"/api/datasets/{did}/report")
    rep = wait(lambda: client.get(f"/api/datasets/{did}/reports").json())
    pdf = client.get(f"/api/reports/{rep[0]['id']}/download")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    # ---- agent monitor has logs, decisions and statuses
    mon = client.get(f"/api/datasets/{did}/monitor").json()
    assert {"decision", "tool", "status"} <= {e["kind"] for e in mon["events"]}
    assert mon["state"]["refs"]
    assert client.get(f"/api/datasets/{did}/download").status_code == 200


def test_upload_validation(client):
    assert client.post("/api/datasets", files={"file": ("x.pdf", b"abc", "application/pdf")}).status_code == 400
    assert client.post("/api/datasets", files={"file": ("x.csv", b"", "text/csv")}).status_code == 400
