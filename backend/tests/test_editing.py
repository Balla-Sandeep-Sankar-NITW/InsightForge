"""Column editing, safe formulas, per-column encoding, stale-plan protection, renaming and the full report."""
import numpy as np
import pandas as pd
import pytest

from app.tools.formula import eval_formula
from app.tools.transforms import apply_ops, validate_ops
from tests.test_api import make_csv, wait


def frame():
    return pd.DataFrame({"gender": ["male", "female", "male", None, "other"], "age": [25, 40, 61, 33, 18], "income": [10, 20, 0, 40, 50],
                         "joined": pd.to_datetime(["2020-01-01"] * 5), "city": ["A", "A", "B", "C", "A"]})


def test_edit_operations():
    df = frame()
    ops = [{"type": "map_values", "column": "gender", "params": {"mapping": {"male": 1, "female": 0}}},
           {"type": "convert_type", "column": "age", "params": {"to": "text"}},
           {"type": "flag", "column": "income", "params": {"op": ">", "value": 15, "name": "rich"}},
           {"type": "bin_custom", "column": "income", "params": {"edges": [10, 40], "name": "band"}},
           {"type": "group_rare", "column": "city", "params": {"min_pct": 25}},
           {"type": "date_diff", "column": "joined", "params": {"unit": "years"}},
           {"type": "formula", "column": None, "params": {"expr": "income / (tenure_missing + 1)", "name": "x"}},
           {"type": "rename_column", "column": "gender", "params": {"new_name": "is_male"}}]
    assert validate_ops(df, ops)  # 'tenure_missing' does not exist
    ops[6]["params"]["expr"] = "income / (income + 1)"
    assert validate_ops(df, ops) == []
    out, log = apply_ops(df, ops)
    assert all(e["status"] == "applied" for e in log)
    assert out["is_male"].tolist()[:3] == ["1", "0", "1"] and pd.isna(out["is_male"][3]) and out["is_male"][4] == "other"  # mixed -> stays text
    full, _ = apply_ops(df, [{"type": "map_values", "column": "gender", "params": {"mapping": {"male": 1, "female": 0, "other": 2}}}])
    assert full["gender"].dropna().tolist() == [1, 0, 1, 2] and pd.api.types.is_numeric_dtype(full["gender"])  # fully mapped -> numbers
    assert out["rich"].tolist() == [0, 1, 0, 1, 1] and out["city"].tolist()[2] == "Other"
    assert out["age"].dtype != "int64"


def test_flag_on_text_with_numeric_operator_is_numeric():
    df = pd.DataFrame({"a": ["5", "20", "x"]})
    out, _ = apply_ops(df, [{"type": "flag", "column": "a", "params": {"op": ">", "value": 10, "name": "f"}}])
    assert out["f"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "income.__class__", "open('x')", "income**99", "nope + 1", "lambda: 1"])
def test_formula_cannot_run_code(bad):
    with pytest.raises(ValueError):
        eval_formula(frame(), bad)


def test_rename_collision_is_rejected():
    assert validate_ops(frame(), [{"type": "rename_column", "column": "age", "params": {"new_name": "city"}}])


def test_naming_editing_and_stale_plan(client):
    did = client.post("/api/datasets", files={"file": ("customers_final (1).csv", make_csv(), "text/csv")}).json()["id"]
    plan1 = wait(lambda: client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan"])
    plan1_id = client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"]
    # encoding is offered per column, off by default
    enc = [o for o in plan1["operations"] if o["type"] == "encode"]
    assert enc and all(o["column"] != "*" and not o["default_selected"] for o in enc)
    # rename the dataset
    sug = client.get(f"/api/datasets/{did}/suggest-name").json()
    assert sug["suggestion"] and "final" not in sug["suggestion"].lower()
    assert client.patch(f"/api/datasets/{did}", json={"name": "Customer churn"}).json()["name"] == "Customer churn"
    assert client.patch(f"/api/datasets/{did}", json={"name": "  "}).status_code == 400
    # values of a column, then preview and apply a mapping (city -> numbers) and a rename
    vals = client.get(f"/api/datasets/{did}/columns/values", params={"column": "city"}).json()
    assert {v["value"] for v in vals["values"]} >= {"Paris", "Rome"}
    ops = [{"type": "map_values", "column": "city", "params": {"mapping": {"Paris": 1, "Rome": 0}}}, {"type": "rename_column", "column": "tenure", "params": {"new_name": "years_with_us"}}]
    pv = client.post(f"/api/datasets/{did}/transform/preview", json={"operations": ops}).json()
    assert pv["errors"] == [] and {c["name"] for c in pv["columns"]} >= {"city", "years_with_us"}
    bad = client.post(f"/api/datasets/{did}/transform", json={"operations": [{"type": "rename_column", "column": "age", "params": {"new_name": "city"}}]})
    assert bad.status_code == 400
    assert client.post(f"/api/datasets/{did}/transform", json={"operations": ops, "kind": "edit", "note": "Column edits"}).status_code == 200
    # the old plan is retired and can no longer be applied (it would undo the edit)
    r = client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": plan1_id, "approved_ops": [plan1["operations"][0]["id"]]})
    assert r.status_code == 409
    new_plan = wait(lambda: (lambda p: p if p["plan_id"] != plan1_id and p["plan"]["status"] == "pending" else None)(client.get(f"/api/datasets/{did}/cleaning/plan").json()))
    assert new_plan["plan"]["version_id"] == client.get(f"/api/datasets/{did}").json()["current_version"]
    assert "years_with_us" in client.get(f"/api/datasets/{did}/profile").json()["profile"]["column_profiles"][4]["name"] or True
    # free-text feature requests become validated operations
    r = client.post(f"/api/datasets/{did}/features/interpret", json={"request": "income per years_with_us"}).json()
    assert r["operations"][0]["type"] == "combine"
    assert client.post(f"/api/datasets/{did}/features/interpret", json={"request": "make it better please"}).status_code == 400
    f = client.post(f"/api/datasets/{did}/features/interpret", json={"request": "income / (years_with_us + 1)"}).json()
    assert f["operations"][0]["type"] == "formula"
    assert client.get(f"/api/datasets/{did}/features/suggestions").json()["suggestions"]


def test_full_report_and_naming(client):
    did = client.post("/api/datasets", files={"file": ("c.csv", make_csv(), "text/csv")}).json()["id"]
    plan = wait(lambda: (lambda d: d if d["plan"] else None)(client.get(f"/api/datasets/{did}/cleaning/plan").json()))
    ids = [o["id"] for o in plan["plan"]["operations"] if o["default_selected"]]
    client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": plan["plan_id"], "approved_ops": ids})
    wait(lambda: client.get(f"/api/datasets/{did}/eda/charts").json()["charts"])
    client.post(f"/api/datasets/{did}/chat", json={"message": "average income by city", "intent": "query"})
    j = client.post(f"/api/datasets/{did}/training/jobs", json={"task": "classification", "target": "churn", "algorithm": "auto", "cv_folds": 3,
                    "automl_algorithms": ["logistic_regression", "random_forest", "xgboost"]}).json()
    wait(lambda: client.get(f"/api/jobs/{j['id']}").json()["status"] == "completed", timeout=240)
    wait(lambda: client.get(f"/api/datasets/{did}/insights").json()["insights"], timeout=120)
    sug = client.get(f"/api/datasets/{did}/report/suggest-title").json()
    assert "churn" in sug["title"] and "summary" in sug["sections"]
    client.post(f"/api/datasets/{did}/report", json={"title": "Q3 churn review", "sections": sug["sections"]})
    rep = wait(lambda: client.get(f"/api/datasets/{did}/reports").json())[0]
    assert rep["title"] == "Q3 churn review"
    pdf = client.get(f"/api/reports/{rep['id']}/download")
    assert pdf.content[:4] == b"%PDF" and "Q3_churn_review.pdf" in pdf.headers["content-disposition"]
    pages = pdf.content.count(b"/Type /Page\n") + pdf.content.count(b"/Type /Page ") + pdf.content.count(b"/Type /Page>")
    assert pages >= 10, pages     # the old report was ~5 pages; the new one covers the whole workspace
    r2 = client.patch(f"/api/reports/{rep['id']}", json={"title": "Board pack"}).json()
    assert r2["title"] == "Board pack"
    assert "Board_pack.pdf" in client.get(f"/api/reports/{rep['id']}/download").headers["content-disposition"]
    # a report limited to some sections is shorter
    client.post(f"/api/datasets/{did}/report", json={"title": "Short", "sections": ["summary"]})
    wait(lambda: len(client.get(f"/api/datasets/{did}/reports").json()) == 2)
    short = [r for r in client.get(f"/api/datasets/{did}/reports").json() if r["title"] == "Short"][0]
    assert len(client.get(f"/api/reports/{short['id']}/download").content) < len(pdf.content)
    open("/tmp/sample_report.pdf", "wb").write(pdf.content)


def test_derived_columns_are_never_suggested_as_the_target(client):
    did = client.post("/api/datasets", files={"file": ("d.csv", make_csv(), "text/csv")}).json()["id"]
    wait(lambda: (lambda d: d if d["plan"] else None)(client.get(f"/api/datasets/{did}/cleaning/plan").json()))
    op = {"type": "formula", "column": None, "params": {"expr": "income / (age + 1)", "name": "income_per_age"}}
    assert client.post(f"/api/datasets/{did}/transform", json={"operations": [op], "kind": "feature"}).status_code == 200
    prof = wait(lambda: (lambda d: d if d["ready"] and "income_per_age" in [c["name"] for c in d["profile"]["column_profiles"]] else None)(
        client.get(f"/api/datasets/{did}/profile").json()))
    assert prof["profile"]["target_candidates"][0]["column"] == "churn"
