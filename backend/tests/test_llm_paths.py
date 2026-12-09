"""LLM integration paths, exercised with a fake model (no network). Shows that the LLM only returns specs / text and
that Python validates everything."""
import json

import pandas as pd

from app.llm.client import LLM, parse_json


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    assert parse_json("not json") is None and parse_json(None) is None


def _fake(monkeypatch, responder):
    monkeypatch.setattr(LLM, "available", property(lambda self: True))
    monkeypatch.setattr(LLM, "_invoke", lambda self, system, user, fast, json_mode: responder(system, user, json_mode))


def test_llm_chart_spec_is_validated_by_python(client, monkeypatch):
    from tests.test_api import make_csv, wait
    did = client.post("/api/datasets", files={"file": ("c.csv", make_csv(), "text/csv")}).json()["id"]
    wait(lambda: client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan"])
    # 1) LLM returns a good spec -> python draws it
    _fake(monkeypatch, lambda s, u, j: json.dumps({"type": "scatter", "x": "age", "y": "income", "color": None}) if "chart spec" in s else "ok")
    m = client.post(f"/api/datasets/{did}/chat", json={"message": "relationship of age and income", "intent": "chart"}).json()
    assert m["data"]["chart"]["spec"]["type"] == "scatter"
    assert m["data"]["chart"]["figure"]["data"][0]["x"]  # numbers were produced by pandas, not by the LLM
    # 2) LLM hallucinates a column -> python rejects it and the rule parser takes over
    _fake(monkeypatch, lambda s, u, j: json.dumps({"type": "scatter", "x": "salary_usd", "y": "income"}) if "chart spec" in s else "ok")
    m = client.post(f"/api/datasets/{did}/chat", json={"message": "scatter of age vs income", "intent": "chart"}).json()
    assert m["data"]["kind"] == "chart" and m["data"]["chart"]["spec"]["x"] == "age"
    # 3) LLM query spec is executed by pandas
    spec = {"filters": [{"column": "city", "op": "==", "value": "Paris"}], "aggregations": [{"column": "income", "fn": "mean"}]}
    _fake(monkeypatch, lambda s, u, j: json.dumps(spec) if "query spec" in s else "Paris customers earn about X.")
    q = client.post(f"/api/datasets/{did}/chat", json={"message": "average income in Paris", "intent": "query"}).json()
    assert q["data"]["table"]["rows"][0][0] > 0
    # 4) free-form routing decided by the LLM
    _fake(monkeypatch, lambda s, u, j: json.dumps({"intent": "insight"}) if "supervisor" in s else "Here is my answer.")
    a = client.post(f"/api/datasets/{did}/chat", json={"message": "what should I do next?"}).json()
    assert a["content"] == "Here is my answer."


def test_llm_failure_falls_back(client, monkeypatch):
    from tests.test_api import make_csv, wait
    monkeypatch.setattr(LLM, "available", property(lambda self: True))
    monkeypatch.setattr(LLM, "_invoke", lambda self, *a, **k: None)  # provider down / rate limited
    did = client.post("/api/datasets", files={"file": ("d.csv", make_csv(), "text/csv")}).json()["id"]
    plan = wait(lambda: client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan"])
    assert plan["summary_source"] == "rules" and plan["operations"]
