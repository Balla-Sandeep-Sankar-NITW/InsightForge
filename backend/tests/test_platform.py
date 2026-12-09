"""Sign-in (Brevo mocked), data isolation between users, and the analysis workbench through the real API."""
import io
import time

import numpy as np
import pandas as pd
import pytest

from tests.test_api import make_csv, wait


@pytest.fixture()
def secured(client):
    from app.config import settings
    settings.auth_enabled, old = True, settings.auth_enabled
    try:
        yield client
    finally:
        settings.auth_enabled = old


def login(client, email):
    r = client.post("/api/auth/request-code", json={"email": email})
    assert r.status_code == 200, r.text
    code = r.json()["dev_code"]
    v = client.post("/api/auth/verify", json={"email": email, "code": code})
    assert v.status_code == 200, v.text
    return {"Authorization": f"Bearer {v.json()['token']}"}, v.json()["user"]


def test_signin_flow_and_isolation(secured):
    c = secured
    assert c.get("/api/datasets").status_code == 401                       # nothing works without signing in
    assert c.get("/api/auth/config").json()["enabled"] is True              # but the sign-in screen can ask how to sign in
    assert c.post("/api/auth/request-code", json={"email": "not-an-email"}).status_code == 400
    ha, ua = login(c, "alice@example.com")
    hb, ub = login(c, "bob@example.com")
    assert ua["id"] != ub["id"] and c.get("/api/auth/me", headers=ha).json()["user"]["email"] == "alice@example.com"
    did = c.post("/api/datasets", headers=ha, files={"file": ("a.csv", make_csv(120), "text/csv")}).json()["id"]
    assert did in [d["id"] for d in c.get("/api/datasets", headers=ha).json()]
    assert c.get("/api/datasets", headers=hb).json() == []                  # Bob sees none of Alice's data
    for path in (f"/api/datasets/{did}", f"/api/datasets/{did}/preview", f"/api/datasets/{did}/monitor", f"/api/datasets/{did}/download"):
        assert c.get(path, headers=hb).status_code == 404, path             # and cannot open it even with the id
    assert c.delete(f"/api/datasets/{did}", headers=hb).status_code == 404
    assert c.get(f"/api/datasets/{did}", headers=ha).status_code == 200
    # sessions end on logout; accounts can be deleted with all their data
    assert c.post("/api/auth/logout", headers=hb).status_code == 200
    assert c.get("/api/datasets", headers=hb).status_code == 401
    assert c.delete("/api/auth/me", headers=ha).json()["deleted"] is True
    assert c.get("/api/datasets", headers=ha).status_code == 401


def test_codes_are_single_use_limited_and_hashed(secured):
    from app import db
    c = secured
    email = "carol@example.com"
    code = c.post("/api/auth/request-code", json={"email": email}).json()["dev_code"]
    assert code not in str(db.one("SELECT * FROM login_codes WHERE email=?", (email,)))   # only a keyed hash is stored
    wrong = "000000" if code != "000000" else "111111"
    assert c.post("/api/auth/verify", json={"email": email, "code": wrong}).status_code == 400
    assert c.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 200
    assert c.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 400  # a code works once
    code = c.post("/api/auth/request-code", json={"email": email}).json()["dev_code"]
    for _ in range(5):
        c.post("/api/auth/verify", json={"email": email, "code": "999999" if code != "999999" else "888888"})
    assert c.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 400  # too many wrong tries burn the code
    db.execute("UPDATE login_codes SET expires_at=? WHERE email=?", (time.time() - 5, email))
    assert c.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 400  # expired


def test_rate_limit(secured):
    codes = [secured.post("/api/auth/request-code", json={"email": "dave@example.com"}).status_code for _ in range(6)]
    assert codes[:4] == [200] * 4 and 429 in codes


def test_brevo_is_called_and_code_is_not_leaked(secured, monkeypatch):
    from app.config import settings
    from app.services import auth
    sent = {}

    class R:
        status_code = 201

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(url=url, headers=headers, json=json)
        return R()
    monkeypatch.setattr(auth.httpx, "post", fake_post)
    monkeypatch.setattr(settings, "brevo_api_key", "xkeysib-test")
    monkeypatch.setattr(settings, "brevo_sender_email", "no-reply@example.com")
    r = secured.post("/api/auth/request-code", json={"email": "erin@example.com"}).json()
    assert "dev_code" not in r and sent["url"] == "https://api.brevo.com/v3/smtp/email"
    assert sent["headers"]["api-key"] == "xkeysib-test" and sent["json"]["to"] == [{"email": "erin@example.com"}]
    code = sent["json"]["textContent"].split("code is ")[1][:6]
    assert secured.post("/api/auth/verify", json={"email": "erin@example.com", "code": code}).status_code == 200
    monkeypatch.setattr(auth.httpx, "post", lambda *a, **k: type("R", (), {"status_code": 401})())   # Brevo rejects the request
    assert secured.post("/api/auth/request-code", json={"email": "frank@example.com"}).status_code == 502


def test_email_domain_allowlist(secured, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "allowed_email_domains", "corp.com")
    assert secured.post("/api/auth/request-code", json={"email": "x@other.com"}).status_code == 403
    assert secured.post("/api/auth/request-code", json={"email": "x@corp.com"}).status_code == 200


# ------------------------------------------------------------------------------------------------ analysis workbench
@pytest.fixture(scope="module")
def ds(client):
    rng = np.random.default_rng(5)
    n = 500
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n), "grp": rng.choice(["x", "y", "z"], n),
                       "when": pd.date_range("2020-01-01", periods=n, freq="D").astype(str)})
    df["d"] = df.a * 2 + rng.normal(scale=.3, size=n)
    df["income"] = 50 + df.a * 8 + (df.grp == "x") * 6 + rng.normal(scale=3, size=n)
    df["y"] = np.where(df.a + df.b + rng.normal(size=n) > 0, "yes", "no")
    df.loc[:5, "a"] += 15
    did = client.post("/api/datasets", files={"file": ("t.csv", df.to_csv(index=False).encode(), "text/csv")}).json()["id"]
    wait(lambda: (lambda d: d if d["plan"] else None)(client.get(f"/api/datasets/{did}/cleaning/plan").json()))
    return did


def test_dimensionality_reduction(client, ds):
    base = f"/api/datasets/{ds}/analysis/reduction"
    ms = client.get(f"{base}/methods").json()
    assert {m["key"] for m in ms["methods"]} >= {"pca", "svd", "kernel_pca", "ica", "factor", "lda", "tsne", "umap", "isomap"}
    feats = ["a", "b", "c", "d"]
    r = client.post(f"{base}/run", json={"method": "pca", "features": feats, "n_components": 3, "color": "y"}).json()
    assert {"scree", "scatter2d", "scatter3d", "matrix", "loadings", "top_loadings", "biplot"} <= set(r["figures"])
    assert abs(sum(r["explained"]) - 1) < 0.35 and r["stats"]["components_for_variance"] and r["notes"]
    assert r["figures"]["scatter2d"]["data"][0]["type"] == "scatter"
    assert r["figures"]["scatter3d"]["data"][0]["type"] == "scatter3d"
    for m in ("svd", "ica", "factor", "kernel_pca", "isomap", "tsne"):
        assert client.post(f"{base}/run", json={"method": m, "features": feats, "n_components": 2, "color": "grp"}).status_code == 200, m
    lda = client.post(f"{base}/run", json={"method": "lda", "features": feats, "target": "y", "n_components": 2}).json()
    assert lda["n_components"] == 1 and "distribution" in lda["figures"]        # two categories -> one discriminant axis
    assert client.post(f"{base}/run", json={"method": "lda", "features": feats}).status_code == 400
    assert client.post(f"{base}/run", json={"method": "nope", "features": feats}).status_code == 400
    ap = client.post(f"{base}/apply", json={"method": "pca", "features": feats, "n_components": 2, "keep_originals": True})
    assert ap.status_code == 200
    cols = client.get(f"/api/datasets/{ds}/preview", params={"version": ap.json()["version"]["id"]}).json()["columns"]
    assert "PC1" in cols and "PC2" in cols and "a" in cols
    assert client.post(f"{base}/apply", json={"method": "tsne", "features": feats}).status_code == 400   # t-SNE cannot score new rows


def test_statistics(client, ds):
    url = f"/api/datasets/{ds}/analysis/stats"
    r = client.post(url, json={"kind": "compare", "value": "income", "group": "grp"}).json()
    assert r["significant"] and r["conclusion"].startswith("Yes") and len(r["tables"]) == 3 and r["figures"]
    assert client.post(url, json={"kind": "compare", "value": "income", "group": "y"}).json()["tables"]
    a = client.post(url, json={"kind": "associate", "a": "a", "b": "d"}).json()
    assert a["significant"] and "positive" in a["conclusion"]
    assert client.post(url, json={"kind": "associate", "a": "grp", "b": "y"}).json()["tables"]
    assert client.post(url, json={"kind": "normality", "column": "b"}).json()["figures"]
    reg = client.post(url, json={"kind": "regression", "target": "income", "features": ["a", "grp"]}).json()
    assert reg["significant"] and "variation" in reg["conclusion"]
    assert client.post(url, json={"kind": "regression", "target": "y", "features": ["a", "b"]}).json()["tables"]
    assert client.post(url, json={"kind": "compare", "value": "grp", "group": "y"}).status_code == 400       # value must be numeric
    assert client.post(url, json={"kind": "compare", "value": "nope", "group": "y"}).status_code == 400
    assert client.post(url, json={"kind": "mystery"}).status_code == 400


def test_feature_selection_timeseries_anomalies(client, ds):
    base = f"/api/datasets/{ds}/analysis"
    s = client.post(f"{base}/select-features", json={"target": "y", "task": "classification", "features": ["a", "b", "c", "d", "grp"]}).json()
    by = {r["feature"]: r["status"] for r in s["rows"]}
    assert by["c"] == "drop" and (by["a"] == "keep" or by["d"] == "keep") and "scores" in s["figures"]
    ts = client.post(f"{base}/timeseries", json={"date": "when", "value": "income", "agg": "mean", "freq": "M", "horizon": 3}).json()
    assert ts["winner"] and "forecast" in ts["figures"] and len(ts["tables"]) == 2
    assert client.post(f"{base}/timeseries", json={"date": "grp", "value": "income"}).status_code == 400
    an = client.post(f"{base}/anomalies", json={"features": ["a", "b", "c"], "contamination": 0.02}).json()
    assert an["n_anomalies"] >= 5 and an["rows"][0]["why"] and {"scores", "map"} <= set(an["figures"])
    fl = client.post(f"{base}/anomalies/apply", json={"features": ["a", "b", "c"], "contamination": 0.02, "mode": "flag"}).json()
    cols = client.get(f"/api/datasets/{ds}/preview", params={"version": fl["version"]["id"]}).json()["columns"]
    assert "is_anomaly" in cols and "anomaly_score" in cols


def test_wrangling_and_combine(client, ds):
    cur = client.get(f"/api/datasets/{ds}").json()["current_version"]
    ops = [{"type": "filter_rows", "params": {"conditions": [{"column": "grp", "op": "==", "value": "x"}], "mode": "keep"}},
           {"type": "sort_rows", "params": {"by": ["income"], "ascending": False}},
           {"type": "aggregate", "params": {"group_by": ["y"], "aggs": [{"column": "income", "fn": "mean"}, {"column": "*", "fn": "count"}]}}]
    pv = client.post(f"/api/datasets/{ds}/transform/preview", json={"operations": ops, "ordered": True, "version": cur}).json()
    assert pv["errors"] == [] and {"y", "mean_income", "count_rows"} <= {c["name"] for c in pv["columns"]}
    bad = client.post(f"/api/datasets/{ds}/transform", json={"operations": [{"type": "sort_rows", "params": {"by": []}}], "ordered": True})
    assert bad.status_code == 400
    # combine two datasets: join by key, then append
    other = pd.DataFrame({"grp": ["x", "y", "z"], "region": ["north", "south", "east"]})
    oid = client.post("/api/datasets", files={"file": ("lookup.csv", other.to_csv(index=False).encode(), "text/csv")}).json()["id"]
    j = client.post(f"/api/datasets/{ds}/analysis/combine", json={"other_id": oid, "mode": "join", "how": "left", "left_on": ["grp"], "right_on": ["grp"]})
    assert j.status_code == 200, j.text
    jv = j.json()["version"]
    assert jv["rows"] == 500 and "region" in client.get(f"/api/datasets/{ds}/preview", params={"version": jv["id"]}).json()["columns"]
    assert client.post(f"/api/datasets/{ds}/analysis/combine", json={"other_id": ds, "mode": "join"}).status_code == 400
    assert client.post(f"/api/datasets/{ds}/analysis/combine", json={"other_id": oid, "mode": "join", "left_on": ["nope"]}).status_code == 400
    ap = client.post(f"/api/datasets/{ds}/analysis/combine", json={"other_id": oid, "mode": "append", "version": cur}).json()
    assert ap["version"]["rows"] == 503


def test_model_checks_batch_scoring_pca_and_report_selection(client, ds):
    cur = client.get(f"/api/datasets/{ds}").json()["current_version"]
    cfg = {"task": "classification", "target": "y", "algorithm": "auto", "cv_folds": 3, "features": ["a", "b", "c", "d"], "version": cur,
           "automl_algorithms": ["logistic_regression", "random_forest"], "reduction": {"method": "pca", "variance": 0.9}}
    jid = client.post(f"/api/datasets/{ds}/training/jobs", json=cfg).json()["id"]
    job = wait(lambda: (lambda j: j if j["status"] in ("completed", "failed") else None)(client.get(f"/api/jobs/{jid}").json()), timeout=240)
    assert job["status"] == "completed", job
    wait(lambda: client.get(f"/api/datasets/{ds}/insights").json()["insights"], timeout=120)
    models = client.get(f"/api/datasets/{ds}/models").json()["models"]
    assert len(models) == 2 and client.get(f"/api/models/{models[0]['id']}").json()["metrics"]["reduction"]["method"] == "pca"
    mid = models[0]["id"]
    th = client.get(f"/api/models/{mid}/checks/threshold").json()
    assert 0 < th["best_threshold"] < 1 and th["figures"]
    assert client.get(f"/api/models/{mid}/checks/calibration").json()["summary"]
    assert len(client.get(f"/api/models/{mid}/checks/lift").json()["figures"]) == 2
    pd_ = client.get(f"/api/models/{mid}/checks/pdp").json()
    assert pd_["features"] and pd_["figures"]
    assert client.get(f"/api/models/{mid}/checks/nope").status_code == 404
    # batch scoring: upload new rows, get predictions back
    new = pd.DataFrame({"a": [1.5, -2.0, 0.1], "b": [0.5, -1.0, 0.0], "c": [0, 0, 0], "d": [3.0, -4.0, 0.2]})
    up = {"file": ("new.csv", new.to_csv(index=False).encode(), "text/csv")}
    pv = client.post(f"/api/models/{mid}/predict-batch", params={"preview": "true"}, files=up).json()
    assert pv["total"] == 3 and "prediction" in pv["columns"] and pv["rows"]
    csv = client.post(f"/api/models/{mid}/predict-batch", files={"file": ("new.csv", new.to_csv(index=False).encode(), "text/csv")})
    scored = pd.read_csv(io.BytesIO(csv.content))
    assert list(scored["prediction"]) == ["yes", "no", scored["prediction"][2]] and "confidence" in scored
    assert client.post(f"/api/models/{mid}/predict-batch", files={"file": ("x.csv", b"p,q\n1,2\n", "text/csv")}).status_code == 400
    # a report that contains only the models the user picked
    client.post(f"/api/datasets/{ds}/report", json={"title": "Both", "sections": ["summary", "results"], "model_ids": [m["id"] for m in models]})
    client.post(f"/api/datasets/{ds}/report", json={"title": "One", "sections": ["summary", "results"], "model_ids": [mid]})
    reps = wait(lambda: (lambda r: r if len(r) >= 2 else None)(client.get(f"/api/datasets/{ds}/reports").json()), timeout=90)
    size = {r["title"]: len(client.get(f"/api/reports/{r['id']}/download").content) for r in reps}
    assert size["Both"] > size["One"]


def test_sample_datasets(client):
    keys = [s["key"] for s in client.get("/api/datasets/samples").json()]
    assert set(keys) == {"churn", "housing", "sales", "segments"}
    r = client.post("/api/datasets/samples/sales")
    assert r.status_code == 200 and r.json()["name"] == "Monthly sales" and r.json()["current"]["rows"] == 36
    assert client.post("/api/datasets/samples/nope").status_code == 404
    did = r.json()["id"]
    wait(lambda: client.get(f"/api/datasets/{did}/profile").json()["ready"])
    ts = client.post(f"/api/datasets/{did}/analysis/timeseries", json={"date": "month", "value": "sales", "freq": "M", "horizon": 6}).json()
    assert ts["period"] == 12 and ts["seasonal_strength"] > 0.4 and ts["winner"].startswith("ETS")   # the sample really has seasonality


def test_delete_version(client):
    """Versions can be deleted safely, numbering never collides, and the protected cases are refused with a clear message."""
    import io
    csv = "a,b,c\n" + "\n".join(f"{i},{i * 2},{'x' if i % 2 else 'y'}" for i in range(60))
    ds = client.post("/api/datasets", files={"file": ("vers.csv", io.BytesIO(csv.encode()), "text/csv")}).json()
    did, v1 = ds["id"], ds["current_version"]
    op = lambda n: [{"type": "rename_column", "column": "a", "params": {"new_name": n}}]
    v2 = client.post(f"/api/datasets/{did}/transform", json={"version": v1, "operations": op("a2"), "kind": "edit"}).json()["version"]["id"]
    v3 = client.post(f"/api/datasets/{did}/transform", json={"version": v2, "operations": [{"type": "rename_column", "column": "a2", "params": {"new_name": "a3"}}], "kind": "edit"}).json()["version"]["id"]
    assert client.delete(f"/api/datasets/{did}/versions/{v1}").status_code == 409          # original is protected
    assert client.delete(f"/api/datasets/{did}/versions/{v2}").status_code == 200           # middle version
    vs = client.get(f"/api/datasets/{did}/versions").json()
    assert [v["label"] for v in vs] == ["v1", "v3"] and vs[1]["parent_id"] == v1            # child re-parented
    v4 = client.post(f"/api/datasets/{did}/transform", json={"version": v3, "operations": [{"type": "rename_column", "column": "a3", "params": {"new_name": "a4"}}], "kind": "edit"}).json()["version"]
    assert v4["label"] == "v4"                                                              # no id collision after a delete
    assert client.delete(f"/api/datasets/{did}/versions/{v4['id']}").status_code == 200     # delete the current one
    assert client.get(f"/api/datasets/{did}").json()["current_version"] == v3               # falls back to the newest left
    assert client.delete(f"/api/datasets/{did}/versions/nope").status_code == 404
    client.delete(f"/api/datasets/{did}")


def test_password_login(secured):
    """Email + password: no email is sent to sign up or sign in; reset uses a code once; passwords are never stored in clear."""
    import uuid
    t = uuid.uuid4().hex[:8]                       # unique addresses, so the test also passes on a database that keeps data between runs
    A, B, W = f"pw.{t}@example.com", f"otp.{t}@example.com", f"weak.{t}@example.com"
    c = secured
    r0 = c.post("/api/auth/register", json={"email": A, "password": "correct horse 9", "name": "Pat"})
    assert r0.status_code == 200 and r0.json()["verify"] is True and "token" not in r0.json()           # a code is emailed; no account yet
    assert c.post("/api/auth/login", json={"email": A, "password": "correct horse 9"}).status_code == 401  # not signed up until the address is confirmed
    assert c.post("/api/auth/register/verify", json={"email": A, "code": "000000"}).status_code == 400
    r = c.post("/api/auth/register/verify", json={"email": A, "code": r0.json()["dev_code"]})
    assert r.status_code == 200 and r.json()["user"]["has_password"] is True and r.json()["user"]["name"] == "Pat"
    assert c.post("/api/auth/register/verify", json={"email": A, "code": r0.json()["dev_code"]}).status_code == 400   # a code works once
    h = {"Authorization": f"Bearer {r.json()['token']}"}
    assert c.get("/api/auth/me", headers=h).json()["user"]["has_password"] is True
    assert c.post("/api/auth/register", json={"email": A, "password": "another pass 1"}).status_code == 409   # no takeover of an existing email
    assert c.post("/api/auth/register", json={"email": W, "password": "short"}).status_code == 400
    assert c.post("/api/auth/login", json={"email": A, "password": "wrong password"}).status_code == 401
    assert c.post("/api/auth/login", json={"email": f"nobody.{t}@example.com", "password": "whatever 123"}).status_code == 401        # same answer for unknown emails
    ok = c.post("/api/auth/login", json={"email": A.upper(), "password": "correct horse 9"})
    assert ok.status_code == 200 and ok.json()["user"]["name"] == "Pat"
    from app import db
    assert "correct horse" not in db.one("SELECT password_hash FROM users WHERE email=?", (A,))["password_hash"]
    # change password: needs the current one, signs out other sessions
    h2 = {"Authorization": f"Bearer {ok.json()['token']}"}
    assert c.post("/api/auth/change-password", headers=h2, json={"current": "nope nope 1", "password": "brand new pass 5"}).status_code == 400
    assert c.post("/api/auth/change-password", headers=h2, json={"current": "correct horse 9", "password": "brand new pass 5"}).status_code == 200
    assert c.get("/api/auth/me", headers=h).status_code == 401 and c.get("/api/auth/me", headers=h2).status_code == 200
    # forgot password: code proves the address
    code = c.post("/api/auth/request-code", json={"email": A, "purpose": "reset"}).json()["dev_code"]
    assert c.post("/api/auth/reset-password", json={"email": A, "code": "000000", "password": "reset pass 77"}).status_code == 400
    assert c.post("/api/auth/reset-password", json={"email": A, "code": code, "password": "reset pass 77"}).status_code == 200
    assert c.post("/api/auth/login", json={"email": A, "password": "reset pass 77"}).status_code == 200
    assert c.post("/api/auth/login", json={"email": A, "password": "brand new pass 5"}).status_code == 401
    # an account made with an emailed code can add a password later
    code = c.post("/api/auth/request-code", json={"email": B}).json()["dev_code"]
    t = c.post("/api/auth/verify", json={"email": B, "code": code}).json()
    assert t["user"]["has_password"] is False
    assert c.post("/api/auth/change-password", headers={"Authorization": f"Bearer {t['token']}"}, json={"password": "first password 3"}).status_code == 200
    assert c.post("/api/auth/login", json={"email": B, "password": "first password 3"}).status_code == 200
