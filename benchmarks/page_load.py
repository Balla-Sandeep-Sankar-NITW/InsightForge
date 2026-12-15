"""Page-load benchmark. Simulates a remote database (Neon): every connection checkout costs one pre-ping round trip and every
statement one more. Counts the statements and measures wall time for what the app fetches when a dataset is opened."""
import os, sys, tempfile, time, statistics
B = os.environ.get("BACKEND", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")); sys.path.insert(0, B); sys.path.insert(0, B + "/tests")
os.environ.update(DATA_DIR=tempfile.mkdtemp(), GROQ_API_KEY="", MLFLOW_ENABLED="false", AUTH_ENABLED="false")
from fastapi.testclient import TestClient
from app import db
from app.main import app
from test_api import make_csv, wait

RTT = float(os.environ.get("RTT", "0.04"))
calls = {"n": 0}
from sqlalchemy import event
_eng = db.engine()
@event.listens_for(_eng, "engine_connect")           # a connection check-out = the pre-ping round trip on Postgres
def _co(conn, *a):
    time.sleep(RTT)
@event.listens_for(_eng, "before_cursor_execute")    # one statement = one round trip
def _st(conn, cursor, statement, *a):
    calls["n"] += 1; time.sleep(RTT)

def timed(c, method, url, **kw):
    calls["n"] = 0; t = time.perf_counter()
    r = getattr(c, method)(url, **kw); dt = (time.perf_counter() - t) * 1000
    assert r.status_code == 200, (url, r.status_code, r.text[:200])
    return dt, calls["n"], len(r.content), r.headers.get("content-encoding", "")

with TestClient(app) as c:
    RTT_SAVE, RTT = RTT, 0.0
    did = c.post("/api/datasets", files={"file": ("c.csv", make_csv(2000), "text/csv")}).json()["id"]
    pl = wait(lambda: c.get(f"/api/datasets/{did}/cleaning/plan").json().get("plan"), timeout=180)
    pid = c.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"]
    c.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": pid, "approved_ops": [o["id"] for o in pl["operations"] if o["default_selected"]]})
    wait(lambda: (c.get(f"/api/datasets/{did}/eda/charts").json() or {}).get("charts"), timeout=240)
    time.sleep(2)
    RTT = RTT_SAVE
    ep = [("get", "/api/datasets"), ("get", f"/api/datasets/{did}"), ("get", f"/api/datasets/{did}/versions"),
          ("get", f"/api/datasets/{did}/profile"), ("get", f"/api/datasets/{did}/eda"), ("get", f"/api/datasets/{did}/eda/charts"),
          ("get", f"/api/datasets/{did}/preview"), ("get", f"/api/datasets/{did}/cleaning/plan"), ("get", f"/api/datasets/{did}/models")]
    post = [("post", f"/api/datasets/{did}/analysis/stats", {"json": {"kind": "normality", "column": "age"}}),
            ("post", f"/api/datasets/{did}/analysis/reduction/run", {"json": {"features": ["age", "income", "tenure"], "method": "pca", "n_components": 2}})]
    print(f"simulated DB round trip: {RTT*1000:.0f} ms\n{'endpoint':52s} {'cold ms':>8s} {'warm ms':>8s} {'queries':>8s} {'KB':>7s} enc")
    tot_cold = tot_warm = 0
    for m, u, *kw in ep + post:
        kw = kw[0] if kw else {}
        cold = timed(c, m, u, **kw)
        warm = [timed(c, m, u, **kw) for _ in range(3)]
        w = statistics.median(x[0] for x in warm)
        tot_cold += cold[0]; tot_warm += w
        print(f"{u.replace(did,'<id>')[:50]:52s} {cold[0]:8.0f} {w:8.0f} {warm[-1][1]:8d} {warm[-1][2]/1024:7.1f} {warm[-1][3]}")
    print(f"{'TOTAL':52s} {tot_cold:8.0f} {tot_warm:8.0f}")
