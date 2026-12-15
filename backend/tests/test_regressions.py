"""Regression tests for problems found in real use."""
from test_api import make_csv, wait


def _plan(client, did):
    return (client.get(f"/api/datasets/{did}/cleaning/plan").json() or {}).get("plan")


def test_deleting_the_cleaned_version_brings_the_cleaning_proposal_back(client):
    did = client.post("/api/datasets", files={"file": ("c.csv", make_csv(), "text/csv")}).json()["id"]
    plan = wait(lambda: _plan(client, did))
    pid = client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"]
    ids = [o["id"] for o in plan["operations"] if o["default_selected"]]
    assert client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": pid, "approved_ops": ids}).status_code == 200
    vers = wait(lambda: (lambda v: v if len(v) >= 2 else None)(client.get(f"/api/datasets/{did}/versions").json()))
    cleaned = vers[-1]["id"]
    wait(lambda: (_plan(client, did) or {}).get("status") == "applied")

    # the mistake: delete the cleaned version
    assert client.delete(f"/api/datasets/{did}/versions/{cleaned}").status_code == 200
    # the Clean page must offer the fixes again, not say the data is clean
    again = wait(lambda: (lambda p: p if p and p["status"] == "pending" else None)(_plan(client, did)), timeout=60)
    assert again["operations"]


def test_clear_chat_needs_a_real_dataset(client):
    assert client.delete("/api/datasets/ds_doesnotexist/chat").status_code == 404


def test_interrupted_work_is_marked_failed_on_restart(client):
    from app import db
    db.execute("INSERT INTO jobs(id, dataset_id, version_id, config, status, progress, message, created_at) VALUES(?,?,?,?,?,?,?,?)",
               ("job_stuck", "ds_x", "ds_x-v1", "{}", "running", 10, "Training", db.now()))
    db.recover_interrupted()
    j = db.one("SELECT status FROM jobs WHERE id=?", ("job_stuck",))
    assert j["status"] == "failed"
    db.execute("DELETE FROM jobs WHERE id=?", ("job_stuck",))
