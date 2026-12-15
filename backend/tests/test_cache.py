"""The caches must make things faster without ever showing out-of-date data."""
import time

from test_api import make_csv, wait


def _upload(client, n=300):
    did = client.post("/api/datasets", files={"file": ("cache.csv", make_csv(n), "text/csv")}).json()["id"]
    wait(lambda: client.get(f"/api/datasets/{did}/cleaning/plan").json().get("plan"), timeout=120)
    return did


def test_rename_is_visible_immediately_after_a_cached_read(client):
    did = _upload(client)
    assert client.get(f"/api/datasets/{did}").json()["name"]
    client.get("/api/datasets")  # fill the list cache too
    assert client.patch(f"/api/datasets/{did}", json={"name": "Brand New Name"}).status_code == 200
    assert client.get(f"/api/datasets/{did}").json()["name"] == "Brand New Name"
    assert any(d["name"] == "Brand New Name" for d in client.get("/api/datasets").json())


def test_list_matches_single_reads(client):
    from app.services import datasets
    did = _upload(client)
    listed = {d["id"]: d for d in datasets.list_datasets(None)}
    single = datasets.get_dataset(did)
    assert listed[did]["version_count"] == single["version_count"]
    assert listed[did]["current"] == single["current"]
    assert [v["id"] for v in datasets.list_versions(did)] == [r["id"] for r in client.get(f"/api/datasets/{did}/versions").json()]


def test_profile_cache_follows_new_versions_and_artifacts(client):
    did = _upload(client)
    first = client.get(f"/api/datasets/{did}/profile")
    again = client.get(f"/api/datasets/{did}/profile")
    assert again.headers["x-cache"] == "hit" and again.json() == first.json()
    # a new version changes what "current" is; the profile must describe the new one
    r = client.post(f"/api/datasets/{did}/transform", json={"operations": [{"type": "sort", "column": "age", "ascending": True}]})
    if r.status_code == 200:
        now = client.get(f"/api/datasets/{did}/profile").json()
        assert now["version"]["id"] == client.get(f"/api/datasets/{did}").json()["current_version"]


def test_analysis_results_are_reused_but_depend_on_the_request(client):
    did = _upload(client)
    url = f"/api/datasets/{did}/analysis/stats"
    a = client.post(url, json={"kind": "normality", "column": "age"})
    b = client.post(url, json={"kind": "normality", "column": "age"})
    c = client.post(url, json={"kind": "normality", "column": "income"})
    assert a.status_code == b.status_code == c.status_code == 200
    assert b.headers["x-cache"] == "hit" and a.json() == b.json()
    assert c.headers["x-cache"] == "miss" and c.json() != a.json()
    assert client.post(url, json={"kind": "normality", "column": "nope"}).status_code == 400  # errors are never cached
    assert client.post(url, json={"kind": "normality", "column": "nope"}).status_code == 400


def test_a_deleted_version_disappears_from_cached_lists(client):
    did = _upload(client)
    pid = client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan_id"]
    plan = client.get(f"/api/datasets/{did}/cleaning/plan").json()["plan"]
    client.post(f"/api/datasets/{did}/cleaning/approve", json={"plan_id": pid, "approved_ops": [o["id"] for o in plan["operations"] if o["default_selected"]]})
    vers = wait(lambda: (lambda v: v if len(v) >= 2 else None)(client.get(f"/api/datasets/{did}/versions").json()))
    client.get(f"/api/datasets/{did}/preview"); client.get(f"/api/datasets/{did}/profile")  # warm every cache
    gone = vers[-1]["id"]
    assert client.delete(f"/api/datasets/{did}/versions/{gone}").status_code == 200
    assert gone not in [v["id"] for v in client.get(f"/api/datasets/{did}/versions").json()]
    assert client.get(f"/api/datasets/{did}").json()["current_version"] != gone
    assert client.get(f"/api/datasets/{did}/preview", params={"version": gone}).status_code == 404


def test_signing_out_takes_effect_at_once_despite_the_cache():
    from app import db
    from app.services import auth
    uid = db.new_id("usr")
    db.execute("INSERT INTO users(id, email, name, created_at, last_login) VALUES(?,?,?,?,?)", (uid, f"{uid}@example.com", "T", time.time(), time.time()))
    sess = auth._start_session({"id": uid, "email": f"{uid}@example.com", "name": "T"})
    token = sess["token"]
    assert auth.user_for_token(token)["id"] == uid
    assert auth.user_for_token(token)["id"] == uid  # served from the cache
    auth.logout(token)
    assert auth.user_for_token(token) is None


def test_memory_cache_is_bounded(client):
    from app.services import datasets
    import pandas as pd
    old = datasets.CACHE_BYTES
    try:
        datasets.CACHE_BYTES = 200_000
        datasets._CACHE.clear()
        for i in range(6):
            datasets._cache_put(f"/x/{i}", pd.DataFrame({"a": range(5000)}))   # ~40 KB each
        assert sum(s for _, s in datasets._CACHE.values()) <= 200_000
        datasets._cache_put("/x/huge", pd.DataFrame({"a": range(100_000)}))    # larger than the whole budget: not kept
        assert "/x/huge" not in datasets._CACHE
    finally:
        datasets.CACHE_BYTES = old
        datasets._CACHE.clear()


def test_event_stream_is_prompt_and_idle_streams_do_not_poll(client):
    import asyncio
    import json
    from app import db
    from app.api.common import sse
    from app.services import events

    did = db.new_id("ds")
    polls = {"n": 0}

    def fetch(last):
        if last is None:
            return (0, [])
        polls["n"] += 1
        return events.events_since(did, last, limit=50)

    async def scenario():
        resp = sse(fetch, None, interval=0.7)
        it = resp.body_iterator
        await asyncio.sleep(3.0)                      # idle: nothing is written meanwhile
        idle_polls = polls["n"]
        events.emit(did, "profiling", "hello", kind="log")
        t0 = time.time()
        while True:
            chunk = await asyncio.wait_for(it.__anext__(), timeout=5)
            if chunk.startswith("id:"):
                break
        latency = time.time() - t0
        await it.aclose()
        return idle_polls, latency, json.loads(chunk.split("data: ", 1)[1])

    idle_polls, latency, ev = asyncio.run(scenario())
    assert ev["message"] == "hello"
    assert idle_polls <= 1, f"an idle stream polled the database {idle_polls} times in 3 s"
    assert latency < 1.5, f"a new event took {latency:.1f}s to arrive"
    db.execute("DELETE FROM events WHERE dataset_id=?", (did,))
