import asyncio
import functools
import inspect
import json

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool

from fastapi import Request

from .. import db
from ..config import settings
from ..services import auth, datasets
from ..utils.jsonsafe import sanitize


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(sanitize(content), allow_nan=False, ensure_ascii=False).encode("utf-8")


class SafeRoute(APIRoute):
    """Sanitises endpoint results (numpy types, NaN, inf) before FastAPI serialises them."""

    def __init__(self, path, endpoint, **kwargs):
        def clean(v):
            return v if isinstance(v, Response) else sanitize(v)

        if inspect.iscoroutinefunction(endpoint):
            @functools.wraps(endpoint)
            async def wrapped(*a, **k):
                return clean(await endpoint(*a, **k))
        else:
            @functools.wraps(endpoint)
            def wrapped(*a, **k):
                return clean(endpoint(*a, **k))
        super().__init__(path, wrapped, **kwargs)


async def require_user(request: Request) -> dict:
    """Runs on every protected request. Sets the signed-in user for the rest of the request (including threadpool endpoints)."""
    if not settings.auth_enabled:
        auth.user_var.set(auth.LOCAL_USER)
        return auth.LOCAL_USER
    header = request.headers.get("authorization", "")
    user = auth.user_for_token(header[7:] if header.lower().startswith("bearer ") else None)
    if not user:
        raise HTTPException(401, "Please sign in to continue.")
    auth.user_var.set(user)
    return user


def need_dataset(dataset_id: str) -> dict:
    d = datasets.get_dataset(dataset_id)
    if not d or (settings.auth_enabled and d.get("user_id") != auth.current_user()["id"]):
        raise HTTPException(404, "Dataset not found")  # never reveal that someone else's dataset exists
    return d


def need_version(dataset_id: str, version: str | None) -> str:
    d = need_dataset(dataset_id)
    if version:
        v = datasets.get_version(version)
        if not v or v["dataset_id"] != dataset_id:
            raise HTTPException(404, "Version not found")
        return version
    return d["current_version"]


def sse(fetch, is_done=None, interval: float = 0.6, heartbeat: float = 15.0, max_interval: float = 4.0):
    """Server-Sent Events from a polling function: fetch(after_id) -> list of events with an 'id'.
    Polls quickly while events are flowing and slows down (up to max_interval) when nothing happens, so an open but idle page costs the database little."""
    async def gen():
        last, idle, wait = 0, 0.0, interval
        seen, quiet_for = None, 0.0
        first = await run_in_threadpool(fetch, None)  # allows the caller to set the starting cursor
        if isinstance(first, tuple):
            last = first[0]
        while True:
            # Every event is written by this server, so `generation` tells for free whether anything new can exist. While it has not moved,
            # skip the database (an idle open tab then costs nothing and keeps a suspended Neon database asleep) and look again soon,
            # so new events also show up faster. A real poll still happens every 20 s in case another server instance wrote one.
            g = db.generation("events")
            skipped = is_done is None and seen == g and quiet_for < 20.0
            if skipped:
                items = []
            else:
                items = await run_in_threadpool(fetch, last)
                seen, quiet_for = g, 0.0
                if isinstance(items, tuple):
                    items = items[1]
            for it in items:
                last = it["id"]
                yield f"id: {it['id']}\ndata: {json.dumps(sanitize(it), allow_nan=False)}\n\n"
                idle, wait = 0.0, interval
            if is_done and await run_in_threadpool(is_done):
                await asyncio.sleep(0.6)  # let the worker flush its last events
                tail = await run_in_threadpool(fetch, last)
                for it in (tail[1] if isinstance(tail, tuple) else tail):
                    yield f"id: {it['id']}\ndata: {json.dumps(sanitize(it), allow_nan=False)}\n\n"
                yield "event: end\ndata: {}\n\n"
                return
            quiet = not items
            step = 0.4 if skipped else wait
            idle += step
            if idle >= heartbeat:
                yield ": keepalive\n\n"
                idle = 0.0
            await asyncio.sleep(step)
            quiet_for += step
            if quiet and not skipped:
                wait = min(max_interval, wait * 1.35)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})
