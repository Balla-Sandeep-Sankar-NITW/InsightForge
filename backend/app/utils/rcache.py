"""Cache of finished JSON responses for expensive, repeatable work (profiles, EDA payloads, statistics, projections).

Data versions are immutable, so the answer for (version, question) never changes; keys for things that can change (artifacts)
include the database generation from `db.generation`, which moves on every write. A hit skips the computation, the
JSON clean-up and the serialisation. The cache holds bytes only and is bounded by total size, least recently used out first."""
import json
import os
import threading
import time
from collections import OrderedDict

from fastapi import Response

from .jsonsafe import sanitize

MAX_BYTES = int(float(os.environ.get("RESPONSE_CACHE_MB", "64")) * 1024 * 1024)
_store: "OrderedDict[tuple, tuple[float, bytes]]" = OrderedDict()
_total = 0
_lock = threading.Lock()
stats = {"hits": 0, "misses": 0}


def cached(key: tuple, compute, ttl: float = 1800.0) -> Response:
    global _total
    now = time.time()
    with _lock:
        hit = _store.get(key)
        if hit and hit[0] > now:
            _store.move_to_end(key)
            stats["hits"] += 1
            return Response(hit[1], media_type="application/json", headers={"X-Cache": "hit"})
        if hit:
            _total -= len(hit[1]); del _store[key]
    body = json.dumps(sanitize(compute()), allow_nan=False, ensure_ascii=False).encode("utf-8")  # an exception here is never cached
    with _lock:
        stats["misses"] += 1
        if len(body) <= MAX_BYTES // 4:
            old = _store.pop(key, None)
            if old:
                _total -= len(old[1])
            _store[key] = (now + ttl, body); _total += len(body)
            while _total > MAX_BYTES and _store:
                _, (_, b) = _store.popitem(last=False); _total -= len(b)
    return Response(body, media_type="application/json", headers={"X-Cache": "miss"})


def clear() -> None:
    global _total
    with _lock:
        _store.clear(); _total = 0
