"""Database layer built on SQLAlchemy.

* Production: Neon PostgreSQL. Set DATABASE_URL to the connection string from the Neon dashboard.
* Local / tests: if DATABASE_URL is empty, a SQLite file inside DATA_DIR is used, so the app still runs with no setup.

The schema is declared once below as SQLAlchemy tables and created with `metadata.create_all`.
The small `execute / query / one / insert` helpers keep the rest of the code simple. They take SQL with `?`
placeholders, which are turned into bound parameters, so values are never pasted into the statement.
"""
import re
import threading
from collections import OrderedDict
import time
import uuid

from sqlalchemy import (Column, Float, Index, Integer, MetaData, String, Table, Text, create_engine, event, inspect,
                        insert as sa_insert, text)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from .config import settings
from .utils.jsonsafe import dumps, loads  # noqa: F401  (re-exported)

# One database for everything: the app, the agents' checkpoints (LangGraph) and experiment tracking (MLflow) all live in the same one.
# MLflow also has tables called "datasets" and "jobs", so the app's tables carry a prefix and can never collide with another library's.
P = "if_"
TABLES = ("datasets", "versions", "events", "agent_status", "artifacts", "jobs", "models", "chat", "users", "login_codes", "sessions", "reports")
_NAME = re.compile(r"\b(FROM|JOIN|INTO|UPDATE|TABLE)(\s+)(" + "|".join(TABLES) + r")\b", re.I)
metadata = MetaData()
_ts = lambda: Float(53)  # noqa: E731  unix time with sub-second precision (DOUBLE PRECISION on Postgres)

Table(P + "datasets", metadata, Column("id", String, primary_key=True), Column("name", Text), Column("filename", Text),
      Column("created_at", _ts()), Column("current_version", String), Column("meta", Text), Column("user_id", String, server_default="local"),
      Index("idx_datasets_user", "user_id"))
Table(P + "versions", metadata, Column("id", String, primary_key=True), Column("dataset_id", String), Column("number", Integer),
      Column("parent_id", String), Column("kind", String), Column("path", Text), Column("rows", Integer), Column("cols", Integer),
      Column("operations", Text), Column("note", Text), Column("created_at", _ts()), Index("idx_versions_ds", "dataset_id", "number"))
Table(P + "events", metadata, Column("id", Integer, primary_key=True, autoincrement=True), Column("dataset_id", String), Column("job_id", String),
      Column("ts", _ts()), Column("agent", String), Column("level", String), Column("kind", String), Column("message", Text), Column("data", Text),
      Index("idx_events_ds", "dataset_id", "id"), Index("idx_events_job", "job_id", "id"))
Table(P + "agent_status", metadata, Column("dataset_id", String, primary_key=True), Column("agent", String, primary_key=True),
      Column("status", String), Column("message", Text), Column("updated_at", _ts()))
Table(P + "artifacts", metadata, Column("id", String, primary_key=True), Column("dataset_id", String), Column("version_id", String),
      Column("kind", String), Column("path", Text), Column("meta", Text), Column("created_at", _ts()),
      Index("idx_art", "dataset_id", "kind", "created_at"))
Table(P + "jobs", metadata, Column("id", String, primary_key=True), Column("dataset_id", String), Column("version_id", String), Column("config", Text),
      Column("status", String), Column("progress", _ts()), Column("message", Text), Column("error", Text), Column("model_ids", Text),
      Column("created_at", _ts()), Column("started_at", _ts()), Column("finished_at", _ts()))
Table(P + "models", metadata, Column("id", String, primary_key=True), Column("dataset_id", String), Column("version_id", String), Column("job_id", String),
      Column("name", Text), Column("algorithm", String), Column("task", String), Column("config", Text), Column("metrics", Text), Column("path", Text),
      Column("mlflow_run_id", String), Column("is_best", Integer, server_default="0"), Column("created_at", _ts()), Index("idx_models_ds", "dataset_id"))
Table(P + "chat", metadata, Column("id", Integer, primary_key=True, autoincrement=True), Column("dataset_id", String), Column("role", String),
      Column("content", Text), Column("data", Text), Column("ts", _ts()), Index("idx_chat_ds", "dataset_id", "id"))
Table(P + "users", metadata, Column("id", String, primary_key=True), Column("email", String, unique=True), Column("name", Text),
      Column("created_at", _ts()), Column("last_login", _ts()), Column("password_hash", Text))
Table(P + "login_codes", metadata, Column("email", String, primary_key=True), Column("code_hash", String), Column("expires_at", _ts()),
      Column("attempts", Integer, server_default="0"), Column("created_at", _ts()), Column("payload", Text))
Table(P + "sessions", metadata, Column("token_hash", String, primary_key=True), Column("user_id", String), Column("created_at", _ts()),
      Column("expires_at", _ts()), Index("idx_sessions_user", "user_id"))
Table(P + "reports", metadata, Column("id", String, primary_key=True), Column("dataset_id", String), Column("title", Text), Column("path", Text),
      Column("summary", Text), Column("created_at", _ts()), Index("idx_reports_ds", "dataset_id"))

_engine: Engine | None = None
_engine_lock = threading.Lock()


def _make_engine() -> Engine:
    url = settings.sqlalchemy_url
    if url.startswith("sqlite"):
        eng = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30}, poolclass=NullPool)

        @event.listens_for(eng, "connect")
        def _pragmas(dbapi_conn, _):  # WAL lets API threads and the training worker share the file
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL"); cur.execute("PRAGMA busy_timeout=30000")
            cur.close()
        return eng
    # Neon suspends idle compute and closes idle connections, so test connections before use and recycle them often.
    return create_engine(url, pool_size=settings.db_pool_size, max_overflow=settings.db_max_overflow, pool_pre_ping=True,
                         pool_recycle=240, connect_args={"connect_timeout": 20})


def engine() -> Engine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = _make_engine()
    return _engine


def is_postgres() -> bool:
    return engine().dialect.name == "postgresql"


def init_db() -> None:
    eng = engine()
    have = set(inspect(eng).get_table_names())
    with eng.begin() as c:  # databases made before the prefix existed keep their data: rename the old tables once
        for t in TABLES:
            if t in have and P + t not in have and not (t in ("datasets", "jobs") and _is_foreign(eng, t)):
                c.execute(text(f"ALTER TABLE {t} RENAME TO {P}{t}"))
    metadata.create_all(eng)
    if "password_hash" not in {c["name"] for c in inspect(eng).get_columns(P + "users")}:  # databases created before password sign-in existed
        with eng.begin() as c:
            c.execute(text(f"ALTER TABLE {P}users ADD COLUMN password_hash TEXT"))
    if "payload" not in {c["name"] for c in inspect(eng).get_columns(P + "login_codes")}:  # pending sign-ups carry the chosen name and password hash
        with eng.begin() as c:
            c.execute(text(f"ALTER TABLE {P}login_codes ADD COLUMN payload TEXT"))
    cols = {c["name"] for c in inspect(eng).get_columns(P + "datasets")}
    if "user_id" not in cols:  # databases created before sign-in existed
        with eng.begin() as c:
            c.execute(text(f"ALTER TABLE {P}datasets ADD COLUMN user_id TEXT DEFAULT 'local'"))
            c.execute(text(f"UPDATE {P}datasets SET user_id='local' WHERE user_id IS NULL"))


def _is_foreign(eng, table: str) -> bool:
    """MLflow has its own tables named datasets / jobs; never rename those. Ours have a `current_version` / `config` + `dataset_id` shape."""
    cols = {c["name"] for c in inspect(eng).get_columns(table)}
    return not ({"current_version"} <= cols if table == "datasets" else {"dataset_id", "version_id"} <= cols)


def _bind(sql: str, params: tuple):
    """Turn `?` placeholders into named bound parameters."""
    sql = _NAME.sub(lambda m: f"{m.group(1)}{m.group(2)}{P}{m.group(3)}", sql)
    parts = sql.split("?")
    if len(parts) - 1 != len(params):
        raise ValueError(f"SQL expects {len(parts) - 1} values but {len(params)} were given")
    out = parts[0]
    for i, rest in enumerate(parts[1:]):
        out += f":p{i}{rest}"
    return text(out), {f"p{i}": v for i, v in enumerate(params)}


# --------------------------------------------------------------------------- read cache
# With a remote database every statement costs a network round trip (plus a connection check), and one page load used to need
# dozens of them. Reads of the slow-changing tables below are therefore kept in memory. Correctness comes from invalidation:
# every write made through this module bumps a "generation" counter for the tables it touched, and a cached read is only
# reused while the generations it was read under are unchanged. The TTL is only a safety net (e.g. a second server instance).
# Tables that change constantly or must be fresh (events, jobs, agent_status, chat, login_codes) are never cached.
CACHED_TABLES = {"datasets", "versions", "sessions", "users", "artifacts", "models", "reports"}
CACHE_TTL = 60.0
CACHE_MAX = 3000
_TOUCH = re.compile(r"\b(?:FROM|JOIN|INTO|UPDATE|TABLE)\s+(" + "|".join(TABLES) + r")\b", re.I)
_gen: dict[str, int] = {t: 0 for t in TABLES}
_rows: "OrderedDict[tuple, tuple[float, list[dict]]]" = OrderedDict()
_cache_lock = threading.Lock()
cache_stats = {"hits": 0, "misses": 0}


def generation(*tables: str) -> tuple:
    """Changes whenever any of these tables is written. Other caches (computed responses) use it as part of their key."""
    return tuple(_gen[t] for t in tables)


def bump(*tables: str) -> None:
    with _cache_lock:
        for t in tables:
            _gen[t] = _gen.get(t, 0) + 1


def clear_cache() -> None:
    with _cache_lock:
        _rows.clear()
        for t in list(_gen):
            _gen[t] += 1


def execute(sql: str, params: tuple = ()) -> None:
    stmt, binds = _bind(sql, params)
    with engine().begin() as conn:
        conn.execute(stmt, binds)
    bump(*{t.lower() for t in _TOUCH.findall(sql)})  # after the commit, so no reader can cache the old rows under the new generation


def insert(table: str, values: dict) -> int:
    """Insert one row into a table with an auto-increment `id` and return that id (works on Postgres and SQLite)."""
    with engine().begin() as conn:
        res = conn.execute(sa_insert(metadata.tables[P + table]).values(**values))
        new_id_ = int(res.inserted_primary_key[0])
    bump(table)
    return new_id_


def query(sql: str, params: tuple = ()) -> list[dict]:
    tables = sorted({t.lower() for t in _TOUCH.findall(sql)})
    key = None
    if tables and set(tables) <= CACHED_TABLES and sql.lstrip()[:6].upper() == "SELECT":
        try:
            key = (sql, tuple(params), generation(*tables))  # generations are read BEFORE the query, so a racing write can only make this entry unused
            hash(key)
        except TypeError:
            key = None
    if key is not None:
        with _cache_lock:
            hit = _rows.get(key)
            if hit and time.time() - hit[0] < CACHE_TTL:
                _rows.move_to_end(key)
                cache_stats["hits"] += 1
                return [dict(r) for r in hit[1]]
    stmt, binds = _bind(sql, params)
    with engine().connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(stmt, binds)]
    if key is not None:
        with _cache_lock:
            cache_stats["misses"] += 1
            _rows[key] = (time.time(), [dict(r) for r in rows])
            while len(_rows) > CACHE_MAX:
                _rows.popitem(last=False)
    return rows


def one(sql: str, params: tuple = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


_now_lock = threading.Lock()
_last = 0.0


def now() -> float:
    """Unix time that never repeats inside one process, so `ORDER BY created_at` is a stable order even on clocks with coarse resolution."""
    global _last
    with _now_lock:
        t = time.time()
        _last = t if t > _last else _last + 1e-6
        return _last


def recover_interrupted() -> None:
    """Training jobs and agent runs live in threads of this process, so a restart (e.g. a host waking from sleep) ends them
    silently. Mark them failed so nothing looks 'running' forever and the user can start them again."""
    t = now()
    execute("UPDATE jobs SET status='failed', error=?, message=?, finished_at=? WHERE status IN ('queued','running')",
            ("Interrupted by a server restart.", "Interrupted by a server restart. Start it again.", t))
    execute("UPDATE agent_status SET status='failed', message=?, updated_at=? WHERE (status='running' OR (status='waiting' AND message='Queued')) AND agent<>'supervisor'",
            ("Interrupted by a server restart. Run it again.", t))
    execute("UPDATE agent_status SET status='failed', message=?, updated_at=? WHERE status='running' AND agent='supervisor'",
            ("Interrupted by a server restart.", t))
