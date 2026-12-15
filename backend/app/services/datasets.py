"""Dataset storage with versioning. Every transformation creates a new immutable parquet version."""
import io
import json
import os
import shutil
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import db
from ..config import settings
from ..utils.dtypes import is_text
from . import events

ALLOWED = {".csv", ".tsv", ".txt", ".xlsx"}


def _dir(dataset_id: str) -> Path:
    p = settings.datasets_dir / dataset_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_upload(filename: str, content: bytes) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type '{ext}'. Upload a .csv, .tsv, .txt or .xlsx file.")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"File is larger than {settings.max_upload_mb} MB.")
    if ext == ".xlsx":
        df = pd.read_excel(io.BytesIO(content))
    else:
        df = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(content), encoding=enc, sep="\t" if ext == ".tsv" else ",")
                if df.shape[1] == 1:  # wrong delimiter? let pandas sniff it
                    df = pd.read_csv(io.BytesIO(content), encoding=enc, sep=None, engine="python")
                break
            except UnicodeDecodeError:
                continue
            except pd.errors.ParserError:
                df = pd.read_csv(io.BytesIO(content), encoding=enc, sep=None, engine="python")
                break
        if df is None:
            raise ValueError("Could not decode the file. Save it as UTF-8 CSV and try again.")
    return normalize_frame(df)


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or df.shape[1] == 0:
        raise ValueError("The file has no data rows or columns.")
    names, seen = [], {}
    for i, c in enumerate(df.columns):
        c = str(c).strip() or f"column_{i + 1}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 1
        names.append(c)
    df = df.copy()
    df.columns = names
    for c in df.columns:
        if is_text(df[c]):
            kind = pd.api.types.infer_dtype(df[c], skipna=True)
            if kind.startswith("mixed"):
                df[c] = df[c].where(df[c].isna(), df[c].astype(str))
    return df


def create_dataset(filename: str, content: bytes, user_id: str = "local") -> dict:
    df = read_upload(filename, content)
    did = db.new_id("ds")
    name = Path(filename).stem
    db.execute("INSERT INTO datasets(id, name, filename, created_at, current_version, meta, user_id) VALUES(?,?,?,?,?,?,?)",
               (did, name, filename, db.now(), None, "{}", user_id))
    (_dir(did) / f"original{Path(filename).suffix.lower()}").write_bytes(content)
    version = save_version(did, df, None, "upload", [], "Original upload")
    events.reset_statuses(did)
    events.emit(did, "supervisor", f"Dataset '{name}' uploaded: {len(df):,} rows x {df.shape[1]} columns", kind="log")
    return get_dataset(did)


def save_version(dataset_id: str, df: pd.DataFrame, parent_id: str | None, kind: str,
                 operations: list, note: str = "") -> dict:
    n = ((db.one("SELECT MAX(number) AS m FROM versions WHERE dataset_id=?", (dataset_id,)) or {}).get("m") or 0) + 1  # MAX, not COUNT: numbers are never reused after a delete
    vid = f"{dataset_id}-v{n}"
    path = _dir(dataset_id) / f"v{n}.parquet"
    df = normalize_frame(df) if kind == "upload" else df
    df.to_parquet(path, index=False)
    db.execute("INSERT INTO versions(id, dataset_id, number, parent_id, kind, path, rows, cols, operations, note, created_at) "
               "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
               (vid, dataset_id, n, parent_id, kind, str(path), len(df), df.shape[1], db.dumps(operations), note, db.now()))
    db.execute("UPDATE datasets SET current_version=? WHERE id=?", (vid, dataset_id))
    return get_version(vid)


class VersionError(ValueError):
    """The version cannot be deleted; the message says why and is safe to show."""


def delete_version(dataset_id: str, version_id: str) -> dict:
    """Remove one saved version of a dataset (its file, its analysis artifacts) and keep the rest consistent.

    Refused when it is the original upload or the only version, or when models or a running job still depend on it,
    so nothing is ever lost silently. Child versions are re-parented, and if the current version is deleted the newest remaining one becomes current."""
    v = db.one("SELECT * FROM versions WHERE id=? AND dataset_id=?", (version_id, dataset_id))
    if not v:
        raise KeyError("Version not found")
    siblings = db.query("SELECT id, number FROM versions WHERE dataset_id=? ORDER BY number", (dataset_id,))
    if len(siblings) <= 1:
        raise VersionError("This is the only version. Delete the whole dataset instead.")
    if v["kind"] == "upload" or v["number"] == siblings[0]["number"]:
        raise VersionError("The original upload cannot be deleted because every other version is built from it.")
    n_models = (db.one("SELECT COUNT(*) AS c FROM models WHERE version_id=?", (version_id,)) or {"c": 0})["c"]
    if n_models:
        raise VersionError(f"{n_models} trained model{'s were' if n_models > 1 else ' was'} built on this version. Delete {'them' if n_models > 1 else 'it'} first (Results step).")
    if db.one("SELECT id FROM jobs WHERE version_id=? AND status IN ('queued','running')", (version_id,)):
        raise VersionError("A training run is using this version. Wait for it to finish or cancel it first.")
    d = db.one("SELECT current_version FROM datasets WHERE id=?", (dataset_id,))
    doomed = {a["id"]: a["path"] for a in db.query("SELECT id, path FROM artifacts WHERE version_id=?", (version_id,))}
    for a in db.query("SELECT id, path FROM artifacts WHERE dataset_id=? AND kind='cleaning_plan'", (dataset_id,)):
        try:  # a cleaning plan that produced this version no longer describes anything that exists
            if json.loads(Path(a["path"]).read_text(encoding="utf-8")).get("result_version_id") == version_id:
                doomed[a["id"]] = a["path"]
        except (OSError, ValueError):
            pass
    for aid, path in doomed.items():
        Path(path).unlink(missing_ok=True)
        db.execute("DELETE FROM artifacts WHERE id=?", (aid,))
    db.execute("DELETE FROM jobs WHERE version_id=?", (version_id,))
    db.execute("UPDATE versions SET parent_id=? WHERE parent_id=?", (v["parent_id"], version_id))
    db.execute("DELETE FROM versions WHERE id=?", (version_id,))
    Path(v["path"]).unlink(missing_ok=True)
    with _CACHE_LOCK:
        _CACHE.pop(v["path"], None)
    if d and d["current_version"] == version_id:
        newest = [s_ for s_ in siblings if s_["id"] != version_id][-1]["id"]
        db.execute("UPDATE datasets SET current_version=? WHERE id=?", (newest, dataset_id))
        events.emit(dataset_id, "supervisor", f"Version v{v['number']} was deleted; v{[s_ for s_ in siblings if s_['id'] == newest][0]['number']} is now the current version.", kind="log")
    else:
        events.emit(dataset_id, "supervisor", f"Version v{v['number']} was deleted.", kind="log")
    return get_dataset(dataset_id)


def get_version(version_id: str) -> dict | None:
    v = db.one("SELECT * FROM versions WHERE id=?", (version_id,))
    if not v:
        return None
    v["operations"] = db.loads(v["operations"], [])
    v["label"] = f"v{v['number']}"
    return v


def _version_row(v: dict) -> dict:
    v["operations"] = db.loads(v["operations"], [])
    v["label"] = f"v{v['number']}"
    return v


def list_versions(dataset_id: str) -> list[dict]:
    """One query for all versions (this used to be one query per version)."""
    return [_version_row(v) for v in db.query("SELECT * FROM versions WHERE dataset_id=? ORDER BY number", (dataset_id,))]


def get_dataset(dataset_id: str) -> dict | None:
    d = db.one("SELECT * FROM datasets WHERE id=?", (dataset_id,))
    if not d:
        return None
    d["meta"] = db.loads(d["meta"], {})
    cur = get_version(d["current_version"]) if d["current_version"] else None
    d["current"] = cur
    d["version_count"] = (db.one("SELECT COUNT(*) AS c FROM versions WHERE dataset_id=?", (dataset_id,)) or {"c": 0})["c"]
    return d


def list_datasets(user_id: str | None = None) -> list[dict]:
    """Three queries in total, however many datasets there are (this used to be three per dataset)."""
    rows = db.query("SELECT * FROM datasets WHERE user_id=? ORDER BY created_at DESC", (user_id,)) if user_id else db.query("SELECT * FROM datasets ORDER BY created_at DESC")
    if not rows:
        return []
    marks = ",".join("?" * len(rows))
    current = {v["id"]: _version_row(v) for v in db.query(f"SELECT * FROM versions WHERE id IN ({marks})", tuple(r["current_version"] for r in rows if r["current_version"]) or ("",))} \
        if any(r["current_version"] for r in rows) else {}
    counts = {c["dataset_id"]: c["c"] for c in db.query(f"SELECT dataset_id, COUNT(*) AS c FROM versions WHERE dataset_id IN ({marks}) GROUP BY dataset_id", tuple(r["id"] for r in rows))}
    for d in rows:
        d["meta"] = db.loads(d["meta"], {})
        d["current"] = current.get(d["current_version"])
        d["version_count"] = counts.get(d["id"], 0)
    return rows


def count_datasets(user_id: str | None = None) -> int:
    r = db.one("SELECT COUNT(*) AS c FROM datasets WHERE user_id=?", (user_id,)) if user_id else db.one("SELECT COUNT(*) AS c FROM datasets")
    return int(r["c"]) if r else 0


def delete_dataset(dataset_id: str) -> None:
    # trained model files and report PDFs live outside the dataset folder; remove them too so nothing is orphaned on disk
    for t in ("models", "reports"):
        for r in db.query(f"SELECT path FROM {t} WHERE dataset_id=?", (dataset_id,)):
            if r.get("path"):
                Path(r["path"]).unlink(missing_ok=True)
    for t in ("versions", "events", "agent_status", "artifacts", "jobs", "models", "chat", "reports"):
        db.execute(f"DELETE FROM {t} WHERE dataset_id=?", (dataset_id,))
    db.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
    shutil.rmtree(settings.datasets_dir / dataset_id, ignore_errors=True)
    with _CACHE_LOCK:
        for k in [k for k in _CACHE if f'/{dataset_id}/' in k.replace(chr(92), '/')]:
            _CACHE.pop(k, None)


def current_version_id(dataset_id: str) -> str:
    d = db.one("SELECT current_version FROM datasets WHERE id=?", (dataset_id,))
    if not d or not d["current_version"]:
        raise KeyError("Dataset not found")
    return d["current_version"]


_CACHE: "OrderedDict[str, tuple[pd.DataFrame, int]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
CACHE_BYTES = int(float(os.environ.get("DF_CACHE_MB", "150")) * 1024 * 1024)  # a count limit alone could hold gigabytes on a small host


def _cache_put(path: str, df: pd.DataFrame) -> None:
    size = int(df.memory_usage(deep=True).sum())
    if size > CACHE_BYTES:  # too big to keep alongside anything else: use it once, do not cache it
        return
    with _CACHE_LOCK:
        _CACHE[path] = (df, size)
        _CACHE.move_to_end(path)
        while sum(sz for _, sz in _CACHE.values()) > CACHE_BYTES and len(_CACHE) > 1:
            _CACHE.popitem(last=False)


def load_version(dataset_id: str, version_id: str | None = None) -> pd.DataFrame:
    """Versions are immutable, so a loaded frame can be shared. Callers get a shallow copy: adding or replacing a column is safe."""
    version_id = version_id or current_version_id(dataset_id)
    v = db.one("SELECT path, dataset_id FROM versions WHERE id=?", (version_id,))
    if not v or v["dataset_id"] != dataset_id:
        raise KeyError("Version not found")
    with _CACHE_LOCK:
        hit = _CACHE.get(v["path"])
        if hit is not None:
            _CACHE.move_to_end(v["path"])
    if hit is None:
        df = pd.read_parquet(v["path"])
        _cache_put(v["path"], df)
    else:
        df = hit[0]
    return df.copy(deep=False)


def preview(df: pd.DataFrame, page: int = 1, size: int = 25) -> dict:
    size = max(1, min(size, 200))
    page = max(1, page)
    chunk = df.iloc[(page - 1) * size: page * size]
    return {"columns": [str(c) for c in df.columns], "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
            "rows": chunk.astype(object).where(chunk.notna(), None).values.tolist(),
            "page": page, "size": size, "total": len(df)}


def compare_versions(dataset_id: str, a: str, b: str) -> dict:
    da, dbf = load_version(dataset_id, a), load_version(dataset_id, b)
    va, vb = get_version(a), get_version(b)
    ca, cb = set(da.columns), set(dbf.columns)
    common = [c for c in da.columns if c in cb]
    miss, stats = [], []
    for c in common:
        ma, mb = int(da[c].isna().sum()), int(dbf[c].isna().sum())
        if ma != mb:
            miss.append({"column": c, "a": ma, "b": mb})
        if pd.api.types.is_numeric_dtype(da[c]) and pd.api.types.is_numeric_dtype(dbf[c]) and not pd.api.types.is_bool_dtype(da[c]):
            ma_, mb_ = da[c].mean(), dbf[c].mean()
            sa, sb = da[c].std(), dbf[c].std()
            if not (np.isclose(ma_, mb_, equal_nan=True) and np.isclose(sa, sb, equal_nan=True)):
                stats.append({"column": c, "mean_a": ma_, "mean_b": mb_, "std_a": sa, "std_b": sb,
                              "min_a": da[c].min(), "min_b": dbf[c].min(), "max_a": da[c].max(), "max_b": dbf[c].max()})
    return {
        "a": {"id": a, "label": va["label"], "rows": len(da), "cols": da.shape[1], "missing": int(da.isna().sum().sum())},
        "b": {"id": b, "label": vb["label"], "rows": len(dbf), "cols": dbf.shape[1], "missing": int(dbf.isna().sum().sum())},
        "columns_added": sorted(cb - ca), "columns_removed": sorted(ca - cb),
        "missing_changes": miss, "numeric_changes": stats, "operations": vb["operations"],
    }


# --------------------------------------------------------------------------- naming
GENERIC = {"data", "dataset", "export", "file", "untitled", "sheet1", "download", "new", "table", "output", "result", "results", "test", "sample"}


def clean_name(raw: str) -> str:
    n = " ".join(str(raw).replace("_", " ").replace("-", " ").split()).strip()
    n = n[:80].strip()
    if not n:
        raise ValueError("The name cannot be empty.")
    return n


def rename_dataset(dataset_id: str, name: str) -> dict:
    db.execute("UPDATE datasets SET name=? WHERE id=?", (clean_name(name), dataset_id))
    return get_dataset(dataset_id)


def suggest_name(dataset_id: str, llm=None) -> dict:
    import re
    d = get_dataset(dataset_id)
    stem = re.sub(r"[_\-.]+", " ", Path(d["filename"]).stem)
    stem = re.sub(r"\(\d+\)|\b(copy|final|latest|new|v\d+|\d{4} ?\d{2} ?\d{2})\b", " ", stem, flags=re.I)
    base = " ".join(stem.split())
    cols = [str(c) for c in load_version(dataset_id, d["current_version"]).columns][:12]
    if llm is not None and llm.available:
        res = llm.json("Suggest a short, clear, human-friendly title (2 to 5 words, Title Case, no file extension) for a dataset. "
                       'Return JSON: {"name": "..."}', f"File name: {d['filename']}\nColumns: {', '.join(cols)}", fast=True)
        if res and isinstance(res.get("name"), str) and 2 <= len(res["name"].strip()) <= 60:
            return {"suggestion": clean_name(res["name"]), "source": "agent"}
    if not base or base.lower() in GENERIC:
        base = " ".join(cols[:3]) + " data"
    return {"suggestion": clean_name(base.title() if base.islower() else base), "source": "file"}


_ORIG_COLS: dict[str, list[str]] = {}


def original_columns(dataset_id: str) -> list[str]:
    import pyarrow.parquet as pq
    v = db.one("SELECT path FROM versions WHERE dataset_id=? ORDER BY number LIMIT 1", (dataset_id,))
    if not v:
        return []
    if v["path"] not in _ORIG_COLS:
        _ORIG_COLS[v["path"]] = list(pq.read_schema(v["path"]).names)
    return list(_ORIG_COLS[v["path"]])


def profile_for(dataset_id: str, df):
    from ..tools.profiling import profile_dataframe
    return profile_dataframe(df, original_columns(dataset_id))
