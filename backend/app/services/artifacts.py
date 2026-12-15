"""JSON artifacts (profile, cleaning plan, EDA, charts, ...) live on disk; only ids/paths travel in graph state."""
import json
from pathlib import Path

from .. import db
from ..config import settings


def save(dataset_id: str, version_id: str | None, kind: str, obj, meta: dict | None = None) -> str:
    aid = db.new_id("art")
    folder = settings.datasets_dir / dataset_id / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kind}_{aid}.json"
    path.write_text(db.dumps(obj), encoding="utf-8")
    db.execute("INSERT INTO artifacts(id, dataset_id, version_id, kind, path, meta, created_at) VALUES(?,?,?,?,?,?,?)",
               (aid, dataset_id, version_id, kind, str(path), db.dumps(meta or {}), db.now()))
    return aid


def _load_path(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get(artifact_id: str):
    row = db.one("SELECT * FROM artifacts WHERE id=?", (artifact_id,))
    return _load_path(row["path"]) if row else None


def latest(dataset_id: str, kind: str, version_id: str | None = None):
    """Return (artifact_id, content) of the newest artifact of this kind, or (None, None)."""
    if version_id:
        row = db.one("SELECT * FROM artifacts WHERE dataset_id=? AND kind=? AND version_id=? "
                     "ORDER BY created_at DESC, id DESC LIMIT 1", (dataset_id, kind, version_id))
    else:
        row = db.one("SELECT * FROM artifacts WHERE dataset_id=? AND kind=? ORDER BY created_at DESC, id DESC LIMIT 1",
                     (dataset_id, kind))
    if not row:
        return None, None
    return row["id"], _load_path(row["path"])


def update(artifact_id: str, obj) -> None:
    row = db.one("SELECT * FROM artifacts WHERE id=?", (artifact_id,))
    if row:
        Path(row["path"]).write_text(db.dumps(obj), encoding="utf-8")
        db.bump("artifacts")  # the file changed but no row did: cached reads and responses must still notice
