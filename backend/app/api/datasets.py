import io

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from ..agents.runner import run_async
from ..llm.client import get_llm
from ..config import settings
from starlette.concurrency import run_in_threadpool

from ..services import artifacts, auth, datasets, events, samples
from ..utils import rcache
from .common import need_dataset, need_version, SafeRoute

router = APIRouter(route_class=SafeRoute, prefix="/api/datasets", tags=["datasets"])


@router.get("/samples")
def sample_list():
    return [{"key": k, **{kk: vv for kk, vv in v.items()}} for k, v in samples.SAMPLES.items()]


@router.post("/samples/{key}")
def sample_create(key: str):
    if key not in samples.SAMPLES:
        raise HTTPException(404, "Unknown sample")
    user = auth.current_user()
    if datasets.count_datasets(user["id"]) >= settings.max_datasets_per_user:
        raise HTTPException(400, "You have reached the dataset limit. Delete one first.")
    name, df = samples.make(key)
    ds = datasets.create_dataset(f"{name}.csv", df.to_csv(index=False).encode(), user["id"])
    run_async(ds["id"], "analyze")
    return datasets.rename_dataset(ds["id"], name)


@router.post("")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    user = auth.current_user()
    if datasets.count_datasets(user["id"]) >= settings.max_datasets_per_user:
        raise HTTPException(400, f"You have reached the limit of {settings.max_datasets_per_user} datasets. Delete one to upload another.")
    try:
        ds = await run_in_threadpool(datasets.create_dataset, file.filename or "dataset.csv", content, user["id"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not read the file: {e}")
    run_async(ds["id"], "analyze")
    return ds


@router.get("")
def list_all():
    return datasets.list_datasets(auth.current_user()["id"] if settings.auth_enabled else None)


@router.get("/{dataset_id}")
def get_one(dataset_id: str):
    return need_dataset(dataset_id)


@router.delete("/{dataset_id}")
def delete(dataset_id: str):
    need_dataset(dataset_id)
    datasets.delete_dataset(dataset_id)
    return {"ok": True}


@router.get("/{dataset_id}/versions")
def versions(dataset_id: str):
    need_dataset(dataset_id)
    return datasets.list_versions(dataset_id)


@router.delete("/{dataset_id}/versions/{version_id}")
def delete_version(dataset_id: str, version_id: str):
    need_version(dataset_id, version_id)
    before = need_dataset(dataset_id)["current_version"]
    try:
        ds = datasets.delete_version(dataset_id, version_id)
    except datasets.VersionError as e:
        raise HTTPException(409, str(e))
    if ds["current_version"] != before or _needs_cleaning_check(dataset_id, ds["current_version"]):
        # The current data changed (or its cleaning plan was removed along with the deleted version), so look at it again.
        # "analyze" includes the Cleaning Agent; "refresh" does not, which used to leave the Clean page saying "your data looks clean".
        run_async(dataset_id, "analyze", {"version_id": ds["current_version"]})
    return ds


def _needs_cleaning_check(dataset_id: str, current_version: str) -> bool:
    """True when the dataset has no cleaning plan that still describes its current data."""
    _, plan = artifacts.latest(dataset_id, "cleaning_plan")
    if not plan:
        return True
    if plan.get("status") in ("pending", "superseded"):
        return plan.get("version_id") != current_version or plan.get("status") == "superseded"
    return False


@router.get("/{dataset_id}/preview")
def preview(dataset_id: str, version: str | None = None, page: int = 1, size: int = 25):
    vid = need_version(dataset_id, version)
    return rcache.cached(("preview", vid, page, size), lambda: {"version": datasets.get_version(vid), **datasets.preview(datasets.load_version(dataset_id, vid), page, size)})


@router.get("/{dataset_id}/compare")
def compare(dataset_id: str, a: str, b: str):
    need_version(dataset_id, a); need_version(dataset_id, b)
    return datasets.compare_versions(dataset_id, a, b)


@router.get("/{dataset_id}/download")
def download(dataset_id: str, version: str | None = None):
    vid = need_version(dataset_id, version)
    df = datasets.load_version(dataset_id, vid)
    name = f"{need_dataset(dataset_id)['name']}_{datasets.get_version(vid)['label']}.csv"
    return StreamingResponse(io.BytesIO(df.to_csv(index=False).encode("utf-8")), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.patch("/{dataset_id}")
def rename(dataset_id: str, body: dict = Body(...)):
    need_dataset(dataset_id)
    try:
        return datasets.rename_dataset(dataset_id, body.get("name", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/{dataset_id}/suggest-name")
def suggest_name(dataset_id: str):
    need_dataset(dataset_id)
    return datasets.suggest_name(dataset_id, get_llm())


@router.get("/{dataset_id}/columns/values")
def column_values(dataset_id: str, column: str, version: str | None = None):
    """Distinct values of one column (with counts), used by the value-mapping editor."""
    vid = need_version(dataset_id, version)

    def compute():
        df = datasets.load_version(dataset_id, vid)
        if column not in df.columns:
            raise HTTPException(404, f"Column '{column}' not found")
        s = df[column]
        vc = s.dropna().astype(str).value_counts()
        return {"column": column, "unique": int(len(vc)), "missing": int(s.isna().sum()), "truncated": bool(len(vc) > 60),
                "numeric": bool(str(s.dtype).startswith(("int", "float"))),
                "values": [{"value": k, "count": int(v)} for k, v in vc.head(60).items()]}
    return rcache.cached(("values", vid, column), compute)
