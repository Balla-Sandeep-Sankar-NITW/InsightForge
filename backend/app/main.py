from contextlib import asynccontextmanager

import logging
import threading

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from . import db
from .api import analysis, analysis_tools, auth as auth_api, datasets, insights, models, training
from .api.common import SafeJSONResponse, require_user
from .config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    threading.Thread(target=_warm_up, daemon=True).start()  # first real request should not pay for the database waking up
    try:
        db.recover_interrupted()
    except Exception:  # never stop the server from starting because of housekeeping
        logging.getLogger("insightforge").exception("Could not clean up work interrupted by the last shutdown")
    yield


app = FastAPI(title="InsightForge", version="1.0.0", default_response_class=SafeJSONResponse, lifespan=lifespan)
# Added first = inner layer, so CORS headers are still applied to compressed responses. Chart payloads are large and very repetitive JSON,
# which shrinks about 5 to 10 times; on a slow mobile link that is most of the page-load time. (Starlette leaves event streams uncompressed.)
class _Gzip(GZipMiddleware):
    """Never compress live event streams (older Starlette versions did not exclude them and would hold the events back)."""
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].endswith("/stream"):
            return await self.app(scope, receive, send)
        await super().__call__(scope, receive, send)


app.add_middleware(_Gzip, minimum_size=1024, compresslevel=5)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])


def _warm_up() -> None:
    try:
        db.one("SELECT COUNT(*) AS c FROM datasets")      # opens the first database connection (TLS, and Neon resuming if it was suspended)
        import pandas, pyarrow.parquet, sklearn.ensemble  # noqa: F401  heavy libraries are imported now rather than during someone's first click
    except Exception:
        logging.getLogger("insightforge").debug("warm-up skipped", exc_info=True)


def _cors(request: Request) -> dict:
    origin = request.headers.get("origin", "")
    return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"} if origin in settings.cors_list else {}


@app.exception_handler(FileNotFoundError)
async def missing_file(request: Request, exc: FileNotFoundError):
    """The database row exists but its file does not: typical when the host wipes local disk on restart."""
    return JSONResponse({"detail": "The saved file for this item is no longer on the server (the host may have cleared its disk "
                                   "when it restarted). Upload the dataset again, or ask whoever runs the server to attach persistent storage."},
                        status_code=410, headers=_cors(request))


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    """Errors raised outside the CORS layer would reach the browser without CORS headers and look like 'server not answering'.
    Answer with a normal JSON 500 that carries them, so the real message is shown."""
    logging.getLogger("insightforge").exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong on the server. Please try again."}, status_code=500, headers=_cors(request))


app.include_router(auth_api.router)
for r in (datasets.router, analysis.router, analysis_tools.router, training.router, models.router, insights.router):
    app.include_router(r, dependencies=[Depends(require_user)])


@app.get("/api/health")
def health():
    return {"status": "ok"}
