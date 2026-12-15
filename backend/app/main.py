from contextlib import asynccontextmanager

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import db
from .api import analysis, analysis_tools, auth as auth_api, datasets, insights, models, training
from .api.common import SafeJSONResponse, require_user
from .config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    try:
        db.recover_interrupted()
    except Exception:  # never stop the server from starting because of housekeeping
        logging.getLogger("insightforge").exception("Could not clean up work interrupted by the last shutdown")
    yield


app = FastAPI(title="InsightForge", version="1.0.0", default_response_class=SafeJSONResponse, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])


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
