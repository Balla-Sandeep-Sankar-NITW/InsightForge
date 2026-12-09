from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import db
from .api import analysis, analysis_tools, auth as auth_api, datasets, insights, models, training
from .api.common import SafeJSONResponse, require_user
from .config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="InsightForge", version="1.0.0", default_response_class=SafeJSONResponse, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])
app.include_router(auth_api.router)
for r in (datasets.router, analysis.router, analysis_tools.router, training.router, models.router, insights.router):
    app.include_router(r, dependencies=[Depends(require_user)])


@app.get("/api/health")
def health():
    return {"status": "ok"}
