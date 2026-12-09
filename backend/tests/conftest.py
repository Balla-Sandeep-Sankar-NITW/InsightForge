import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_tmp = tempfile.mkdtemp(prefix="insightforge_test_")
os.environ["DATA_DIR"] = _tmp
os.environ["GROQ_API_KEY"] = ""          # tests run on the rule-based fallbacks
os.environ["MLFLOW_ENABLED"] = "false"   # keep the suite fast; MLflow is covered by a manual check
os.environ["AUTH_ENABLED"] = "false"     # sign-in has its own tests (test_platform.py)

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c
    shutil.rmtree(_tmp, ignore_errors=True)
