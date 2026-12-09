"""Make arbitrary pandas / numpy / path objects JSON-safe (NaN and inf become null)."""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def sanitize(o):
    if o is None or o is pd.NaT or o is pd.NA:
        return None
    if isinstance(o, (str, bool)):
        return o
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, pd.Series):
        return sanitize(o.tolist())
    if isinstance(o, (pd.Timestamp, dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, (pd.Timedelta, dt.timedelta)):
        return str(o)
    if isinstance(o, Path):
        return str(o)
    try:
        return str(o)
    except Exception:  # pragma: no cover
        return None


def dumps(o) -> str:
    return json.dumps(sanitize(o), allow_nan=False)


def loads(s, default=None):
    if s is None or s == "":
        return default
    try:
        return json.loads(s)
    except Exception:
        return default
