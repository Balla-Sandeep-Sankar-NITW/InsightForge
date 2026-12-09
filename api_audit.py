"""Checks that every backend endpoint (method + path) is called from the frontend source.
Run from the project root:  python api_audit.py
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))
os.environ.setdefault("DATA_DIR", "/tmp/ifdata_audit")
from app.main import app  # noqa: E402

src = ""
for d, _, files in os.walk(os.path.join(HERE, "frontend", "src")):
    for f in files:
        if f.endswith((".js", ".jsx")):
            src += open(os.path.join(d, f), encoding="utf-8").read() + "\n"

def norm(url: str) -> str:
    url = url.split("?")[0]
    url = re.sub(r"\$\{[^}]*\}", "{}", url)      # template literal parts
    url = re.sub(r"\{[a-z_]+\}", "{}", url)      # openapi params
    return url.rstrip("/")

calls = set()
for m, url in re.findall(r"api\.(get|post|postForm|patch|del)\(\s*[`'\"]([^`'\"]+)[`'\"]", src):
    calls.add(({"get": "GET", "post": "POST", "postForm": "POST", "patch": "PATCH", "del": "DELETE"}[m], norm(url)))
for url in re.findall(r"api\.upload\(", src):
    calls.add(("POST", "/api/datasets"))
for url in re.findall(r"stream\(\s*[`'\"]([^`'\"]+)[`'\"]", src):
    calls.add(("GET", norm(url)))
for url in re.findall(r"href=\{?[`'\"]([^`'\"]+)[`'\"]", src):
    if url.startswith("/api/"):
        calls.add(("GET", norm(url)))
for url in re.findall(r"path=\{?[`'\"](/api/[^`'\"]+)[`'\"]", src):
    calls.add(("GET", norm(url)))
for url in re.findall(r"fetch\(\s*[`'\"]([^`'\"]+)[`'\"]", src):
    calls.add(("GET", norm(url)))

rows = []
for path, ops in sorted(app.openapi()["paths"].items()):
    for method in ops:
        rows.append((method.upper(), path, (method.upper(), norm(path)) in calls))
for m, p, ok in rows:
    print(f"{'OK     ' if ok else 'MISSING'}  {m:6} {p}")
used = sum(1 for *_, ok in rows if ok)
print(f"\n{used}/{len(rows)} backend endpoints are called by the frontend")
missing = [f"{m} {p}" for m, p, ok in rows if not ok]
if missing:
    print("Not used:\n  " + "\n  ".join(missing))
sys.exit(1 if missing else 0)
