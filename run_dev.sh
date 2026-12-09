#!/usr/bin/env bash
# Starts the API (port 8000) and the web app (port 5173). Ctrl+C stops both.
set -e
cd "$(dirname "$0")"
[ -f backend/.env ] || cp backend/.env.example backend/.env
(cd backend && python3 -m uvicorn app.main:app --reload --port 8000) &
API=$!
(cd frontend && [ -d node_modules ] || npm install; npm run dev) &
WEB=$!
trap "kill $API $WEB 2>/dev/null" EXIT
wait
