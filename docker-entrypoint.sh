#!/usr/bin/env bash
# Render (and local Docker): FastAPI only. Streamlit runs on Community Cloud.
set -euo pipefail
cd /app
export PYTHONPATH=/app
unset RAILWAY_INFERENCE_MOCK || true
PORT="${PORT:-8000}"
exec python -m uvicorn backend.main:app --host 0.0.0.0 --port "${PORT}"
