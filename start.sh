#!/usr/bin/env bash
# Start the Smart Railway Platform API (uvicorn) and Streamlit UI.
# Safe to invoke from any directory. Does not train models.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${SCRIPT_DIR}/.venv/bin/python"
STREAMLIT="${SCRIPT_DIR}/.venv/bin/streamlit"
API_HOST="127.0.0.1"
API_PORT="8000"
UI_PORT="8501"
API_URL="http://${API_HOST}:${API_PORT}"
HEALTH_URL="${API_URL}/health"
UI_URL="http://localhost:${UI_PORT}"

BACKEND_PID=""
STARTED_BACKEND=0

port_listening() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

backend_healthy() {
  curl -sf --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1
}

cleanup() {
  if [[ "${STARTED_BACKEND}" -eq 1 && -n "${BACKEND_PID}" ]]; then
    kill "${BACKEND_PID}" 2>/dev/null || true
    wait "${BACKEND_PID}" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing ${PYTHON}" >&2
  echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

if [[ ! -x "${STREAMLIT}" ]]; then
  echo "Missing ${STREAMLIT}" >&2
  echo "Install deps with: .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# YOLO/best.pt is used when this is unset (empty also counts as mock-off).
unset RAILWAY_INFERENCE_MOCK
export PYTHONPATH="."
export RAILWAY_API_URL="${API_URL}"

echo "Smart Railway Platform"
echo "  API health: ${HEALTH_URL}"
echo "  UI:         ${UI_URL}"
echo "  Login:      Rajesh Kumar / railway123"
echo

if port_listening "${API_PORT}"; then
  if backend_healthy; then
    echo "Port ${API_PORT} already serving ${HEALTH_URL} — reusing that API."
  else
    echo "Port ${API_PORT} is in use, but ${HEALTH_URL} is not responding." >&2
    echo "Free the port (or stop the other process) and run ./start.sh again. Not killing it." >&2
    exit 1
  fi
else
  "${PYTHON}" -m uvicorn backend.main:app --host "${API_HOST}" --port "${API_PORT}" &
  BACKEND_PID=$!
  STARTED_BACKEND=1
  echo "Started API (pid ${BACKEND_PID})."

  ready=0
  for _ in $(seq 1 50); do
    if backend_healthy; then
      ready=1
      break
    fi
    if ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
      echo "API process exited before becoming healthy." >&2
      exit 1
    fi
    sleep 0.2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "API did not become healthy at ${HEALTH_URL}." >&2
    exit 1
  fi
fi

if port_listening "${UI_PORT}"; then
  echo "Port ${UI_PORT} is already in use — not starting Streamlit (not killing it)."
  echo "Open ${UI_URL} if that is already the UI."
  if [[ "${STARTED_BACKEND}" -eq 1 ]]; then
    echo "API is running in the background. Ctrl+C stops it."
    wait "${BACKEND_PID}"
  fi
  exit 0
fi

echo "Starting Streamlit (Ctrl+C stops API + UI)."
"${STREAMLIT}" run app.py --server.port "${UI_PORT}" --server.headless true
