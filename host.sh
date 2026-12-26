#!/usr/bin/env bash
# Start API + Streamlit locally, then publish the UI on a public HTTPS URL.
# The API stays on this machine. Streamlit talks to it on localhost.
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
PID_DIR="${SCRIPT_DIR}/.host_pids"
URL_FILE="${SCRIPT_DIR}/.public_url"
LOG_DIR="${SCRIPT_DIR}/.host_logs"

mkdir -p "${PID_DIR}" "${LOG_DIR}"

# Detach so servers survive this script exiting (Cursor/tool shells reap process groups).
daemonize() {
  local pidfile="$1"
  shift
  "${PYTHON}" - "$pidfile" "$@" <<'PY'
import os, subprocess, sys
pidfile = sys.argv[1]
cmd = sys.argv[2:]
log_path = os.environ["HOST_LOG_PATH"]
log = open(log_path, "ab", buffering=0)
proc = subprocess.Popen(
    cmd,
    stdout=log,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    cwd=os.environ.get("HOST_CWD") or os.getcwd(),
    env=os.environ.copy(),
)
with open(pidfile, "w", encoding="utf-8") as fh:
    fh.write(str(proc.pid) + "\n")
PY
}

port_listening() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

backend_healthy() {
  curl -sf --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1
}

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing ${PYTHON}" >&2
  exit 1
fi
if [[ ! -x "${STREAMLIT}" ]]; then
  echo "Missing ${STREAMLIT}" >&2
  exit 1
fi

unset RAILWAY_INFERENCE_MOCK
export PYTHONPATH="."
export RAILWAY_API_URL="${API_URL}"

echo "Smart Railway Platform — public host"
echo "  API (local): ${HEALTH_URL}"
echo "  UI  (local): http://127.0.0.1:${UI_PORT}"
echo "  Login:       Rajesh Kumar / railway123"
echo

if port_listening "${API_PORT}"; then
  if backend_healthy; then
    echo "Reusing API on port ${API_PORT}."
  else
    echo "Port ${API_PORT} is in use but not healthy." >&2
    exit 1
  fi
else
  HOST_LOG_PATH="${LOG_DIR}/api.log" HOST_CWD="${SCRIPT_DIR}" \
    daemonize "${PID_DIR}/api.pid" "${PYTHON}" -m uvicorn backend.main:app --host "${API_HOST}" --port "${API_PORT}"
  echo "Started API (pid $(cat "${PID_DIR}/api.pid"))."
  ready=0
  for _ in $(seq 1 50); do
    if backend_healthy; then
      ready=1
      break
    fi
    sleep 0.2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "API did not become healthy. See ${LOG_DIR}/api.log" >&2
    exit 1
  fi
fi

if ! port_listening "${UI_PORT}"; then
  HOST_LOG_PATH="${LOG_DIR}/ui.log" HOST_CWD="${SCRIPT_DIR}" \
    daemonize "${PID_DIR}/ui.pid" "${STREAMLIT}" run app.py \
      --server.port "${UI_PORT}" \
      --server.address 0.0.0.0 \
      --server.headless true \
      --server.enableCORS false \
      --server.enableXsrfProtection false \
      --browser.gatherUsageStats false
  echo "Started Streamlit (pid $(cat "${PID_DIR}/ui.pid"))."
  for _ in $(seq 1 40); do
    if port_listening "${UI_PORT}"; then
      break
    fi
    sleep 0.25
  done
else
  echo "Reusing Streamlit on port ${UI_PORT}."
fi

PUBLIC_URL=""

write_url() {
  printf '%s\n' "$1" | tee "${URL_FILE}"
  echo
  echo "Open that URL, then sign in as Rajesh Kumar / railway123"
  echo "Stop later with: ./stop.sh"
}

CLOUDFLARED=""
if [[ -x "${SCRIPT_DIR}/.bin/cloudflared" ]]; then
  CLOUDFLARED="${SCRIPT_DIR}/.bin/cloudflared"
elif command -v cloudflared >/dev/null 2>&1; then
  CLOUDFLARED="$(command -v cloudflared)"
fi

# Prefer Cloudflare quick tunnel (no account). Fall back to ngrok.
if [[ -n "${CLOUDFLARED}" ]]; then
  echo "Opening Cloudflare quick tunnel…"
  HOST_LOG_PATH="${LOG_DIR}/tunnel.log" HOST_CWD="${SCRIPT_DIR}" \
    daemonize "${PID_DIR}/tunnel.pid" "${CLOUDFLARED}" tunnel --url "http://127.0.0.1:${UI_PORT}" --no-autoupdate
  for _ in $(seq 1 60); do
    PUBLIC_URL="$(grep -Eo 'https://[a-z0-9.-]+\.trycloudflare\.com' "${LOG_DIR}/tunnel.log" | tail -n 1 || true)"
    if [[ -n "${PUBLIC_URL}" ]]; then
      write_url "${PUBLIC_URL}"
      exit 0
    fi
    sleep 0.5
  done
  echo "cloudflared did not print a URL. See ${LOG_DIR}/tunnel.log" >&2
fi

if command -v ngrok >/dev/null 2>&1; then
  echo "Opening ngrok tunnel…"
  ngrok http "${UI_PORT}" --log=stdout --log-format=json \
    >"${LOG_DIR}/tunnel.log" 2>&1 &
  echo $! >"${PID_DIR}/tunnel.pid"
  for _ in $(seq 1 40); do
    if curl -sf --max-time 2 http://127.0.0.1:4040/api/tunnels >/dev/null 2>&1; then
      PUBLIC_URL="$(python3 - <<'PY'
import json, urllib.request
raw = urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=2).read()
data = json.loads(raw)
for t in data.get("tunnels") or []:
    url = t.get("public_url") or ""
    if url.startswith("https://"):
        print(url)
        break
else:
    for t in data.get("tunnels") or []:
        if t.get("public_url"):
            print(t["public_url"])
            break
PY
)"
      if [[ -n "${PUBLIC_URL}" ]]; then
        write_url "${PUBLIC_URL}"
        exit 0
      fi
    fi
    sleep 0.5
  done
  echo "ngrok did not publish a URL. See ${LOG_DIR}/tunnel.log" >&2
fi

echo "No tunnel client produced a public URL." >&2
echo "Install one of: brew install cloudflared   OR   ngrok (authed)" >&2
echo "Local UI is still at http://127.0.0.1:${UI_PORT}" >&2
exit 1
