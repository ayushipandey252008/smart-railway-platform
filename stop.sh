#!/usr/bin/env bash
# Stop the Smart Railway Platform API (uvicorn) and Streamlit UI.
# Safe to invoke from any directory. Does not kill YOLO training, Cursor,
# or unrelated python — only this project's servers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

API_PORT="8000"
UI_PORT="8501"
TERM_WAIT=2

PIDS=""
STOPPED=0

port_listening() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

pids_on_port() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | sort -un || true
}

process_args() {
  ps -p "$1" -ww -o args= 2>/dev/null || true
}

process_cwd() {
  lsof -a -p "$1" -d cwd -Fn 2>/dev/null | awk '/^n/{print substr($0,2); exit}'
}

pid_alive() {
  kill -0 "$1" 2>/dev/null
}

has_pid() {
  local needle=" $1 "
  [[ " ${PIDS} " == *"${needle}"* ]]
}

add_pid() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  [[ "$pid" -eq $$ ]] && return 0
  has_pid "$pid" && return 0
  PIDS="${PIDS} ${pid}"
}

# True if this PID is uvicorn/streamlit for Smart-Railway-Platform.
is_our_server() {
  local pid="$1"
  local cmd cwd
  cmd="$(process_args "$pid")"
  [[ -n "$cmd" ]] || return 1

  case "$cmd" in
    *stop.sh*|*ai.training*|*ultralytics*|*yolo*|*"/Cursor.app/"*)
      return 1
      ;;
  esac

  local is_uvicorn=0 is_streamlit=0
  case "$cmd" in
    *uvicorn*"backend.main:app"*|*"backend.main:app"*uvicorn*)
      is_uvicorn=1
      ;;
  esac
  case "$cmd" in
    *streamlit*"app.py"*|*"app.py"*streamlit*)
      is_streamlit=1
      ;;
  esac
  if [[ "$is_uvicorn" -ne 1 && "$is_streamlit" -ne 1 ]]; then
    return 1
  fi

  cwd="$(process_cwd "$pid")"
  if [[ "$cmd" == *"${SCRIPT_DIR}"* ]]; then
    return 0
  fi
  if [[ "$cwd" == "$SCRIPT_DIR" || "$cwd" == "${SCRIPT_DIR}/"* ]]; then
    return 0
  fi
  return 1
}

server_label() {
  local cmd="$1"
  case "$cmd" in
    *uvicorn*) echo "API (uvicorn backend.main:app)" ;;
    *streamlit*) echo "UI (streamlit run app.py)" ;;
    *) echo "server" ;;
  esac
}

collect_from_port() {
  local port="$1"
  local name="$2"
  local pid cmd
  local found=0
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if is_our_server "$pid"; then
      add_pid "$pid"
      found=1
    else
      cmd="$(process_args "$pid")"
      echo "Port ${port} (${name}) is in use by pid ${pid} — not this project; not killing."
      if [[ -n "$cmd" ]]; then
        echo "  ${cmd}"
      fi
    fi
  done < <(pids_on_port "$port" || true)
  if [[ "$found" -eq 1 ]]; then
    return 0
  fi
  return 1
}

our_pid_on_port() {
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if is_our_server "$pid"; then
      echo "$pid"
      return 0
    fi
  done < <(pids_on_port "$1")
  return 1
}

collect_from_pgrep() {
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if is_our_server "$pid"; then
      add_pid "$pid"
    fi
  done < <({ pgrep -f uvicorn || true; pgrep -f streamlit || true; } 2>/dev/null)
}

echo "Smart Railway Platform — stop"
echo "  Project: ${SCRIPT_DIR}"
echo

collect_from_port "${API_PORT}" "API" || true
collect_from_port "${UI_PORT}" "UI" || true
collect_from_pgrep

# Public tunnel started by ./host.sh (cloudflared or ngrok).
TUNNEL_PID_FILE="${SCRIPT_DIR}/.host_pids/tunnel.pid"
if [[ -f "${TUNNEL_PID_FILE}" ]]; then
  tunnel_pid="$(tr -d '[:space:]' < "${TUNNEL_PID_FILE}" || true)"
  if [[ "${tunnel_pid}" =~ ^[0-9]+$ ]] && pid_alive "${tunnel_pid}"; then
    add_pid "${tunnel_pid}"
  fi
fi

PIDS="${PIDS# }"

if [[ -z "$PIDS" ]]; then
  if port_listening "${API_PORT}"; then
    echo "Port ${API_PORT} is in use, but not by this project's API. Left as-is."
  else
    echo "Port ${API_PORT} already free."
  fi
  if port_listening "${UI_PORT}"; then
    echo "Port ${UI_PORT} is in use, but not by this project's UI. Left as-is."
  else
    echo "Port ${UI_PORT} already free."
  fi
  exit 0
fi

for pid in $PIDS; do
  cmd="$(process_args "$pid")"
  echo "Stopping $(server_label "$cmd") pid ${pid}."
  if [[ -n "$cmd" ]]; then
    echo "  ${cmd}"
  fi
  kill -TERM "$pid" 2>/dev/null || true
  STOPPED=1
done

sleep "${TERM_WAIT}"

# SIGKILL our servers if they are still bound (or still alive after SIGTERM).
for port in "${API_PORT}" "${UI_PORT}"; do
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if is_our_server "$pid"; then
      cmd="$(process_args "$pid")"
      echo "Still bound to :${port} — SIGKILL pid ${pid}."
      kill -KILL "$pid" 2>/dev/null || true
      STOPPED=1
    fi
  done < <(pids_on_port "$port" || true)
done

for pid in $PIDS; do
  if pid_alive "$pid"; then
    cmd="$(process_args "$pid")"
    echo "Still running — SIGKILL pid ${pid}."
    kill -KILL "$pid" 2>/dev/null || true
  fi
done

sleep 0.2

echo
if port_listening "${API_PORT}"; then
  if our_pid_on_port "${API_PORT}" >/dev/null; then
    echo "Port ${API_PORT} is still bound by this project's API."
  else
    echo "Port ${API_PORT} is in use by another process."
  fi
else
  echo "Port ${API_PORT} is free."
fi
if port_listening "${UI_PORT}"; then
  if our_pid_on_port "${UI_PORT}" >/dev/null; then
    echo "Port ${UI_PORT} is still bound by this project's UI."
  else
    echo "Port ${UI_PORT} is in use by another process."
  fi
else
  echo "Port ${UI_PORT} is free."
fi

if [[ "$STOPPED" -eq 1 ]]; then
  echo "Stopped Smart Railway Platform servers."
fi
