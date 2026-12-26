# Smart Railway Platform — Backend Audit

**Scope:** `backend/`, `database/railway.db`, frontend SQLite helper, `frontend/utils/api.py`, `frontend/utils/auth_session.py`, login/session UI, and remaining mock-data usage.

**Date:** 12 Nov 2026  
**Code state:** FastAPI + SQLite demo with JWT login. Streamlit is the only client. Role-based access, live CCTV, and real YOLO were previously out of scope.

No code was changed for this audit.

---

## 1. Implemented features

### 1.1 API surface (`backend/main.py`)

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | none | Returns `{status, database}` |
| GET | `/api/alerts` | none | Full list, ordered by `id` |
| PATCH | `/api/alerts/{alert_id}` | none | Sets `status` to any string |
| GET | `/api/cameras` | none | Full list |
| GET | `/api/stations` | none | Full list |
| GET | `/api/incidents` | none | Full list, newest first |
| POST | `/api/incidents` | none | Creates a row |
| POST | `/api/auth/login` | public | bcrypt + JWT |
| GET | `/api/auth/me` | Bearer JWT | Current user (no hash) |

Routers live under `backend/api/{alerts,cameras,stations,incidents,auth}.py`. Shared SQLite access is `backend/database.py` → `database/railway.db`.

### 1.2 Authentication (`backend/auth.py`, `backend/api/auth.py`)

- Passwords hashed with bcrypt; verified with `bcrypt.checkpw`.
- JWT (HS256) with `sub`, `iat`, `exp` (default 12 hours).
- Startup `ensure_auth_schema()` adds `users.password_hash` if missing and hashes empty hashes with a demo password.
- Inactive users (`status != "Active"`) cannot log in; error text matches bad credentials.
- Streamlit login form, session restore, and Sign out (client-side only).

### 1.3 Persistence in the live DB (`database/railway.db`)

| Table | Rows (audited) | Primary key |
|---|---|---|
| cameras | 8 | `id` |
| alerts | 5 | `id` |
| stations | 8 | `name` |
| incidents | 3 | `id` (autoincrement) |
| users | 5 | `name` |

`password_hash` exists on `users` via `ALTER TABLE`. Seed script loads cameras/alerts/stations/users from frontend mock lists (`INSERT OR IGNORE`). Incidents are not seeded; they come from UI/API creates.

### 1.4 Frontend already calling the API

Dashboard, Live Monitoring, Alerts, Stations, Cameras, Reports (table/counts), Analytics (resolved count, alert donut, incident timeline), Record Incident, Acknowledge/Resolve.

---

## 2. Missing CRUD endpoints

Relative to the five domain tables and what the UI already needs:

| Resource | Create | Read list | Read one | Update | Delete |
|---|---|---|---|---|---|
| Alerts | missing | GET `/api/alerts` | missing (`GET /{id}`) | PATCH status only | missing |
| Cameras | missing | GET `/api/cameras` | missing | missing | missing |
| Stations | missing | GET `/api/stations` | missing | missing | missing |
| Incidents | POST | GET `/api/incidents` | missing | missing | missing |
| Users | missing | missing | `/me` only | missing (no password change) | missing |
| Auth | login | `/me` | — | — | no logout / token revoke |
| Settings | missing | missing | — | — | — |

**Highest-impact gaps for the current UI**

1. `GET /api/users` — Users page still uses `data.mock_users`.
2. `GET /api/alerts/{id}` and `GET /api/cameras/{id}` — client currently lists the whole table then filters in Python (`get_alert_by_id`, `get_camera_by_id`).
3. Camera/station writes — inventory is read-only; detections and `last_updated` cannot be persisted from the detector.
4. Incident PATCH/DELETE — recorded incidents cannot be edited or closed.
5. Alert create — AI detections cannot become alert rows without SQL.
6. Settings API — thresholds exist only in Streamlit `session_state`.

---

## 3. Unprotected API routes

JWT is enforced **only** on `GET /api/auth/me`.

Unprotected (anyone who can reach port 8000):

- `GET /api/alerts`, `PATCH /api/alerts/{id}`
- `GET /api/cameras`
- `GET /api/stations`
- `GET /api/incidents`, `POST /api/incidents`
- `GET /health` (acceptable for liveness)
- `GET /docs`, `GET /redoc`, `GET /openapi.json` (FastAPI defaults; no disable)

The Streamlit client stores a token but **does not send `Authorization` on data calls**. Protecting routes without also updating `frontend/utils/api.py` would break the logged-in UI.

`PATCH /api/alerts/{id}` and `POST /api/incidents` are write endpoints with no auth, so a caller can spoof acknowledgements or flood incidents.

There is no CORS middleware. That is fine while Streamlit calls the API server-side; it would block a browser SPA unless added later.

---

## 4. Authentication and JWT weaknesses

Severity: **P0** = exploit/demo-secret, **P1** = session design, **P2** = hardening.

### P0

1. **Hardcoded JWT secret**  
   Default `RAILWAY_JWT_SECRET = "smart-railway-dev-secret-change-me"`. Anyone who can read the repo can forge tokens.

2. **Shared demo password for every seeded user**  
   `DEMO_PASSWORD` defaults to `railway123`. Startup hashes that value onto any user with a null/empty `password_hash`. The login page **prints this password** (`frontend/components/login.py`).

3. **JWT stored in the URL**  
   `st.query_params["auth"] = token` puts the bearer token in history, logs, Referer, and screenshots. This is how refresh currently works.

4. **Data APIs ignore JWT**  
   Login is a UI gate only. Direct `curl` to `/api/incidents` or `/api/alerts` works without a token.

### P1

5. **No logout on the server**  
   Sign out only clears Streamlit state/query params. The JWT stays valid until `exp`.

6. **No token revocation / `jti` denylist**  
   Stolen tokens work for up to 12 hours. Inactive users who already hold a token can still call `/me` (`get_current_user` does not re-check `status == "Active"`).

7. **No issuer, audience, or key-id**  
   `jwt.decode` only checks HS256 + `exp`. Tokens are not bound to this API.

8. **Username is display name**  
   PK is `users.name` (`"Rajesh Kumar"`). No email, no unique login id, no case-normalization beyond `strip()`.

9. **Timing leak on unknown users**  
   Missing users verify against `password_hash=""` (fast fail) instead of a dummy bcrypt hash.

10. **No rate limiting / lockout** on `POST /api/auth/login`.

11. **No refresh-token rotation**; one long-lived access token.

12. **`HTTPBearer(auto_error=False)`** — missing header becomes a generic 401 `"Not authenticated"` with no `WWW-Authenticate` challenge.

### P2

13. `@app.on_event("startup")` is deprecated in FastAPI; lifespan context is preferred.
14. No password-change or reset endpoints.
15. Roles (`Admin`, `RPF Officer`, …) are stored but never authorized.
16. bcrypt cost is library default (acceptable for demo).
17. SQLite connections have no busy timeout; concurrent Streamlit + uvicorn can hit `database is locked`.

---

## 5. Missing database fields and relationships

Foreign keys are **PRAGMA-enabled in the backend** (`PRAGMA foreign_keys = ON`) but **no FK constraints are declared**. The frontend helper does not even set that pragma.

### 5.1 No relationships

| Column | Expected link | Reality |
|---|---|---|
| `cameras.station` | `stations.name` | free text |
| `alerts.station` | `stations.name` | free text |
| `alerts.camera` | `cameras.id` | free text |
| `incidents.station` | `stations.name` | free text |
| `incidents.camera` | `cameras.id` | free text |
| `users.station` | `stations.name` | free text |

POST `/api/incidents` accepts any station/camera string (`N/A` included). Invalid references are stored.

### 5.2 Denormalized / stale counters

`stations.cameras` and `stations.active_alerts` are copied from mock seed (e.g. New Delhi `cameras=32`) and **do not match** the eight real camera rows or five alert rows. Dashboard crowd/security stats mix these stale station fields with live camera/alert queries.

### 5.3 Fields the UI uses that SQLite does not store

| UI need | Current workaround |
|---|---|
| Camera `name`, `live` | Derived in `api.py` (`Camera 01`, live if status ≠ Offline) |
| Station `lat` / `lon` | Hardcoded `STATION_COORDINATES` in `api.py` |
| Alert/incident **date** | Only display time `"10:23 AM"` — Reports date filters cannot work |
| `last_login` as a real timestamp | `"Today, 10:57 AM"` string; breaks after midnight / sorting |
| False-alert flag | Hardcoded `4` |
| Response time | Hardcoded `2.3 min` |
| Passenger counts | Hardcoded `18245` |
| Hourly alerts history | `HOURLY_ALERTS` DataFrame |
| Settings (thresholds, toggles) | `st.session_state` only |
| User password | `password_hash` added at runtime, not in original CREATE TABLE on disk until ALTER |
| Username distinct from full name | missing |

### 5.4 Dual database files (bug)

| Module | Path |
|---|---|
| `backend/database.py` | `Smart-Railway-Platform/database/railway.db` (**live API**) |
| `frontend/utils/database.py` | `Smart-Railway-Platform/frontend/database/railway.db` |

`app.py` calls `init_db()` on the **frontend** path. That file has empty cameras/alerts/stations/users and **1 leftover incident**. Record Incident and auth go through FastAPI (correct DB). Any future code that uses `utils.database.save_incident` / `load_incidents` will write the wrong file.

Original `CREATE TABLE users` in the live DB did not include `password_hash`; it was appended with ALTER (`..., password_hash TEXT` in `.schema`). New environments that only run `frontend/utils/database.py` SCHEMA will have the column; old files depend on startup ALTER.

### 5.5 Seed gaps

- Incidents are not seeded.
- Users are inserted **without** `password_hash`; hashes appear only if uvicorn has started `ensure_auth_schema()`.
- Seed does not recompute station `cameras` / `active_alerts` from child tables.

---

## 6. Mock data still used by the frontend

| Location | What is still mock |
|---|---|
| `view_pages/users.py` | Full directory via `data.mock_users.filter_users` |
| `components/analytics.py` | `ANALYTICS_SUMMARY` passengers / false alerts / response time; entire `HOURLY_ALERTS` chart |
| `view_pages/reports.py` | `false_alerts = 4`, Avg Response `2.3 min`; date range ignored |
| `view_pages/settings.py` | All settings |
| `components/camera_grid.py` | Default `CAMERAS[:6]` if caller passes `None` |
| `components/modals.py` | Broadcast + Emergency Alarm (session only, by design) |
| `ai/detector.py` | `MockRailwayDetector` canned boxes |
| `utils/api.py` | `STATION_COORDINATES`, derived camera name/live |
| `data/mock_*.py` | Still imported by seed + leftover pages |

Mock modules that **pages no longer import** (except seed): `mock_alerts.get_alerts`, `mock_stations.STATIONS`, `mock_cameras.CAMERAS` (except camera_grid fallback), `mock_analytics.INCIDENT_TIMELINE` / `ALERT_PRIORITY_SUMMARY`.

---

## 7. Error handling and validation gaps

### 7.1 Backend

- `AlertStatusUpdate.status` is an unconstrained `str`. `"foo"` is persisted. No enum (`Active` / `Acknowledged` / `Resolved`) and no transition rules.
- `IncidentCreate` required fields accept empty strings; no max length; `time` is free text.
- `LoginRequest` has no min length; whitespace-only password after strip is not rejected server-side.
- List endpoints have **no pagination, filtering, or sorting query params**. Filters run in the Streamlit process after downloading the full table.
- No request-id / structured logging. Failed SQL becomes an unhandled 500.
- PATCH alert 404 is correct; POST incident does not validate FKs, so it rarely 400s.
- `get_db()` commits on **every** successful block, including read-only GETs.
- SQLite `connect()` uses default timeout (0 / small); no WAL mode.
- OpenAPI docs expose write APIs with no auth scheme except `/me`.

### 7.2 Frontend client (`frontend/utils/api.py`)

- Only `login()` maps API `detail` into a user-visible error. Other helpers `raise_for_status()` and callers often `except Exception` → generic `"Is the backend running?"`.
- **No JWT attached** except `fetch_current_user`.
- `get_alert_by_id` / `get_camera_by_id` / `get_station_by_name` fetch **all** rows (N+1 / over-fetch).
- Hard 5s timeout; no retries.
- `requests` is not in `requirements.txt` (installed transitively or missing on a clean venv).
- `pytest` / `httpx` not in requirements.

### 7.3 Auth UX

- Login caption discloses the demo password.
- Sign-out via selectbox `on_change` does not call an API.
- `restore_session()` swallows all `/me` failures (expired token looks like “logged out” with no message).

---

## 8. Missing tests

`tests/` exists and is **empty**. No `pytest` config, no CI workflow, no API tests.

There is no automated coverage for:

- Login success / 401 / inactive user
- JWT expiry and tampering
- PATCH alert 404 vs invalid status
- POST incident persistence and GET list
- Auth dependency on protected routes (once added)
- Seed idempotency (`INSERT OR IGNORE`)
- Dual-DB path regression
- Frontend API client error mapping

Ad-hoc Streamlit `AppTest` and `curl` were used in development; they are not in the repo.

---

## 9. Bug list (current behavior)

| ID | Severity | Bug |
|---|---|---|
| B1 | High | Resource APIs are unauthenticated; UI login does not protect data. |
| B2 | High | JWT default secret + shared `railway123` + password shown in UI. |
| B3 | High | Access token placed in `?auth=` query string. |
| B4 | Medium | Two SQLite files; `app.py` `init_db()` uses `frontend/database/railway.db`. |
| B5 | Medium | Station `cameras` / `active_alerts` disagree with actual child rows. |
| B6 | Medium | Alert PATCH accepts arbitrary status strings. |
| B7 | Medium | Reports Date From/To do not filter (no date column). |
| B8 | Medium | Users page ignores the `users` table after real login exists. |
| B9 | Low | `get_current_user` allows deactivated accounts if they already have a token. |
| B10 | Low | Camera grid silent mock fallback if `cameras is None`. |
| B11 | Low | `last_login` / alert `time` are not ISO timestamps. |
| B12 | Low | Seed does not set `password_hash`; first boot depends on uvicorn startup. |
| B13 | Low | `requests` missing from `requirements.txt`. |
| B14 | Info | OpenAPI `/docs` public. |

---

## 10. Prioritized implementation plan

Do not expand into YOLO, RTSP, Postgres, or role matrices until the items below are stable. Prefer small PRs.

### P0 — Close the demo holes (auth actually means auth)

1. Require a non-default `RAILWAY_JWT_SECRET` in non-dev (fail startup if still the placeholder).
2. Stop putting the JWT in query params. Keep it in `session_state` only; document that Streamlit reruns drop it unless you add a server-side cookie/store later.
3. Remove the demo password from the login caption (move to README / env).
4. Attach `Authorization: Bearer` on every `frontend/utils/api.py` call from the stored token.
5. Add `Depends(get_current_user)` to all `/api/alerts|cameras|stations|incidents` routes. Leave `GET /health` public. Optionally lock `/docs` behind env.
6. Reject inactive users in `get_current_user`.
7. Validate alert status with a Literal/enum: `Active | Acknowledged | Resolved`.

### P1 — Correct data model without a rewrite

8. Point **one** DB path from both backend and `frontend/utils/database.py` (project `database/railway.db`). Stop calling `init_db()` on a second file from `app.py`, or make `init_db` use the backend path.
9. `GET /api/users` (public fields only) and switch `view_pages/users.py` off mock data.
10. `GET /api/alerts/{id}`, `GET /api/cameras/{id}` to replace full-list scans.
11. Add `created_at` (ISO) on alerts and incidents **or** parse/store dates so Reports filters work. Keep display `time` if the UI needs it.
12. Optionally add `lat`/`lon` on stations **or** keep coordinates client-side but document it. Recompute `stations.cameras` and `active_alerts` from queries instead of seed constants.
13. Seed `password_hash` in `backend/seed.py` so the DB is usable without a prior uvicorn start.
14. Add `requests` (and `httpx`/`pytest`) to `requirements.txt`.

### P2 — CRUD the UI already implies

15. POST/PATCH cameras (status, detection, last_updated) for detector output later.
16. PATCH/DELETE incidents.
17. Settings GET/PUT (crowd threshold, confidence, timeouts) in SQLite or a config table.
18. Pagination + server-side filters on list endpoints (`station`, `status`, `severity`).
19. FK constraints once data is cleaned (`camera`/`station` references).
20. Logout endpoint + short-lived access tokens (optional refresh).
21. Login rate limit (slowapi or reverse proxy).
22. Dummy bcrypt hash on unknown usernames.

### P3 — Tests and ops

23. `tests/test_auth.py` — login 200/401, `/me` 401 without token, `/me` 200 with token, inactive user.
24. `tests/test_alerts.py` — list, patch valid, patch 404, patch invalid status.
25. `tests/test_incidents.py` — create + list persistence against a temp SQLite.
26. Fixture that copies schema into `tmp_path` so tests never touch `railway.db`.
27. SQLite `timeout=5`, WAL, and a single connection helper.
28. Replace `@app.on_event("startup")` with lifespan.
29. Hide demo credentials; per-user passwords via env or a one-time hash script.

### Explicitly later (not backend-complete blockers)

- Role-based permissions
- Password reset / unique username column (schema change)
- PostgreSQL
- Real detector writing alerts
- Broadcast / emergency alarm persistence

---

## 11. Suggested order of next PRs

1. **Auth on APIs + client Bearer header + drop query-token** (P0.2–P0.6)  
2. **Single DB path** (P1.8)  
3. **Users list endpoint + Users page** (P1.9)  
4. **Alert status enum + GET-by-id** (P0.7, P1.10)  
5. **pytest suite on a temp DB** (P3.23–P3.26)

After those five, the backend matches the product story: “logged-in operators read/write the same SQLite the UI shows,” with tests and without a second database or a JWT in the URL.
