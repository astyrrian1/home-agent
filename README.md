# home-agent

Standalone household event coordinator and safety-bounded decision sidecar for Home Assistant, MQTT voice/perimeter agents, and local observability.

## Design Goals

- **Shadow-mode first:** `passive_mode: true` is the default in both code (`settings.py`) and the example overlay (`config/home-agent.example.yaml`). While passive mode is active, `home-agent` correlates events, persists episodes in SQLite WAL, publishes shadow decisions to MQTT, and updates its Home Assistant activity feed **without** calling any Home Assistant REST service or voice-agent HTTP endpoint.
- **Hard safety boundaries:** Both policy evaluation (`policy.py`) and execution sinks (`sinks.py`) enforce a hard blocklist (`FORBIDDEN_HA_SERVICES`: `lock.unlock`, `alarm_control_panel.alarm_disarm`, `cover.open_cover`) and block autonomous writes to `lock`, `alarm_control_panel`, `cover`, `climate`, `humidifier`, and `water_heater` domains even when `passive_mode: false`.
- **Single-purpose overlay config:** Household entity IDs, room mappings, known plates, schedules, and thresholds live in an external YAML overlay (`HOME_AGENT_CONFIG_PATH` or `HOME_AGENT_OVERLAY_DIR/home-agent.yaml`) so the repository stays completely free of private data.

## Capabilities (V1)

1. **Spatial-temporal episode correlation & voice context injection:** Fuses perimeter, LPR, audio, and voice MQTT events into persisted `VisitEpisode`s and proactively pushes context to the voice agent when an approach transitions to the porch.
2. **Room- & resident-aware routing:** Routes announcements to the occupied room speaker, downgrades non-urgent alerts during quiet hours, switches to mobile + backup notifications when away, and suppresses routine noise shortly after a resident arrives home.
3. **Interactive doorbell callbacks & media duck/resume:** Emits actionable notification buttons (`leave_at_door`, `be_right_there`, `dismiss`) verified via constant-time Bearer auth on `POST /v1/actions/callback`, and ducks/restores active media player volume during doorbell sessions.
4. **Porch watch & perimeter anomalies:** Tracks suspected deliveries in SQLite (surviving restarts), clears on front door opening or resident arrival, alerts when overdue, flags repeat unknown license plates, and detects multi-zone traversals without known residents.
5. **Emergency fast path & entry watchdog:** Bypasses quiet hours/suppression on `urgent: true` or threat level >= 2 and turns on configured exterior lights. Alerts only (never opens, closes, unlocks, or disarms) when garage doors or gates stay open past timeout or during quiet hours/away.
6. **Ops LWT watchdog & daily digest:** Watches peer MQTT availability topics (`home_voice_agent/status`, `perimeter/status`) for offline grace expiry and recovery, and optionally produces a daily summary with a deterministic fallback when no LLM endpoint is configured.

## Architecture

```text
MQTT events & LWT  --->  EpisodeCorrelator + SQLite WAL (episodes.py)
                              |
HA WebSocket mirror --->  Pure Policy Engine (policy.py)  [hard safety blocklist]
                              |
              +---------------+----------------+
              |                                |
       passive_mode=True                passive_mode=False
    (shadow MQTT decisions              (guarded HA REST +
     + activity feed only)               VoiceAgent HTTP sinks)
```

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
cp config/home-agent.example.yaml config/home-agent.yaml

# Validate configuration without starting the server
HOME_AGENT_CONFIG_PATH=config/home-agent.yaml .venv/bin/python -m home_agent --config-check

# Run server (defaults to 127.0.0.1:8193)
HOME_AGENT_CONFIG_PATH=config/home-agent.yaml .venv/bin/python -m home_agent
```

## HTTP Endpoints

- `GET /healthz` — Liveness probe (`{"status": "ok"}`).
- `GET /readyz` — Readiness and runtime counters (`passive_mode`, `mqtt_connected`, `ha_connected`, `ha_hydrated`, `events_received`, `active_episodes`, `decisions_shadow`, `decisions_executed`, `db_path`).
- `GET /metrics` — Prometheus text metrics.
- `GET /v1/episodes/recent` — Recent correlated episodes (Bearer-protected when `EVENT_API_TOKEN` is configured).
- `POST /v1/actions/callback` — Actionable notification callback handler (fail-closed Bearer auth using constant-time comparison; returns `503` if `EVENT_API_TOKEN` is unset and `401` on invalid tokens).

## Verification

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/python scripts/check_public_hygiene.py
.venv/bin/python -m home_agent --config-check
```

## Podman Quadlet Deployment

See [quadlet/home-agent.container](quadlet/home-agent.container) for a hardened rootless Podman unit with read-only rootfs, `NoNewPrivileges=true`, host networking, mounted overlay directory (`/overlay:ro`), and persistent SQLite volume (`/data:rw`).

Because the image runs as non-root `USER 10001:10001`, prepare the persistent data directory ownership before first start under rootless Podman:

```bash
mkdir -p ~/.local/share/home-agent
podman unshare chown 10001:10001 ~/.local/share/home-agent
```
