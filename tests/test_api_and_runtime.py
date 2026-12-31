"""End-to-end runtime and FastAPI endpoint tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from home_agent.episodes import EpisodeStore
from home_agent.main import HomeAgentRuntime, create_app
from home_agent.settings import EnvSettings, HomeAgentConfig
from home_agent.sinks import (
    HomeAssistantActionSink,
    HomeAssistantStateMirror,
    VoiceAgentClient,
)


def _runtime_and_calls(
    tmp_path: Path,
    *,
    passive_mode: bool = True,
    event_api_token: str = "test-api-token-value",
) -> tuple[HomeAgentRuntime, list[httpx.Request]]:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)

    cfg = HomeAgentConfig.model_validate(
        {
            "passive_mode": passive_mode,
            "house": {
                "residents": ["person.resident_1"],
                "occupied_entity": "binary_sensor.house_occupied",
                "quiet_hours_entity": "schedule.quiet_hours",
                "front_door_entity": "binary_sensor.front_door",
                "entry_monitors": [
                    {
                        "entity_id": "cover.garage_door_1",
                        "display_name": "Main Garage",
                        "kind": "garage",
                        "open_timeout_seconds": 300,
                        "alert_in_quiet_hours": True,
                        "alert_when_away": True,
                    }
                ],
                "exterior_lights": ["light.front_porch"],
            },
            "rooms": [
                {
                    "room_id": "living_room",
                    "display_name": "Living Room",
                    "presence_entities": ["sensor.living_room_presence"],
                    "speaker_entity": "notify.living_room_speaker",
                    "media_player_entities": ["media_player.living_room_tv"],
                }
            ],
            "notifications": {
                "mobile_services": ["notify.mobile_primary"],
                "backup_services": ["notify.mobile_backup"],
                "default_speaker_service": "notify.living_room_speaker",
                "callback_action_prefix": "home_agent",
            },
            "thresholds": {
                "episode_window_seconds": 180,
                "porch_watch_seconds": 60,
                "repeat_plate_count": 2,
                "repeat_plate_window_seconds": 600,
                "ops_offline_grace_seconds": 30,
                "multi_zone_anomaly_count": 3,
                "media_duck_level": 0.15,
            },
        }
    )
    env = EnvSettings(
        ha_url="http://127.0.0.1:8123",
        ha_token="",
        mqtt_host="",
        event_api_token=event_api_token,
        voice_agent_token="voice-secret-placeholder",
        home_agent_db_path=str(tmp_path / "runtime.db"),
    )
    store = EpisodeStore(tmp_path / "runtime.db")
    mirror = HomeAssistantStateMirror(
        ha_url=env.ha_url,
        ha_token="",
        watched_entities=cfg.watched_entities(),
    )
    ha_sink = HomeAssistantActionSink(
        ha_url=env.ha_url,
        ha_token="tok",
        passive_mode=passive_mode,
        client=client,
    )
    voice = VoiceAgentClient(
        config=cfg.voice_agent,
        token=env.voice_agent_token,
        passive_mode=passive_mode,
        client=client,
    )
    runtime = HomeAgentRuntime(
        env=env,
        config=cfg,
        store=store,
        ha_mirror=mirror,
        ha_sink=ha_sink,
        voice_client=voice,
    )
    mirror._on_state_change = runtime.handle_ha_state_change
    return runtime, calls


async def test_passive_mode_zero_external_writes_across_all_triggers(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=True)
    try:
        runtime.ha_mirror.states.update(
            {
                "binary_sensor.house_occupied": "on",
                "schedule.quiet_hours": "off",
                "sensor.living_room_presence": "on",
                "media_player.living_room_tv": "playing",
                "cover.garage_door_1": "open",
            }
        )
        runtime.ha_mirror.attributes["media_player.living_room_tv"] = {"volume_level": 0.65}

        # 1. Driveway LPR -> unknown plate repeat
        await runtime.handle_mqtt_message(
            "perimeter/lpr/driveway",
            '{"camera":"driveway","plate":"UNK123"}',
            now=1000.0,
        )
        await runtime.handle_mqtt_message(
            "perimeter/lpr/side_yard",
            '{"camera":"side_yard","plate":"UNK123"}',
            now=1010.0,
        )
        # 2. Porch doorbell with package -> context injection, callbacks, media duck, multi-zone, porch watch
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/doorbell",
            '{"camera":"front_porch","zone":"porch","summary":"Package delivery","doorbell_active":true}',
            now=1020.0,
        )
        # Passive mode must NOT mutate saved_media_volumes.
        assert runtime.saved_media_volumes == {}

        # 3. Doorbell end -> still zero mutation in passive mode.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended"}',
            now=1030.0,
        )
        assert runtime.saved_media_volumes == {}

        # 4. Emergency fast path
        await runtime.handle_mqtt_message(
            "perimeter/events/back_door",
            '{"camera":"back_door","urgent":true,"threat_level":2,"summary":"Forced entry"}',
            now=1040.0,
        )

        # 5. Ops LWT offline
        await runtime.handle_mqtt_message("perimeter/status", "offline", now=1050.0)

        # 6. Trigger periodic checks for porch watch overdue, entry watchdog, and ops watchdog
        runtime.entry_open_since["cover.garage_door_1"] = 500.0
        await runtime.run_periodic_checks(now=1200.0)

        # 7. Callback in passive mode
        action, result = await runtime.handle_callback(
            action_id="home_agent:leave_at_door",
            episode_id="ep-cb",
            now=1205.0,
        )
        assert action is not None
        assert result is not None
        assert result.mode == "shadow"

        assert calls == []
        assert runtime.decisions_shadow > 0
        assert runtime.decisions_executed == 0
    finally:
        await runtime.stop()


def test_api_endpoints_and_callback_auth(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=True, event_api_token="secret-xyz")
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready: dict[str, Any] = client.get("/readyz").json()
        assert ready["passive_mode"] is True
        for key in (
            "mqtt_connected",
            "ha_connected",
            "ha_hydrated",
            "events_received",
            "active_episodes",
            "decisions_shadow",
            "decisions_executed",
            "db_path",
        ):
            assert key in ready

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "home_agent_passive_mode 1" in metrics.text

        # Missing / wrong token -> 401
        assert client.post("/v1/actions/callback", json={"action": "leave_at_door"}).status_code == 401
        assert (
            client.post(
                "/v1/actions/callback",
                json={"action": "leave_at_door"},
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        assert (
            client.get("/v1/episodes/recent", headers={"Authorization": "Bearer wrong-token"}).status_code
            == 401
        )

        # Valid token on episodes & callback (shadow mode -> zero HTTP calls)
        ok_ep = client.get("/v1/episodes/recent", headers={"Authorization": "Bearer secret-xyz"})
        assert ok_ep.status_code == 200

        ok_cb = client.post(
            "/v1/actions/callback",
            json={"action": "home_agent:be_right_there", "episode_id": "ep1"},
            headers={"Authorization": "Bearer secret-xyz"},
        )
        assert ok_cb.status_code == 200
        assert ok_cb.json()["mode"] == "shadow"
        assert calls == []

        bad_cb = client.post(
            "/v1/actions/callback",
            json={"action": "unlock_door"},
            headers={"Authorization": "Bearer secret-xyz"},
        )
        assert bad_cb.status_code == 400


def test_callback_fails_closed_503_when_token_unset(tmp_path: Path) -> None:
    runtime, _calls = _runtime_and_calls(tmp_path, passive_mode=True, event_api_token="")
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        resp = client.post("/v1/actions/callback", json={"action": "leave_at_door"})
        assert resp.status_code == 503


def test_callback_active_mode_dispatches_to_voice_client(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=False, event_api_token="active-tok")
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/actions/callback",
            json={"action": "home_agent:leave_at_door", "episode_id": "ep-act"},
            headers={"Authorization": "Bearer active-tok"},
        )
        assert resp.status_code == 200
        assert resp.json()["mode"] == "executed"
        assert len(calls) == 1
        assert calls[0].method == "POST"
        assert calls[0].url.path == "/v1/events/owner-action"

        # Immediate replay must be deduped (zero double-speak).
        replay = client.post(
            "/v1/actions/callback",
            json={"action": "home_agent:leave_at_door", "episode_id": "ep-act"},
            headers={"Authorization": "Bearer active-tok"},
        )
        assert replay.status_code == 200
        assert replay.json()["mode"] == "deduped"
        assert replay.json()["executed"] is False
        assert len(calls) == 1


async def test_media_duck_resume_reliability_and_emergency_overlap(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=False)
    try:
        runtime.ha_mirror.states.update(
            {
                "binary_sensor.house_occupied": "on",
                "schedule.quiet_hours": "off",
                "sensor.living_room_presence": "on",
                "media_player.living_room_tv": "playing",
            }
        )
        runtime.ha_mirror.attributes["media_player.living_room_tv"] = {"volume_level": 0.65}

        # Ring 1 ducks and resumes.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_started",
            '{"event_type":"session_started","session_id":"s1","camera":"front_porch"}',
            now=100.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.65}
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended","session_id":"s1"}',
            now=120.0,
        )
        assert runtime.saved_media_volumes == {}

        # Ring 2 within 5 minutes at same prior volume MUST resume too.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_started",
            '{"event_type":"session_started","session_id":"s2","camera":"front_porch"}',
            now=310.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.65}
        # session_ended during an emergency episode must STILL resume media.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended","session_id":"s2","urgent":true,"threat_level":2}',
            now=320.0,
        )
        assert runtime.saved_media_volumes == {}
        volume_calls = [c for c in calls if c.url.path == "/api/services/media_player/volume_set"]
        assert len(volume_calls) == 4
    finally:
        await runtime.stop()


async def test_media_resume_failure_keeps_saved_volume_and_stale_expiry(tmp_path: Path) -> None:
    fail_resume = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if fail_resume["fail"] and request.url.path == "/api/services/media_player/volume_set":
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"ok": True})

    runtime, _ = _runtime_and_calls(tmp_path, passive_mode=False)
    runtime.ha_sink._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        runtime.ha_mirror.states["media_player.living_room_tv"] = "playing"
        runtime.ha_mirror.attributes["media_player.living_room_tv"] = {"volume_level": 0.7}

        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_started",
            '{"event_type":"session_started","session_id":"s-fail","camera":"front_porch"}',
            now=100.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.7}

        fail_resume["fail"] = True
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended","session_id":"s-fail"}',
            now=120.0,
        )
        # Saved volume MUST remain when HA returns 500.
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.7}

        # Stale duck expiry retries and restores once HA recovers.
        fail_resume["fail"] = False
        await runtime.run_periodic_checks(now=100.0 + runtime.config.thresholds.episode_window_seconds * 2 + 10)
        assert runtime.saved_media_volumes == {}
    finally:
        await runtime.stop()


async def test_resident_arrival_ignores_unavailable_to_home_flap(tmp_path: Path) -> None:
    runtime, _calls = _runtime_and_calls(tmp_path, passive_mode=True)
    try:
        await runtime.handle_ha_state_change("person.resident_1", "unavailable", "home", {})
        assert runtime.last_resident_arrival_ts is None
        await runtime.handle_ha_state_change("person.resident_1", "unknown", "home", {})
        assert runtime.last_resident_arrival_ts is None
        await runtime.handle_ha_state_change("person.resident_1", "not_home", "home", {})
        assert runtime.last_resident_arrival_ts is not None
    finally:
        await runtime.stop()


async def test_readyz_does_not_prune_or_write_sqlite(tmp_path: Path) -> None:
    runtime, _calls = _runtime_and_calls(tmp_path, passive_mode=True)
    try:
        await runtime.handle_mqtt_message(
            "perimeter/events/porch",
            '{"camera":"front_porch","summary":"Hello"}',
            now=1.0,
        )
        ready = runtime.readiness_payload()
        assert ready["active_episodes"] == 0
        recent = runtime.store.list_recent_episodes(limit=5)
        assert len(recent) == 1
        assert recent[0].closed is False
    finally:
        await runtime.stop()


async def test_media_duck_repeat_ring_within_episode_window(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=False)
    try:
        runtime.ha_mirror.states.update(
            {
                "binary_sensor.house_occupied": "on",
                "schedule.quiet_hours": "off",
                "sensor.living_room_presence": "on",
                "media_player.living_room_tv": "playing",
            }
        )
        runtime.ha_mirror.attributes["media_player.living_room_tv"] = {"volume_level": 0.60}

        # Ring 1 with session_id="s1" ducks to 0.15; duplicate active update does NOT double-duck.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_started",
            '{"event_type":"session_started","session_id":"s1","camera":"front_porch"}',
            now=100.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.60}
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/doorbell",
            '{"event_type":"doorbell","session_id":"s1","camera":"front_porch","doorbell_active":true}',
            now=105.0,
        )
        vol_calls = [c for c in calls if c.url.path == "/api/services/media_player/volume_set"]
        assert len(vol_calls) == 1

        # End ring 1 -> restore to 0.60.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended","session_id":"s1"}',
            now=120.0,
        )
        assert runtime.saved_media_volumes == {}

        # Ring 2 within 60s (same episode_id!) with a NEW session_id="s2" MUST re-duck & re-restore.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_started",
            '{"event_type":"session_started","session_id":"s2","camera":"front_porch"}',
            now=160.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.60}
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended","session_id":"s2"}',
            now=175.0,
        )
        assert runtime.saved_media_volumes == {}

        # Ring 3 within episode_window with NO session_id MUST still re-duck & re-restore.
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/doorbell",
            '{"event_type":"doorbell","camera":"front_porch","doorbell_active":true}',
            now=200.0,
        )
        assert runtime.saved_media_volumes == {"media_player.living_room_tv": 0.60}
        await runtime.handle_mqtt_message(
            "home_voice_agent/events/session_ended",
            '{"event_type":"session_ended"}',
            now=215.0,
        )
        assert runtime.saved_media_volumes == {}

        import json

        vol_levels = [
            json.loads(c.content.decode())["volume_level"]
            for c in calls
            if c.url.path == "/api/services/media_player/volume_set"
        ]
        assert vol_levels == [0.15, 0.6, 0.15, 0.6, 0.15, 0.6]
    finally:
        await runtime.stop()


async def test_flight_events_are_observe_only_and_roll_into_digest(tmp_path: Path) -> None:
    runtime, calls = _runtime_and_calls(tmp_path, passive_mode=False)
    feed_updates: list[tuple[str, dict[str, object]]] = []
    runtime.mqtt_watcher.publish_activity_feed = (  # type: ignore[method-assign]
        lambda summary, attrs: feed_updates.append((summary, dict(attrs)))
    )
    try:
        payload = (
            '{"schema_version":1,"source":"flight_intelligence_service","category":"aircraft",'
            '"event_type":"detected","ts_utc":"2026-12-31T16:30:00+00:00","severity":"info",'
            '"data":{"event_id":"evt-flight-1","hex":"A97A9D","tail":"N71SE","aircraft_name":"Robinson R44",'
            '"category":"helicopter","owner":"Redline Helicopter Tours","distance_mi":2.1,"altitude_ft":4000,'
            '"title":"Over house: Helicopter · Robinson R44 (N71SE)",'
            '"prose":"FedEx package keyword test: Robinson R44 circling 2.1 mi SE at 4,000 ft."}}'
        )
        actions = await runtime.handle_mqtt_message(
            "flight-intel/events/aircraft/detected",
            payload,
            now=1000.0,
        )
        # Strictly observe-only: no duplicate notifications, no HA calls, no ground VisitEpisode
        assert actions == []
        assert calls == []
        assert runtime.store.list_recent_episodes(limit=5) == []
        assert runtime.store.get_active_porch_watches() == []

        # Activity feed received the flight update
        assert len(feed_updates) == 1
        assert "N71SE" in feed_updates[0][0]
        assert feed_updates[0][1]["source"] == "flight"
        assert feed_updates[0][1]["hex"] == "A97A9D"

        # Digest stats and deterministic summary include flight count
        stats = runtime.store.get_digest_stats(since_ts=500.0)
        assert stats["flight_events"] == 1
        digest_text = runtime.digest_summarizer.deterministic_summary(stats)
        assert "1 flights" in digest_text

        # Retention pruning cleans old flight observations
        pruned = runtime.store.prune_older_than(2000.0)
        assert pruned["flight_observations"] == 1
    finally:
        await runtime.stop()
