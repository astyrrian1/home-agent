"""Tests for SQLite WAL store, MQTT event parsing, and episode correlation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from home_agent.episodes import (
    EpisodeCorrelator,
    EpisodeStore,
    parse_mqtt_event,
)
from home_agent.settings import HomeAgentConfig


def _sample_config() -> HomeAgentConfig:
    return HomeAgentConfig.model_validate(
        {
            "passive_mode": True,
            "known_plates": {"SAMPLE01": "Household Sedan"},
            "thresholds": {
                "episode_window_seconds": 180,
                "porch_watch_seconds": 600,
                "repeat_plate_count": 3,
                "repeat_plate_window_seconds": 1800,
                "multi_zone_anomaly_count": 3,
            },
        }
    )


def test_episode_store_wal_persistence_and_prune(tmp_path: Path) -> None:
    db_file = tmp_path / "ha.db"
    cfg = _sample_config()
    store = EpisodeStore(db_file)

    with sqlite3.connect(str(db_file)) as check_conn:
        mode = check_conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    correlator = EpisodeCorrelator(store, cfg)
    evt = parse_mqtt_event(
        "perimeter/events/front_porch",
        '{"camera":"front_porch","zone":"porch","summary":"Package delivery courier"}',
        now=1000.0,
    )
    assert evt is not None
    res = correlator.ingest(evt)
    assert res.porch_watch_armed is True
    ep_id = res.episode.episode_id
    store.close()

    # Reopen and verify both episode and porch watch survived restart.
    reopened = EpisodeStore(db_file)
    restored = reopened.get_episode(ep_id)
    assert restored is not None
    assert restored.delivery_suspected is True
    overdue = reopened.list_overdue_porch_watches(now=1700.0)
    assert len(overdue) == 1
    assert overdue[0].episode_id == ep_id

    cleared = reopened.clear_active_porch_watches(reason="front_door_opened", now=1701.0)
    assert cleared == 1
    assert reopened.get_active_porch_watches() == []

    pruned = reopened.prune_older_than(cutoff_ts=5000.0)
    assert pruned["episodes"] == 1
    assert pruned["porch_watches"] == 1
    reopened.close()


def test_episode_store_unwritable_path_falls_back(tmp_path: Path) -> None:
    # A file where a directory is expected triggers OSError on mkdir.
    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a dir", encoding="utf-8")
    bad_db = blocker / "nested" / "home_agent.db"
    store = EpisodeStore(bad_db)
    try:
        assert store.db_path == Path("/tmp/home_agent.db")
    finally:
        store.close()


def test_parse_mqtt_event_handles_malformed_and_null_safely() -> None:
    assert parse_mqtt_event("perimeter/events/x", "{not-json") is None
    assert parse_mqtt_event("perimeter/events/x", "[1,2,3]") is None
    assert parse_mqtt_event("perimeter/events/x", "") is None
    assert parse_mqtt_event("", '{"a":1}') is None

    evt = parse_mqtt_event(
        "perimeter/events/porch",
        '{"camera":"unknown","zone":"unavailable","summary":null,"threat_level":"L2"}',
        now=500.0,
    )
    assert evt is not None
    assert evt.camera == ""
    assert evt.zone == ""
    assert evt.summary == ""
    assert evt.threat_level == 2

    # Strict threat_level parsing: "zone_2" must be 0, explicit 0 must not fall through to severity.
    zone_evt = parse_mqtt_event(
        "perimeter/events/porch",
        '{"camera":"front_porch","threat_level":"zone_2"}',
        now=500.0,
    )
    assert zone_evt is not None
    assert zone_evt.threat_level == 0

    zero_evt = parse_mqtt_event(
        "perimeter/events/porch",
        '{"camera":"front_porch","threat_level":0,"severity":"critical"}',
        now=500.0,
    )
    assert zero_evt is not None
    assert zero_evt.threat_level == 0

    # Strict status_topics matching: arbitrary */status is NOT treated as peer status.
    assert parse_mqtt_event("random/other/status", "offline", now=501.0) is None

    status_evt = parse_mqtt_event("perimeter/status", "offline", now=501.0)
    assert status_evt is not None
    assert status_evt.source == "status"
    assert status_evt.component == "perimeter"
    assert status_evt.status == "offline"


def test_parse_real_companion_envelopes_and_filters() -> None:
    # Ignored topics & heartbeats
    assert parse_mqtt_event("perimeter/events/latest", '{"camera":"driveway","summary":"old"}') is None
    assert parse_mqtt_event("home_voice_agent/events/latest", '{"event_type":"session_started"}') is None
    assert (
        parse_mqtt_event(
            "perimeter/events/context/house_state",
            '{"source":"home_perimeter_agent","data":{"occupied":true}}',
        )
        is None
    )
    assert (
        parse_mqtt_event(
            "perimeter/events/audio/stt_filtered",
            '{"source":"home_perimeter_agent","camera":"front_porch","data":{"reason":"hallucination"}}',
        )
        is None
    )
    assert (
        parse_mqtt_event(
            "perimeter/lpr/driveway",
            '{"camera":"driveway","plate":"Idle"}',
        )
        is None
    )
    assert (
        parse_mqtt_event(
            "perimeter/audio/front_porch",
            '{"camera":"front_porch","transcript":"Listening"}',
        )
        is None
    )
    assert (
        parse_mqtt_event(
            "perimeter/events/heartbeat",
            '{"status":"idle"}',
        )
        is None
    )
    # Suppressed triage review_evaluated must be dropped.
    assert (
        parse_mqtt_event(
            "perimeter/events/triage/review_evaluated",
            '{"source":"home_perimeter_agent","category":"triage","event_type":"review_evaluated",'
            '"camera":"front_porch","severity":"warning","ts_utc":"2026-12-31T12:00:00Z",'
            '"data":{"suppressed":true,"summary":"ignored"}}',
        )
        is None
    )

    # Non-suppressed triage review_evaluated merges data + top-level and parses ISO-8601 ts_utc.
    review = parse_mqtt_event(
        "perimeter/events/triage/review_evaluated",
        '{"source":"home_perimeter_agent","category":"triage","event_type":"review_evaluated",'
        '"camera":"front_porch","severity":"warning","ts_utc":"2026-12-31T12:00:00Z",'
        '"data":{"suppressed":false,"summary":"Person loitering at porch"}}',
    )
    assert review is not None
    assert review.camera == "front_porch"
    assert review.zone == "front_porch"
    assert review.summary == "Person loitering at porch"
    assert review.threat_level == 1
    assert review.ts > 1_790_000_000.0

    # Millisecond numeric timestamp conversion and NaN guard.
    ms_evt = parse_mqtt_event(
        "perimeter/events/lpr/rescued",
        '{"source":"home_perimeter_agent","event_type":"rescued","camera":"driveway",'
        '"timestamp":1700000000000,"data":{"plate":"ABC123"}}',
    )
    assert ms_evt is not None
    assert ms_evt.plate_norm == "ABC123"
    assert abs(ms_evt.ts - 1_700_000_000.0) < 0.01

    nan_evt = parse_mqtt_event(
        "perimeter/events/porch",
        '{"camera":"front_porch","timestamp":NaN}',
        now=42.0,
    )
    assert nan_evt is not None
    assert nan_evt.ts == 42.0

    # Real home-voice-agent lifecycle events.
    for ev_name in ("session_started", "turn_completed", "live_vision_greeting_completed"):
        ve = parse_mqtt_event(
            f"home_voice_agent/events/{ev_name}",
            f'{{"source":"home_voice_agent","event_type":"{ev_name}","session_id":"sess-42",'
            '"zone_id":"front_door","ts_utc":"2026-12-31T12:01:00Z","data":{"transcript":"Hello"}}',
        )
        assert ve is not None
        assert ve.source == "voice"
        assert ve.doorbell_active is True
        assert ve.doorbell_ended is False
        assert ve.episode_hint == "sess-42"
        assert ve.zone == "front_door"
        assert ve.transcript == "Hello"

    ended = parse_mqtt_event(
        "home_voice_agent/events/session_ended",
        '{"source":"home_voice_agent","event_type":"session_ended","session_id":"sess-42",'
        '"zone_id":"front_door","ts_utc":"2026-12-31T12:02:00Z","data":{"reason":"departed"}}',
    )
    assert ended is not None
    assert ended.doorbell_ended is True
    assert ended.doorbell_active is False


def test_episode_store_readonly_file_falls_back(tmp_path: Path) -> None:
    ro_db = tmp_path / "readonly.db"
    init_conn = sqlite3.connect(str(ro_db))
    init_conn.execute("CREATE TABLE seed (id INTEGER PRIMARY KEY);")
    init_conn.commit()
    init_conn.close()
    ro_db.chmod(0o444)
    store: EpisodeStore | None = None
    try:
        # On root/privileged filesystems 0444 might remain writable; handle gracefully either way.
        store = EpisodeStore(ro_db)
        assert store.db_path == Path("/tmp/home_agent.db") or store.db_path == ro_db
        # Verify the resulting store is writable.
        store.record_plate_sighting(
            plate_norm="TESTRO",
            raw_plate="TESTRO",
            camera="driveway",
            episode_id="ep-ro",
            known=False,
            label="",
            ts=1.0,
        )
    finally:
        if store is not None:
            store.close()
        ro_db.chmod(0o644)


def test_late_known_plate_clears_armed_porch_watch(tmp_path: Path) -> None:
    store = EpisodeStore(tmp_path / "late_plate.db")
    cfg = _sample_config()
    correlator = EpisodeCorrelator(store, cfg)

    pkg = parse_mqtt_event(
        "perimeter/events/front_porch",
        '{"camera":"front_porch","summary":"Package left at door"}',
        now=1000.0,
    )
    assert pkg is not None
    r1 = correlator.ingest(pkg)
    assert r1.porch_watch_armed is True
    assert len(store.get_active_porch_watches()) == 1

    known = parse_mqtt_event(
        "perimeter/lpr/driveway",
        '{"camera":"driveway","plate":"SAMPLE01"}',
        now=1020.0,
    )
    assert known is not None
    r2 = correlator.ingest(known)
    assert r2.episode.episode_id == r1.episode.episode_id
    assert r2.episode.has_known_plate() is True
    assert store.get_active_porch_watches() == []
    store.close()


def test_active_episode_count_is_side_effect_free(tmp_path: Path) -> None:
    store = EpisodeStore(tmp_path / "peek.db")
    cfg = _sample_config()
    correlator = EpisodeCorrelator(store, cfg)

    evt = parse_mqtt_event(
        "perimeter/events/front_porch",
        '{"camera":"front_porch","summary":"Visitor"}',
        now=100.0,
    )
    assert evt is not None
    res = correlator.ingest(evt)
    assert correlator.active_episode_count(now=500.0, prune=False) == 0
    stored = store.get_episode(res.episode.episode_id)
    assert stored is not None
    assert stored.closed is False
    assert correlator.active_episode_count(now=500.0, prune=True) == 0
    stored_after = store.get_episode(res.episode.episode_id)
    assert stored_after is not None
    assert stored_after.closed is True
    store.close()


def test_context_injection_gated_by_feature_toggle(tmp_path: Path) -> None:
    store = EpisodeStore(tmp_path / "toggle.db")
    cfg = HomeAgentConfig.model_validate(
        {
            "passive_mode": True,
            "features": {"episode_correlation_enabled": False},
        }
    )
    correlator = EpisodeCorrelator(store, cfg)
    lpr = parse_mqtt_event("perimeter/lpr/driveway", '{"camera":"driveway","plate":"UNK1"}', now=10.0)
    porch = parse_mqtt_event(
        "home_voice_agent/events/session_started",
        '{"camera":"front_porch","event_type":"session_started"}',
        now=20.0,
    )
    assert lpr is not None
    assert porch is not None
    correlator.ingest(lpr)
    res = correlator.ingest(porch)
    assert res.should_inject_context is False
    assert res.episode.context_injected is False
    store.close()


def test_correlation_context_injection_and_known_plate(tmp_path: Path) -> None:
    store = EpisodeStore(tmp_path / "corr.db")
    cfg = _sample_config()
    correlator = EpisodeCorrelator(store, cfg)

    lpr = parse_mqtt_event(
        "perimeter/lpr/driveway",
        '{"camera":"driveway","zone":"driveway","plate":"sample-01"}',
        now=100.0,
    )
    assert lpr is not None
    r1 = correlator.ingest(lpr)
    assert r1.is_new_episode is True
    assert r1.should_inject_context is False
    assert r1.episode.known_plate_hits == {"SAMPLE01": "Household Sedan"}
    assert r1.is_repeat_plate is False

    porch = parse_mqtt_event(
        "home_voice_agent/events/doorbell",
        '{"camera":"front_porch","zone":"porch","transcript":"Hello","doorbell_active":true}',
        now=130.0,
    )
    assert porch is not None
    r2 = correlator.ingest(porch)
    assert r2.episode.episode_id == r1.episode.episode_id
    assert r2.should_inject_context is True
    assert r2.episode.voice_turns == 1

    # Second porch turn should not re-inject context.
    porch2 = parse_mqtt_event(
        "home_voice_agent/events/doorbell",
        '{"camera":"front_porch","zone":"porch","transcript":"Anyone home?"}',
        now=140.0,
    )
    assert porch2 is not None
    r3 = correlator.ingest(porch2)
    assert r3.should_inject_context is False
    store.close()


def test_repeat_unknown_plate_and_multi_zone_anomaly(tmp_path: Path) -> None:
    store = EpisodeStore(tmp_path / "anom.db")
    cfg = _sample_config()
    correlator = EpisodeCorrelator(store, cfg)

    for idx, cam in enumerate(("driveway", "side_yard", "back_patio")):
        evt = parse_mqtt_event(
            f"perimeter/lpr/{cam}",
            f'{{"camera":"{cam}","plate":"UNK-999"}}',
            now=1000.0 + idx * 10,
        )
        assert evt is not None
        res = correlator.ingest(evt)

    assert res.unknown_plate_repeat_count == 3
    assert res.is_repeat_plate is True
    assert res.is_multi_zone_anomaly is True
    store.close()


def test_parse_flight_intel_activity_envelope_ignores_retained_snapshots_and_maps_status() -> None:
    # Retained snapshots on /latest and /recent must be ignored
    assert parse_mqtt_event("flight-intel/events/latest", '{"schema_version":1,"data":{"hex":"A1"}}') is None
    assert parse_mqtt_event("flight-intel/events/recent", '{"schema_version":1,"events":[]}') is None

    # Status topic maps running -> online, error -> offline
    running = parse_mqtt_event(
        "flight-intel/status",
        '{"state":"running","checked_at":"2026-12-31T10:30:00-06:00"}',
        status_topics=("home_voice_agent/status", "perimeter/status", "flight-intel/status"),
        now=100.0,
    )
    assert running is not None
    assert running.source == "status"
    assert running.status == "online"
    assert running.component == "flight-intel"

    errored = parse_mqtt_event(
        "flight-intel/status",
        '{"state":"error","checked_at":"2026-12-31T10:31:00-06:00"}',
        status_topics=("home_voice_agent/status", "perimeter/status", "flight-intel/status"),
        now=160.0,
    )
    assert errored is not None
    assert errored.source == "status"
    assert errored.status == "offline"
    assert errored.component == "flight-intel"

    # Schema-v1 aircraft event parses as source="flight" and never triggers delivery/doorbell flags
    payload = (
        '{"schema_version":1,"source":"flight_intelligence_service","category":"aircraft",'
        '"event_type":"detected","ts_utc":"2026-12-31T16:30:00+00:00","severity":"info",'
        '"data":{"event_id":"evt-fedex-1","hex":"A12345","tail":"N123FE","aircraft_name":"Boeing 757-200F",'
        '"category":"cargo","owner":"FedEx Express","distance_mi":3.1,"altitude_ft":4500,'
        '"title":"FedEx 757-200F (FDX123)","prose":"FedEx Express cargo jet passing 3.1 mi E at 4,500 ft."}}'
    )
    evt = parse_mqtt_event("flight-intel/events/aircraft/detected", payload, now=200.0)
    assert evt is not None
    assert evt.source == "flight"
    assert evt.event_type == "detected"
    assert evt.delivery_suspected is False
    assert evt.doorbell_active is False
    assert "FedEx Express" in evt.summary
