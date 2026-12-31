"""Tests for pure policy engine, safety blocklist, toggles, and boundary polarities."""

from __future__ import annotations

import math

import pytest

from home_agent.episodes import NormalizedEvent, PorchWatchRecord, VisitEpisode
from home_agent.policy import (
    FORBIDDEN_HA_SERVICES,
    HouseState,
    SafetyViolationError,
    evaluate_callback_action,
    evaluate_doorbell_actions,
    evaluate_emergency_fast_path,
    evaluate_entry_watchdog,
    evaluate_episode_context_injection,
    evaluate_media_duck,
    evaluate_media_resume,
    evaluate_multi_zone_anomaly,
    evaluate_ops_watchdog,
    evaluate_plate_anomaly,
    evaluate_porch_watch_overdue,
    evaluate_routing,
    is_forbidden_service,
    validate_ha_service_safety,
)
from home_agent.settings import HomeAgentConfig


def _cfg(**overrides: object) -> HomeAgentConfig:
    base: dict[str, object] = {
        "passive_mode": True,
        "house": {
            "residents": ["person.resident_1"],
            "occupied_entity": "binary_sensor.house_occupied",
            "quiet_hours_entity": "schedule.quiet_hours",
            "guest_mode_entity": "input_boolean.guest_mode",
            "front_door_entity": "binary_sensor.front_door",
            "entry_monitors": [
                {
                    "entity_id": "cover.garage_door_1",
                    "display_name": "Garage",
                    "kind": "garage",
                    "open_timeout_seconds": 900,
                    "alert_in_quiet_hours": True,
                    "alert_when_away": True,
                }
            ],
            "exterior_lights": ["light.front_porch"],
        },
        "rooms": [
            {
                "room_id": "office",
                "display_name": "Office",
                "presence_entities": ["sensor.office_presence"],
                "speaker_entity": "notify.office_speaker",
                "media_player_entities": ["media_player.office_tv"],
            }
        ],
        "notifications": {
            "mobile_services": ["notify.mobile_primary"],
            "backup_services": ["notify.mobile_backup"],
            "default_speaker_service": "notify.living_room_speaker",
            "callback_action_prefix": "home_agent",
        },
        "thresholds": {
            "media_duck_level": 0.15,
            "ops_offline_grace_seconds": 120,
            "resident_arrival_suppress_seconds": 300,
        },
    }
    base.update(overrides)
    return HomeAgentConfig.model_validate(base)


def test_forbidden_services_exact_and_blocked_domains() -> None:
    assert frozenset(
        {
            ("lock", "unlock"),
            ("alarm_control_panel", "alarm_disarm"),
            ("cover", "open_cover"),
        }
    ) == FORBIDDEN_HA_SERVICES

    for dom, svc in FORBIDDEN_HA_SERVICES:
        assert is_forbidden_service(dom, svc) is True
        with pytest.raises(SafetyViolationError):
            validate_ha_service_safety(dom, svc)

    # Also ensure zero autonomous writes to HVAC/BMS, alarm arming, locks, cover close, or proxy domains.
    for dom, svc in (
        ("lock", "lock"),
        ("alarm_control_panel", "alarm_arm_away"),
        ("cover", "close_cover"),
        ("climate", "set_temperature"),
        ("humidifier", "turn_on"),
        ("water_heater", "turn_on"),
        ("homeassistant", "turn_on"),
        ("script", "turn_on"),
        ("automation", "trigger"),
        ("shell_command", "run_it"),
        ("rest_command", "notify"),
        ("mqtt", "publish"),
    ):
        assert is_forbidden_service(dom, svc) is True
        with pytest.raises(SafetyViolationError):
            validate_ha_service_safety(dom, svc)

    # Path traversal characters in domain or service must be blocked.
    for dom, svc in (
        ("notify/../lock", "unlock"),
        ("notify", "mobile?x=1"),
        ("notify", "mobile#frag"),
        ("notify", "a/b"),
    ):
        with pytest.raises(SafetyViolationError):
            validate_ha_service_safety(dom, svc)

    assert is_forbidden_service("notify", "mobile_primary") is False
    assert is_forbidden_service("light", "turn_on") is False
    assert is_forbidden_service("media_player", "volume_set") is False


def test_routing_polarities_room_quiet_away_and_arrival_suppression() -> None:
    cfg = _cfg()
    ep = VisitEpisode(episode_id="ep1", first_seen=100.0, last_seen=110.0, visitor_summary="Visitor")

    # Home, active room, daytime -> active room speaker
    home_state = HouseState(
        states={
            "binary_sensor.house_occupied": "on",
            "schedule.quiet_hours": "off",
            "sensor.office_presence": "on",
        }
    )
    a_home = evaluate_routing(ep, "Hi", "Alert", cfg, home_state, now=200.0)
    assert [a.service for a in a_home] == ["notify.office_speaker"]

    # Home, quiet hours, non-urgent -> downgraded to low-priority mobile
    quiet_state = HouseState(
        states={
            "binary_sensor.house_occupied": "on",
            "schedule.quiet_hours": "on",
            "sensor.office_presence": "on",
        }
    )
    a_quiet = evaluate_routing(ep, "Hi", "Alert", cfg, quiet_state, now=200.0)
    assert [a.service for a in a_quiet] == ["notify.mobile_primary"]
    assert a_quiet[0].priority == "low"

    # Home, quiet hours, urgent -> bypasses downgrade
    a_urgent = evaluate_routing(ep, "Help", "Urgent", cfg, quiet_state, urgent=True, now=200.0)
    services = {a.service for a in a_urgent}
    assert "notify.office_speaker" in services
    assert all(a.priority == "critical" for a in a_urgent)

    # Away -> mobile + backup
    away_state = HouseState(states={"binary_sensor.house_occupied": "off"})
    a_away = evaluate_routing(ep, "Motion", "Alert", cfg, away_state, now=200.0)
    assert {a.service for a in a_away} == {"notify.mobile_primary", "notify.mobile_backup"}

    # Recent resident arrival suppresses routine alerts, not urgent
    arrived_state = HouseState(
        states={"binary_sensor.house_occupied": "on", "schedule.quiet_hours": "off"},
        last_resident_arrival_ts=150.0,
    )
    assert evaluate_routing(ep, "Routine", "Alert", cfg, arrived_state, now=200.0) == []
    assert len(evaluate_routing(ep, "Urgent", "Alert", cfg, arrived_state, urgent=True, now=200.0)) > 0


def test_house_state_null_and_nan_safety() -> None:
    state = HouseState(
        states={
            "binary_sensor.house_occupied": "unavailable",
            "schedule.quiet_hours": "unknown",
            "media_player.office_tv": "playing",
        },
        attributes={
            "media_player.office_tv": {"volume_level": math.nan},
        },
    )
    cfg = _cfg()
    assert state.get_state("binary_sensor.house_occupied") is None
    assert state.is_quiet_hours(cfg) is False
    assert state.is_away(cfg) is False
    assert state.get_float_attr("media_player.office_tv", "volume_level") is None


def test_media_duck_and_resume_boundaries() -> None:
    cfg = _cfg()
    ep = VisitEpisode(episode_id="ep2", first_seen=1.0, last_seen=2.0, doorbell_active=True)

    state = HouseState(
        states={"media_player.office_tv": "playing"},
        attributes={"media_player.office_tv": {"volume_level": 0.6}},
    )
    ducks = evaluate_media_duck(ep, cfg, state, saved_volumes={})
    assert len(ducks) == 1
    assert ducks[0].service == "media_player.volume_set"
    assert ducks[0].payload["volume_level"] == 0.15

    # Repeated call while already saved must NOT lower further.
    assert evaluate_media_duck(ep, cfg, state, saved_volumes={"media_player.office_tv": 0.6}) == []

    # Already quiet player should not be raised or touched.
    low_state = HouseState(
        states={"media_player.office_tv": "playing"},
        attributes={"media_player.office_tv": {"volume_level": 0.1}},
    )
    assert evaluate_media_duck(ep, cfg, low_state, saved_volumes={}) == []

    # Resume restores prior volume if available, skips if unavailable.
    resumes = evaluate_media_resume(cfg, state, saved_volumes={"media_player.office_tv": 0.6})
    assert len(resumes) == 1
    assert resumes[0].payload["volume_level"] == 0.6

    unavail_state = HouseState(states={"media_player.office_tv": "unavailable"})
    assert evaluate_media_resume(cfg, unavail_state, saved_volumes={"media_player.office_tv": 0.6}) == []


def test_emergency_fast_path_and_alert_only_entry_watchdog() -> None:
    cfg = _cfg()
    quiet_state = HouseState(
        states={"binary_sensor.house_occupied": "on", "schedule.quiet_hours": "on"},
        last_resident_arrival_ts=190.0,
    )
    urgent_ep = VisitEpisode(
        episode_id="em1", first_seen=195.0, last_seen=200.0, urgent=True, threat_level=2
    )
    em_actions = evaluate_emergency_fast_path(urgent_ep, cfg, quiet_state, now=200.0)
    assert any(a.service == "light.turn_on" and a.target == "light.front_porch" for a in em_actions)
    assert any(a.service == "notify.mobile_primary" and a.priority == "critical" for a in em_actions)
    assert any(a.service == "notify.mobile_backup" and a.priority == "critical" for a in em_actions)

    entry = cfg.house.entry_monitors[0]
    # Short open during daytime -> no alert
    day_state = HouseState(states={"binary_sensor.house_occupied": "on", "schedule.quiet_hours": "off"})
    assert evaluate_entry_watchdog(entry, "open", 60.0, cfg, day_state) == []

    # Long open -> notify ONLY, never cover.*
    alerts = evaluate_entry_watchdog(entry, "open", 901.0, cfg, day_state)
    assert len(alerts) >= 1
    assert all(a.service.startswith("notify.") for a in alerts)

    # Open during quiet hours -> alert immediately even under timeout
    quiet_alerts = evaluate_entry_watchdog(entry, "open", 5.0, cfg, quiet_state)
    assert len(quiet_alerts) >= 1
    assert all(a.service.startswith("notify.") for a in quiet_alerts)


def test_ops_watchdog_and_callback_actions() -> None:
    cfg = _cfg()
    state = HouseState()
    assert evaluate_ops_watchdog("perimeter", 60.0, cfg, state) == []
    offline = evaluate_ops_watchdog("perimeter", 150.0, cfg, state, already_alerted=False)
    assert len(offline) == 1
    assert evaluate_ops_watchdog("perimeter", 300.0, cfg, state, already_alerted=True) == []
    recovered = evaluate_ops_watchdog("perimeter", 0.0, cfg, state, already_alerted=True, recovered=True)
    assert len(recovered) == 1
    assert "back online" in recovered[0].payload["message"]

    leave = evaluate_callback_action("home_agent:leave_at_door", "ep1", cfg)
    assert leave is not None
    assert leave.action_kind == "voice_owner_utterance"
    assert leave.payload["action"] == "REPLY"
    assert leave.payload["session_id"] == "ep1"
    assert "leave the delivery" in leave.payload["reply_text"].lower()

    be_right = evaluate_callback_action("be_right_there", "ep1", cfg)
    assert be_right is not None
    assert be_right.action_kind == "voice_owner_utterance"
    assert be_right.payload["action"] == "WAIT"

    leave_now = evaluate_callback_action("home_agent:leave", "ep1", cfg)
    assert leave_now is not None
    assert leave_now.payload["action"] == "LEAVE"

    ask = evaluate_callback_action("home_agent:ask_reason", "ep1", cfg)
    assert ask is not None
    assert ask.payload["action"] == "ASK_REASON"

    dismiss = evaluate_callback_action("home_agent:dismiss", "ep1", cfg)
    assert dismiss is not None
    assert dismiss.action_kind == "noop"

    assert evaluate_callback_action("unlock_front_door", "ep1", cfg) is None


def test_plate_anomaly_dedupe_key_scoped_to_plate() -> None:
    cfg = _cfg()
    ep = VisitEpisode(episode_id="ep-p", first_seen=1.0, last_seen=2.0)
    state = HouseState(states={"binary_sensor.house_occupied": "on"})
    a3 = evaluate_plate_anomaly(ep, "UNK99", 3, cfg, state, now=10.0)
    a4 = evaluate_plate_anomaly(ep, "UNK99", 4, cfg, state, now=20.0)
    assert a3
    assert a4
    assert a3[0].dedupe_key == a4[0].dedupe_key


def test_exterior_lights_must_be_light_domain() -> None:
    with pytest.raises(ValueError, match="light\\."):
        _cfg(house={"exterior_lights": ["lock.front_door"]})


def test_disabled_toggles_produce_zero_actions() -> None:
    disabled_features = {
        "episode_correlation_enabled": False,
        "room_routing_enabled": False,
        "doorbell_callbacks_enabled": False,
        "media_duck_enabled": False,
        "porch_watch_enabled": False,
        "plate_anomaly_enabled": False,
        "emergency_fast_path_enabled": False,
        "entry_watchdog_enabled": False,
        "daily_digest_enabled": False,
        "ops_watchdog_enabled": False,
    }
    cfg = _cfg(features=disabled_features)
    ep = VisitEpisode(
        episode_id="off1",
        first_seen=1.0,
        last_seen=2.0,
        urgent=True,
        threat_level=2,
        cameras=["c1", "c2", "c3"],
    )
    evt = NormalizedEvent(topic="t", source="perimeter", event_type="det", ts=2.0, camera="porch")
    watch = PorchWatchRecord(episode_id="off1", armed_at=1.0, due_at=2.0, summary="pkg", camera="porch", status="armed")
    state = HouseState(
        states={"media_player.office_tv": "playing", "schedule.quiet_hours": "on"},
        attributes={"media_player.office_tv": {"volume_level": 0.7}},
    )

    assert evaluate_episode_context_injection(ep, evt, cfg, state) == []
    assert evaluate_routing(ep, "msg", "title", cfg, state) == []
    assert evaluate_doorbell_actions(ep, cfg, state) == []
    assert evaluate_media_duck(ep, cfg, state, {}) == []
    assert evaluate_media_resume(cfg, state, {"media_player.office_tv": 0.7}) == []
    assert evaluate_porch_watch_overdue(watch, cfg, state) == []
    assert evaluate_plate_anomaly(ep, "UNK1", 4, cfg, state) == []
    assert evaluate_multi_zone_anomaly(ep, cfg, state) == []
    assert evaluate_emergency_fast_path(ep, cfg, state) == []
    assert evaluate_entry_watchdog(cfg.house.entry_monitors[0], "open", 9999.0, cfg, state) == []
    assert evaluate_ops_watchdog("perimeter", 9999.0, cfg, state) == []
    assert evaluate_callback_action("leave_at_door", "off1", cfg) is None
