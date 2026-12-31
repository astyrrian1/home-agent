"""Pure deterministic policy engine and hard safety blocklist."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from home_agent.episodes import NormalizedEvent, PorchWatchRecord, VisitEpisode
from home_agent.settings import EntryMonitorConfig, HomeAgentConfig, RoomConfig

# Hard safety blocklist: MUST NEVER be invoked autonomously or bypassed in active mode.
FORBIDDEN_HA_SERVICES: frozenset[tuple[str, str]] = frozenset(
    {
        ("lock", "unlock"),
        ("alarm_control_panel", "alarm_disarm"),
        ("cover", "open_cover"),
    }
)

# Domains blocked from any autonomous write (locks, alarm arm/disarm, covers, HVAC/BMS, proxy domains).
FORBIDDEN_AUTONOMOUS_DOMAINS: frozenset[str] = frozenset(
    {
        "lock",
        "alarm_control_panel",
        "cover",
        "climate",
        "humidifier",
        "water_heater",
        "homeassistant",
        "script",
        "automation",
        "shell_command",
        "rest_command",
        "mqtt",
    }
)

_CONTEXT_KEY_CLEAN_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_PATH_TRAVERSAL_CHARS = ("/", "\\", "?", "#")


def sanitize_context_key(raw: str) -> str:
    """Sanitize a context key to match home-voice-agent's ^[a-zA-Z0-9_-]{1,64}$ pattern."""
    cleaned = _CONTEXT_KEY_CLEAN_RE.sub("_", raw.strip()).strip("_")
    if not cleaned:
        return "perimeter_episode"
    return cleaned[:64]

_INVALID_STATES = frozenset({"", "unknown", "unavailable", "none", "null"})
_ON_STATES = frozenset({"on", "home", "detected", "active", "occupied", "true", "open", "opening"})
_OPEN_STATES = frozenset({"open", "opening", "on", "unlocked"})
_PLAYING_STATES = frozenset({"playing", "buffering"})

_CALLBACK_UTTERANCES: dict[str, str] = {
    "leave_at_door": "Please leave the delivery at the front door. Thank you.",
    "be_right_there": "Please hold on a moment, someone will be right there.",
}

_CALLBACK_ACTION_MAP: dict[str, str] = {
    "leave_at_door": "REPLY",
    "be_right_there": "WAIT",
    "leave": "LEAVE",
    "ask_reason": "ASK_REASON",
}


class SafetyViolationError(RuntimeError):
    """Raised when an action attempts to call a forbidden Home Assistant service or domain."""


def is_forbidden_service(domain: str, service: str) -> bool:
    """Return True if (domain, service) matches FORBIDDEN_HA_SERVICES or a blocked domain."""
    dom = domain.strip().lower()
    svc = service.strip().lower()
    if (dom, svc) in FORBIDDEN_HA_SERVICES:
        return True
    return dom in FORBIDDEN_AUTONOMOUS_DOMAINS


def validate_ha_service_safety(domain: str, service: str) -> None:
    """Raise SafetyViolationError if (domain, service) violates hard safety boundaries."""
    dom = domain.strip().lower()
    svc = service.strip().lower()
    if (
        not dom
        or not svc
        or ".." in dom
        or ".." in svc
        or any(ch in dom for ch in _PATH_TRAVERSAL_CHARS)
        or any(ch in svc for ch in _PATH_TRAVERSAL_CHARS)
    ):
        raise SafetyViolationError(f"Invalid Home Assistant service path segment: {domain!r}.{service!r}")
    if (dom, svc) in FORBIDDEN_HA_SERVICES:
        raise SafetyViolationError(f"Blocked forbidden Home Assistant service: {dom}.{svc}")
    if dom in FORBIDDEN_AUTONOMOUS_DOMAINS:
        raise SafetyViolationError(f"Blocked autonomous write to protected domain: {dom}.{svc}")


def _split_service(service: str) -> tuple[str, str] | None:
    if "." not in service:
        return None
    dom, svc = service.split(".", 1)
    return dom.strip().lower(), svc.strip().lower()


def validate_action_safety(action: ProposedAction) -> None:
    """Validate a ProposedAction against hard safety rules."""
    if action.action_kind == "ha_service":
        parts = _split_service(action.service)
        if parts is None:
            raise SafetyViolationError(f"Invalid Home Assistant service format: {action.service!r}")
        validate_ha_service_safety(parts[0], parts[1])


@dataclass(frozen=True, slots=True)
class HouseState:
    """Immutable snapshot of mirrored Home Assistant entity states."""

    states: Mapping[str, str] = field(default_factory=dict)
    attributes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    last_resident_arrival_ts: float | None = None

    def get_state(self, entity_id: str | None) -> str | None:
        if not entity_id:
            return None
        raw = self.states.get(entity_id)
        if raw is None:
            return None
        text = str(raw).strip()
        if text.lower() in _INVALID_STATES:
            return None
        return text

    def is_on(self, entity_id: str | None) -> bool:
        val = self.get_state(entity_id)
        return val is not None and val.lower() in _ON_STATES

    def is_open(self, entity_id: str | None) -> bool:
        val = self.get_state(entity_id)
        return val is not None and val.lower() in _OPEN_STATES

    def is_playing(self, entity_id: str) -> bool:
        val = self.get_state(entity_id)
        return val is not None and val.lower() in _PLAYING_STATES

    def get_float_attr(self, entity_id: str, attr: str) -> float | None:
        if self.get_state(entity_id) is None:
            return None
        attrs = self.attributes.get(entity_id)
        if not attrs:
            return None
        raw = attrs.get(attr)
        if isinstance(raw, bool) or raw is None:
            return None
        try:
            num = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(num):
            return None
        return num

    def is_quiet_hours(self, config: HomeAgentConfig) -> bool:
        return self.is_on(config.house.quiet_hours_entity)

    def is_guest_mode(self, config: HomeAgentConfig) -> bool:
        return self.is_on(config.house.guest_mode_entity)

    def any_resident_home(self, config: HomeAgentConfig) -> bool:
        return any(
            (val := self.get_state(entity_id)) is not None and val.lower() == "home"
            for entity_id in config.house.residents
        )

    def is_occupied(self, config: HomeAgentConfig) -> bool:
        if config.house.occupied_entity:
            occ_val = self.get_state(config.house.occupied_entity)
            if occ_val is not None:
                return occ_val.lower() in _ON_STATES
        return self.any_resident_home(config) or self.is_guest_mode(config)

    def is_away(self, config: HomeAgentConfig) -> bool:
        if config.house.occupied_entity and self.get_state(config.house.occupied_entity) is not None:
            return not self.is_occupied(config)
        if config.house.residents:
            known_resident_states = [
                self.get_state(entity_id) for entity_id in config.house.residents
            ]
            if any(val is not None for val in known_resident_states):
                return not self.any_resident_home(config) and not self.is_guest_mode(config)
        return False

    def recently_arrived(self, config: HomeAgentConfig, now: float) -> bool:
        window = config.thresholds.resident_arrival_suppress_seconds
        if window <= 0 or self.last_resident_arrival_ts is None:
            return False
        delta = now - self.last_resident_arrival_ts
        return 0.0 <= delta <= window

    def active_room(self, config: HomeAgentConfig) -> RoomConfig | None:
        for room in config.rooms:
            if any(self.is_on(entity_id) for entity_id in room.presence_entities):
                return room
        return None


@dataclass(frozen=True, slots=True)
class ProposedAction:
    """Pure policy decision emitted before shadow logging or guarded execution."""

    action_kind: str
    capability: str
    target: str
    service: str
    payload: dict[str, Any]
    reason: str
    priority: str
    dedupe_key: str
    category: str
    episode_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_kind": self.action_kind,
            "capability": self.capability,
            "target": self.target,
            "service": self.service,
            "payload": dict(self.payload),
            "reason": self.reason,
            "priority": self.priority,
            "dedupe_key": self.dedupe_key,
            "category": self.category,
            "episode_id": self.episode_id,
        }


def _notify_action(
    *,
    capability: str,
    service: str,
    title: str,
    message: str,
    priority: str,
    reason: str,
    dedupe_key: str,
    category: str,
    episode_id: str | None = None,
    actions: Sequence[dict[str, str]] | None = None,
) -> ProposedAction:
    data: dict[str, Any] = {"priority": priority}
    if actions:
        data["actions"] = list(actions)
    action = ProposedAction(
        action_kind="ha_service",
        capability=capability,
        target=service,
        service=service,
        payload={"title": title, "message": message, "data": data},
        reason=reason,
        priority=priority,
        dedupe_key=dedupe_key,
        category=category,
        episode_id=episode_id,
    )
    validate_action_safety(action)
    return action


def evaluate_episode_context_injection(
    episode: VisitEpisode,
    event: NormalizedEvent,
    config: HomeAgentConfig,
    house_state: HouseState,
) -> list[ProposedAction]:
    """Capability 1: proactively inject correlated approach context into the voice agent."""
    del house_state
    if not config.features.episode_correlation_enabled:
        return []
    summary_parts: list[str] = []
    if episode.cameras:
        summary_parts.append(f"cameras={','.join(episode.cameras)}")
    if episode.plates:
        summary_parts.append(f"plates={','.join(episode.plates)}")
    if episode.known_plate_hits:
        summary_parts.append(f"known={','.join(episode.known_plate_hits.values())}")
    if episode.visitor_summary:
        summary_parts.append(episode.visitor_summary)
    context_text = (
        "; ".join(summary_parts) or f"Approach event on {event.camera or event.zone or 'perimeter'}"
    )[:300]
    context_key = sanitize_context_key(f"home_agent_{episode.episode_id}")
    ttl_seconds = float(min(86400, max(1, config.thresholds.episode_window_seconds)))

    return [
        ProposedAction(
            action_kind="voice_context",
            capability="episode_correlation",
            target=config.voice_agent.base_url,
            service=f"{config.voice_agent.context_path.rstrip('/')}/{context_key}",
            payload={
                "key": context_key,
                "note": context_text,
                "ttl_seconds": ttl_seconds,
                "episode_id": episode.episode_id,
                "context": context_text,
                "cameras": list(episode.cameras),
                "plates": list(episode.plates),
                "delivery_suspected": episode.delivery_suspected,
            },
            reason="Approach signal correlated with porch arrival",
            priority="normal",
            dedupe_key=f"voice_ctx:{episode.episode_id}",
            category="context",
            episode_id=episode.episode_id,
        )
    ]


def evaluate_routing(
    episode: VisitEpisode | None,
    message: str,
    title: str,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    urgent: bool = False,
    now: float = 0.0,
    capability: str = "room_routing",
    category: str = "routing",
    dedupe_key: str = "",
    actions: Sequence[dict[str, str]] | None = None,
) -> list[ProposedAction]:
    """Capability 2: room-aware and resident-aware alert routing."""
    if not config.features.room_routing_enabled:
        return []

    ep_id = episode.episode_id if episode is not None else None
    key_base = dedupe_key or f"{capability}:{ep_id or 'global'}"

    if not urgent and house_state.recently_arrived(config, now):
        return []

    quiet = house_state.is_quiet_hours(config)
    away = house_state.is_away(config)
    priority = "critical" if urgent else ("low" if quiet else "normal")

    proposed: list[ProposedAction] = []
    if away or actions:
        targets = list(config.notifications.mobile_services)
        if urgent or away:
            for svc in config.notifications.backup_services:
                if svc not in targets:
                    targets.append(svc)
        for svc in targets:
            proposed.append(
                _notify_action(
                    capability=capability,
                    service=svc,
                    title=title,
                    message=message,
                    priority=priority,
                    reason="Away routing" if away else "Actionable mobile alert",
                    dedupe_key=f"{key_base}:{svc}",
                    category=category,
                    episode_id=ep_id,
                    actions=actions,
                )
            )

    if not away and (urgent or not quiet):
        active_room = house_state.active_room(config)
        speaker = (
            active_room.speaker_entity
            if active_room is not None and active_room.speaker_entity
            else config.notifications.default_speaker_service
        )
        if speaker:
            reason = (
                f"Active room speaker ({active_room.room_id})"
                if active_room is not None and active_room.speaker_entity
                else "Default speaker fallback"
            )
            proposed.append(
                _notify_action(
                    capability=capability,
                    service=speaker,
                    title=title,
                    message=message,
                    priority=priority,
                    reason=reason,
                    dedupe_key=f"{key_base}:{speaker}",
                    category=category,
                    episode_id=ep_id,
                )
            )
    elif not away and quiet and not urgent and not proposed:
        # Quiet-hours downgrade: silent/low-priority mobile notification instead of speaker announcement.
        for svc in config.notifications.mobile_services:
            proposed.append(
                _notify_action(
                    capability=capability,
                    service=svc,
                    title=title,
                    message=message,
                    priority="low",
                    reason="Quiet hours downgrade from speaker to low-priority mobile",
                    dedupe_key=f"{key_base}:quiet:{svc}",
                    category=category,
                    episode_id=ep_id,
                )
            )

    return proposed


def evaluate_doorbell_actions(
    episode: VisitEpisode,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 3a: interactive doorbell actionable notification buttons."""
    if not config.features.doorbell_callbacks_enabled:
        return []
    if not episode.urgent and house_state.recently_arrived(config, now):
        return []

    prefix = config.notifications.callback_action_prefix.strip(":")
    def _action_id(name: str) -> str:
        return f"{prefix}:{name}" if prefix else name

    buttons = [
        {"action": _action_id("leave_at_door"), "title": "Leave at door"},
        {"action": _action_id("be_right_there"), "title": "Be right there"},
        {"action": _action_id("dismiss"), "title": "Dismiss"},
    ]
    summary = episode.visitor_summary or "Visitor at front door"
    targets = list(config.notifications.mobile_services)
    priority = "high" if not house_state.is_quiet_hours(config) or episode.urgent else "normal"
    return [
        _notify_action(
            capability="doorbell_callbacks",
            service=svc,
            title="Doorbell",
            message=summary,
            priority=priority,
            reason="Active doorbell session actionable buttons",
            dedupe_key=f"doorbell_cb:{episode.episode_id}:{svc}",
            category="doorbell",
            episode_id=episode.episode_id,
            actions=buttons,
        )
        for svc in targets
    ]


def evaluate_media_duck(
    episode: VisitEpisode,
    config: HomeAgentConfig,
    house_state: HouseState,
    saved_volumes: Mapping[str, float],
    *,
    session_id: str | None = None,
) -> list[ProposedAction]:
    """Capability 3b: duck active media players during a doorbell session without lowering further."""
    if not config.features.media_duck_enabled:
        return []
    target_level = config.thresholds.media_duck_level
    scope = session_id or episode.episode_id
    actions: list[ProposedAction] = []
    seen_players: set[str] = set()
    for room in config.rooms:
        for player in room.media_player_entities:
            if player in seen_players or player in saved_volumes:
                continue
            seen_players.add(player)
            if not house_state.is_playing(player):
                continue
            current_vol = house_state.get_float_attr(player, "volume_level")
            if current_vol is None or current_vol <= target_level:
                continue
            action = ProposedAction(
                action_kind="ha_service",
                capability="media_duck",
                target=player,
                service="media_player.volume_set",
                payload={"entity_id": player, "volume_level": target_level},
                reason=f"Duck media volume from {current_vol:.2f} to {target_level:.2f} for doorbell",
                priority="normal",
                dedupe_key=f"media_duck:{scope}:{player}",
                category="media",
                episode_id=episode.episode_id,
            )
            validate_action_safety(action)
            actions.append(action)
    return actions


def evaluate_media_resume(
    config: HomeAgentConfig,
    house_state: HouseState,
    saved_volumes: Mapping[str, float],
    *,
    episode_id: str | None = None,
) -> list[ProposedAction]:
    """Capability 3c: restore previously saved media volumes when doorbell session ends."""
    if not config.features.media_duck_enabled:
        return []
    scope = episode_id or "expiry"
    actions: list[ProposedAction] = []
    for player, prior_vol in saved_volumes.items():
        if house_state.get_state(player) is None:
            continue
        action = ProposedAction(
            action_kind="ha_service",
            capability="media_duck",
            target=player,
            service="media_player.volume_set",
            payload={"entity_id": player, "volume_level": round(prior_vol, 3)},
            reason=f"Restore media volume to {prior_vol:.2f} after doorbell session",
            priority="normal",
            dedupe_key=f"media_resume:{scope}:{player}",
            category="media",
            episode_id=episode_id,
        )
        validate_action_safety(action)
        actions.append(action)
    return actions


def evaluate_porch_watch_overdue(
    watch: PorchWatchRecord,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 4a: remind household of an unattended suspected delivery."""
    if not config.features.porch_watch_enabled:
        return []
    msg = f"Delivery reminder: {watch.summary} ({watch.camera}) still waiting at porch."
    return evaluate_routing(
        None,
        msg,
        "Porch Watch",
        config,
        house_state,
        urgent=False,
        now=now,
        capability="porch_watch",
        category="porch_watch",
        dedupe_key=f"porch_watch:{watch.episode_id}",
    )


def evaluate_plate_anomaly(
    episode: VisitEpisode,
    plate_norm: str,
    count: int,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 4b: alert on repeated unknown license plate sightings."""
    if not config.features.plate_anomaly_enabled:
        return []
    msg = f"Repeat unknown plate {plate_norm} seen {count} times in recent window."
    return evaluate_routing(
        episode,
        msg,
        "Plate Anomaly",
        config,
        house_state,
        urgent=False,
        now=now,
        capability="plate_anomaly",
        category="anomaly",
        dedupe_key=f"plate_anomaly:{plate_norm}",
    )


def evaluate_multi_zone_anomaly(
    episode: VisitEpisode,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 4c: alert when an unknown visitor traverses multiple perimeter zones."""
    if not config.features.plate_anomaly_enabled:
        return []
    zones = ", ".join(sorted(episode.distinct_locations()))
    msg = f"Multi-zone movement detected without known resident ({zones})."
    return evaluate_routing(
        episode,
        msg,
        "Perimeter Anomaly",
        config,
        house_state,
        urgent=False,
        now=now,
        capability="multi_zone_anomaly",
        category="anomaly",
        dedupe_key=f"multi_zone:{episode.episode_id}",
    )


def evaluate_emergency_fast_path(
    episode: VisitEpisode,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 5a: bypass quiet hours & suppression for urgent/high-threat events and illuminate exterior."""
    del house_state, now
    if not config.features.emergency_fast_path_enabled:
        return []
    if not (episode.urgent or episode.threat_level >= 2):
        return []

    summary = episode.visitor_summary or "Urgent perimeter event detected"
    title = "EMERGENCY ALERT"
    message = f"{summary} (threat level {episode.threat_level})"
    proposed: list[ProposedAction] = []

    notify_targets: list[str] = []
    for svc in (
        *config.notifications.mobile_services,
        *config.notifications.backup_services,
    ):
        if svc and svc not in notify_targets:
            notify_targets.append(svc)
    if (
        config.notifications.default_speaker_service
        and config.notifications.default_speaker_service not in notify_targets
    ):
        notify_targets.append(config.notifications.default_speaker_service)
    for room in config.rooms:
        if room.speaker_entity and room.speaker_entity not in notify_targets:
            notify_targets.append(room.speaker_entity)

    for svc in notify_targets:
        proposed.append(
            _notify_action(
                capability="emergency_fast_path",
                service=svc,
                title=title,
                message=message,
                priority="critical",
                reason="Emergency fast path bypasses quiet hours and suppression",
                dedupe_key=f"emergency:{episode.episode_id}:{svc}",
                category="emergency",
                episode_id=episode.episode_id,
            )
        )

    for light in config.house.exterior_lights:
        action = ProposedAction(
            action_kind="ha_service",
            capability="emergency_fast_path",
            target=light,
            service="light.turn_on",
            payload={"entity_id": light},
            reason="Illuminate exterior during emergency event",
            priority="critical",
            dedupe_key=f"emergency_light:{episode.episode_id}:{light}",
            category="emergency",
            episode_id=episode.episode_id,
        )
        validate_action_safety(action)
        proposed.append(action)

    return proposed


def evaluate_entry_watchdog(
    entry: EntryMonitorConfig,
    state_value: str | None,
    open_duration_seconds: float,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 5b: alert-only watchdog for open doors, garage doors, or gates (never actuates entries)."""
    del now
    if not config.features.entry_watchdog_enabled:
        return []
    if state_value is None or state_value.strip().lower() not in _OPEN_STATES:
        return []

    quiet = house_state.is_quiet_hours(config)
    away = house_state.is_away(config)
    timeout_hit = open_duration_seconds >= entry.open_timeout_seconds
    quiet_hit = quiet and entry.alert_in_quiet_hours
    away_hit = away and entry.alert_when_away

    if not (timeout_hit or quiet_hit or away_hit):
        return []

    reasons: list[str] = []
    if timeout_hit:
        reasons.append(f"open for {int(open_duration_seconds)}s")
    if quiet_hit:
        reasons.append("during quiet hours")
    if away_hit:
        reasons.append("while house is away")
    reason_text = ", ".join(reasons)
    priority = "high" if (away_hit or quiet_hit) else "normal"
    msg = f"{entry.display_name} ({entry.entity_id}) is {state_value} ({reason_text}). Alert only."

    targets: list[str] = []
    for svc in (*config.notifications.mobile_services, *config.notifications.backup_services):
        if svc and svc not in targets:
            targets.append(svc)
    return [
        _notify_action(
            capability="entry_watchdog",
            service=svc,
            title="Entry Watchdog",
            message=msg,
            priority=priority,
            reason=f"Alert-only entry watchdog ({reason_text})",
            dedupe_key=f"entry_watchdog:{entry.entity_id}",
            category="entry_watchdog",
        )
        for svc in targets
    ]


def evaluate_ops_watchdog(
    component: str,
    offline_seconds: float,
    config: HomeAgentConfig,
    house_state: HouseState,
    *,
    already_alerted: bool = False,
    recovered: bool = False,
    now: float = 0.0,
) -> list[ProposedAction]:
    """Capability 6: single deduped LWT offline alert after grace window plus recovery notice."""
    del house_state, now
    if not config.features.ops_watchdog_enabled:
        return []

    targets = list(config.notifications.mobile_services) or list(config.notifications.backup_services)
    if recovered:
        if not already_alerted:
            return []
        msg = f"Component '{component}' is back online."
        return [
            _notify_action(
                capability="ops_watchdog",
                service=svc,
                title="Ops Recovery",
                message=msg,
                priority="normal",
                reason=f"Peer {component} recovered online",
                dedupe_key=f"ops_recovery:{component}",
                category="ops",
            )
            for svc in targets
        ]

    if already_alerted or offline_seconds < config.thresholds.ops_offline_grace_seconds:
        return []

    msg = f"Component '{component}' has been offline for {int(offline_seconds)}s."
    return [
        _notify_action(
            capability="ops_watchdog",
            service=svc,
            title="Ops Watchdog",
            message=msg,
            priority="high",
            reason=f"Peer {component} offline beyond grace window",
            dedupe_key=f"ops_offline:{component}",
            category="ops",
        )
        for svc in targets
    ]


def evaluate_callback_action(
    action_id: str,
    episode_id: str | None,
    config: HomeAgentConfig,
    *,
    note: str | None = None,
) -> ProposedAction | None:
    """Map an interactive doorbell callback button ID to a voice utterance or noop."""
    if not config.features.doorbell_callbacks_enabled:
        return None
    raw = action_id.strip()
    prefix = config.notifications.callback_action_prefix.strip(":")
    if prefix and raw.startswith(f"{prefix}:"):
        raw = raw[len(prefix) + 1 :]
    normalized = raw.lower()

    if normalized == "dismiss":
        return ProposedAction(
            action_kind="noop",
            capability="doorbell_callbacks",
            target="none",
            service="dismiss",
            payload={"action": "dismiss", "episode_id": episode_id},
            reason="User dismissed doorbell notification",
            priority="normal",
            dedupe_key=f"callback:dismiss:{episode_id or 'global'}",
            category="callback",
            episode_id=episode_id,
        )

    mapped_verb = _CALLBACK_ACTION_MAP.get(normalized)
    if mapped_verb is None:
        return None
    template = _CALLBACK_UTTERANCES.get(normalized, "")
    reply_text = note.strip() if note and note.strip() else template
    return ProposedAction(
        action_kind="voice_owner_utterance",
        capability="doorbell_callbacks",
        target=config.voice_agent.base_url,
        service=config.voice_agent.owner_utterance_path,
        payload={
            "session_id": episode_id or "",
            "episode_id": episode_id,
            "action": mapped_verb,
            "reply_text": reply_text,
            "utterance": reply_text,
        },
        reason=f"Mapped interactive callback '{normalized}' to owner action '{mapped_verb}'",
        priority="normal",
        dedupe_key=f"callback:{normalized}:{episode_id or 'global'}",
        category="callback",
        episode_id=episode_id,
    )
