"""SQLite WAL persistence, MQTT event normalization, and spatial-temporal episode correlation."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from home_agent.settings import HomeAgentConfig, normalize_plate

logger = logging.getLogger(__name__)

_FALLBACK_DB_PATH = Path("/tmp/home_agent.db")

_DELIVERY_KEYWORDS = (
    "package",
    "delivery",
    "parcel",
    "courier",
    "fedex",
    "ups",
    "usps",
    "amazon",
    "dhl",
    "drop off",
    "dropoff",
    "leave at door",
)

_APPROACH_KEYWORDS = (
    "driveway",
    "front_yard",
    "front yard",
    "yard",
    "street",
    "approach",
    "curb",
    "lpr",
    "gate",
)

_PORCH_KEYWORDS = (
    "porch",
    "doorbell",
    "front_door",
    "front door",
    "entry",
    "stoop",
)

_THREAT_LEVEL_RE = re.compile(r"^(?:l|level\s*)?(\d+)$", re.IGNORECASE)

_VOICE_LIFECYCLE_EVENTS: frozenset[str] = frozenset(
    {
        "session_started",
        "session_ended",
        "turn_completed",
        "live_vision_greeting_completed",
        "notification_dispatched",
        "owner_utterance_completed",
        "door_opened",
        "person_departed",
        "session_rejected",
        "barge_in_rollback",
        "announce_executed",
        "zone_preempted",
    }
)

_DOORBELL_ACTIVE_EVENTS: frozenset[str] = frozenset(
    {
        "session_started",
        "turn_completed",
        "live_vision_greeting_completed",
        "session_start",
        "ring",
        "visitor_turn",
        "call_started",
    }
)

_DOORBELL_ENDED_EVENTS: frozenset[str] = frozenset(
    {
        "session_ended",
        "session_end",
        "doorbell_end",
        "call_ended",
        "hangup",
        "ended",
    }
)


def _parse_timestamp(raw: Any, default: float) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return default
        if val > 1e12:
            val /= 1000.0
        return val
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default
        try:
            iso_text = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
            dt = datetime.fromisoformat(iso_text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            parsed = dt.timestamp()
            return parsed if math.isfinite(parsed) else default
        except ValueError:
            try:
                num = float(text)
            except ValueError:
                return default
            if not math.isfinite(num):
                return default
            if num > 1e12:
                num /= 1000.0
            return num
    return default


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    if text.lower() in {"unknown", "unavailable", "none", "null"}:
        return default
    return text


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _parse_threat_level(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = str(value).strip().lower()
    if not text:
        return 0
    if text in {"critical", "high", "emergency", "severe"}:
        return 2
    if text in {"elevated", "medium", "warn", "warning"}:
        return 1
    match = _THREAT_LEVEL_RE.search(text)
    if match:
        return max(0, int(match.group(1)))
    return 0


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


@dataclass(frozen=True, slots=True)
class NormalizedEvent:
    """Normalized representation of an inbound MQTT event or status heartbeat."""

    topic: str
    source: str
    event_type: str
    ts: float
    camera: str = ""
    zone: str = ""
    plate: str = ""
    plate_norm: str = ""
    transcript: str = ""
    summary: str = ""
    urgent: bool = False
    threat_level: int = 0
    delivery_suspected: bool = False
    doorbell_active: bool = False
    doorbell_ended: bool = False
    status: str = ""
    component: str = ""
    episode_hint: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VisitEpisode:
    """Correlated multi-signal visit episode persisted in SQLite."""

    episode_id: str
    first_seen: float
    last_seen: float
    closed: bool = False
    cameras: list[str] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    plates: list[str] = field(default_factory=list)
    known_plate_hits: dict[str, str] = field(default_factory=dict)
    transcripts: list[str] = field(default_factory=list)
    voice_turns: int = 0
    visitor_summary: str = ""
    urgent: bool = False
    threat_level: int = 0
    delivery_suspected: bool = False
    context_injected: bool = False
    doorbell_active: bool = False
    media_ducked: bool = False

    def distinct_locations(self) -> set[str]:
        """Return distinct camera and zone identifiers observed during this episode."""
        return {item.lower() for item in (*self.cameras, *self.zones) if item}

    def has_known_plate(self) -> bool:
        return bool(self.known_plate_hits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "closed": self.closed,
            "cameras": list(self.cameras),
            "zones": list(self.zones),
            "plates": list(self.plates),
            "known_plate_hits": dict(self.known_plate_hits),
            "transcripts": list(self.transcripts),
            "voice_turns": self.voice_turns,
            "visitor_summary": self.visitor_summary,
            "urgent": self.urgent,
            "threat_level": self.threat_level,
            "delivery_suspected": self.delivery_suspected,
            "context_injected": self.context_injected,
            "doorbell_active": self.doorbell_active,
            "media_ducked": self.media_ducked,
        }


@dataclass(frozen=True, slots=True)
class PorchWatchRecord:
    """Persisted porch delivery watch entry."""

    episode_id: str
    armed_at: float
    due_at: float
    summary: str
    camera: str
    status: str
    cleared_reason: str = ""
    cleared_at: float | None = None


def parse_mqtt_event(
    topic: str,
    payload: str | bytes,
    *,
    status_topics: Iterable[str] = ("home_voice_agent/status", "perimeter/status"),
    now: float | None = None,
) -> NormalizedEvent | None:
    """Parse an inbound MQTT topic/payload into a NormalizedEvent without raising on bad input."""
    clean_topic = topic.strip()
    if not clean_topic:
        return None
    ts_default = time.time() if now is None else now
    try:
        text = payload.decode("utf-8", errors="replace").strip() if isinstance(payload, bytes) else str(payload).strip()
    except Exception:
        return None
    if not text:
        return None

    status_set = {t.strip() for t in status_topics if t.strip()}
    if clean_topic in status_set:
        component = clean_topic.split("/", 1)[0]
        lowered = text.lower()
        if lowered in {"online", "offline"}:
            return NormalizedEvent(
                topic=clean_topic,
                source="status",
                event_type="status",
                ts=ts_default,
                status=lowered,
                component=component,
            )
        try:
            decoded_status: Any = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(decoded_status, dict):
            raw_state = _safe_str(decoded_status.get("status") or decoded_status.get("state")).lower()
            state_map = {
                "online": "online",
                "running": "online",
                "offline": "offline",
                "error": "offline",
            }
            state_val = state_map.get(raw_state, "")
            if state_val in {"online", "offline"}:
                return NormalizedEvent(
                    topic=clean_topic,
                    source="status",
                    event_type="status",
                    ts=ts_default,
                    status=state_val,
                    component=_safe_str(decoded_status.get("component"), default=component),
                    raw=decoded_status,
                )
        return None

    # Ignore retained snapshots, house-state context echoes, and filtered STT noise topics.
    if clean_topic.endswith(("/latest", "/recent", "/context/house_state", "/audio/stt_filtered")) or clean_topic in {
        "latest",
        "recent",
        "context/house_state",
        "audio/stt_filtered",
    }:
        return None

    try:
        envelope: Any = json.loads(text)
    except json.JSONDecodeError:
        logger.debug("Ignoring malformed JSON payload on topic=%s", clean_topic)
        return None
    if not isinstance(envelope, dict):
        return None

    # Merge companion envelope["data"] while keeping top-level fields authoritative when non-None.
    inner = envelope.get("data")
    if isinstance(inner, dict):
        data = dict(inner)
        for key, value in envelope.items():
            if key != "data" and (key not in data or value is not None):
                data[key] = value
    else:
        data = dict(envelope)

    # Filter suppressed evaluations, idle heartbeats, and non-actionable listener markers.
    if (
        envelope.get("suppressed") is True
        or (isinstance(inner, dict) and inner.get("suppressed") is True)
        or data.get("suppressed") is True
    ):
        return None
    if str(data.get("status") or "").strip().lower() == "idle":
        return None
    raw_plate_check = data.get("plate") or data.get("license_plate") or data.get("plate_text")
    if isinstance(raw_plate_check, str) and raw_plate_check.strip().lower() == "idle":
        return None
    raw_transcript_check = data.get("transcript") or data.get("text") or data.get("utterance")
    if isinstance(raw_transcript_check, str) and raw_transcript_check.strip().lower() == "listening":
        return None

    raw_ts = data.get("ts_utc")
    if raw_ts is None:
        raw_ts = data.get("timestamp")
    if raw_ts is None:
        raw_ts = data.get("ts")
    ts = _parse_timestamp(raw_ts, ts_default)

    parts = clean_topic.split("/")
    root = parts[0] if parts else ""
    sub = parts[1] if len(parts) > 1 else ""
    leaf = parts[-1] if parts else ""

    source = "perimeter"
    event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or sub or "event")
    event_type_lower = event_type.lower()
    raw_source = _safe_str(data.get("source")).lower()

    if root == "home_voice_agent" or raw_source == "home_voice_agent" or event_type_lower in _VOICE_LIFECYCLE_EVENTS:
        source = "voice"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or "voice")
    elif root == "perimeter" and sub == "lpr":
        source = "lpr"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default="plate")
    elif root == "perimeter" and sub == "audio":
        source = "audio"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or "audio")
    elif root == "perimeter":
        source = "perimeter"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or "detection")
    elif root == "flight-intel" or raw_source == "flight_intelligence_service":
        source = "flight"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or "detected")
    else:
        source = root or "unknown"
        event_type = _safe_str(data.get("event_type") or data.get("type"), default=leaf or "event")

    camera = _safe_str(data.get("camera") or data.get("camera_name") or data.get("source_camera"))
    zone = _safe_str(data.get("zone_id") or data.get("zone") or data.get("area") or data.get("location"))
    if not zone and isinstance(data.get("zones"), list) and data["zones"]:
        zone = _safe_str(data["zones"][0])
    if not zone and camera:
        zone = camera
    plate = _safe_str(data.get("plate") or data.get("license_plate") or data.get("plate_text"))
    plate_norm = normalize_plate(plate) if plate else ""
    transcript = _safe_str(data.get("transcript") or data.get("text") or data.get("utterance"))
    summary = _safe_str(
        data.get("summary")
        or data.get("visitor_summary")
        or data.get("prose")
        or data.get("title")
        or data.get("description")
        or data.get("label")
    )
    urgent = _safe_bool(data.get("urgent")) or _safe_bool(data.get("emergency"))

    raw_threat = data.get("threat_level")
    if raw_threat is None:
        raw_threat = data.get("severity")
    if raw_threat is None:
        raw_threat = data.get("threat")
    threat_level = _parse_threat_level(raw_threat)

    label_text = _safe_str(data.get("label") or data.get("object") or data.get("class"))
    combined_text = " ".join(p for p in (event_type, label_text, summary, transcript) if p)
    delivery_suspected = (
        False
        if source == "flight"
        else (
            _safe_bool(data.get("delivery"))
            or _safe_bool(data.get("delivery_suspected"))
            or _safe_bool(data.get("package"))
            or _contains_any(combined_text, _DELIVERY_KEYWORDS)
        )
    )

    event_type_lower = event_type.lower()
    topic_lower = clean_topic.lower()
    doorbell_ended = (
        event_type_lower in _DOORBELL_ENDED_EVENTS
        or _safe_bool(data.get("doorbell_ended"))
        or _safe_bool(data.get("session_ended"))
    )
    doorbell_active = (
        False
        if source == "flight"
        else (
            not doorbell_ended
            and (
                _safe_bool(data.get("doorbell"))
                or _safe_bool(data.get("doorbell_active"))
                or "doorbell" in event_type_lower
                or "doorbell" in topic_lower
                or event_type_lower in _DOORBELL_ACTIVE_EVENTS
            )
        )
    )
    episode_hint = _safe_str(data.get("episode_id") or data.get("session_id"))

    return NormalizedEvent(
        topic=clean_topic,
        source=source,
        event_type=event_type,
        ts=ts,
        camera=camera,
        zone=zone,
        plate=plate,
        plate_norm=plate_norm,
        transcript=transcript,
        summary=summary,
        urgent=urgent,
        threat_level=threat_level,
        delivery_suspected=delivery_suspected,
        doorbell_active=doorbell_active,
        doorbell_ended=doorbell_ended,
        episode_hint=episode_hint,
        raw=data,
    )


class EpisodeStore:
    """Thread-safe SQLite WAL persistence for episodes, plates, decisions, and porch watches."""

    def __init__(self, db_path: str | Path) -> None:
        self._lock = threading.Lock()
        self.db_path = self._resolve_writable_path(Path(db_path))
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    @staticmethod
    def _resolve_writable_path(requested: Path) -> Path:
        try:
            requested.parent.mkdir(parents=True, exist_ok=True)
            test_conn = sqlite3.connect(str(requested))
            try:
                test_conn.execute("PRAGMA journal_mode=WAL;")
                test_conn.execute("BEGIN IMMEDIATE;")
                test_conn.execute("ROLLBACK;")
            finally:
                test_conn.close()
            return requested
        except (OSError, sqlite3.Error) as exc:
            logger.warning(
                "DB path %s unwritable (%s); falling back to %s",
                requested,
                exc,
                _FALLBACK_DB_PATH,
            )
            _FALLBACK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            return _FALLBACK_DB_PATH

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                closed INTEGER NOT NULL DEFAULT 0,
                cameras_json TEXT NOT NULL,
                zones_json TEXT NOT NULL,
                plates_json TEXT NOT NULL,
                known_plate_hits_json TEXT NOT NULL,
                transcripts_json TEXT NOT NULL,
                voice_turns INTEGER NOT NULL DEFAULT 0,
                visitor_summary TEXT NOT NULL DEFAULT '',
                urgent INTEGER NOT NULL DEFAULT 0,
                threat_level INTEGER NOT NULL DEFAULT 0,
                delivery_suspected INTEGER NOT NULL DEFAULT 0,
                context_injected INTEGER NOT NULL DEFAULT 0,
                doorbell_active INTEGER NOT NULL DEFAULT 0,
                media_ducked INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS plate_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_norm TEXT NOT NULL,
                raw_plate TEXT NOT NULL,
                camera TEXT NOT NULL,
                episode_id TEXT NOT NULL,
                known INTEGER NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                ts REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_plate_sightings_norm_ts
                ON plate_sightings (plate_norm, ts);

            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                episode_id TEXT,
                capability TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                target TEXT NOT NULL,
                service TEXT NOT NULL,
                priority TEXT NOT NULL,
                mode TEXT NOT NULL,
                reason TEXT NOT NULL,
                dedupe_key TEXT NOT NULL,
                category TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_decisions_ts ON decisions (ts);

            CREATE TABLE IF NOT EXISTS porch_watches (
                episode_id TEXT PRIMARY KEY,
                armed_at REAL NOT NULL,
                due_at REAL NOT NULL,
                summary TEXT NOT NULL,
                camera TEXT NOT NULL,
                status TEXT NOT NULL,
                cleared_reason TEXT NOT NULL DEFAULT '',
                cleared_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_porch_watches_status_due
                ON porch_watches (status, due_at);

            CREATE TABLE IF NOT EXISTS flight_observations (
                event_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                hex TEXT NOT NULL DEFAULT '',
                tail TEXT NOT NULL DEFAULT '',
                aircraft_name TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT '',
                owner TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                prose TEXT NOT NULL DEFAULT '',
                distance_mi REAL,
                altitude_ft INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_flight_observations_ts
                ON flight_observations (ts);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_episode(self, episode: VisitEpisode) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, first_seen, last_seen, closed,
                    cameras_json, zones_json, plates_json, known_plate_hits_json,
                    transcripts_json, voice_turns, visitor_summary, urgent,
                    threat_level, delivery_suspected, context_injected,
                    doorbell_active, media_ducked, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    last_seen=excluded.last_seen,
                    closed=excluded.closed,
                    cameras_json=excluded.cameras_json,
                    zones_json=excluded.zones_json,
                    plates_json=excluded.plates_json,
                    known_plate_hits_json=excluded.known_plate_hits_json,
                    transcripts_json=excluded.transcripts_json,
                    voice_turns=excluded.voice_turns,
                    visitor_summary=excluded.visitor_summary,
                    urgent=excluded.urgent,
                    threat_level=excluded.threat_level,
                    delivery_suspected=excluded.delivery_suspected,
                    context_injected=excluded.context_injected,
                    doorbell_active=excluded.doorbell_active,
                    media_ducked=excluded.media_ducked,
                    updated_at=excluded.updated_at
                """,
                (
                    episode.episode_id,
                    episode.first_seen,
                    episode.last_seen,
                    int(episode.closed),
                    json.dumps(episode.cameras),
                    json.dumps(episode.zones),
                    json.dumps(episode.plates),
                    json.dumps(episode.known_plate_hits),
                    json.dumps(episode.transcripts),
                    episode.voice_turns,
                    episode.visitor_summary,
                    int(episode.urgent),
                    episode.threat_level,
                    int(episode.delivery_suspected),
                    int(episode.context_injected),
                    int(episode.doorbell_active),
                    int(episode.media_ducked),
                    time.time(),
                ),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> VisitEpisode:
        return VisitEpisode(
            episode_id=str(row["episode_id"]),
            first_seen=float(row["first_seen"]),
            last_seen=float(row["last_seen"]),
            closed=bool(row["closed"]),
            cameras=list(json.loads(row["cameras_json"])),
            zones=list(json.loads(row["zones_json"])),
            plates=list(json.loads(row["plates_json"])),
            known_plate_hits=dict(json.loads(row["known_plate_hits_json"])),
            transcripts=list(json.loads(row["transcripts_json"])),
            voice_turns=int(row["voice_turns"]),
            visitor_summary=str(row["visitor_summary"]),
            urgent=bool(row["urgent"]),
            threat_level=int(row["threat_level"]),
            delivery_suspected=bool(row["delivery_suspected"]),
            context_injected=bool(row["context_injected"]),
            doorbell_active=bool(row["doorbell_active"]),
            media_ducked=bool(row["media_ducked"]),
        )

    def get_episode(self, episode_id: str) -> VisitEpisode | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
        return self._row_to_episode(row) if row is not None else None

    def list_recent_episodes(self, limit: int = 25) -> list[VisitEpisode]:
        bounded = max(1, min(limit, 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM episodes ORDER BY last_seen DESC LIMIT ?",
                (bounded,),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def record_plate_sighting(
        self,
        *,
        plate_norm: str,
        raw_plate: str,
        camera: str,
        episode_id: str,
        known: bool,
        label: str,
        ts: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO plate_sightings
                    (plate_norm, raw_plate, camera, episode_id, known, label, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (plate_norm, raw_plate, camera, episode_id, int(known), label, ts),
            )
            self._conn.commit()

    def count_plate_sightings_since(self, plate_norm: str, since_ts: float) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM plate_sightings WHERE plate_norm = ? AND ts >= ?",
                (plate_norm, since_ts),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def record_decision(
        self,
        *,
        ts: float,
        episode_id: str | None,
        capability: str,
        action_kind: str,
        target: str,
        service: str,
        priority: str,
        mode: str,
        reason: str,
        dedupe_key: str,
        category: str,
        payload: Mapping[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO decisions (
                    ts, episode_id, capability, action_kind, target, service,
                    priority, mode, reason, dedupe_key, category, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    episode_id,
                    capability,
                    action_kind,
                    target,
                    service,
                    priority,
                    mode,
                    reason,
                    dedupe_key,
                    category,
                    json.dumps(dict(payload)),
                ),
            )
            self._conn.commit()

    def list_recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        bounded = max(1, min(limit, 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM decisions ORDER BY ts DESC LIMIT ?",
                (bounded,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "ts": float(r["ts"]),
                "episode_id": r["episode_id"],
                "capability": str(r["capability"]),
                "action_kind": str(r["action_kind"]),
                "target": str(r["target"]),
                "service": str(r["service"]),
                "priority": str(r["priority"]),
                "mode": str(r["mode"]),
                "reason": str(r["reason"]),
                "dedupe_key": str(r["dedupe_key"]),
                "category": str(r["category"]),
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def arm_porch_watch(
        self,
        *,
        episode_id: str,
        armed_at: float,
        due_at: float,
        summary: str,
        camera: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO porch_watches (episode_id, armed_at, due_at, summary, camera, status)
                VALUES (?, ?, ?, ?, ?, 'armed')
                ON CONFLICT(episode_id) DO NOTHING
                """,
                (episode_id, armed_at, due_at, summary, camera),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_porch_watch(row: sqlite3.Row) -> PorchWatchRecord:
        cleared_at_raw = row["cleared_at"]
        return PorchWatchRecord(
            episode_id=str(row["episode_id"]),
            armed_at=float(row["armed_at"]),
            due_at=float(row["due_at"]),
            summary=str(row["summary"]),
            camera=str(row["camera"]),
            status=str(row["status"]),
            cleared_reason=str(row["cleared_reason"]),
            cleared_at=float(cleared_at_raw) if cleared_at_raw is not None else None,
        )

    def get_active_porch_watches(self) -> list[PorchWatchRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM porch_watches WHERE status = 'armed' ORDER BY due_at ASC"
            ).fetchall()
        return [self._row_to_porch_watch(r) for r in rows]

    def list_overdue_porch_watches(self, now: float) -> list[PorchWatchRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM porch_watches WHERE status = 'armed' AND due_at <= ? ORDER BY due_at ASC",
                (now,),
            ).fetchall()
        return [self._row_to_porch_watch(r) for r in rows]

    def mark_porch_watch_alerted(self, episode_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE porch_watches SET status = 'overdue_alerted' WHERE episode_id = ?",
                (episode_id,),
            )
            self._conn.commit()

    def clear_porch_watch(self, *, episode_id: str, reason: str, now: float) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE porch_watches
                SET status = 'cleared', cleared_reason = ?, cleared_at = ?
                WHERE episode_id = ? AND status IN ('armed', 'overdue_alerted')
                """,
                (reason, now, episode_id),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def clear_active_porch_watches(self, *, reason: str, now: float) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE porch_watches
                SET status = 'cleared', cleared_reason = ?, cleared_at = ?
                WHERE status IN ('armed', 'overdue_alerted')
                """,
                (reason, now),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def record_flight_observation(
        self,
        *,
        event_id: str,
        ts: float,
        hex_id: str,
        tail: str,
        aircraft_name: str,
        category: str,
        owner: str,
        title: str,
        prose: str,
        distance_mi: float | None = None,
        altitude_ft: int | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO flight_observations (
                    event_id, ts, hex, tail, aircraft_name, category, owner,
                    title, prose, distance_mi, altitude_ft
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    ts=excluded.ts,
                    title=excluded.title,
                    prose=excluded.prose
                """,
                (
                    event_id,
                    ts,
                    hex_id,
                    tail,
                    aircraft_name,
                    category,
                    owner,
                    title,
                    prose,
                    distance_mi,
                    altitude_ft,
                ),
            )
            self._conn.commit()

    def get_digest_stats(self, since_ts: float) -> dict[str, Any]:
        with self._lock:
            ep_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN delivery_suspected = 1 THEN 1 ELSE 0 END) AS deliveries,
                    SUM(CASE WHEN urgent = 1 OR threat_level >= 2 THEN 1 ELSE 0 END) AS urgent_count
                FROM episodes
                WHERE first_seen >= ?
                """,
                (since_ts,),
            ).fetchone()
            dec_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN mode = 'shadow' THEN 1 ELSE 0 END) AS shadow,
                    SUM(CASE WHEN mode = 'executed' THEN 1 ELSE 0 END) AS executed
                FROM decisions
                WHERE ts >= ?
                """,
                (since_ts,),
            ).fetchone()
            plate_row = self._conn.execute(
                """
                SELECT COUNT(DISTINCT plate_norm) AS unknown_plates
                FROM plate_sightings
                WHERE ts >= ? AND known = 0
                """,
                (since_ts,),
            ).fetchone()
            flight_row = self._conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM flight_observations
                WHERE ts >= ?
                """,
                (since_ts,),
            ).fetchone()
        return {
            "episodes": int(ep_row["total"] or 0) if ep_row is not None else 0,
            "deliveries": int(ep_row["deliveries"] or 0) if ep_row is not None else 0,
            "urgent_events": int(ep_row["urgent_count"] or 0) if ep_row is not None else 0,
            "decisions_total": int(dec_row["total"] or 0) if dec_row is not None else 0,
            "decisions_shadow": int(dec_row["shadow"] or 0) if dec_row is not None else 0,
            "decisions_executed": int(dec_row["executed"] or 0) if dec_row is not None else 0,
            "unknown_plates": int(plate_row["unknown_plates"] or 0) if plate_row is not None else 0,
            "flight_events": int(flight_row["total"] or 0) if flight_row is not None else 0,
        }

    def prune_older_than(self, cutoff_ts: float) -> dict[str, int]:
        with self._lock:
            ep = self._conn.execute("DELETE FROM episodes WHERE last_seen < ?", (cutoff_ts,))
            pl = self._conn.execute("DELETE FROM plate_sightings WHERE ts < ?", (cutoff_ts,))
            dc = self._conn.execute("DELETE FROM decisions WHERE ts < ?", (cutoff_ts,))
            pw = self._conn.execute(
                "DELETE FROM porch_watches WHERE armed_at < ? AND status != 'armed'",
                (cutoff_ts,),
            )
            fl = self._conn.execute("DELETE FROM flight_observations WHERE ts < ?", (cutoff_ts,))
            self._conn.commit()
            return {
                "episodes": int(ep.rowcount),
                "plate_sightings": int(pl.rowcount),
                "decisions": int(dc.rowcount),
                "porch_watches": int(pw.rowcount),
                "flight_observations": int(fl.rowcount),
            }


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    """Result returned by EpisodeCorrelator.ingest."""

    episode: VisitEpisode
    is_new_episode: bool
    should_inject_context: bool
    unknown_plate_repeat_count: int
    is_repeat_plate: bool
    is_multi_zone_anomaly: bool
    porch_watch_armed: bool


class EpisodeCorrelator:
    """Sliding-window spatial-temporal correlator fusing voice, perimeter, LPR, and audio events."""

    def __init__(self, store: EpisodeStore, config: HomeAgentConfig) -> None:
        self._store = store
        self._config = config
        self._known_plates = config.normalized_known_plates()
        self._active_episode: VisitEpisode | None = None

    def active_episode(self, now: float | None = None, *, prune: bool = True) -> VisitEpisode | None:
        if self._active_episode is None:
            return None
        current = time.time() if now is None else now
        if self._active_episode.closed:
            return None
        if current - self._active_episode.last_seen > self._config.thresholds.episode_window_seconds:
            if prune:
                self._active_episode.closed = True
                self._store.upsert_episode(self._active_episode)
                self._active_episode = None
            return None
        return self._active_episode

    def active_episode_count(self, now: float | None = None, *, prune: bool = False) -> int:
        return 1 if self.active_episode(now=now, prune=prune) is not None else 0

    def lookup_plate(self, plate: str) -> tuple[str, bool, str]:
        """Return (normalized_plate, is_known, label)."""
        norm = normalize_plate(plate)
        if not norm:
            return "", False, ""
        label = self._known_plates.get(norm, "")
        return norm, bool(label), label

    @staticmethod
    def _append_unique(items: list[str], value: str) -> None:
        if value and value not in items:
            items.append(value)

    @staticmethod
    def _has_approach_signal(episode: VisitEpisode) -> bool:
        if episode.plates:
            return True
        return any(
            _contains_any(loc, _APPROACH_KEYWORDS)
            for loc in (*episode.cameras, *episode.zones)
        )

    @staticmethod
    def _is_porch_event(event: NormalizedEvent) -> bool:
        if event.doorbell_active:
            return True
        combined = " ".join(p for p in (event.camera, event.zone, event.event_type, event.topic) if p)
        return _contains_any(combined, _PORCH_KEYWORDS)

    def ingest(self, event: NormalizedEvent) -> CorrelationResult:
        """Correlate an event into the active or a new VisitEpisode and persist it."""
        window = self._config.thresholds.episode_window_seconds
        current = self.active_episode(now=event.ts)

        is_new = False
        if current is None or event.ts - current.last_seen > window:
            ep_id = event.episode_hint or f"ep-{int(event.ts)}-{uuid.uuid4().hex[:8]}"
            current = VisitEpisode(
                episode_id=ep_id,
                first_seen=event.ts,
                last_seen=event.ts,
            )
            is_new = True
        else:
            current.last_seen = max(current.last_seen, event.ts)

        had_approach_before = self._has_approach_signal(current)

        if event.camera:
            self._append_unique(current.cameras, event.camera)
        if event.zone:
            self._append_unique(current.zones, event.zone)
        if event.transcript:
            self._append_unique(current.transcripts, event.transcript)
        if event.source == "voice":
            current.voice_turns += 1
        if event.summary:
            current.visitor_summary = event.summary
        if event.urgent:
            current.urgent = True
        if event.threat_level > current.threat_level:
            current.threat_level = event.threat_level
        if event.delivery_suspected:
            current.delivery_suspected = True

        if event.doorbell_active:
            current.doorbell_active = True
        if event.doorbell_ended:
            current.doorbell_active = False

        repeat_count = 0
        is_repeat_plate = False
        if event.plate_norm:
            plate_norm, is_known, plate_label = self.lookup_plate(event.plate_norm)
            self._append_unique(current.plates, plate_norm)
            if is_known:
                current.known_plate_hits[plate_norm] = plate_label
            self._store.record_plate_sighting(
                plate_norm=plate_norm,
                raw_plate=event.plate or plate_norm,
                camera=event.camera,
                episode_id=current.episode_id,
                known=is_known,
                label=plate_label,
                ts=event.ts,
            )
            if not is_known:
                since_ts = event.ts - self._config.thresholds.repeat_plate_window_seconds
                repeat_count = self._store.count_plate_sightings_since(plate_norm, since_ts)
                is_repeat_plate = repeat_count >= self._config.thresholds.repeat_plate_count

        if current.has_known_plate():
            self._store.clear_porch_watch(
                episode_id=current.episode_id,
                reason="known_plate_detected",
                now=event.ts,
            )

        porch_watch_armed = False
        if (
            current.delivery_suspected
            and self._config.features.porch_watch_enabled
            and not current.has_known_plate()
        ):
            due_at = event.ts + self._config.thresholds.porch_watch_seconds
            self._store.arm_porch_watch(
                episode_id=current.episode_id,
                armed_at=event.ts,
                due_at=due_at,
                summary=current.visitor_summary or "Suspected package delivery",
                camera=event.camera or (current.cameras[0] if current.cameras else "porch"),
            )
            porch_watch_armed = True

        should_inject = (
            self._config.features.episode_correlation_enabled
            and not current.context_injected
            and had_approach_before
            and self._is_porch_event(event)
        )
        if should_inject:
            current.context_injected = True

        is_multi_zone = (
            len(current.distinct_locations()) >= self._config.thresholds.multi_zone_anomaly_count
            and not current.has_known_plate()
        )

        self._active_episode = current
        self._store.upsert_episode(current)

        return CorrelationResult(
            episode=current,
            is_new_episode=is_new,
            should_inject_context=should_inject,
            unknown_plate_repeat_count=repeat_count,
            is_repeat_plate=is_repeat_plate,
            is_multi_zone_anomaly=is_multi_zone,
            porch_watch_armed=porch_watch_armed,
        )

    def clear_porch_watches(self, *, reason: str, now: float) -> int:
        return self._store.clear_active_porch_watches(reason=reason, now=now)

    def overdue_porch_watches(self, now: float) -> list[PorchWatchRecord]:
        return self._store.list_overdue_porch_watches(now)

    def mark_porch_watch_alerted(self, episode_id: str) -> None:
        self._store.mark_porch_watch_alerted(episode_id)
