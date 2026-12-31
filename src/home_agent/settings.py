"""Configuration models, environment settings, and overlay loader."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]+")


def normalize_plate(raw: str) -> str:
    """Normalize a license plate string to uppercase alphanumeric characters."""
    return _PLATE_CLEAN_RE.sub("", raw.upper())


class FeatureToggles(BaseModel):
    """Per-capability feature toggles. All default True while passive_mode=True keeps them shadow-only."""

    model_config = ConfigDict(extra="forbid")

    episode_correlation_enabled: bool = True
    room_routing_enabled: bool = True
    doorbell_callbacks_enabled: bool = True
    media_duck_enabled: bool = True
    porch_watch_enabled: bool = True
    plate_anomaly_enabled: bool = True
    emergency_fast_path_enabled: bool = True
    entry_watchdog_enabled: bool = True
    daily_digest_enabled: bool = True
    ops_watchdog_enabled: bool = True


class EntryMonitorConfig(BaseModel):
    """Configuration for a monitored door, garage door, or gate (alert-only)."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    display_name: str
    kind: Literal["garage", "gate", "door", "window", "other"] = "garage"
    open_timeout_seconds: int = Field(default=900, ge=1)
    alert_in_quiet_hours: bool = True
    alert_when_away: bool = True


class HouseConfig(BaseModel):
    """Household entities used for presence, quiet hours, entry monitoring, and emergency lights."""

    model_config = ConfigDict(extra="forbid")

    residents: list[str] = Field(default_factory=list)
    occupied_entity: str | None = None
    quiet_hours_entity: str | None = None
    guest_mode_entity: str | None = None
    alarm_entity: str | None = None
    front_door_entity: str | None = None
    entry_monitors: list[EntryMonitorConfig] = Field(default_factory=list)
    exterior_lights: list[str] = Field(default_factory=list)

    @field_validator("exterior_lights")
    @classmethod
    def _validate_exterior_lights(cls, values: list[str]) -> list[str]:
        for entity_id in values:
            clean = entity_id.strip()
            if not clean.startswith("light.") or len(clean) <= len("light."):
                raise ValueError(
                    f"exterior_lights entries must be valid light.* entity IDs, got {entity_id!r}"
                )
        return values


class RoomConfig(BaseModel):
    """Room presence and output mapping for room-aware routing and media ducking."""

    model_config = ConfigDict(extra="forbid")

    room_id: str
    display_name: str
    presence_entities: list[str] = Field(default_factory=list)
    speaker_entity: str | None = None
    media_player_entities: list[str] = Field(default_factory=list)


class NotificationsConfig(BaseModel):
    """Notification services and actionable callback settings."""

    model_config = ConfigDict(extra="forbid")

    mobile_services: list[str] = Field(default_factory=list)
    backup_services: list[str] = Field(default_factory=list)
    default_speaker_service: str | None = None
    callback_action_prefix: str = "home_agent"
    callback_webhook_url: str = ""


class MqttConfig(BaseModel):
    """MQTT topic subscriptions, decision publishing, and Home Assistant discovery settings."""

    model_config = ConfigDict(extra="forbid")

    subscribe_topics: list[str] = Field(
        default_factory=lambda: [
            "home_voice_agent/events/#",
            "perimeter/events/#",
            "perimeter/audio/#",
            "perimeter/lpr/#",
        ]
    )
    status_topics: list[str] = Field(
        default_factory=lambda: [
            "home_voice_agent/status",
            "perimeter/status",
        ]
    )
    decision_prefix: str = "home_agent/decisions"
    availability_topic: str = "home_agent/status"
    discovery_prefix: str = "homeassistant"
    feed_sensor_name: str = "Home Agent Activity Feed"


class VoiceAgentConfig(BaseModel):
    """Peer voice agent HTTP endpoint settings."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://127.0.0.1:8189"
    context_path: str = "/v1/context"
    owner_utterance_path: str = "/v1/events/owner-action"
    timeout_seconds: float = Field(default=5.0, gt=0.0)


class DigestConfig(BaseModel):
    """Daily read-only digest schedule and optional LLM summarizer settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    hour_local: int = Field(default=20, ge=0, le=23)
    minute_local: int = Field(default=30, ge=0, le=59)
    timezone: str = "UTC"
    llm_base_url: str = ""
    llm_model: str = ""
    timeout_seconds: float = Field(default=15.0, gt=0.0)


class ThresholdsConfig(BaseModel):
    """Numeric correlation, anomaly, watchdog, media, and retention thresholds."""

    model_config = ConfigDict(extra="forbid")

    episode_window_seconds: int = Field(default=180, ge=1)
    porch_watch_seconds: int = Field(default=900, ge=1)
    repeat_plate_count: int = Field(default=3, ge=2)
    repeat_plate_window_seconds: int = Field(default=1800, ge=1)
    ops_offline_grace_seconds: int = Field(default=120, ge=1)
    multi_zone_anomaly_count: int = Field(default=3, ge=2)
    media_duck_level: float = Field(default=0.15, ge=0.0, le=1.0)
    retention_days: int = Field(default=30, ge=1)
    resident_arrival_suppress_seconds: int = Field(default=300, ge=0)


class HomeAgentConfig(BaseModel):
    """Top-level YAML overlay configuration for home-agent."""

    model_config = ConfigDict(extra="forbid")

    passive_mode: bool = True
    features: FeatureToggles = Field(default_factory=FeatureToggles)
    house: HouseConfig = Field(default_factory=HouseConfig)
    rooms: list[RoomConfig] = Field(default_factory=list)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    known_plates: dict[str, str] = Field(default_factory=dict)
    mqtt: MqttConfig = Field(default_factory=MqttConfig)
    voice_agent: VoiceAgentConfig = Field(default_factory=VoiceAgentConfig)
    digest: DigestConfig = Field(default_factory=DigestConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)

    def normalized_known_plates(self) -> dict[str, str]:
        """Return known license plates keyed by uppercase alphanumeric plate."""
        return {
            norm: label
            for plate, label in self.known_plates.items()
            if (norm := normalize_plate(plate))
        }

    def watched_entities(self) -> list[str]:
        """Return deduplicated sorted Home Assistant entity IDs to mirror."""
        entities: set[str] = set()
        entities.update(self.house.residents)
        for optional_entity in (
            self.house.occupied_entity,
            self.house.quiet_hours_entity,
            self.house.guest_mode_entity,
            self.house.alarm_entity,
            self.house.front_door_entity,
        ):
            if optional_entity:
                entities.add(optional_entity)
        for entry in self.house.entry_monitors:
            entities.add(entry.entity_id)
        entities.update(self.house.exterior_lights)
        for room in self.rooms:
            entities.update(room.presence_entities)
            if room.speaker_entity:
                entities.add(room.speaker_entity)
            entities.update(room.media_player_entities)
        return sorted(e for e in entities if e)


class EnvSettings(BaseSettings):
    """Environment-backed runtime settings and credentials."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    ha_url: str = "http://127.0.0.1:8123"
    ha_token: str = ""
    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = Field(default=1883, ge=1, le=65535)
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_client_id: str = "home-agent"
    event_api_token: str = ""
    voice_agent_token: str = ""
    digest_llm_api_key: str = ""
    home_agent_host: str = "127.0.0.1"
    home_agent_port: int = Field(default=8193, ge=1, le=65535)
    home_agent_db_path: str = "/data/home_agent.db"
    home_agent_config_path: str = ""
    home_agent_overlay_dir: str = "/overlay"


def resolve_config_path(
    config_path: str | Path | None = None,
    overlay_dir: str | Path | None = None,
) -> Path | None:
    """Resolve the overlay YAML config path, if specified or present."""
    if config_path is not None and str(config_path).strip():
        return Path(config_path)
    env_cfg = os.environ.get("HOME_AGENT_CONFIG_PATH", "").strip()
    if env_cfg:
        return Path(env_cfg)
    base_dir = (
        Path(overlay_dir)
        if overlay_dir is not None and str(overlay_dir).strip()
        else Path(os.environ.get("HOME_AGENT_OVERLAY_DIR", "/overlay"))
    )
    candidate = base_dir / "home-agent.yaml"
    if candidate.exists():
        return candidate
    return None


def load_config(
    config_path: str | Path | None = None,
    overlay_dir: str | Path | None = None,
) -> HomeAgentConfig:
    """Load and validate HomeAgentConfig from YAML, defaulting safely to passive_mode=True."""
    resolved = resolve_config_path(config_path=config_path, overlay_dir=overlay_dir)
    if resolved is None:
        return HomeAgentConfig()
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    loaded: Any = yaml.safe_load(raw_text)
    if loaded is None:
        return HomeAgentConfig()
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping in {resolved}")
    return HomeAgentConfig.model_validate(loaded)
