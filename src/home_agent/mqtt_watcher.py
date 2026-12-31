"""paho-mqtt client with LWT, reconnect re-subscription, decision publishing, and HA discovery."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from home_agent.settings import MqttConfig

logger = logging.getLogger(__name__)

_ACTIVITY_FEED_OBJECT_ID = "home_agent_activity_feed"
_ACTIVITY_FEED_MAX_LEN = 250


def truncate_summary(summary: str, max_len: int = _ACTIVITY_FEED_MAX_LEN) -> str:
    """Truncate activity feed summary cleanly to <= max_len characters."""
    clean = " ".join(summary.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def build_discovery_payload(config: MqttConfig) -> tuple[str, dict[str, Any]]:
    """Build Home Assistant MQTT Discovery topic and payload for sensor.home_agent_activity_feed."""
    prefix = config.discovery_prefix.strip("/")
    discovery_topic = f"{prefix}/sensor/{_ACTIVITY_FEED_OBJECT_ID}/config"
    state_topic = f"{config.decision_prefix.strip('/')}/activity_feed"
    payload: dict[str, Any] = {
        "name": config.feed_sensor_name,
        "unique_id": _ACTIVITY_FEED_OBJECT_ID,
        "object_id": _ACTIVITY_FEED_OBJECT_ID,
        "state_topic": state_topic,
        "json_attributes_topic": state_topic,
        "value_template": "{{ value_json.summary | truncate(250, true, '...') }}",
        "availability_topic": config.availability_topic,
        "payload_available": "online",
        "payload_not_available": "offline",
        "device": {
            "identifiers": ["home_agent_coordinator"],
            "name": "Home Agent Coordinator",
            "manufacturer": "home-agent",
            "model": "Event Coordinator Sidecar",
        },
    }
    return discovery_topic, payload


def build_activity_feed_payload(
    summary: str,
    attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build activity feed state JSON with truncated summary <= 250 chars."""
    payload: dict[str, Any] = dict(attributes or {})
    payload["summary"] = truncate_summary(summary)
    return payload


class MqttWatcher:
    """Thread-safe MQTT watcher forwarding inbound messages to an asyncio.Queue."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        client_id: str,
        config: MqttConfig,
        username: str = "",
        password: str = "",
        queue_maxsize: int = 1000,
    ) -> None:
        self._host = host
        self._port = port
        self._config = config
        self._username = username
        self._password = password
        self._loop: asyncio.AbstractEventLoop | None = None
        self.queue: asyncio.Queue[tuple[str, bytes]] = asyncio.Queue(maxsize=queue_maxsize)
        self.connected = False
        self.dropped_messages = 0

        self._client = mqtt.Client(
            callback_api_version=CallbackAPIVersion.VERSION2,
            client_id=client_id,
        )
        if self._username:
            self._client.username_pw_set(self._username, self._password or None)
        self._client.will_set(
            self._config.availability_topic,
            payload="offline",
            qos=1,
            retain=True,
        )
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._started = False

    def _topics_to_subscribe(self) -> list[tuple[str, int]]:
        seen: set[str] = set()
        topics: list[tuple[str, int]] = []
        for topic in (*self._config.subscribe_topics, *self._config.status_topics):
            clean = topic.strip()
            if clean and clean not in seen:
                seen.add(clean)
                topics.append((clean, 1))
        return topics

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        del userdata, flags, properties
        if getattr(reason_code, "is_failure", False):
            logger.warning("MQTT connection rejected: %s", reason_code)
            self.connected = False
            return
        self.connected = True
        client.publish(self._config.availability_topic, payload="online", qos=1, retain=True)
        topics = self._topics_to_subscribe()
        if topics:
            client.subscribe(topics)
        self.publish_discovery()

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        disconnect_flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        del client, userdata, disconnect_flags, reason_code, properties
        self.connected = False

    def _enqueue(self, topic: str, payload: bytes) -> None:
        try:
            self.queue.put_nowait((topic, payload))
        except asyncio.QueueFull:
            self.dropped_messages += 1
            logger.warning("MQTT inbound queue full; dropped message on %s", topic)

    def _on_message(self, client: mqtt.Client, userdata: Any, message: mqtt.MQTTMessage) -> None:
        del client, userdata
        if self._loop is None or self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(self._enqueue, message.topic, bytes(message.payload))

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self._host:
            logger.info("MQTT_HOST empty; MqttWatcher disabled.")
            return
        if self._started:
            return
        self._client.connect_async(self._host, self._port, keepalive=60)
        self._client.loop_start()
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        with suppress(Exception):
            info = self._client.publish(
                self._config.availability_topic,
                payload="offline",
                qos=1,
                retain=True,
            )
            if info is not None and hasattr(info, "wait_for_publish"):
                info.wait_for_publish(timeout=1.0)
        with suppress(Exception):
            self._client.disconnect()
        self._client.loop_stop()
        self.connected = False
        self._started = False

    def publish_discovery(self) -> None:
        discovery_topic, payload = build_discovery_payload(self._config)
        self._client.publish(
            discovery_topic,
            payload=json.dumps(payload),
            qos=1,
            retain=True,
        )

    def publish_decision(self, category: str, payload: Mapping[str, Any]) -> None:
        prefix = self._config.decision_prefix.strip("/")
        cat = category.strip("/") or "general"
        encoded = json.dumps(dict(payload))
        self._client.publish(f"{prefix}/{cat}", payload=encoded, qos=0, retain=False)
        self._client.publish(f"{prefix}/latest", payload=encoded, qos=0, retain=True)

    def publish_activity_feed(
        self,
        summary: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = build_activity_feed_payload(summary, attributes)
        state_topic = f"{self._config.decision_prefix.strip('/')}/activity_feed"
        self._client.publish(state_topic, payload=json.dumps(payload), qos=0, retain=True)
        return payload
