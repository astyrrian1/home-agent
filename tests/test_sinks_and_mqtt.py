"""Tests for guarded sinks, digest fallback, MQTT discovery/LWT payloads, and WS mirror ordering."""

from __future__ import annotations

import json
from contextlib import suppress
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from home_agent.mqtt_watcher import (
    MqttWatcher,
    build_activity_feed_payload,
    build_discovery_payload,
    truncate_summary,
)
from home_agent.policy import FORBIDDEN_HA_SERVICES, SafetyViolationError
from home_agent.settings import DigestConfig, MqttConfig, VoiceAgentConfig
from home_agent.sinks import (
    DigestSummarizer,
    HomeAssistantActionSink,
    HomeAssistantStateMirror,
    VoiceAgentClient,
)


async def test_passive_mode_zero_http_calls_for_ha_and_voice() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ha_sink = HomeAssistantActionSink(
            ha_url="http://127.0.0.1:8123",
            ha_token="tok-placeholder",
            passive_mode=True,
            client=client,
        )
        voice = VoiceAgentClient(
            config=VoiceAgentConfig(base_url="http://127.0.0.1:8192"),
            token="voice-placeholder",
            passive_mode=True,
            client=client,
        )
        r1 = await ha_sink.call_service("notify", "mobile_primary", {"message": "hi"})
        r2 = await voice.push_context({"context": "driveway"})
        r3 = await voice.send_owner_utterance({"utterance": "leave at door"})

    assert calls == []
    assert r1.executed is False
    assert r1.mode == "shadow"
    assert r2.executed is False
    assert r2.mode == "shadow"
    assert r3.executed is False
    assert r3.mode == "shadow"
    assert ha_sink.shadow_skips == 1
    assert voice.shadow_skips == 2


async def test_ha_sink_rejects_forbidden_services_even_when_active() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ha_sink = HomeAssistantActionSink(
            ha_url="http://127.0.0.1:8123",
            ha_token="tok-placeholder",
            passive_mode=False,
            client=client,
        )
        for dom, svc in FORBIDDEN_HA_SERVICES:
            with pytest.raises(SafetyViolationError):
                await ha_sink.call_service(dom, svc, {"entity_id": "x.y"})

        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("climate", "set_temperature", {"temperature": 72})

        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("alarm_control_panel", "alarm_arm_away", {})

        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("lock", "lock", {"entity_id": "lock.front_gate"})

    assert calls == []
    assert ha_sink.blocked_calls == 6


async def test_ha_sink_active_allowed_service_calls_rest() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json=[])

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ha_sink = HomeAssistantActionSink(
            ha_url="http://127.0.0.1:8123",
            ha_token="tok-placeholder",
            passive_mode=False,
            client=client,
        )
        res = await ha_sink.call_service("light", "turn_on", {"entity_id": "light.front_porch"})

    assert res.executed is True
    assert seen == ["POST /api/services/light/turn_on"]


async def test_ha_sink_blocks_path_traversal_segments() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=[])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ha_sink = HomeAssistantActionSink(
            ha_url="http://127.0.0.1:8123",
            ha_token="tok-placeholder",
            passive_mode=False,
            client=client,
        )
        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("notify/../lock", "unlock", {})
        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("light", "turn_on?x=1", {})
        with pytest.raises(SafetyViolationError):
            await ha_sink.call_service("light", "turn_on#bad", {})
    assert calls == []
    assert ha_sink.blocked_calls == 3


async def test_voice_agent_client_exact_wire_contract() -> None:
    captured: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    cfg = VoiceAgentConfig()
    assert cfg.base_url == "http://127.0.0.1:8189"
    assert cfg.context_path == "/v1/context"
    assert cfg.owner_utterance_path == "/v1/events/owner-action"

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        voice = VoiceAgentClient(config=cfg, token="vtok", passive_mode=False, client=client)
        r_ctx = await voice.push_context(
            {"episode_id": "ep/123:abc", "note": "x" * 350, "ttl_seconds": 180.0}
        )
        assert r_ctx.executed is True

        r_reply = await voice.send_owner_utterance(
            {"session_id": "sess-1", "action": "leave_at_door", "reply_text": "Leave it please."}
        )
        r_wait = await voice.send_owner_utterance(
            {"session_id": "sess-1", "action": "be_right_there", "reply_text": "One moment."}
        )
        r_leave = await voice.send_owner_utterance({"session_id": "sess-1", "action": "leave"})
        r_ask = await voice.send_owner_utterance({"session_id": "sess-1", "action": "ask_reason"})
        assert all(r.executed for r in (r_reply, r_wait, r_leave, r_ask))

    assert captured[0][0] == "PUT"
    assert captured[0][1] == "/v1/context/home_agent_ep_123_abc"
    assert len(captured[0][2]["note"]) == 300
    assert captured[0][2]["ttl_seconds"] == 180.0

    assert captured[1] == (
        "POST",
        "/v1/events/owner-action",
        {"session_id": "sess-1", "action": "REPLY", "reply_text": "Leave it please."},
    )
    assert captured[2] == (
        "POST",
        "/v1/events/owner-action",
        {"session_id": "sess-1", "action": "WAIT", "reply_text": "One moment."},
    )
    assert captured[3] == (
        "POST",
        "/v1/events/owner-action",
        {"session_id": "sess-1", "action": "LEAVE", "reply_text": ""},
    )
    assert captured[4] == (
        "POST",
        "/v1/events/owner-action",
        {"session_id": "sess-1", "action": "ASK_REASON", "reply_text": ""},
    )


async def test_ha_ws_mirror_max_size_and_subscribe_before_get_states() -> None:
    connect_kwargs: dict[str, Any] = {}
    sent_types: list[str] = []

    class FakeWS:
        def __init__(self) -> None:
            self._inbox = [
                json.dumps({"type": "auth_required"}),
                json.dumps({"type": "auth_ok"}),
                json.dumps({"id": 1, "type": "result", "success": True}),
                json.dumps(
                    {
                        "id": 2,
                        "type": "result",
                        "success": True,
                        "result": [{"entity_id": "person.resident_1", "state": "home", "attributes": {}}],
                    }
                ),
            ]

        async def __aenter__(self) -> FakeWS:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            sent_types.append(str(msg.get("type")))

        async def recv(self) -> str:
            if self._inbox:
                return self._inbox.pop(0)
            mirror._stop_event.set()
            raise RuntimeError("done")

    def fake_connect(url: str, **kwargs: Any) -> FakeWS:
        del url
        connect_kwargs.update(kwargs)
        return FakeWS()

    mirror = HomeAssistantStateMirror(ha_url="http://127.0.0.1:8123", ha_token="tok")
    with patch("home_agent.sinks.websockets.connect", side_effect=fake_connect), suppress(RuntimeError):
        await mirror._connect_and_stream()

    assert connect_kwargs.get("max_size", 0) >= 16 * 1024 * 1024
    assert sent_types == ["auth", "subscribe_events", "get_states"]


async def test_digest_summarizer_fallback_and_llm_path() -> None:
    stats: dict[str, Any] = {
        "episodes": 4,
        "deliveries": 2,
        "urgent_events": 0,
        "unknown_plates": 1,
        "decisions_shadow": 9,
        "decisions_executed": 0,
    }
    fallback_only = DigestSummarizer(config=DigestConfig(llm_base_url="", llm_model=""))
    text = await fallback_only.summarize(stats)
    await fallback_only.close()
    assert "4 episodes" in text
    assert "2 deliveries" in text

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Quiet day with two deliveries."}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = DigestSummarizer(
            config=DigestConfig(llm_base_url="http://127.0.0.1:8080", llm_model="local"),
            client=client,
        )
        llm_text = await llm.summarize(stats)
    assert llm_text == "Quiet day with two deliveries."


def test_mqtt_discovery_and_truncation() -> None:
    cfg = MqttConfig()
    topic, payload = build_discovery_payload(cfg)
    assert topic == "homeassistant/sensor/home_agent_activity_feed/config"
    assert payload["value_template"] == "{{ value_json.summary | truncate(250, true, '...') }}"
    assert payload["availability_topic"] == "home_agent/status"
    assert payload["json_attributes_topic"] == "home_agent/decisions/activity_feed"
    assert payload["device"]["identifiers"] == ["home_agent_coordinator"]

    long_summary = "A" * 320
    feed = build_activity_feed_payload(long_summary, {"mode": "shadow"})
    assert len(feed["summary"]) == 250
    assert feed["summary"].endswith("...")
    assert truncate_summary("short text") == "short text"


def test_mqtt_watcher_configures_lwt_and_publishes_decisions() -> None:
    watcher = MqttWatcher(
        host="127.0.0.1",
        port=1883,
        client_id="home-agent-test",
        config=MqttConfig(),
    )
    published: list[tuple[str, str, int, bool]] = []

    def fake_publish(topic: str, payload: str | None = None, qos: int = 0, retain: bool = False) -> None:
        published.append((topic, str(payload), qos, retain))

    watcher._client.publish = fake_publish  # type: ignore[method-assign]
    watcher.publish_decision("routing", {"mode": "shadow"})
    assert published[0][0] == "home_agent/decisions/routing"
    assert published[0][3] is False
    assert published[1][0] == "home_agent/decisions/latest"
    assert published[1][3] is True
    assert json.loads(published[1][1])["mode"] == "shadow"
    assert watcher._client._will_topic == b"home_agent/status"
    assert watcher._client._will_payload == b"offline"
