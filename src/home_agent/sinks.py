"""External I/O clients: Home Assistant WS mirror, guarded action sink, voice client, and digest summarizer."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import httpx
import websockets

from home_agent.policy import SafetyViolationError, sanitize_context_key, validate_ha_service_safety
from home_agent.settings import DigestConfig, VoiceAgentConfig

logger = logging.getLogger(__name__)

StateChangeCallback = Callable[[str, str | None, str | None, Mapping[str, Any]], Awaitable[None] | None]

_HANDSHAKE_TIMEOUT_SECONDS = 10.0
_HA_WS_MAX_SIZE = 16 * 1024 * 1024
_VOICE_ACTION_MAP: dict[str, str] = {
    "leave_at_door": "REPLY",
    "be_right_there": "WAIT",
    "leave": "LEAVE",
    "ask_reason": "ASK_REASON",
    "stop": "STOP",
}


@dataclass(frozen=True, slots=True)
class SinkResult:
    """Outcome of a shadow-mode skip or executed external call."""

    executed: bool
    mode: str
    reason: str
    status_code: int | None = None
    error: str | None = None


def _http_to_ws_url(ha_url: str) -> str:
    clean = ha_url.strip().rstrip("/")
    if clean.startswith("https://"):
        ws_base = "wss://" + clean[len("https://") :]
    elif clean.startswith("http://"):
        ws_base = "ws://" + clean[len("http://") :]
    elif clean.startswith(("ws://", "wss://")):
        ws_base = clean
    else:
        ws_base = "ws://" + clean
    return ws_base if ws_base.endswith("/api/websocket") else f"{ws_base}/api/websocket"


class HomeAssistantStateMirror:
    """Read-only Home Assistant WebSocket mirror with subscribe-before-get_states ordering."""

    def __init__(
        self,
        *,
        ha_url: str,
        ha_token: str,
        watched_entities: list[str] | None = None,
        on_state_change: StateChangeCallback | None = None,
        handshake_timeout: float = _HANDSHAKE_TIMEOUT_SECONDS,
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
    ) -> None:
        self._ws_url = _http_to_ws_url(ha_url)
        self._ha_token = ha_token
        self._watched = set(watched_entities) if watched_entities else set()
        self._on_state_change = on_state_change
        self._handshake_timeout = handshake_timeout
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff

        self.states: dict[str, str] = {}
        self.attributes: dict[str, dict[str, Any]] = {}
        self.connected = False
        self.hydrated = False
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if not self._ha_token:
            logger.info("HA_TOKEN not configured; HomeAssistantStateMirror disabled.")
            return
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="ha-state-mirror")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.connected = False

    def snapshot(self) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        return dict(self.states), {k: dict(v) for k, v in self.attributes.items()}

    def _should_track(self, entity_id: str) -> bool:
        return not self._watched or entity_id in self._watched

    async def _apply_state_record(self, record: Mapping[str, Any], *, notify: bool) -> None:
        entity_id = str(record.get("entity_id") or "").strip()
        if not entity_id or not self._should_track(entity_id):
            return
        old_state = self.states.get(entity_id)
        raw_state = record.get("state")
        new_state = "" if raw_state is None else str(raw_state)
        raw_attrs = record.get("attributes")
        attrs = dict(raw_attrs) if isinstance(raw_attrs, Mapping) else {}
        self.states[entity_id] = new_state
        self.attributes[entity_id] = attrs

        if notify and self._on_state_change is not None:
            maybe_coro = self._on_state_change(entity_id, old_state, new_state, attrs)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

    async def _recv_json(self, ws: Any) -> dict[str, Any]:
        raw = await asyncio.wait_for(ws.recv(), timeout=self._handshake_timeout)
        data: Any = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object from Home Assistant WebSocket")
        return data

    async def _connect_and_stream(self) -> None:
        async with websockets.connect(
            self._ws_url,
            ping_interval=30,
            ping_timeout=15,
            max_size=_HA_WS_MAX_SIZE,
        ) as ws:
            auth_req = await self._recv_json(ws)
            if auth_req.get("type") != "auth_required":
                raise RuntimeError(f"Unexpected HA WS greeting: {auth_req.get('type')!r}")

            await ws.send(json.dumps({"type": "auth", "access_token": self._ha_token}))
            auth_resp = await self._recv_json(ws)
            if auth_resp.get("type") != "auth_ok":
                raise PermissionError(f"HA WS authentication failed: {auth_resp.get('message', '')}")

            self.connected = True
            self.hydrated = False

            # Critical ordering: subscribe_events BEFORE get_states to avoid missed transitions.
            sub_id = 1
            await ws.send(
                json.dumps(
                    {
                        "id": sub_id,
                        "type": "subscribe_events",
                        "event_type": "state_changed",
                    }
                )
            )
            sub_ack = await self._recv_json(ws)
            if not sub_ack.get("success", False):
                raise RuntimeError(f"HA WS subscribe_events failed: {sub_ack}")

            get_states_id = 2
            await ws.send(json.dumps({"id": get_states_id, "type": "get_states"}))

            pending_events: list[Mapping[str, Any]] = []
            while not self._stop_event.is_set():
                if not self.hydrated:
                    msg = await self._recv_json(ws)
                else:
                    raw = await ws.recv()
                    parsed: Any = json.loads(raw)
                    if not isinstance(parsed, dict):
                        continue
                    msg = parsed

                msg_type = msg.get("type")
                if msg_type == "result" and msg.get("id") == get_states_id:
                    if not msg.get("success", False):
                        raise RuntimeError(f"HA WS get_states failed: {msg}")
                    result_list = msg.get("result")
                    if isinstance(result_list, list):
                        for item in result_list:
                            if isinstance(item, Mapping):
                                await self._apply_state_record(item, notify=False)
                    self.hydrated = True
                    # Replay any state_changed events received during hydration.
                    for queued in pending_events:
                        await self._apply_state_record(queued, notify=True)
                    pending_events.clear()
                elif msg_type == "event":
                    event_obj = msg.get("event")
                    if not isinstance(event_obj, Mapping):
                        continue
                    data_obj = event_obj.get("data")
                    if not isinstance(data_obj, Mapping):
                        continue
                    new_state = data_obj.get("new_state")
                    if not isinstance(new_state, Mapping):
                        continue
                    if not self.hydrated:
                        pending_events.append(new_state)
                    else:
                        await self._apply_state_record(new_state, notify=True)

    async def _run_loop(self) -> None:
        backoff = self._initial_backoff
        while not self._stop_event.is_set():
            try:
                await self._connect_and_stream()
                backoff = self._initial_backoff
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                self.hydrated = False
                logger.warning("HA WS mirror error (%s); retrying in %.1fs", exc, backoff)
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                backoff = min(backoff * 2.0, self._max_backoff)
        self.connected = False


class HomeAssistantActionSink:
    """Guarded Home Assistant REST service sink enforcing hard safety rules and passive mode."""

    def __init__(
        self,
        *,
        ha_url: str,
        ha_token: str,
        passive_mode: bool = True,
        timeout_seconds: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._ha_url = ha_url.strip().rstrip("/")
        self._ha_token = ha_token
        self.passive_mode = passive_mode
        self._timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=4.5),
        )
        self.shadow_skips = 0
        self.executed_calls = 0
        self.blocked_calls = 0

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def call_service(
        self,
        domain: str,
        service: str,
        payload: Mapping[str, Any] | None = None,
    ) -> SinkResult:
        """Invoke a Home Assistant service after safety checks and passive_mode gate."""
        try:
            validate_ha_service_safety(domain, service)
        except SafetyViolationError:
            self.blocked_calls += 1
            raise

        if self.passive_mode:
            self.shadow_skips += 1
            return SinkResult(executed=False, mode="shadow", reason="passive_mode")

        if not self._ha_token or not self._ha_url:
            return SinkResult(
                executed=False,
                mode="error",
                reason="ha_not_configured",
                error="Missing HA_URL or HA_TOKEN",
            )

        url = f"{self._ha_url}/api/services/{domain.strip().lower()}/{service.strip().lower()}"
        headers = {
            "Authorization": f"Bearer {self._ha_token}",
            "Content-Type": "application/json",
        }
        try:
            resp = await self._client.post(url, json=dict(payload or {}), headers=headers)
            resp.raise_for_status()
            self.executed_calls += 1
            return SinkResult(
                executed=True,
                mode="executed",
                reason="ok",
                status_code=resp.status_code,
            )
        except httpx.HTTPError as exc:
            logger.warning("HA service %s.%s failed: %s", domain, service, exc)
            return SinkResult(
                executed=False,
                mode="error",
                reason="http_error",
                error=str(exc),
            )


class VoiceAgentClient:
    """Guarded HTTP client for pushing context and owner utterances to the peer voice agent."""

    def __init__(
        self,
        *,
        config: VoiceAgentConfig,
        token: str,
        passive_mode: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._token = token
        self.passive_mode = passive_mode
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=config.timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=4.5),
        )
        self.shadow_skips = 0
        self.executed_calls = 0

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _request(self, method: str, path: str, payload: Mapping[str, Any]) -> SinkResult:
        if self.passive_mode:
            self.shadow_skips += 1
            return SinkResult(executed=False, mode="shadow", reason="passive_mode")

        base = self._config.base_url.strip().rstrip("/")
        if not base:
            return SinkResult(
                executed=False,
                mode="error",
                reason="voice_agent_not_configured",
                error="Missing voice_agent.base_url",
            )
        url = f"{base}/{path.lstrip('/')}"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            resp = await self._client.request(method, url, json=dict(payload), headers=headers)
            resp.raise_for_status()
            self.executed_calls += 1
            return SinkResult(
                executed=True,
                mode="executed",
                reason="ok",
                status_code=resp.status_code,
            )
        except httpx.HTTPError as exc:
            logger.warning("Voice agent %s %s failed: %s", method, path, exc)
            return SinkResult(
                executed=False,
                mode="error",
                reason="http_error",
                error=str(exc),
            )

    async def push_context(self, payload: Mapping[str, Any]) -> SinkResult:
        raw_key = payload.get("key")
        if not raw_key:
            ep_id = str(payload.get("episode_id") or "").strip()
            raw_key = f"home_agent_{ep_id}" if ep_id else "perimeter_episode"
        key = sanitize_context_key(str(raw_key))

        raw_note = payload.get("note")
        if raw_note is None:
            raw_note = payload.get("context", "")
        note = str(raw_note).strip()[:300]

        raw_ttl = payload.get("ttl_seconds")
        ttl_seconds: float | None = None
        if isinstance(raw_ttl, (int, float)) and not isinstance(raw_ttl, bool):
            ttl_val = float(raw_ttl)
            if math.isfinite(ttl_val) and ttl_val > 0.0:
                ttl_seconds = min(ttl_val, 86400.0)

        path = f"{self._config.context_path.rstrip('/')}/{key}"
        body = {"note": note, "ttl_seconds": ttl_seconds}
        return await self._request("PUT", path, body)

    async def send_owner_utterance(self, payload: Mapping[str, Any]) -> SinkResult:
        raw_action = str(payload.get("action") or "REPLY").strip()
        action = _VOICE_ACTION_MAP.get(raw_action.lower(), raw_action.upper())
        session_id = str(payload.get("session_id") or payload.get("episode_id") or "").strip()
        raw_reply = payload.get("reply_text")
        if raw_reply is None:
            raw_reply = payload.get("utterance", "")
        reply_text = str(raw_reply).strip()

        body = {
            "session_id": session_id,
            "action": action,
            "reply_text": reply_text,
        }
        return await self._request("POST", self._config.owner_utterance_path, body)


class DigestSummarizer:
    """Optional read-only OpenAI-compatible daily digest summarizer with deterministic fallback."""

    def __init__(
        self,
        *,
        config: DigestConfig,
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=config.timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=4.5),
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @staticmethod
    def deterministic_summary(stats: Mapping[str, Any]) -> str:
        flights = int(stats.get("flight_events", 0) or 0)
        flight_part = f", {flights} flights" if flights > 0 else ""
        return (
            f"Daily digest: {stats.get('episodes', 0)} episodes, "
            f"{stats.get('deliveries', 0)} deliveries, "
            f"{stats.get('urgent_events', 0)} urgent events, "
            f"{stats.get('unknown_plates', 0)} unknown plates"
            f"{flight_part}, "
            f"{stats.get('decisions_shadow', 0)} shadow / "
            f"{stats.get('decisions_executed', 0)} executed decisions."
        )

    async def summarize(self, stats: Mapping[str, Any]) -> str:
        fallback = self.deterministic_summary(stats)
        if not (self._config.enabled and self._config.llm_base_url and self._config.llm_model):
            return fallback

        url = f"{self._config.llm_base_url.rstrip('/')}/v1/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = {
            "model": self._config.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Summarize these daily household coordinator metrics in 2 concise sentences.",
                },
                {"role": "user", "content": json.dumps(dict(stats), sort_keys=True)},
            ],
            "temperature": 0.2,
            "max_tokens": 160,
        }
        try:
            resp = await self._client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            data: Any = resp.json()
            if isinstance(data, dict):
                choices = data.get("choices")
                if isinstance(choices, list) and choices:
                    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if isinstance(content, str):
                        text = content.strip()
                        if text:
                            return text
        except Exception as exc:
            logger.warning("Digest LLM summary failed (%s); using deterministic fallback.", exc)
        return fallback
