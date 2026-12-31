"""FastAPI application and runtime orchestrator for home-agent."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from home_agent.episodes import (
    EpisodeCorrelator,
    EpisodeStore,
    NormalizedEvent,
    parse_mqtt_event,
)
from home_agent.mqtt_watcher import MqttWatcher
from home_agent.policy import (
    HouseState,
    ProposedAction,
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
    validate_action_safety,
)
from home_agent.settings import EnvSettings, HomeAgentConfig, load_config
from home_agent.sinks import (
    DigestSummarizer,
    HomeAssistantActionSink,
    HomeAssistantStateMirror,
    SinkResult,
    VoiceAgentClient,
)

logger = logging.getLogger(__name__)


class TTLDedupe:
    """Bounded TTL deduplication cache preventing runaway memory growth or alert spam."""

    def __init__(self, *, ttl_seconds: float = 300.0, max_entries: int = 2048) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._entries: OrderedDict[str, float] = OrderedDict()

    def seen_recently(self, key: str, now: float) -> bool:
        self._evict_expired(now)
        ts = self._entries.get(key)
        if ts is not None and now - ts < self._ttl:
            self._entries.move_to_end(key)
            return True
        self._entries[key] = now
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return False

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self._ttl
        while self._entries:
            oldest_key, oldest_ts = next(iter(self._entries.items()))
            if oldest_ts >= cutoff:
                break
            del self._entries[oldest_key]


class CallbackRequest(BaseModel):
    """Inbound payload for actionable notification callbacks."""

    action: str
    episode_id: str | None = None
    note: str | None = None


class HomeAgentRuntime:
    """Coordinates MQTT events, HA state mirroring, policy evaluation, and guarded execution."""

    def __init__(
        self,
        *,
        env: EnvSettings,
        config: HomeAgentConfig,
        store: EpisodeStore | None = None,
        ha_mirror: HomeAssistantStateMirror | None = None,
        ha_sink: HomeAssistantActionSink | None = None,
        voice_client: VoiceAgentClient | None = None,
        digest_summarizer: DigestSummarizer | None = None,
        mqtt_watcher: MqttWatcher | None = None,
    ) -> None:
        self.env = env
        self.config = config
        self.store = store or EpisodeStore(env.home_agent_db_path)
        self.correlator = EpisodeCorrelator(self.store, config)
        self.ha_mirror = ha_mirror or HomeAssistantStateMirror(
            ha_url=env.ha_url,
            ha_token=env.ha_token,
            watched_entities=config.watched_entities(),
            on_state_change=self.handle_ha_state_change,
        )
        self.ha_sink = ha_sink or HomeAssistantActionSink(
            ha_url=env.ha_url,
            ha_token=env.ha_token,
            passive_mode=config.passive_mode,
        )
        self.voice_client = voice_client or VoiceAgentClient(
            config=config.voice_agent,
            token=env.voice_agent_token,
            passive_mode=config.passive_mode,
        )
        self.digest_summarizer = digest_summarizer or DigestSummarizer(
            config=config.digest,
            api_key=env.digest_llm_api_key,
        )
        self.mqtt_watcher = mqtt_watcher or MqttWatcher(
            host=env.mqtt_host,
            port=env.mqtt_port,
            client_id=env.mqtt_client_id,
            config=config.mqtt,
            username=env.mqtt_username,
            password=env.mqtt_password,
        )

        self.dedupe = TTLDedupe(ttl_seconds=300.0, max_entries=2048)
        self._callback_dedupe = TTLDedupe(ttl_seconds=10.0, max_entries=256)
        self.events_received = 0
        self.decisions_shadow = 0
        self.decisions_executed = 0
        self.last_resident_arrival_ts: float | None = None
        self.saved_media_volumes: dict[str, float] = {}
        self._media_duck_ts: float | None = None
        self._media_duck_episode_id: str | None = None
        self.entry_open_since: dict[str, float] = {}
        self.entry_alerted: set[str] = set()
        self.component_status: dict[str, str] = {}
        self.component_offline_since: dict[str, float] = {}
        self.component_alerted: set[str] = set()
        self._last_digest_date: str | None = None
        self._last_prune_ts: float = 0.0

        self._stop_event = asyncio.Event()
        self._consumer_task: asyncio.Task[None] | None = None
        self._periodic_task: asyncio.Task[None] | None = None

    def house_state(self) -> HouseState:
        states, attributes = self.ha_mirror.snapshot()
        return HouseState(
            states=states,
            attributes=attributes,
            last_resident_arrival_ts=self.last_resident_arrival_ts,
        )

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._stop_event.clear()
        self.ha_mirror.start()
        self.mqtt_watcher.start(loop)
        self._consumer_task = asyncio.create_task(self._mqtt_consumer_loop(), name="mqtt-consumer")
        self._periodic_task = asyncio.create_task(self._periodic_loop(), name="periodic-checks")

    async def stop(self) -> None:
        self._stop_event.set()
        for task in (self._consumer_task, self._periodic_task):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._consumer_task = None
        self._periodic_task = None
        self.mqtt_watcher.stop()
        await self.ha_mirror.stop()
        await self.ha_sink.close()
        await self.voice_client.close()
        await self.digest_summarizer.close()
        self.store.close()

    async def _mqtt_consumer_loop(self) -> None:
        while not self._stop_event.is_set():
            topic, payload = await self.mqtt_watcher.queue.get()
            try:
                await self.handle_mqtt_message(topic, payload)
            except Exception:
                logger.exception("Unhandled error processing MQTT message on %s", topic)

    async def _periodic_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_periodic_checks(now=time.time())
            except Exception:
                logger.exception("Error in periodic background checks")
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)

    async def handle_ha_state_change(
        self,
        entity_id: str,
        old_state: str | None,
        new_state: str | None,
        attrs: Mapping[str, Any],
    ) -> None:
        del attrs
        now = time.time()
        new_lower = (new_state or "").strip().lower()
        old_lower = (old_state or "").strip().lower()

        if (
            entity_id in self.config.house.residents
            and new_lower == "home"
            and old_lower not in {"home", "unknown", "unavailable", ""}
        ):
            self.last_resident_arrival_ts = now
            self.correlator.clear_porch_watches(reason="resident_arrived", now=now)

        if (
            self.config.house.front_door_entity
            and entity_id == self.config.house.front_door_entity
            and new_lower in {"on", "open", "opening"}
        ):
            self.correlator.clear_porch_watches(reason="front_door_opened", now=now)

        entry_map = {e.entity_id: e for e in self.config.house.entry_monitors}
        if entity_id in entry_map:
            if new_lower in {"open", "opening", "on", "unlocked"}:
                self.entry_open_since.setdefault(entity_id, now)
            elif new_lower in {"closed", "off", "locked"}:
                self.entry_open_since.pop(entity_id, None)
                self.entry_alerted.discard(entity_id)

    async def _dispatch_action(
        self,
        action: ProposedAction,
        *,
        now: float,
        respect_dedupe: bool = True,
    ) -> SinkResult:
        validate_action_safety(action)
        if respect_dedupe and action.dedupe_key and self.dedupe.seen_recently(action.dedupe_key, now):
            return SinkResult(executed=False, mode="deduped", reason="duplicate_within_ttl")

        if action.action_kind == "noop":
            result = SinkResult(executed=False, mode="noop", reason=action.reason)
        elif action.action_kind == "ha_service":
            domain, service = action.service.split(".", 1)
            result = await self.ha_sink.call_service(domain, service, action.payload)
        elif action.action_kind == "voice_context":
            result = await self.voice_client.push_context(action.payload)
        elif action.action_kind == "voice_owner_utterance":
            result = await self.voice_client.send_owner_utterance(action.payload)
        else:
            result = SinkResult(executed=False, mode="noop", reason=f"unknown_kind:{action.action_kind}")

        if result.mode == "shadow":
            self.decisions_shadow += 1
        elif result.executed:
            self.decisions_executed += 1

        record_payload = {
            "ts": now,
            "mode": result.mode,
            "executed": result.executed,
            "action": action.to_dict(),
        }
        self.store.record_decision(
            ts=now,
            episode_id=action.episode_id,
            capability=action.capability,
            action_kind=action.action_kind,
            target=action.target,
            service=action.service,
            priority=action.priority,
            mode=result.mode,
            reason=action.reason,
            dedupe_key=action.dedupe_key,
            category=action.category,
            payload=action.payload,
        )
        try:
            self.mqtt_watcher.publish_decision(action.category, record_payload)
            self.mqtt_watcher.publish_activity_feed(
                f"[{result.mode}] {action.capability}: {action.reason}",
                {
                    "capability": action.capability,
                    "target": action.target,
                    "service": action.service,
                    "mode": result.mode,
                    "priority": action.priority,
                    "episode_id": action.episode_id,
                },
            )
        except Exception:
            logger.debug("MQTT publish skipped/failed for action %s", action.dedupe_key)
        return result

    async def _handle_status_event(self, event: NormalizedEvent, now: float) -> list[ProposedAction]:
        component = event.component or event.topic.split("/", 1)[0]
        prev = self.component_status.get(component)
        self.component_status[component] = event.status
        state = self.house_state()

        if event.status == "offline":
            self.component_offline_since.setdefault(component, event.ts)
            return []

        if event.status == "online":
            was_alerted = component in self.component_alerted
            self.component_offline_since.pop(component, None)
            self.component_alerted.discard(component)
            if prev == "offline" and was_alerted:
                actions = evaluate_ops_watchdog(
                    component,
                    0.0,
                    self.config,
                    state,
                    already_alerted=True,
                    recovered=True,
                    now=now,
                )
                for action in actions:
                    await self._dispatch_action(action, now=now, respect_dedupe=False)
                return actions
        return []

    async def _handle_flight_event(self, event: NormalizedEvent, now: float) -> list[ProposedAction]:
        raw = event.raw if isinstance(event.raw, Mapping) else {}
        hex_id = str(raw.get("hex") or "").strip().upper()
        tail = str(raw.get("tail") or "").strip().upper()
        aircraft_name = str(raw.get("aircraft_name") or "").strip()
        category = str(raw.get("category") or "").strip()
        owner = str(raw.get("local_operator") or raw.get("owner") or "").strip()
        title = str(raw.get("title") or "").strip() or (
            f"{aircraft_name or 'Aircraft'} ({tail or hex_id or 'unknown'})"
        )
        prose = str(raw.get("prose") or event.summary or title).strip()
        event_id = str(raw.get("event_id") or "").strip() or f"flight-{int(now)}-{hex_id or 'unk'}"
        dist_raw = raw.get("distance_mi")
        alt_raw = raw.get("altitude_ft")
        distance_mi = float(dist_raw) if isinstance(dist_raw, (int, float)) and not isinstance(dist_raw, bool) else None
        altitude_ft = int(alt_raw) if isinstance(alt_raw, (int, float)) and not isinstance(alt_raw, bool) else None

        self.store.record_flight_observation(
            event_id=event_id,
            ts=now,
            hex_id=hex_id,
            tail=tail,
            aircraft_name=aircraft_name,
            category=category,
            owner=owner,
            title=title,
            prose=prose,
            distance_mi=distance_mi,
            altitude_ft=altitude_ft,
        )
        try:
            self.mqtt_watcher.publish_activity_feed(
                f"[flight] {title}",
                {
                    "source": "flight",
                    "event_id": event_id,
                    "hex": hex_id,
                    "tail": tail,
                    "aircraft_name": aircraft_name,
                    "category": category,
                    "owner": owner,
                    "distance_mi": distance_mi,
                    "altitude_ft": altitude_ft,
                    "prose": prose,
                },
            )
        except Exception:
            logger.debug("Flight activity feed publish failed for %s", event_id)
        return []

    async def handle_mqtt_message(
        self,
        topic: str,
        payload: str | bytes,
        *,
        now: float | None = None,
    ) -> list[ProposedAction]:
        ts = time.time() if now is None else now
        event = parse_mqtt_event(
            topic,
            payload,
            status_topics=self.config.mqtt.status_topics,
            now=ts,
        )
        if event is None:
            return []

        self.events_received += 1
        if event.source == "status":
            return await self._handle_status_event(event, ts)
        if event.source == "flight":
            return await self._handle_flight_event(event, ts)

        corr = self.correlator.ingest(event)
        ep = corr.episode
        state = self.house_state()
        proposed: list[ProposedAction] = []

        if corr.should_inject_context:
            proposed.extend(evaluate_episode_context_injection(ep, event, self.config, state))

        emergency_actions = evaluate_emergency_fast_path(ep, self.config, state, now=ts)
        if emergency_actions:
            proposed.extend(emergency_actions)

        resume_action_keys: set[str] = set()
        duck_prior_vols: dict[str, float] = {}

        if event.doorbell_ended and self.saved_media_volumes:
            resume_actions = evaluate_media_resume(
                self.config,
                state,
                self.saved_media_volumes,
                episode_id=ep.episode_id,
            )
            resume_action_keys.update(act.dedupe_key for act in resume_actions)
            proposed.extend(resume_actions)
        elif not emergency_actions and event.doorbell_active:
            proposed.extend(evaluate_doorbell_actions(ep, self.config, state, now=ts))
            duck_actions = evaluate_media_duck(
                ep,
                self.config,
                state,
                self.saved_media_volumes,
                session_id=event.episode_hint or None,
            )
            for act in duck_actions:
                current_vol = state.get_float_attr(act.target, "volume_level")
                if current_vol is not None:
                    duck_prior_vols[act.dedupe_key] = current_vol
            proposed.extend(duck_actions)
        elif not emergency_actions and (event.summary or event.transcript):
            summary_msg = event.summary or event.transcript
            proposed.extend(
                evaluate_routing(
                    ep,
                    summary_msg,
                    "Perimeter Event",
                    self.config,
                    state,
                    urgent=False,
                    now=ts,
                    dedupe_key=f"event:{ep.episode_id}:{event.event_type}",
                )
            )

        if corr.is_repeat_plate and event.plate_norm:
            proposed.extend(
                evaluate_plate_anomaly(
                    ep,
                    event.plate_norm,
                    corr.unknown_plate_repeat_count,
                    self.config,
                    state,
                    now=ts,
                )
            )
        if corr.is_multi_zone_anomaly:
            proposed.extend(evaluate_multi_zone_anomaly(ep, self.config, state, now=ts))

        duck_action_keys = set(duck_prior_vols.keys())
        for action in proposed:
            is_resume = action.dedupe_key in resume_action_keys
            is_duck = action.dedupe_key in duck_action_keys
            result = await self._dispatch_action(
                action,
                now=ts,
                respect_dedupe=not (is_resume or is_duck),
            )
            # Only mutate saved_media_volumes in active mode AND after HA confirms success.
            if not self.config.passive_mode and result.executed:
                if is_duck:
                    self.saved_media_volumes[action.target] = duck_prior_vols[action.dedupe_key]
                    self._media_duck_ts = ts
                    self._media_duck_episode_id = ep.episode_id
                elif is_resume:
                    self.saved_media_volumes.pop(action.target, None)
                    if not self.saved_media_volumes:
                        self._media_duck_ts = None
                        self._media_duck_episode_id = None
        return proposed

    async def handle_callback(
        self,
        *,
        action_id: str,
        episode_id: str | None = None,
        note: str | None = None,
        now: float | None = None,
    ) -> tuple[ProposedAction | None, SinkResult | None]:
        ts = time.time() if now is None else now
        action = evaluate_callback_action(action_id, episode_id, self.config, note=note)
        if action is None:
            return None, None
        replay_key = f"{action.dedupe_key}:{(note or '').strip()}"
        if self._callback_dedupe.seen_recently(replay_key, ts):
            return action, SinkResult(
                executed=False,
                mode="deduped",
                reason="duplicate_callback_within_ttl",
            )
        result = await self._dispatch_action(action, now=ts, respect_dedupe=False)
        return action, result

    async def run_periodic_checks(self, *, now: float | None = None) -> list[ProposedAction]:
        ts = time.time() if now is None else now
        state = self.house_state()
        proposed: list[ProposedAction] = []

        # 1. Overdue porch watches
        if self.config.features.porch_watch_enabled:
            for watch in self.correlator.overdue_porch_watches(ts):
                actions = evaluate_porch_watch_overdue(watch, self.config, state, now=ts)
                if actions:
                    self.correlator.mark_porch_watch_alerted(watch.episode_id)
                    proposed.extend(actions)

        # 2. Alert-only entry watchdog
        if self.config.features.entry_watchdog_enabled:
            for entry in self.config.house.entry_monitors:
                val = state.get_state(entry.entity_id)
                if val is not None and val.lower() in {"open", "opening", "on", "unlocked"}:
                    open_since = self.entry_open_since.setdefault(entry.entity_id, ts)
                    if entry.entity_id not in self.entry_alerted:
                        actions = evaluate_entry_watchdog(
                            entry,
                            val,
                            ts - open_since,
                            self.config,
                            state,
                            now=ts,
                        )
                        if actions:
                            self.entry_alerted.add(entry.entity_id)
                            proposed.extend(actions)
                else:
                    self.entry_open_since.pop(entry.entity_id, None)
                    self.entry_alerted.discard(entry.entity_id)

        # 3. Ops LWT watchdog
        if self.config.features.ops_watchdog_enabled:
            for component, offline_since in list(self.component_offline_since.items()):
                actions = evaluate_ops_watchdog(
                    component,
                    ts - offline_since,
                    self.config,
                    state,
                    already_alerted=component in self.component_alerted,
                    now=ts,
                )
                if actions:
                    self.component_alerted.add(component)
                    proposed.extend(actions)

        for action in proposed:
            await self._dispatch_action(action, now=ts)

        # 3b. Stale media duck safety expiry (resume if session ended/timed out without restore).
        stale_limit = self.config.thresholds.episode_window_seconds * 2
        if (
            not self.config.passive_mode
            and self.saved_media_volumes
            and self._media_duck_ts is not None
            and ts - self._media_duck_ts > stale_limit
        ):
            resume_actions = evaluate_media_resume(
                self.config,
                state,
                self.saved_media_volumes,
                episode_id=self._media_duck_episode_id or "stale_expiry",
            )
            for resume_act in resume_actions:
                result = await self._dispatch_action(resume_act, now=ts, respect_dedupe=False)
                if result.executed:
                    self.saved_media_volumes.pop(resume_act.target, None)
            if not self.saved_media_volumes:
                self._media_duck_ts = None
                self._media_duck_episode_id = None
            proposed.extend(resume_actions)

        # 4. Daily digest scheduler
        if self.config.features.daily_digest_enabled and self.config.digest.enabled:
            await self._maybe_run_digest(ts)

        # 5. Periodic retention pruning (once per hour)
        if ts - self._last_prune_ts >= 3600.0:
            cutoff = ts - (self.config.thresholds.retention_days * 86400.0)
            self.store.prune_older_than(cutoff)
            self._last_prune_ts = ts

        return proposed

    async def _maybe_run_digest(self, ts: float) -> None:
        try:
            tz = ZoneInfo(self.config.digest.timezone)
        except ZoneInfoNotFoundError:
            tz = ZoneInfo("UTC")
        local_dt = datetime.fromtimestamp(ts, tz=tz)
        date_key = local_dt.date().isoformat()
        if self._last_digest_date == date_key:
            return
        if (local_dt.hour, local_dt.minute) < (
            self.config.digest.hour_local,
            self.config.digest.minute_local,
        ):
            return
        stats = self.store.get_digest_stats(since_ts=ts - 86400.0)
        if self.config.passive_mode:
            summary = self.digest_summarizer.deterministic_summary(stats)
        else:
            summary = await self.digest_summarizer.summarize(stats)
        self._last_digest_date = date_key
        try:
            self.mqtt_watcher.publish_decision(
                "digest",
                {"ts": ts, "date": date_key, "summary": summary, "stats": stats},
            )
            self.mqtt_watcher.publish_activity_feed(summary, {"digest_date": date_key, **stats})
        except Exception:
            logger.debug("Digest MQTT publish failed")

    def readiness_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "passive_mode": self.config.passive_mode,
            "mqtt_connected": self.mqtt_watcher.connected,
            "ha_connected": self.ha_mirror.connected,
            "ha_hydrated": self.ha_mirror.hydrated,
            "events_received": self.events_received,
            "active_episodes": self.correlator.active_episode_count(),
            "decisions_shadow": self.decisions_shadow,
            "decisions_executed": self.decisions_executed,
            "db_path": str(self.store.db_path),
        }

    def metrics_text(self) -> str:
        lines = [
            "# HELP home_agent_passive_mode Whether passive shadow mode is enabled (1=yes, 0=no).",
            "# TYPE home_agent_passive_mode gauge",
            f"home_agent_passive_mode {1 if self.config.passive_mode else 0}",
            "# HELP home_agent_mqtt_connected MQTT broker connection status.",
            "# TYPE home_agent_mqtt_connected gauge",
            f"home_agent_mqtt_connected {1 if self.mqtt_watcher.connected else 0}",
            "# HELP home_agent_ha_connected Home Assistant WebSocket connection status.",
            "# TYPE home_agent_ha_connected gauge",
            f"home_agent_ha_connected {1 if self.ha_mirror.connected else 0}",
            "# HELP home_agent_ha_hydrated Home Assistant WebSocket state hydration status.",
            "# TYPE home_agent_ha_hydrated gauge",
            f"home_agent_ha_hydrated {1 if self.ha_mirror.hydrated else 0}",
            "# HELP home_agent_events_received_total Total inbound MQTT events received.",
            "# TYPE home_agent_events_received_total counter",
            f"home_agent_events_received_total {self.events_received}",
            "# HELP home_agent_active_episodes Active correlated visit episodes.",
            "# TYPE home_agent_active_episodes gauge",
            f"home_agent_active_episodes {self.correlator.active_episode_count()}",
            "# HELP home_agent_decisions_shadow_total Total shadow-mode decisions recorded.",
            "# TYPE home_agent_decisions_shadow_total counter",
            f"home_agent_decisions_shadow_total {self.decisions_shadow}",
            "# HELP home_agent_decisions_executed_total Total executed decisions.",
            "# TYPE home_agent_decisions_executed_total counter",
            f"home_agent_decisions_executed_total {self.decisions_executed}",
        ]
        return "\n".join(lines) + "\n"


def _verify_bearer(authorization: str | None, expected_token: str, *, required: bool) -> None:
    if not expected_token:
        if required:
            raise HTTPException(status_code=503, detail="EVENT_API_TOKEN is not configured")
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid Bearer token")


def create_app(
    *,
    runtime: HomeAgentRuntime | None = None,
    env: EnvSettings | None = None,
    config: HomeAgentConfig | None = None,
) -> FastAPI:
    """Create the FastAPI application with managed runtime lifespan."""
    resolved_env = env or EnvSettings()
    resolved_config = config or load_config(
        config_path=resolved_env.home_agent_config_path or None,
        overlay_dir=resolved_env.home_agent_overlay_dir or None,
    )
    active_runtime = runtime or HomeAgentRuntime(env=resolved_env, config=resolved_config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await active_runtime.start()
        try:
            yield
        finally:
            await active_runtime.stop()

    app = FastAPI(title="home-agent", version="0.1.0", lifespan=lifespan)
    app.state.runtime = active_runtime

    def _require_callback_auth(authorization: str | None = Header(default=None)) -> None:
        _verify_bearer(authorization, active_runtime.env.event_api_token, required=True)

    def _optional_read_auth(authorization: str | None = Header(default=None)) -> None:
        _verify_bearer(authorization, active_runtime.env.event_api_token, required=False)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return active_runtime.readiness_payload()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        return active_runtime.metrics_text()

    @app.get("/v1/episodes/recent", dependencies=[Depends(_optional_read_auth)])
    async def recent_episodes(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
        episodes = active_runtime.store.list_recent_episodes(limit=limit)
        return {"episodes": [ep.to_dict() for ep in episodes]}

    @app.post("/v1/actions/callback", dependencies=[Depends(_require_callback_auth)])
    async def action_callback(body: CallbackRequest) -> dict[str, Any]:
        action, result = await active_runtime.handle_callback(
            action_id=body.action,
            episode_id=body.episode_id,
            note=body.note,
        )
        if action is None or result is None:
            raise HTTPException(status_code=400, detail=f"Unsupported or disabled action: {body.action}")
        return {
            "status": "ok",
            "mode": result.mode,
            "executed": result.executed,
            "action": action.to_dict(),
        }

    return app
