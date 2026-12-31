"""Tests for configuration loading, defaults, and public repository hygiene."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from home_agent.settings import (
    FeatureToggles,
    HomeAgentConfig,
    load_config,
    normalize_plate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_passive_mode_and_toggles() -> None:
    cfg = HomeAgentConfig()
    assert cfg.passive_mode is True
    toggles = FeatureToggles()
    for field_name in FeatureToggles.model_fields:
        assert getattr(toggles, field_name) is True


def test_example_yaml_loads_with_passive_mode_true() -> None:
    example_path = REPO_ROOT / "config" / "home-agent.example.yaml"
    cfg = load_config(config_path=example_path)
    assert cfg.passive_mode is True
    watched = cfg.watched_entities()
    assert "person.resident_1" in watched
    assert "cover.garage_door_1" in watched
    assert "media_player.living_room_tv" in watched
    assert len(watched) == len(set(watched))


def test_load_config_missing_explicit_path_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(config_path=missing)


def test_load_config_absent_overlay_returns_safe_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOME_AGENT_CONFIG_PATH", raising=False)
    cfg = load_config(overlay_dir=tmp_path)
    assert cfg.passive_mode is True


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("passive_mode: true\ntypo_section: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="typo_section"):
        load_config(config_path=bad_file)


def test_normalize_plate() -> None:
    assert normalize_plate("ab-12 34c!") == "AB1234C"
    assert normalize_plate("sample01") == "SAMPLE01"


def test_public_hygiene_script_passes_on_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    script_path = REPO_ROOT / "scripts" / "check_public_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_public_hygiene", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.chdir(REPO_ROOT)
    findings = mod.check_hygiene()
    assert findings == []
