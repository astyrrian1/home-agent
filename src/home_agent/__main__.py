"""CLI entry point for home-agent."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import uvicorn

from home_agent.main import create_app
from home_agent.settings import EnvSettings, load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the home-agent coordinator service.")
    parser.add_argument(
        "--config-check",
        action="store_true",
        help="Validate environment and YAML overlay configuration, then exit.",
    )
    args = parser.parse_args(argv)

    env = EnvSettings()
    try:
        config = load_config(
            config_path=env.home_agent_config_path or None,
            overlay_dir=env.home_agent_overlay_dir or None,
        )
    except Exception as exc:
        print(f"Configuration check failed: {exc}", file=sys.stderr)
        return 1

    if args.config_check:
        print(
            "Configuration OK: "
            f"passive_mode={config.passive_mode}, "
            f"watched_entities={len(config.watched_entities())}, "
            f"rooms={len(config.rooms)}"
        )
        return 0

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = create_app(env=env, config=config)
    uvicorn.run(
        app,
        host=env.home_agent_host,
        port=env.home_agent_port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
