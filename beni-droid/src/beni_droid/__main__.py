"""CLI entry point for Beni Droid."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from beni_droid.config import DroidConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Beni Droid — Ultra-responsive Star Wars Voice AI for Beni")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8485, help="Bind port (default: 8485)")
    parser.add_argument("--sim", action="store_true", help="Pre-connect to the built-in 3D Beni simulator")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Simulator only: never probe/connect the physical robot; no LAN model hosts, no System-2/cloud calls",
    )
    parser.add_argument("--data-dir", default="", help="Data directory (default: BENI_DATA_DIR or beni-droid/data)")
    parser.add_argument("--robot-host", default="", help="Auto-connect to physical Beni LAN IP on startup")
    parser.add_argument(
        "--engine",
        choices=("hybrid", "reflex"),
        default=None,
        help="Voice AI engine (default: from BENI_ENGINE or hybrid)",
    )
    parser.add_argument("--log-level", default="info", help="Log level (default: info)")
    args = parser.parse_args()
    if args.offline and args.robot_host:
        parser.error("--offline cannot be combined with --robot-host")

    if args.data_dir:
        # The household roster (`household.py`) resolves `<data dir>/household.json` when it is first imported.
        os.environ["BENI_DATA_DIR"] = str(Path(args.data_dir).expanduser())
    from beni_droid.app import create_app

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = DroidConfig.from_env(
        host=args.host,
        port=args.port,
        start_simulator=args.sim,
        robot_host=args.robot_host,
        engine=args.engine,
        data_dir=Path(args.data_dir).expanduser() if args.data_dir else None,
    )
    if args.offline:
        cfg.apply_offline_profile()
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        loop="asyncio",
        log_level=args.log_level.lower(),
        timeout_graceful_shutdown=2,
    )


if __name__ == "__main__":
    main()
