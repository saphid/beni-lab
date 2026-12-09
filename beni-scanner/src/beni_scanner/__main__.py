"""CLI entrypoint for `beni-scanner`."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from beni_scanner.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="beni-scanner", description="Beni Room Scanner web studio")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8484, help="HTTP port (default: 8484)")
    parser.add_argument("--sim", action="store_true", help="Connect to built-in 3D simulator on startup")
    parser.add_argument("--scans-dir", type=Path, default=None, help="Directory to persist room scans")
    args = parser.parse_args()

    app = create_app(start_simulator=args.sim, scans_dir=args.scans_dir)
    # Use stdlib asyncio loop: uvloop's libuv UDP recv assertion can abort under 60fps UCP H.265 bursts.
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", loop="asyncio")


if __name__ == "__main__":
    main()
