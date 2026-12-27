#!/usr/bin/env python3
"""Per-surface system identification for Beni: what does each stick value actually do?

`run` asks beni-droid (`POST /api/plant/sysid`) to execute a schedule of timed jogs (ly steps,
pivots on lx vs rx, rolling turns) as an executor-owned exclusive motion, recording the axes sent,
session odometry, velocity, sport_mode and VLoc 6-DoF fixes per tick. `analyze` turns a run log
into a JSON plant table: stick->speed, stick->turn rate per channel, deadband, latency.

DRY RUN BY DEFAULT: `run` prints the schedule and exits without contacting anything.
  sysid.py run --surface rug
  sysid.py run --surface sim --url http://127.0.0.1:8495 --execute --allow-simulator
  sysid.py run --surface rug --url http://127.0.0.1:8485 --execute  # LIVE service; robot standing,
                                                                    # ~1.5 m clear
  sysid.py analyze runs/rug.jsonl --out plant_rug.json

Safety (enforced in the service before every write): STOP/preemption generation, fresh BALANCING
telemetry (<0.3 s), tilt/pickup interlock, no person within the patrol hold distance (1.4 m), the
geofence projection for ly jogs, axes clamped to --max-stick, and a whole-run abort on measured
overspeed (--max-speed-mps, default 0.6, hard max 1.0). Ctrl-C sends /api/stop. On the physical robot every
frame carries MotionCore's own bits 54-57 (speed gear, nav flag); without safe ones the run is refused.

A jog counts only if every tick that dispatched it sent exactly the requested sticks (MotionCore's per-dispatch
audit); otherwise the run is "inconclusive: clamped by MotionCore" (exit 1). A result without a verified verdict
and per-jog evidence (e.g. from an older service) is UNVERIFIED (exit 3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beni_droid.plant_client import PlantClient
from beni_droid.plant_id import (
    DEFAULT_MAX_SPEED_MPS,
    DEFAULT_MAX_STICK,
    SYSID_KINDS,
    analyze_run,
    default_schedule,
    validate_limits,
)


def _print_plan(surface: str, limits: object, sched: list) -> None:
    total = sum(j.duration_s + j.settle_s for j in sched)
    print(f"sysid DRY RUN — surface={surface!r} max_stick={limits.max_stick} max_speed_mps={limits.max_speed_mps}")  # type: ignore[attr-defined]
    print(f"{len(sched)} jogs, ~{total:.0f}s:")
    for i, j in enumerate(sched):
        print(f"  {i:2d} {j.kind:<11} ly={j.ly:+.2f} lx={j.lx:+.2f} rx={j.rx:+.2f}  {j.duration_s:.1f}s + settle {j.settle_s:.1f}s")
    print("Nothing sent. Re-run with --url <beni-droid> --execute.")


EXIT_UNVERIFIED = 3


def _int(v: object) -> int:
    """A count as an int, -1 unless it is a real (non-boolean) integer."""
    return v if isinstance(v, int) and not isinstance(v, bool) else -1


def verify_result(res: dict) -> tuple[str, list[str]]:
    """("measured" | "not ok" | "unverified", reasons). Measured only if the verdict says so AND every jog run
    carries MotionCore's clean per-dispatch audit; a bare `{"ok": true}` (older service) is unverified."""
    verdict = res.get("verdict")
    if not verdict:
        return "unverified", ["the service gave no verified verdict (older service?)"]
    if not (res.get("ok") is True and verdict == "measured"):
        return "not ok", [str(verdict)]
    if res.get("abort") or res.get("inconclusive") or res.get("clamped_jogs"):
        return "unverified", ["measured verdict conflicts with an abort or clamp"]
    jogs = res.get("jogs")
    if not isinstance(jogs, list) or not jogs or len(jogs) != _int(res.get("jogs_run")):
        return "unverified", ["no per-jog wire evidence"]
    if {_int(j.get("jog")) for j in jogs if isinstance(j, dict)} != set(range(len(jogs))):
        return "unverified", ["expected one audit for each jog"]
    why = [f"jog {j.get('jog')}: no clean MotionCore dispatch audit" for j in jogs
           if _int(j.get("dispatches")) < 1 or _int(j.get("dispatches_bad")) != 0 or j.get("clamped") is not False]
    return ("unverified", why) if why else ("measured", [])


def _run(args: argparse.Namespace, limits: object, kinds: list[str] | None) -> int:
    pc = PlantClient.from_args(args.url, args.token)
    try:
        started = pc.post("/api/plant/sysid", {
            "execute": True, "surface": args.surface, "max_stick": limits.max_stick,  # type: ignore[attr-defined]
            "max_speed_mps": limits.max_speed_mps, "kinds": kinds, "vloc": not args.no_vloc,  # type: ignore[attr-defined]
            "allow_simulator": args.allow_simulator,
        })
        st = pc.wait(on_log=print)
        name = started.get("run_log") or st.get("run_log")
        log_bytes = pc.fetch_run(name) if name else b""
    finally:
        pc.close()
    res = st.get("result") or {}
    print(f"sysid: {res}")
    status, why = verify_result(res)
    label = {"measured": "OK — measured", "unverified": "UNVERIFIED — ", "not ok": "NOT OK — "}[status]
    print(f"sysid: {label}{'; '.join(why)}")
    if name:
        out = Path(args.out or name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(log_bytes)
        table = analyze_run(log_bytes.decode("utf-8").splitlines(), surface=args.surface)
        table_path = out.with_suffix(".plant.json")
        table_path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
        print(f"sysid: run log -> {out}; plant table -> {table_path}")
    return {"measured": 0, "unverified": EXIT_UNVERIFIED}.get(status, 1)


def _analyze(args: argparse.Namespace) -> int:
    table = analyze_run(Path(args.run).read_text(encoding="utf-8").splitlines(), surface=args.surface or None)
    text = json.dumps(table, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"sysid: plant table -> {args.out}")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or dry-run) the jog schedule via the service")
    r.add_argument("--surface", required=True, help="surface label, e.g. rug, hardwood, tile")
    r.add_argument("--execute", action="store_true", help="ask the service to move the robot (default: dry run)")
    r.add_argument("--url", default="", help="beni-droid base URL (required with --execute)")
    r.add_argument("--token", default="", help="API token (default: BENI_API_TOKEN)")
    r.add_argument("--allow-simulator", action="store_true", help="permit measuring the simulator (offline service)")
    r.add_argument("--max-stick", type=float, default=DEFAULT_MAX_STICK, help="stick limit for every axis (0..1]")
    r.add_argument("--max-speed-mps", type=float, default=DEFAULT_MAX_SPEED_MPS, help="whole-run overspeed abort (<=1.0)")
    r.add_argument("--kinds", default="", help=f"comma list subset of {','.join(SYSID_KINDS)}")
    r.add_argument("--no-vloc", action="store_true", help="don't request VLoc fixes")
    r.add_argument("--out", default="", help="where to save the run log (.jsonl); plant table goes next to it")
    a = sub.add_parser("analyze", help="turn a recorded run log into a plant table (offline)")
    a.add_argument("run", help="run log (.jsonl)")
    a.add_argument("--surface", default="", help="override the surface label")
    a.add_argument("--out", default="", help="write the plant table here (default: stdout)")
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        return _analyze(args)
    kinds = [k for k in args.kinds.split(",") if k] or None
    try:
        limits = validate_limits(args.max_stick, args.max_speed_mps)
        sched = default_schedule(max_stick=limits.max_stick, kinds=kinds)
    except ValueError as exc:
        ap.error(str(exc))
    if not args.execute:
        _print_plan(args.surface, limits, sched)
        return 0
    if not args.url:
        ap.error("--execute needs --url <beni-droid base URL>")
    try:
        return _run(args, limits, kinds)
    except RuntimeError as exc:
        print(f"sysid: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
