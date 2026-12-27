#!/usr/bin/env python3
"""Standing-still gear probe: which joystick bits actually change the firmware's `sport_mode`?

The probe runs INSIDE beni-droid (`POST /api/plant/gear_probe`) as an executor-owned exclusive
motion, so STOP, the tilt/pickup interlock, the people check and fresh-telemetry checks apply.
For each value 0..2 it writes bits 56-57 (nebi SpeedGear), then bits 54-55 (what beni-droid uses
for "speed gear"; nebi PostureCmd), holds and reads `sport_mode` back. Sticks stay neutral, any failed
send aborts, and the original fields are restored (never to an unsafe posture) on every exit path.

SIMULATOR ONLY. The service refuses the probe on the physical robot: there bits 56-57 are the firmware
nav_flag (0 off, 1 obstacle avoidance, 2 auto-jump), not a gear, so it needs a redesign first.

DRY RUN BY DEFAULT: prints the exact 64-bit frames and exits without contacting anything.
  gear_probe.py
  gear_probe.py --url http://127.0.0.1:8495 --execute --allow-simulator   # offline service (scripts/dev)
Ctrl-C sends /api/stop.

Every step reports the word MotionCore actually put on the wire next to the requested bits, and MotionCore's
audit of every tick that dispatched it. If any of them differs from the request (a MotionCore clamp, a rewrite,
a drop), the step is CLAMPED and the result is "inconclusive: clamped by MotionCore" (exit 1). A result without
a verified verdict and that per-step wire evidence (e.g. from an older service) is UNVERIFIED (exit 3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beni_droid.plant_client import PlantClient
from beni_droid.plant_id import gear_probe_dry_frames, read_gear_bits


def _print_dry_run() -> None:
    print("gear_probe DRY RUN — nothing sent. Frames (neutral sticks, default height, bit 59 from the live latch):")
    for f in gear_probe_dry_frames():
        note = f"  [{f['note']}]" if f["note"] else ""
        print(f"  {f['field']}={f['value']}: {f['hex']}  (bits54_55={f['bits54_55']} bits56_57={f['bits56_57']}){note}")
    print("Each frame is held and sport_mode read back. Simulator only: the physical robot refuses the probe.")
    print("Re-run with --url <beni-droid> --execute.")


def _bits(d: dict | None) -> str:
    if not d:
        return "?"
    return f"54_55={d.get('bits54_55')} 56_57={d.get('bits56_57')}"


EXIT_UNVERIFIED = 3


def _int(v: object) -> int:
    """A count as an int, -1 unless it is a real (non-boolean) integer."""
    return v if isinstance(v, int) and not isinstance(v, bool) else -1


def _wire_word(h: object) -> int | None:
    """The sent wire word if `h` is a 0x-prefixed unsigned 64-bit hex string, else None."""
    if not isinstance(h, str) or not h.lower().startswith("0x"):
        return None
    try:
        v = int(h, 16)
    except ValueError:
        return None
    return v if 0 <= v < 1 << 64 else None


def _step_evidence_problem(name: str, s: dict) -> str:
    """Why one step's record is not wire evidence ("" = it is)."""
    sent = s.get("sent")
    if not isinstance(sent, dict):
        return f"{name}: no sent wire word"
    positions = ("first", "last") if "first" in sent else ("last",)
    for position in positions:
        frame = sent.get(position)
        word = _wire_word(frame.get("hex")) if isinstance(frame, dict) else None
        if word is None:
            return f"{name}: no {position} wire word"
        bits = read_gear_bits(word)
        field = s.get("field")
        if name != "baseline" and (not isinstance(field, str) or bits.get(field) != _int(s.get("value"))):
            return f"{name}: {position} wire word disagrees with step"
        requested = s.get("requested", bits)
        if not isinstance(requested, dict) or any(_int(requested.get(k)) != v for k, v in bits.items()):
            return f"{name}: {position} wire word disagrees with request"
        if any(_int(frame.get(k, v)) != v for k, v in bits.items()):
            return f"{name}: {position} wire word disagrees with reported bits"
    if _int(s.get("frames_sent")) < 1 or s.get("delivered", True) is not True:
        return f"{name}: no confirmed delivery"
    if _int(s.get("dispatches")) < 1 or _int(s.get("dispatches_bad")) != 0:
        return f"{name}: no clean MotionCore dispatch audit"
    if s.get("clamped") is not False or _int(s.get("frames_clamped", 0)) != 0:
        return f"{name}: clamped or unknown"
    return ""


def verify_result(res: dict) -> tuple[str, list[str]]:
    """("measured" | "not ok" | "unverified", reasons). Only a result whose verdict says measured AND whose
    baseline and every step carry wire evidence is measured; anything else that claims ok is unverified."""
    verdict = res.get("verdict")
    if not verdict:
        return "unverified", ["the service gave no verified verdict (older service?)"]
    if not (res.get("ok") is True and verdict == "measured"):
        return "not ok", [str(verdict)]
    if res.get("abort") or res.get("inconclusive") or res.get("clamped_steps"):
        return "unverified", ["measured verdict conflicts with an abort or clamp"]
    steps = res.get("steps")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) for s in steps):
        return "unverified", ["missing or malformed probe steps"]
    if not isinstance(res.get("baseline"), dict):
        return "unverified", ["missing or malformed baseline"]
    rows = [("baseline", res["baseline"])] + [(f"{s.get('field')}={s.get('value')}", s) for s in steps]
    why = [w for w in (_step_evidence_problem(n, s) for n, s in rows) if w]
    return ("unverified", why) if why else ("measured", [])


def print_result(res: dict) -> int:
    """Human summary: requested vs sent bits per step, clamps, sport_mode, and the verdict. Returns the exit code."""
    status, why = verify_result(res)
    if status == "unverified":
        print(f"gear_probe: UNVERIFIED — {'; '.join(why)}")
        return EXIT_UNVERIFIED
    rows = ([("baseline", res["baseline"])] if res.get("baseline") else []) + [(f"{s['field']}={s['value']}", s) for s in res.get("steps") or []]
    for name, s in rows:
        sent = (s.get("sent") or {}).get("last")
        sm = s.get("sport_mode") or {}
        flag = "CLAMPED" if s.get("clamped") else "ok"
        print(f"  {name:<12} requested {_bits(s.get('requested'))}  sent {_bits(sent)} {(sent or {}).get('hex', '')}  "
              f"[{flag}, {s.get('frames_clamped', '?')}/{s.get('frames_sent', '?')} frames]  sport_mode {sm.get('last')} (seen {sm.get('seen')})")
        if s.get("clamped"):
            print(f"      mismatch: {'; '.join(s.get('mismatch') or [])}")
            print(f"      clamps:   {'; '.join(s.get('clamps') or [])}")
    if status == "measured":
        print("gear_probe: OK — measured")
        return 0
    print(f"gear_probe: NOT OK — {why[0]}")
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="ask the service to run the probe (default: dry run)")
    ap.add_argument("--url", default="", help="beni-droid base URL (required with --execute)")
    ap.add_argument("--token", default="", help="API token (default: BENI_API_TOKEN)")
    ap.add_argument("--allow-simulator", action="store_true", help="permit measuring the simulator (offline service)")
    ap.add_argument("--hold-s", type=float, default=1.5, help="seconds to hold each frame before reading sport_mode")
    ap.add_argument("--out", default="", help="write the JSON result here")
    args = ap.parse_args(argv)
    if not args.execute:
        _print_dry_run()
        return 0
    if not args.url:
        ap.error("--execute needs --url <beni-droid base URL>")
    pc = PlantClient.from_args(args.url, args.token)
    try:
        pc.post("/api/plant/gear_probe", {"execute": True, "hold_s": args.hold_s, "allow_simulator": args.allow_simulator})
        st = pc.wait(on_log=print)
    except RuntimeError as exc:
        print(f"gear_probe: {exc}", file=sys.stderr)
        return 2
    finally:
        pc.close()
    res = st.get("result") or {}
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"gear_probe: wrote {args.out}")
    else:
        print(text)
    return print_result(res)


if __name__ == "__main__":
    sys.exit(main())
