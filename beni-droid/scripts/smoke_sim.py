#!/usr/bin/env python3
"""Deterministic simulator smoke test for beni-droid (agent-runnable live proof).

Boots `python -m beni_droid --offline` (simulator only, robot/LAN/cloud unreachable) on a free
loopback port with a throwaway data dir, turns 180 deg, drives one short straight navigation leg
through the real HTTP API, then checks the per-tick flight log and prints a PASS/FAIL summary.

Exit code 0 = PASS. Use `--keep` to keep the data dir and `--verbose` to stream service logs.

`--scenario follow`: Stage-2 follow-me through MotionCore. The simulator person (id 101) walks x 2.3-4.1 m with a 14 s
period. Simulator-only hooks make the (fictional example roster) owner the caller (`sim_speaker` + `sim_transcript`: that turn's follow authorization)
and inject the visual identity of id 101 (`sim_visual_identity`, standing in for a face recognizer); the robot binds to
that one person and trails at a 2 m standoff (estimated range). The follow flight log (`nav_logs/follow_*.jsonl`, one record per MotionCore tick) must show:
the robot advances; every nonzero sent `ly` comes from a tick whose follow check saw the followed target fresh
(<= 0.5 s) and > 1.4 m (MotionCore's own evidence, and an independent targets read); zero reverse frames; holds when
the person walks back in; `stop_follow` ends it with a delivered neutral. It reports the simulator's true separation
against nebi's box-height estimate.

Why the turn: the simulator scene has a person ~2 m straight ahead of the start pose, and
MotionCore's people rule refuses any translation toward a person inside the +-35 deg / 3 m
travel cone. So the smoke first turns around with a closed-loop `turn` action (in the simulator
`_drive_turn` closes on the simulator's ground-truth yaw and records the rotation into the world
model's yaw) and then navigates to a goal behind the start, away from the person.

Known sim limitation: the built-in simulator reports yaw_deg=0 (like the real LZ110) and the
offline stack has no optical-flow yaw from sim frames, so navigation pivots never converge in sim;
the navigation leg itself is straight.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from beni_droid.household import EXAMPLE_ROSTER_PATH, load_roster

SMOKE_OWNER_ID = next(pid for pid, m in load_roster(EXAMPLE_ROSTER_PATH).members.items() if m["role"] == "owner")

ROOT = Path(__file__).resolve().parents[1]
TURN_DEG = 180.0
GOAL = (-0.80, 0.00)  # behind the start pose, i.e. straight ahead after the 180 deg turn
NAV_TIMEOUT_S = 25.0
BOOT_TIMEOUT_S = 60.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def analyze_flight_log(records: list[dict[str, Any]], goal: tuple[float, float] = GOAL) -> dict[str, Any]:
    """Summarize a simulator flight log and list failed checks (empty list = pass)."""
    fails: list[str] = []
    n = len(records)
    if n < 5:
        fails.append(f"flight log has {n} ticks (< 5)")
        return {"ticks": n, "fails": fails}
    if any(r.get("v") != 2 for r in records):
        fails.append("flight log records are not schema v2")
    sent = [r.get("sent") or {} for r in records]
    if not all({"ly", "lx", "rx"} <= set(s) for s in sent):
        fails.append("some ticks lack sent ly/lx/rx")
    if any(abs(float(s.get("lx", 0.0))) > 1e-6 for s in sent):
        fails.append("simulator ticks wrote lx (sim must steer on rx; lx is the physical channel)")
    # MotionCore chooses sticks through the plant table (and caps the speed), so judge the commanded physical
    # target, plus a real nonzero forward stick on the wire.
    max_ly = max(float(s.get("ly", 0.0)) for s in sent)
    max_v = max(float((r.get("target") or {}).get("v", 0.0) or 0.0) for r in records)
    if max_v < 0.1 or max_ly < 0.05:
        fails.append(f"never commanded forward motion (max target v={max_v:.2f} m/s, max sent ly={max_ly:.2f})")
    if any(r.get("sport_mode") is None for r in records):
        fails.append("sport_mode missing from flight log")
    if not all({"target", "stick", "lease", "clamps"} <= set(r) for r in records):
        fails.append("flight log lacks MotionCore fields (target/stick/lease/clamps)")
    gx, gy = goal
    d0 = math.hypot(float(records[0]["x"]) - gx, float(records[0]["y"]) - gy)
    d1 = math.hypot(float(records[-1]["x"]) - gx, float(records[-1]["y"]) - gy)
    progress = d0 - d1
    odom0 = records[0].get("odom") or 0.0
    odom1 = records[-1].get("odom") or 0.0
    # Pose in the log lags odometry by a tick or two (and the log ends at arrival), so only
    # require progress toward the goal; final pose vs goal is checked from /api/state.
    if progress <= 0.0:
        fails.append(f"logged pose made no progress toward the goal ({progress:+.2f} m)")
    if (odom1 - odom0) < 0.3:
        fails.append(f"session odometry progressed only {odom1 - odom0:.2f} m")
    return {
        "ticks": n,
        "duration_s": round(float(records[-1]["el"]) - float(records[0]["el"]), 2),
        "progress_m": round(progress, 3),
        "odom_delta_m": round(odom1 - odom0, 3),
        "max_sent_ly": round(max_ly, 3),
        "max_target_v": round(max_v, 3),
        "clamps": sorted({c.split(" (")[0] for r in records for c in (r.get("clamps") or [])}),
        "peak_vel_mps": max(float(r.get("vel") or 0.0) for r in records),
        "sport_modes": sorted({r.get("sport_mode") for r in records if r.get("sport_mode") is not None}),
        "fails": fails,
    }


FOLLOW_RUN_S = 28.0
FOLLOW_HOLD_M = 1.40  # MotionCore's all-round hold (PERSON_HOLD_DISTANCE_M)
FOLLOW_STANDOFF_M = 2.0
FOLLOW_MAX_AGE_S = 0.5
LY_EPS = 1e-3


def analyze_follow_log(records: list[dict[str, Any]], *, target_id: Any = 101) -> dict[str, Any]:
    """Summarize a follow flight log (one record per MotionCore tick while the follow ran) and list failed checks."""
    fails: list[str] = []
    frames = [r for r in records if "sent" in r]
    if len(frames) < 50:
        return {"ticks": len(frames), "fails": [f"follow log has {len(frames)} ticks (< 50)"]}

    def ly(r: dict[str, Any]) -> float:
        return float((r.get("sent") or {}).get("ly") or 0.0)

    def mine(r: dict[str, Any]) -> dict[str, Any] | None:
        return next((t for t in r.get("targets") or [] if t.get("id") == target_id and t.get("label") == "person"), None)

    moving = [r for r in frames if ly(r) > LY_EPS]
    reverse = [r for r in frames if ly(r) < -LY_EPS]
    if len(moving) < 25:
        fails.append(f"robot barely advanced: {len(moving)} translating ticks (< 25)")
    if reverse:
        fails.append(f"{len(reverse)} reverse frames (first t={reverse[0]['t']})")
    bad: list[str] = []
    for r in moving:
        chk = r.get("check") or {}
        d = chk.get("distance_m")
        age = chk.get("age_s")
        ind = mine(r)
        why = ""
        if r.get("source") != "follow":
            why = f"source {r.get('source')!r}"
        elif chk.get("verdict") != "ok" or chk.get("target") != target_id:
            why = f"MotionCore follow check {chk.get('verdict')!r} for target {chk.get('target')!r}"
        elif not isinstance(d, int | float) or d <= FOLLOW_HOLD_M:
            why = f"target distance {d!r} (<= {FOLLOW_HOLD_M} m or unknown)"
        elif not isinstance(age, int | float) or age > FOLLOW_MAX_AGE_S:
            why = f"target age {age!r} s (> {FOLLOW_MAX_AGE_S} s or unknown)"
        elif ind is None or not isinstance(ind.get("d"), int | float) or ind["d"] <= FOLLOW_HOLD_M:
            why = f"independent targets read: followed person {ind!r}"
        elif (r.get("targets_age_s") is None) or r["targets_age_s"] > FOLLOW_MAX_AGE_S:
            why = f"independent targets age {r.get('targets_age_s')!r}"
        if why:
            bad.append(f"t={r['t']}: {why}")
    if bad:
        fails.append(f"{len(bad)} translating ticks without a fresh followed target > {FOLLOW_HOLD_M} m: {bad[:3]}")
    # Holds when the person walks back in: after advancing, ticks with the followed estimate at/inside the standoff and
    # no translation.
    held_in = [r for r in frames if (mine(r) or {}).get("d") is not None and float(mine(r)["d"]) <= FOLLOW_STANDOFF_M
               and abs(ly(r)) <= LY_EPS and moving and r["t"] > moving[0]["t"]]
    if not held_in:
        fails.append("never held with the person back inside the standoff after advancing")
    truth = [r["truth"] for r in frames if isinstance(r.get("truth"), dict) and "sep_m" in r["truth"]]
    robot0 = truth[0]["robot"] if truth else None
    robot1 = truth[-1]["robot"] if truth else None
    advanced = math.hypot(robot1[0] - robot0[0], robot1[1] - robot0[1]) if robot0 and robot1 else 0.0
    if truth and advanced < 0.3:
        fails.append(f"robot ground-truth displacement only {advanced:.2f} m")
    if not truth:
        fails.append("no simulator ground truth in the follow log")
    pairs = [(float(mine(r)["d"]), float(r["truth"]["sep_m"])) for r in frames
             if isinstance(r.get("truth"), dict) and "sep_m" in r["truth"] and mine(r) is not None
             and isinstance(mine(r).get("d"), int | float)]
    moving_true = [float(r["truth"]["sep_m"]) for r in moving if isinstance(r.get("truth"), dict) and "sep_m" in r["truth"]]
    ratios = sorted(e / t for e, t in pairs if t > 0)
    return {
        "ticks": len(frames),
        "translating_ticks": len(moving),
        "reverse_ticks": len(reverse),
        "held_inside_standoff_ticks": len(held_in),
        "max_sent_ly": round(max(ly(r) for r in frames), 3),
        "robot_displacement_m": round(advanced, 3),
        "true_sep_while_translating_m": [round(min(moving_true), 2), round(max(moving_true), 2)] if moving_true else None,
        "min_true_sep_m": round(min(t for _, t in pairs), 2) if pairs else None,
        "est_over_true": {"min": round(ratios[0], 3), "median": round(ratios[len(ratios) // 2], 3), "max": round(ratios[-1], 3)}
        if ratios else None,
        "clamps": sorted({c.split(" (")[0] for r in frames for c in (r.get("clamps") or [])})[:12],
        "fails": fails,
    }


def simulator_identity_problems(state: dict[str, Any]) -> list[str]:
    """Reasons the service is NOT positively a non-physical simulator (empty list = safe to move)."""
    tel = state.get("telemetry") or {}
    conn = state.get("connection") or {}
    settings = state.get("settings") or {}
    probs = []
    if tel.get("connected") is not True:
        probs.append("telemetry not connected")
    if tel.get("physical") is not False or conn.get("physical") is not False:
        probs.append(f"physical flag not False (telemetry={tel.get('physical')!r}, connection={conn.get('physical')!r})")
    if tel.get("mode") != "simulator" or conn.get("flow") != "simulator":
        probs.append(f"not the simulator flow (mode={tel.get('mode')!r}, flow={conn.get('flow')!r})")
    if settings.get("simulator_only") is not True:
        probs.append("service is not in simulator-only mode")
    if tel.get("host") not in ("127.0.0.1", "localhost") or conn.get("host") not in ("127.0.0.1", "localhost"):
        probs.append(f"robot host is not loopback ({tel.get('host')!r}/{conn.get('host')!r})")
    return probs


def _wait_state(client: httpx.Client, proc: subprocess.Popen[bytes]) -> dict[str, Any]:
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited early with code {proc.returncode}")
        try:
            r = client.get("/api/state")
            if r.status_code == 200:
                st = r.json()
                if (st.get("telemetry") or {}).get("connected"):
                    return st
            last_err = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last_err = repr(exc)
        time.sleep(0.5)
    raise RuntimeError(f"service not ready after {BOOT_TIMEOUT_S:.0f}s ({last_err})")


class _ScenarioDone(Exception):
    """The non-default scenario finished its own checks (skip the navigation steps)."""


def _follow_scenario(client: httpx.Client, checks: list[tuple[str, bool, str]]) -> None:
    """Follow the simulator person as the example roster's owner, then `stop_follow`; checks go into `checks`."""
    # Simulator-only hooks: the owner says "follow me" (mints that turn's one-use follow authorization) and a stand-in for
    # an independent face/appearance recognizer reports that target 101 is the owner, an adult (refused off the simulator).
    owner = SMOKE_OWNER_ID
    r = client.post("/api/action", json={"cmd": "follow_me", "args": {"mode": "trail"}, "sim_speaker": owner, "sim_transcript": "follow me",
                                         "sim_visual_identity": {"target_id": 101, "person_id": owner, "age_group": "adult"}},
                    timeout=10.0)
    checks.append(("follow_me accepted", r.status_code == 200, f"HTTP {r.status_code} {r.text[:160] if r.status_code != 200 else ''}".strip()))
    deadline = time.monotonic() + 8.0
    fol: dict[str, Any] = {}
    while time.monotonic() < deadline:
        fol = client.get("/api/state").json().get("follow") or {}
        if fol.get("state") in ("tracking", "holding", "lost_grace", "ended"):
            break
        time.sleep(0.2)
    started = fol.get("state") in ("tracking", "holding", "lost_grace")
    checks.append(("follow bound to the identified adult", started and fol.get("identity") == owner,
                   f"state={fol.get('state')} target={fol.get('target_id')} identity={fol.get('identity')} reason={fol.get('reason')!r}"))
    states: set[str] = set()
    end = time.monotonic() + (FOLLOW_RUN_S if started else 0.0)
    while time.monotonic() < end:
        fol = client.get("/api/state").json().get("follow") or {}
        states.add(str(fol.get("state")))
        if fol.get("state") == "ended":
            break
        time.sleep(0.25)
    checks.append(("follow ran until stop_follow", started and fol.get("state") != "ended",
                   f"states seen={sorted(states)} last={fol.get('state')} reason={fol.get('reason')!r}"))
    r = client.post("/api/action", json={"cmd": "stop_follow"}, timeout=10.0)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        time.sleep(0.2)
        fol = client.get("/api/state").json().get("follow") or {}
        if fol.get("state") == "ended" and fol.get("neutral_confirmed") is not None:
            break
    checks.append(("stop_follow ends it with a delivered neutral",
                   r.status_code == 200 and fol.get("state") == "ended" and fol.get("neutral_confirmed") is True,
                   f"HTTP {r.status_code} state={fol.get('state')} reason={fol.get('reason')!r} neutral_confirmed={fol.get('neutral_confirmed')}"))
    stop_r = client.post("/api/stop")
    stop_body = stop_r.json() if stop_r.status_code == 200 else {}
    checks.append(("STOP confirmed", stop_r.status_code == 200 and stop_body.get("neutral_confirmed") is True,
                   f"HTTP {stop_r.status_code} detail={stop_body.get('detail')!r}"))
    final = client.get("/api/state").json()
    ep = ((final.get("motion") or {}).get("transport") or {}).get("endpoint") or {}
    checks.append(("one wire owner", bool(ep.get("connected")) and ep.get("foreign_sends") == 0 and ep.get("send_errors") == 0,
                   f"endpoint={ep}"))
    checks.append(("never physical", not (final.get("telemetry") or {}).get("physical"), ""))


def run(keep: bool, verbose: bool, scenario: str = "nav") -> int:
    if keep:  # scripts/smoke runs in a throwaway sandbox HOME/TMPDIR, so kept data goes under the repo
        keep_root = ROOT / ".smoke-data"
        keep_root.mkdir(exist_ok=True)
        data_dir = Path(tempfile.mkdtemp(prefix="run-", dir=keep_root))
    else:
        data_dir = Path(tempfile.mkdtemp(prefix="beni-smoke-"))
    port = _free_port()
    token = secrets.token_hex(12)
    env = {**os.environ, "BENI_API_TOKEN": token, "BENI_AUTO_PATROL": "0", "BENI_DATA_DIR": str(data_dir),
           "BENI_HOUSEHOLD_FILE": str(EXAMPLE_ROSTER_PATH)}  # the fictional example roster, whatever is installed
    cmd = [
        sys.executable, "-m", "beni_droid", "--offline", "--host", "127.0.0.1", "--port", str(port),
        "--data-dir", str(data_dir), "--log-level", "info" if verbose else "warning",
    ]
    out = None if verbose else subprocess.DEVNULL
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=out)
    checks: list[tuple[str, bool, str]] = []
    summary: dict[str, Any] = {}
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {token}"}, timeout=5.0, trust_env=False
        ) as client:
            st = _wait_state(client, proc)
            tel = st["telemetry"]
            settings = st.get("settings") or {}
            checks.append(("boot", True, f"ready in {time.monotonic() - t0:.1f}s on :{port}"))
            probs = simulator_identity_problems(st)
            checks.append(("positively simulator", not probs, "; ".join(probs) or
                           f"mode={tel.get('mode')} physical={tel.get('physical')} simulator_only={settings.get('simulator_only')} host={tel.get('host')}"))
            if probs:
                raise RuntimeError("refusing to send any motion request: target is not positively a non-physical simulator")
            checks.append(("sport_mode in /api/state", isinstance(tel.get("sport_mode"), int),
                           f"sport_mode={tel.get('sport_mode')} ({tel.get('sport_mode_label')})"))

            # nebi's simulator can lose its telemetry stream for good if the joystick word starts changing in the
            # first ~second of a session (reproduced with plain nebi); the goals below stop on telemetry odometry.
            time.sleep(2.0)
            if scenario == "follow":
                _follow_scenario(client, checks)
                raise _ScenarioDone
            # Turn away from the simulator's person (see the module docstring), then drive.
            turn_r = client.post("/api/action", json={"cmd": "turn", "args": {"direction": "left", "degrees": TURN_DEG}}, timeout=20.0)
            turn_deadline = time.monotonic() + 15.0  # the action runs as a background executor task
            time.sleep(0.3)
            while time.monotonic() < turn_deadline and client.get("/api/state").json().get("active_action") not in ("idle", None):
                time.sleep(0.2)
            yaw = float(((client.get("/api/state").json().get("world") or {}).get("pose") or {}).get("yaw_deg", 0.0) or 0.0)
            yaw_err = abs(((yaw - TURN_DEG) + 180.0) % 360.0 - 180.0)
            turn_detail = "" if yaw_err <= 15.0 else str((turn_r.json() or {}).get("result"))[:300]
            checks.append(("turn 180 via MotionCore", turn_r.status_code == 200 and yaw_err <= 15.0,
                           f"HTTP {turn_r.status_code} world yaw={yaw:.1f} deg (err {yaw_err:.1f}, limit 15) {turn_detail}".strip()))
            r = client.post("/api/navigate/to", json={"x_m": GOAL[0], "y_m": GOAL[1], "room_id": "living room", "label": "smoke"})
            started = r.status_code == 200 and bool(r.json().get("ok"))
            wps = ((r.json().get("route") or {}).get("waypoints") or [{}]) if started else [{}]
            arrive_tol = float(wps[-1].get("tol_m", 0.28) or 0.28)
            checks.append(("navigate/to accepted", started, f"HTTP {r.status_code} {r.text[:120] if not started else ''}".strip()))
            nav: dict[str, Any] = {}
            if started:
                deadline = time.monotonic() + NAV_TIMEOUT_S
                while time.monotonic() < deadline:
                    time.sleep(0.25)
                    nav = client.get("/api/state").json().get("navigation") or {}
                    if not nav.get("active") and nav.get("status") not in ("navigating", "starting"):
                        break
            checks.append(("navigation arrived", nav.get("status") == "arrived",
                           f"status={nav.get('status')} detail={nav.get('detail', '')!s:.80}"))
            stop_r = client.post("/api/stop")
            time.sleep(0.5)  # let odometry settle after STOP before judging the final pose
            stop_body = stop_r.json() if stop_r.status_code == 200 else {}
            checks.append(("STOP confirmed", stop_r.status_code == 200 and stop_body.get("neutral_confirmed") is True,
                           f"HTTP {stop_r.status_code} detail={stop_body.get('detail')!r}"))
            final = client.get("/api/state").json()
            mot = final.get("motion") or {}
            tr = mot.get("transport") or {}
            ep = tr.get("endpoint") or {}
            checks.append(("one wire owner", tr.get("mode") == "motor-loop" and ep.get("connected") and ep.get("foreign_sends") == 0
                           and ep.get("send_errors") == 0,
                           f"transport={tr} tick={mot.get('tick')}"))
            final_tel = final.get("telemetry") or {}
            pose = (final.get("world") or {}).get("pose") or {}
            err = math.hypot(float(pose.get("x_m", 0.0)) - GOAL[0], float(pose.get("y_m", 0.0)) - GOAL[1])
            # The navigator declares arrival inside the waypoint tolerance; allow that plus 0.15 m of coast.
            checks.append(("final pose near goal", err <= arrive_tol + 0.15,
                           f"pose=({pose.get('x_m')}, {pose.get('y_m')}) err={err:.2f} m (limit {arrive_tol + 0.15:.2f})"))
            checks.append(("never physical", not final_tel.get("physical"), f"physical={final_tel.get('physical')}"))
    except _ScenarioDone:
        pass
    except Exception as exc:  # report, then fall through to cleanup + summary
        checks.append(("service run", False, repr(exc)))
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    logs = sorted((data_dir / "nav_logs").glob("follow_*.jsonl" if scenario == "follow" else "nav_*.jsonl"))
    records: list[dict[str, Any]] = []
    for p in logs:
        records.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    summary = analyze_follow_log(records) if scenario == "follow" else analyze_flight_log(records)
    checks.append(("flight log", not summary["fails"], "; ".join(summary["fails"]) or f"{summary['ticks']} ticks"))

    ok = all(passed for _, passed, _ in checks)
    print(f"beni-droid simulator smoke ({scenario})")
    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("  flight log: " + json.dumps({k: v for k, v in summary.items() if k != "fails"}))
    print(f"SMOKE {'PASS' if ok else 'FAIL'} in {time.monotonic() - t0:.1f}s")
    if keep:
        print(f"  data dir kept: {data_dir}")
    else:
        shutil.rmtree(data_dir, ignore_errors=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the temporary data dir (flight logs)")
    ap.add_argument("--verbose", action="store_true", help="stream service logs")
    ap.add_argument("--scenario", choices=("nav", "follow"), default="nav", help="nav (default): turn + navigate; follow: follow-me")
    args = ap.parse_args()
    return run(args.keep, args.verbose, args.scenario)


if __name__ == "__main__":
    sys.exit(main())
