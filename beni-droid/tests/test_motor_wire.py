"""The wire proof: one thread owns nebi's UCP endpoint, so no moving joystick word can follow a confirmed STOP.

Real nebi `UcpClient` (on MotionCore's motor loop) against nebi's real `UcpServer` on loopback. The server floods
reliable segments (as the real robot does with video), so the client emits an ACK datagram carrying
`session.joystick_word` for each one; heartbeats run every 200 ms. A separate thread drives ly=0.5 and fires STOP at
~1000 random phases of the 50 Hz tick, including while the app event loop is blocked for 1 s. At the RECEIVER:
  * channel-0 `sn` strictly increases in arrival order (one sender, one counter);
  * after the first neutral word that arrives after a STOP, no non-neutral word arrives;
  * every client datagram was sent by the motor thread;
  * every STOP was confirmed (a neutral word sent on the current connection with an empty write buffer).
The UDP wire itself is last-arrival-wins with no ordering guarantee, so a permuted-delivery model documents the
remaining bound: a stale moving word can be applied for at most one tick plus the reorder delay.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import ucp_rig
from nebi.transport.ucp_codec import seq_diff
from ucp_rig import Link, Robot, is_neutral_word, sends_by_thread

from beni_droid.motion_core import MotionCore

PHASES = int(os.environ.get("BENI_WIRE_PHASES", "1000"))


def _motor_ident(core: MotionCore) -> int | None:
    ident = getattr(core, "motor_ident", None)
    if ident is None and core._thread is not None:
        ident = core._thread.ident
    return ident


class WireGateError(AssertionError):
    """The wire gate failed (see the report)."""


def _burn(stop: threading.Event) -> None:
    x = 0
    while not stop.is_set():  # pure-Python CPU load: holds the GIL between switch intervals
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF


async def wire_trials(*, phases: int = PHASES, block_app_loop: bool = True, seed: int = 20261130, flood_hz: float = 1000.0,
                      suppress_acks: bool = False, cpu_burners: int = 0) -> dict[str, Any]:
    """Drive ly=0.5 and STOP from another thread at `phases` random phases of the tick while the robot floods reliable
    segments (forcing ACK echoes); return the receiver-side analysis (see `check_wire_gate`). Each trial is located on
    the wire by sequence number: from the first sn after its drive started to the sn of the datagram that CONFIRMED
    its STOP neutral, and on to the next trial's first sn. ACK echoes are counted where it matters, at the RECEIVER:
    the channel-0 sn of every datagram emitted inside nebi's `send_ack_only` is recorded per trial and matched against
    that trial's arrivals. `suppress_acks` (negative control) makes `send_ack_only` a no-op; `cpu_burners` runs that
    many CPU-bound Python threads throughout (with the service's GIL switch interval)."""
    from nebi.transport.ucp_codec import UCP_CH_CONTROL, decode_ucp_datagram

    from beni_droid.motion_core import prefer_motor_latency

    # Collect cycles left by earlier tests before timing the motor loop. GC stays enabled during the trials.
    gc.collect()
    robot = Robot()
    link = Link(physical=True)
    core = MotionCore(link, targets=list, stop_gen=lambda: 0)
    core.start()
    acks = [0]
    cur = [0]  # index of the trial the stopper thread is running
    in_ack = [False]
    ack_sns: dict[int, set[int]] = {}
    burn_stop = threading.Event()
    burners = [threading.Thread(target=_burn, args=(burn_stop,), daemon=True) for _ in range(cpu_burners)]
    switch = sys.getswitchinterval()
    try:
        link.client = await ucp_rig.connect_client(core, robot.port)
        counts = sends_by_thread(link.client.ucp)
        sess = link.client.ucp.inner.session
        raw_ack, raw_send = sess.send_ack_only, sess._send_datagram

        def _ack() -> None:
            if suppress_acks:
                return
            in_ack[0] = True
            try:
                raw_ack()
            finally:
                in_ack[0] = False

        def _send(data: bytes) -> None:
            if in_ack[0] and not data.startswith(b"ucp:"):
                for seg in decode_ucp_datagram(data):
                    if seg.channel == UCP_CH_CONTROL and not seg.reliable and len(seg.payload) == 8:
                        acks[0] += 1
                        ack_sns.setdefault(cur[0], set()).add(seg.sn)
            raw_send(data)

        sess.send_ack_only = _ack
        sess._send_datagram = _send
        if flood_hz > 0:
            robot.flood(flood_hz)
        if burners:
            prefer_motor_latency()
            for b in burners:
                b.start()
        await asyncio.sleep(0.2)
        trials: list[dict[str, Any]] = []
        rng = random.Random(seed)
        done = threading.Event()
        errors: list[BaseException] = []

        def _cycles() -> None:
            try:
                for k in range(phases):
                    cur[0] = k
                    first_sn = int(sess.unrel_sn)  # every datagram of this trial has sn >= this
                    lease = core.acquire("nav", bind_task=False, preempt=True)
                    t_go = time.monotonic()
                    core.set_sticks(lease=lease, ly=0.5)
                    time.sleep(rng.uniform(0.0, 0.021))  # any phase of the 20 ms tick
                    t_stop = time.monotonic()
                    ok = core.stop_now("STOP", timeout=0.25)
                    trials.append({"first_sn": first_sn, "t_go": t_go, "t_stop": t_stop, "ok": ok,
                                   "confirm_sn": core.neutral_confirm_sn if ok else None})
                    time.sleep(0.004)  # heartbeats/ACKs/ticks keep flowing after the STOP
            except BaseException as exc:  # surfaced below
                errors.append(exc)
            finally:
                done.set()

        th = threading.Thread(target=_cycles, name="stopper", daemon=True)
        th.start()
        blocked_at = blocked_until = -1.0
        if block_app_loop:
            await asyncio.sleep(1.0)
            blocked_at = time.monotonic()
            time.sleep(1.0)  # noqa: ASYNC251 -- the app event loop is blocked; the motor loop must not care
            blocked_until = time.monotonic()
        while not done.is_set():
            await asyncio.sleep(0.05)
        th.join(1.0)
        if errors:
            raise errors[0]
        robot.stop_flood()
        await asyncio.sleep(0.1)
        arrivals = robot.snapshot()
        stats = core.stats.summary()
        motor = _motor_ident(core)
    finally:
        burn_stop.set()
        for b in burners:
            b.join(2.0)
        sys.setswitchinterval(switch)
        core.close()
        robot.close()

    sn_violations = [(a.sn, b.sn) for a, b in zip(arrivals, arrivals[1:], strict=False) if seq_diff(b.sn, a.sn) <= 0]
    by_sn = {a.sn: a for a in arrivals}
    order_violations: list[tuple[int, str]] = []
    moving_trials = pending_trials = moving_while_blocked = acks_received = 0
    for i, tr in enumerate(trials):
        lo_i, hi_i = tr["first_sn"], trials[i + 1]["first_sn"] if i + 1 < len(trials) else None
        mine = ack_sns.get(i - 1, set()) | ack_sns.get(i, set()) | ack_sns.get(i + 1, set())  # boundary races
        acks_received += sum(1 for a in arrivals if a.sn in mine and seq_diff(a.sn, lo_i) >= 0
                             and (hi_i is None or seq_diff(a.sn, hi_i) < 0))
        if tr["confirm_sn"] is None:
            continue  # counted as unconfirmed below
        lo, csn = tr["first_sn"], tr["confirm_sn"]
        hi = trials[i + 1]["first_sn"] if i + 1 < len(trials) else None
        conf = by_sn.get(csn)
        if conf is None or not is_neutral_word(conf.word):
            order_violations.append((i, f"confirmed neutral sn {csn} {'never arrived' if conf is None else 'is not neutral'}"))
            continue
        before = [a for a in arrivals if seq_diff(a.sn, lo) >= 0 and seq_diff(a.sn, csn) < 0]
        after = [a for a in arrivals if seq_diff(a.sn, csn) > 0 and (hi is None or seq_diff(a.sn, hi) < 0)]
        if any(not is_neutral_word(a.word) for a in before):  # the robot saw this trial's motion before its STOP
            moving_trials += 1
            if blocked_at <= tr["t_stop"] <= blocked_until:
                moving_while_blocked += 1
        else:
            pending_trials += 1  # the STOP cancelled the drive before any moving word went out
        late = [a for a in after if not is_neutral_word(a.word)]
        if late:
            order_violations.append((i, f"{len(late)} moving word(s) after the confirmed neutral sn {csn}: {[a.sn for a in late][:5]}"))
    foreign = {k: v for k, v in counts.items() if k != motor}
    unconfirmed = [i for i, tr in enumerate(trials) if not tr["ok"] or tr["confirm_sn"] is None]
    return {"phases": phases, "trials": len(trials), "moving_trials": moving_trials, "pending_cancellation_trials": pending_trials,
            "arrivals": len(arrivals), "flood_segments": robot.flood_sent, "acks_sent": acks[0], "acks_received": acks_received,
            "block_app_loop": block_app_loop, "cpu_burners": cpu_burners,
            "moving_trials_while_app_loop_blocked": moving_while_blocked, "sn_violations": len(sn_violations),
            "order_violations": len(order_violations), "order_examples": order_violations[:5],
            "foreign_sends": {str(k): v for k, v in foreign.items()}, "unconfirmed_stops": len(unconfirmed), "tick": stats}


def run_wire_trials(**kw: Any) -> dict[str, Any]:
    return asyncio.run(wire_trials(**kw))


def check_wire_gate(report: dict[str, Any]) -> None:
    """Raise WireGateError unless the run proves something: the ACK path was exercised (the flood forced ACK echoes),
    most trials saw motion at the receiver before their confirmed STOP neutral (also while the app loop was blocked),
    and no moving word followed a confirmed neutral."""
    problems = []
    if report["trials"] != report["phases"]:
        problems.append(f"only {report['trials']}/{report['phases']} trials ran")
    if report["moving_trials"] < max(10, report["phases"] // 2):
        problems.append(f"too few moving trials ({report['moving_trials']}/{report['phases']}): the gate proves nothing")
    if report["acks_received"] < report["phases"] or report["flood_segments"] < report["phases"]:
        problems.append(f"no ACK traffic exercised (ACK datagrams received {report['acks_received']}, sent {report['acks_sent']}, "
                        f"flood {report['flood_segments']})")
    for key in ("sn_violations", "order_violations", "unconfirmed_stops"):
        if report[key]:
            problems.append(f"{key}={report[key]}")
    if report["foreign_sends"]:
        problems.append(f"foreign sends {report['foreign_sends']}")
    if report["block_app_loop"] and report["moving_trials_while_app_loop_blocked"] < 10:
        problems.append("too few moving trials while the app loop was blocked")
    tick = report["tick"]
    if tick.get("max_ms") is None or tick["max_ms"] >= 100.0:
        problems.append(f"motor tick max {tick.get('max_ms')} ms")
    if tick.get("stalls"):
        problems.append(f"{tick['stalls']} stall revocation(s)")
    if problems:
        raise WireGateError("; ".join(problems) + f" | {json.dumps(report)}")


@pytest.mark.asyncio
async def test_stop_is_the_last_word_under_ack_flood_at_random_phases() -> None:
    report = await wire_trials()
    sys.stdout.write(f"WIRE PROOF {json.dumps(report)}\n")
    if os.environ.get("BENI_WIRE_REPORT"):
        Path(os.environ["BENI_WIRE_REPORT"]).write_text(json.dumps(report, indent=1), encoding="utf-8")  # noqa: ASYNC240
    check_wire_gate(report)


def test_wire_gate_rejects_runs_that_prove_nothing() -> None:
    """Self-check of the gate on synthetic reports: no motion, no ACK traffic, a late moving word, a foreign sender,
    an unconfirmed STOP, too little motion while the app loop was blocked: each fails it."""
    good = {"phases": 100, "trials": 100, "moving_trials": 97, "pending_cancellation_trials": 3, "acks_sent": 900, "acks_received": 900,
            "flood_segments": 900, "sn_violations": 0, "order_violations": 0, "unconfirmed_stops": 0, "foreign_sends": {},
            "block_app_loop": True, "moving_trials_while_app_loop_blocked": 40, "tick": {"max_ms": 21.0, "stalls": 0}}
    check_wire_gate(good)
    for bad in ({"moving_trials": 0, "pending_cancellation_trials": 100}, {"acks_received": 0}, {"flood_segments": 0},
                {"order_violations": 1}, {"foreign_sends": {"1": 3}}, {"unconfirmed_stops": 2}, {"trials": 99},
                {"moving_trials_while_app_loop_blocked": 2}, {"tick": {"max_ms": 120.0, "stalls": 0}}, {"tick": {"max_ms": 21.0, "stalls": 1}}):
        with pytest.raises(WireGateError):
            check_wire_gate({**good, **bad})


@pytest.mark.asyncio
async def test_stop_is_the_last_word_with_cpu_burners() -> None:
    """The same gate with two CPU-bound Python threads running (the service's GIL switch interval applies): tick max
    under 100 ms and no stall revocation."""
    report = await wire_trials(cpu_burners=2, seed=20261201)
    sys.stdout.write(f"WIRE PROOF (cpu burners) {json.dumps(report)}\n")
    if os.environ.get("BENI_WIRE_REPORT"):
        Path(os.environ["BENI_WIRE_REPORT"] + ".burners.json").write_text(json.dumps(report, indent=1), encoding="utf-8")  # noqa: ASYNC240
    check_wire_gate(report)


def test_wire_gate_fails_live_without_ack_echoes() -> None:
    """Negative control at the receiver: with the flood on but nebi's ACK sender a no-op, no ACK-originated datagram
    arrives, and the gate must refuse the run (it counts ACK datagrams by sn at the receiver, not handler calls)."""
    report = run_wire_trials(phases=40, block_app_loop=False, suppress_acks=True)
    assert report["flood_segments"] >= 40 and report["acks_received"] == 0
    with pytest.raises(WireGateError, match="ACK"):
        check_wire_gate(report)


def test_wire_gate_fails_live_with_the_flood_off() -> None:
    """A live run without the robot's reliable flood exercises no ACK echoes: the gate must refuse it."""
    report = run_wire_trials(phases=40, block_app_loop=False, flood_hz=0.0)
    assert report["moving_trials"] >= 20 and report["order_violations"] == 0
    with pytest.raises(WireGateError, match="ACK"):
        check_wire_gate(report)


@pytest.mark.asyncio
async def test_close_with_a_queued_tick_sends_neutral_before_leaving() -> None:
    robot = Robot()
    link = Link(physical=False)
    core = MotionCore(link)
    try:
        link.client = await ucp_rig.connect_client(core, robot.port)
        lease = core.acquire("nav", bind_task=False)
        assert core.set_sticks(lease=lease, ly=0.5)
        assert await asyncio.to_thread(robot.wait_for, lambda: bool(robot.words) and not is_neutral_word(robot.words[-1].word))

        # Hold the loop so the next command tick sees the close request before it runs.
        blocked = threading.Event()

        def hold_until_close() -> None:
            blocked.set()
            core._stop_evt.wait(2.0)

        loop = core.motor_loop()
        assert loop is not None
        loop.call_soon_threadsafe(hold_until_close)
        assert await asyncio.to_thread(blocked.wait, 1.0)
        assert core.set_sticks(lease=lease, ly=0.5)
        core.close()

        assert await asyncio.to_thread(robot.wait_for, lambda: robot.server.session is None)
        assert is_neutral_word(robot.words[-1].word)
        assert lease.revoked and not link.client.ucp.connected
    finally:
        core.close()
        robot.close()


@pytest.mark.asyncio
async def test_sender_never_emits_a_moving_word_after_its_neutral() -> None:
    """Astra round 2: the receiver applied seq0 ly .5 -> seq2 ly 0 -> seq1 ly .5 because two senders (MotionCore on a
    dup() socket, nebi's ACK path on the loop) shared one session. With one wire owner the SENDER's own datagram
    sequence is the proof: sn strictly increasing in send order, and nothing moving after the STOP neutral."""
    import struct

    from nebi.transport.ucp_codec import UCP_CH_CONTROL, decode_ucp_datagram

    robot = Robot()
    link = Link(physical=True)
    core = MotionCore(link, targets=list, stop_gen=lambda: 0)
    core.start()
    sent: list[tuple[int, int, int]] = []  # (sn, word, thread)
    try:
        link.client = await ucp_rig.connect_client(core, robot.port)
        sess = link.client.ucp.inner.session
        orig = sess._send_datagram

        def _rec(data: bytes) -> None:
            for s in decode_ucp_datagram(data) if not data.startswith(b"ucp:") else []:
                if s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == 8:
                    sent.append((s.sn, struct.unpack("<Q", s.payload)[0], threading.get_ident()))
            orig(data)

        sess._send_datagram = _rec
        robot.flood(2000.0)
        cycles: list[tuple[int, int, int]] = []  # (index at STOP, index when STOP returned, index at the next drive)
        for _ in range(60):
            if cycles:
                cycles[-1] = (*cycles[-1][:2], len(sent))
            lease = core.acquire("nav", bind_task=False, preempt=True)
            core.set_sticks(lease=lease, ly=0.5)
            await asyncio.to_thread(time.sleep, random.uniform(0.0, 0.02))
            i_stop = len(sent)
            assert await asyncio.to_thread(core.stop_now, "STOP", timeout=0.25)
            cycles.append((i_stop, len(sent), -1))
            await asyncio.to_thread(time.sleep, 0.005)
        cycles[-1] = (*cycles[-1][:2], len(sent))
        motor = _motor_ident(core)
    finally:
        core.close()
        robot.close()
    assert len(sent) > 600
    assert all(seq_diff(b[0], a[0]) == 1 for a, b in zip(sent, sent[1:], strict=False))  # one counter: no gaps, no repeats
    assert {th for _, _, th in sent} == {motor}
    for i_stop, i_conf, i_next in cycles:
        window = sent[i_stop:i_next]
        first = next(k for k, (_, w, _) in enumerate(window) if is_neutral_word(w))
        assert i_stop + first < i_conf  # the confirmed neutral went out before stop_now returned
        assert all(is_neutral_word(w) for _, w, _ in window[first:])  # and nothing moving after it


def _apply_with_reorder(sends: list[tuple[float, int]], delays: list[float]) -> list[tuple[float, int]]:
    """Last-arrival-wins receiver: (arrival time, word) in arrival order."""
    arr = sorted(((t + d, w) for (t, w), d in zip(sends, delays, strict=True)), key=lambda x: x[0])
    return arr


def test_permuted_delivery_is_bounded_by_one_tick_plus_the_reorder_delay() -> None:
    """The wire has no ordering guarantee (all 63 payload bits are allocated; channel-0 sn/ts are ignored by the
    robot), so even a perfectly ordered sender can be permuted by the network. Model: one sender emits a moving word
    every tick plus ACK/heartbeat echoes of the current word in between; STOP sends neutral at once and then every
    tick. Each datagram is delayed by up to D. The robot (last arrival wins) may apply a stale moving word after the
    STOP, but for at most one tick plus the reorder delay (2 D: the stale word's and the next neutral's)."""
    period = 0.02
    rng = random.Random(7)
    for d_max in (0.0, 0.005, 0.015, 0.04):
        worst = 0.0
        for _ in range(1500):
            t_stop = rng.uniform(0.1, 0.3)
            sends: list[tuple[float, int]] = []
            t = rng.uniform(0.0, period)
            moving, neutral = 1, 0
            while t < t_stop + 0.3:
                sends.append((t, moving if t < t_stop else neutral))
                for _ in range(rng.randint(0, 3)):  # ACK echoes of the current word between ticks
                    te = t + rng.uniform(0.0, period)
                    sends.append((te, moving if te < t_stop else neutral))
                t += period
            sends.append((t_stop, neutral))  # STOP: tick_now sends neutral immediately
            sends.sort()
            arrivals = _apply_with_reorder(sends, [rng.uniform(0.0, d_max) for _ in sends])
            # how long after the STOP the robot's applied word can still be a moving one
            applied_moving_until = t_stop
            current = moving
            for ta, w in arrivals:
                if current == moving and ta > t_stop:
                    applied_moving_until = max(applied_moving_until, ta)
                current = w
            worst = max(worst, applied_moving_until - t_stop)
        assert worst <= period + 2 * d_max + 1e-9, (d_max, worst)
        if d_max == 0.0:
            assert worst <= 1e-9  # an in-order wire applies the STOP neutral immediately


@pytest.mark.asyncio
async def test_stand_sequence_reaches_the_wire_in_order_with_motioncore_sticks_only() -> None:
    """MotionCore's stand (bit 59 1 -> 0 from latch 0) goes out in order, each level held for several delivered
    frames (never coalesced away); nebi's own stick value and its own stand request never reach the wire."""
    from fake_ucp import attach

    link = Link(physical=False)
    core = MotionCore(link, targets=list, stop_gen=lambda: 0)
    core.start()
    try:
        link.client, sess = attach(core)
        motion = link.client.motion
        motion.joystick.ly = 0.7  # nebi's own stick value must never reach the wire
        t0 = time.monotonic()
        await motion.stand(force=True)  # nebi's own request: no bit 59 on the wire
        lease = core.acquire("posture", bind_task=False)
        assert (await core.stand(lease)).ok
        await asyncio.sleep(0.25)
        frames = [st for _, st, _ in sess.frames(since=t0)]
    finally:
        core.close()
    latch = [bool(st.stand_up_fold) for st in frames]
    first_up = latch.index(True)
    back_down = latch.index(False, first_up)
    assert back_down - first_up >= 5  # bit 59 = 1 held for several ticks before the 1 -> 0 edge
    assert not any(latch[back_down:])  # and the latch stays down
    assert all(abs(st.ly) < 1e-3 for st in frames)
