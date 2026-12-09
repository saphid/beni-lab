"""Follow-me runner (Stage 2): a state machine over leased MotionCore targets, plus its executor driver.

    BINDING -> TRACKING <-> HOLDING (standoff / MotionCore veto / obstacle guard)
                  |  ^
                  v  |  (the SAME target id back within the grace, fresh, WITH fresh independent visual identity)
              LOST_GRACE (2 s, neutral)
    any state -> ENDED: stop, revoked, tilt, lost, identity changed, no visual identity, blocked > 5 s, 5 min limit

A loss MotionCore saw on any tick is latched on the lease (`Lease.follow_lost`) and counts as a loss here too, even if
the target is back before this loop looks; MotionCore stays neutral until the driver re-arms it
(`MotionCore.rearm_follow`) with identity evidence observed after its latest loss tick, else the follow ends.

Rules: a follow starts only from a one-use authorization minted from the current spoken turn (`follow_auth.py`: an
explicit first-person request from a voice-identified household adult); enablement, mode and that authorization are
checked BEFORE any posture change or motion (`follow_preflight`). Binding, and every reacquisition after a loss, needs
INDEPENDENT visual evidence that the visible target is that adult (`follow_identity.py`; the voice match and profile
fields copied from it never count): none = refuse to start / end the follow. nebi's range comes from the box height, so
a short person reads too far, hence adults only. Never rebinds to another id and never falls back to the largest
detection; unknown range holds; no reverse, no search turns, no escape manoeuvres (an obstacle HOLDS). Every translation goes through MotionCore
as `source="follow"` on a lease carrying `follow_target`/`follow_identity`, so MotionCore exempts only that person and
only from the travel cone, and re-checks freshness and identity every tick. No firmware follow or tracking call is
made (`scripts/check_no_firmware_follow.py`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beni_droid.follow import FOLLOW_STANDOFF_M, FollowPolicy, clamp_standoff
from beni_droid.follow_auth import FollowAuthorization, authorization_problem, plan_turn
from beni_droid.follow_identity import EVIDENCE_MAX_AGE_S, evidence_problem, visual_identity_evidence
from beni_droid.household import HOUSEHOLD_MEMBERS, canonical_person_id
from beni_droid.motion_core import FOLLOW_MAX_AGE_S, FOLLOW_SOURCE

logger = logging.getLogger(__name__)

BINDING, TRACKING, HOLDING, LOST_GRACE, ENDED = "binding", "tracking", "holding", "lost_grace", "ended"
LOST_GRACE_S = 2.0
BLOCKED_LIMIT_S = 5.0
MAX_FOLLOW_S = 300.0
LOOP_PERIOD_S = 0.05
TRAIL_MODES = frozenset({"", "trail", "behind", "follow", "default"})
REFUSED_MODES = frozenset({"orbit", "circle", "lead", "front", "parallel", "side", "spotlight"})


def follow_mode(raw: Any) -> tuple[str, str]:
    """("trail", "") for every mode that can map to trailing; ("", why) for orbit/lead/parallel (and synonyms)."""
    mode = str(raw or "").strip().lower()
    if mode in REFUSED_MODES:
        return "", f"follow mode {mode!r} is not available (only trailing behind)"
    return "trail", ""


def follow_refusal(identity: Any, *, visual_age_group: str = "") -> str:
    """Why this caller may not be followed ("" = an identified household adult)."""
    pid = canonical_person_id(identity)
    if pid is None:
        return "caller not identified as a household adult"
    if str(HOUSEHOLD_MEMBERS[pid].get("age_group")) != "adult":
        return f"{HOUSEHOLD_MEMBERS[pid]['display_name']} is not an adult: only identified adults can be followed"
    if str(visual_age_group or "").strip().lower() == "child":
        return f"the person bound as {HOUSEHOLD_MEMBERS[pid]['display_name']} looks like a child"
    return ""


def _tget(target: Any, key: str) -> Any:
    return target.get(key) if isinstance(target, dict) else getattr(target, key, None)


@dataclass
class Observation:
    """What the driver saw this loop (all about the ONE bound target id)."""

    target: Any = None  # the live detection with the bound id, None when not in view
    targets_age_s: float = math.inf
    obstacle_cm: Any = None
    tilted: bool = False
    lease_ok: bool = True
    stop: bool = False
    guard_hold: str = ""  # obstacle guard wants a hold ("" = clear)
    vetoed: str = ""  # MotionCore refused this follow's last translation ("" = not)
    evidence: Any = None  # follow_identity.VisualIdentityEvidence for the bound target (None = none)
    evidence_age_s: float = math.inf
    core_lost: bool = False  # MotionCore latched a loss of the target (`Lease.follow_lost`): neutral until re-armed


@dataclass(frozen=True)
class FollowStep:
    state: str
    v_mps: float = 0.0
    omega_dps: float = 0.0
    reason: str = ""
    range_m: float | None = None
    rearm: bool = False  # reacquired on post-loss visual identity: the driver must re-arm MotionCore's latched loss

    @property
    def ended(self) -> bool:
        return self.state == ENDED


@dataclass
class FollowMachine:
    """Pure follow state machine (injected clock). Never rebinds: it only ever looks at `target_id`."""

    target_id: Any
    identity: str | None
    clock: Callable[[], float] = time.monotonic
    standoff_m: float = FOLLOW_STANDOFF_M
    lost_grace_s: float = LOST_GRACE_S
    blocked_limit_s: float = BLOCKED_LIMIT_S
    max_duration_s: float = MAX_FOLLOW_S
    max_age_s: float = FOLLOW_MAX_AGE_S
    evidence_max_age_s: float = EVIDENCE_MAX_AGE_S
    state: str = BINDING
    end_reason: str = ""
    policy: FollowPolicy = field(init=False)
    started_at: float = field(init=False)
    lost_since: float | None = field(default=None, init=False)
    blocked_since: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.policy = FollowPolicy(self.standoff_m)
        self.started_at = self.clock()

    def end(self, reason: str) -> FollowStep:
        if self.state != ENDED:
            self.state, self.end_reason = ENDED, reason
        return FollowStep(ENDED, reason=self.end_reason)

    def _evidence_problem(self, obs: Observation) -> str:
        return evidence_problem(obs.evidence, obs.evidence_age_s, target_id=self.target_id, identity=self.identity,
                                max_age_s=self.evidence_max_age_s)

    def _fresh(self, obs: Observation) -> bool:
        if obs.target is None or _tget(obs.target, "label") not in (None, "person"):
            return False
        try:
            age = float(obs.targets_age_s)
        except (TypeError, ValueError):
            return False
        return math.isfinite(age) and age <= self.max_age_s

    def step(self, obs: Observation) -> FollowStep:
        if self.state == ENDED:
            return FollowStep(ENDED, reason=self.end_reason)
        now = self.clock()
        if obs.stop:
            return self.end("stop")
        if not obs.lease_ok:
            return self.end("revoked")
        if obs.tilted:
            return self.end("tilt")
        if now - self.started_at >= self.max_duration_s:
            return self.end("time limit")
        want = str(self.identity or "").strip().lower()
        if obs.target is not None:
            have = str(_tget(obs.target, "known_identity") or "").strip().lower()
            if want and have and have != want:
                return self.end("identity changed")
        ev = obs.evidence
        if ev is not None and getattr(ev, "target_id", None) == self.target_id and (
                getattr(ev, "person_id", "") != want or getattr(ev, "age_group", "") != "adult"):
            return self.end("identity changed")  # the image says this target is someone else, or not an adult
        fresh = self._fresh(obs)
        if self.state == BINDING:
            if not fresh:
                return self.end("not in view")
            why = self._evidence_problem(obs)
            if why:
                return self.end(f"no visual identity: {why}")
            self.state = TRACKING
        if self.state == LOST_GRACE and now - (self.lost_since if self.lost_since is not None else now) >= self.lost_grace_s:
            return self.end("lost")  # the grace deadline is checked BEFORE any reacquisition is considered
        if not fresh or (obs.core_lost and self.state != LOST_GRACE):
            # MotionCore's latch counts as a loss even if the target is back by now (it may have vanished between
            # two runner loops): the same id then needs fresh post-loss visual identity like any reacquisition.
            if self.state != LOST_GRACE:
                self.state, self.lost_since = LOST_GRACE, now
                self.blocked_since = None
            why = ("target not in view" if obs.target is None else "target observation stale") if not fresh else \
                "MotionCore saw the target lost"
            return FollowStep(LOST_GRACE, reason=why)
        if self.state == LOST_GRACE:
            # The same tracker id back is no proof of the same person: it needs fresh independent visual identity,
            # observed after the loss began. None: end (never resume on an unconfirmed person).
            why = self._evidence_problem(obs)
            if not why and now - float(obs.evidence_age_s) < float(self.lost_since or now):
                why = "visual evidence predates the loss"
            if why:
                return self.end(f"reacquired without visual identity: {why}")
            self.state, self.lost_since = TRACKING, None  # resume, but only beyond the resume range
            self.policy.advancing = False
            if obs.core_lost:  # neutral this loop; the driver re-arms MotionCore with this evidence (or ends)
                return FollowStep(TRACKING, 0.0, 0.0, "re-arming on post-loss visual identity", rearm=True)
        cmd = self.policy.command(obs.target, obs.obstacle_cm)
        blocked = obs.guard_hold or (obs.vetoed if cmd.v_mps > 0.0 else "")
        if blocked:
            self.blocked_since = now if self.blocked_since is None else self.blocked_since
            if now - self.blocked_since > self.blocked_limit_s:
                return self.end(f"blocked: {blocked}")
            self.state = HOLDING
            if obs.guard_hold:  # an obstacle ahead: hold completely (no escape manoeuvre)
                return FollowStep(HOLDING, 0.0, 0.0, f"obstacle: {obs.guard_hold}", cmd.range_m)
            # MotionCore vetoed the translation: keep asking, it re-checks every tick (and keep facing the person)
            return FollowStep(HOLDING, cmd.v_mps, cmd.omega_dps, f"vetoed: {obs.vetoed}", cmd.range_m)
        self.blocked_since = None
        if cmd.v_mps <= 0.0:
            self.state = HOLDING
            return FollowStep(HOLDING, 0.0, cmd.omega_dps, cmd.hold or "standoff", cmd.range_m)
        self.state = TRACKING
        return FollowStep(TRACKING, cmd.v_mps, cmd.omega_dps, "", cmd.range_m)


# ---------------------------------------------------------------------------
# Flight log: what MotionCore actually decided and sent, per tick, while a follow runs
# ---------------------------------------------------------------------------


def _sim_truth(link: Any, target_id: Any) -> dict[str, Any] | None:
    """Simulator ground truth (robot pose, followed actor, true separation); None off the simulator."""
    sim = getattr(link, "simulator", None)
    sim_t = getattr(sim, "beni_sim_t", None) if sim is not None else None
    if sim_t is None:
        return None
    try:
        from nebi.sim.render import world_actors

        actor = next((a for a in world_actors(float(sim_t)) if a.get("id") == target_id), None)
        rx, ry = float(sim.pos_x), float(sim.pos_y)
        out: dict[str, Any] = {"sim_t": round(float(sim_t), 3), "robot": [round(rx, 3), round(ry, 3), round(math.degrees(float(sim.yaw_rad)), 1)]}
        if actor is not None:
            out["person"] = [round(float(actor["x"]), 3), round(float(actor["y"]), 3)]
            out["sep_m"] = round(math.hypot(float(actor["x"]) - rx, float(actor["y"]) - ry), 3)
        return out
    except Exception:
        return None


class FollowRecorder:
    """Per-tick follow log. `on_frame` runs on the motor thread (append only); `drain` writes on the app loop."""

    def __init__(self, ex: Any, target_id: Any, path: Path | None) -> None:
        self.ex, self.target_id = ex, target_id
        self.buf: deque[dict[str, Any]] = deque(maxlen=4000)
        self.fp = None
        self.path = path
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.fp = path.open("a", encoding="utf-8")
            except OSError:
                self.fp = None
        self.state = BINDING

    def on_frame(self, frame: Any, rec: dict[str, Any] | None) -> None:
        core = self.ex.motion_core
        try:
            targets = list(self.ex._motion_targets() or [])
            age = float(self.ex._motion_targets_age())
        except Exception:
            targets, age = [], math.inf
        sent = rec or {}
        self.buf.append({
            "t": round(float(frame.t), 4),
            "state": self.state,
            "source": frame.source,
            "sent": {k: sent.get(k) for k in ("ly", "lx", "rx", "delivered", "seq")},
            "target_v": frame.target_v,
            "clamps": list(frame.clamps),
            "check": dict(core.follow_check) if core.follow_check else None,
            "targets_age_s": round(age, 3) if math.isfinite(age) else None,
            "targets": [{"id": _tget(t, "target_id"), "label": _tget(t, "label"), "d": _tget(t, "distance_m"), "cx": _tget(t, "cx")}
                        for t in targets],
            "truth": _sim_truth(self.ex.link, self.target_id),
        })

    def note(self, **kw: Any) -> None:
        self.buf.append({"t": round(time.monotonic(), 4), "event": kw})

    def drain(self) -> None:
        lines = []
        while self.buf:
            lines.append(json.dumps(self.buf.popleft(), default=str))
        if self.fp is not None and lines:
            with contextlib.suppress(OSError):
                self.fp.write("\n".join(lines) + "\n")

    def close(self) -> None:
        self.drain()
        if self.fp is not None:
            with contextlib.suppress(OSError):
                self.fp.close()
            self.fp = None


def _vetoed(frame: Any) -> str:
    """The translation veto MotionCore applied to this follow's last frame ("" when none)."""
    if getattr(frame, "source", "") != FOLLOW_SOURCE:
        return ""
    for c in getattr(frame, "clamps", ()) or ():
        if str(c).startswith(("people:", "follow:", "geofence", "people check")):
            return str(c)
    return ""


def _positively_simulator(link: Any) -> bool:
    return getattr(link, "simulator", None) is not None and getattr(link, "is_physical", True) is False


# ---------------------------------------------------------------------------
# Executor driver
# ---------------------------------------------------------------------------


async def _refuse(ex: Any, reason: str, detail: str, *, subtitle: str, emotion: str = "negative") -> dict[str, Any]:
    ex._follow_status = {"state": ENDED, "reason": reason, "detail": detail, "neutral_confirmed": None, "ts": time.time()}
    with contextlib.suppress(Exception):
        await ex.emit_beep(emotion, subtitle=subtitle, expression="no")
    await ex._emit_event({"type": "action_blocked", "cmd": "follow_me", "reason": reason, "detail": detail})
    return {"ok": False, "reason": reason, "detail": detail}


def guard_verdict(clearance: Any, stalled_s: float) -> str:
    """The obstacle guard's hold reason ("" = clear). A valid blocked-front or stall verdict is honoured whatever the
    followed person's box size (a big box is no proof that the blockage IS that person)."""
    if not getattr(clearance, "valid", False):
        return "visual guard has no valid view"
    if getattr(clearance, "blocked_front", False) or float(stalled_s or 0.0) >= 0.72:
        return str(getattr(clearance, "reason", "") or "front blocked")
    return ""


async def follow_preflight(ex: Any, args: dict[str, Any]) -> tuple[dict[str, Any] | None, FollowAuthorization | None]:
    """The gates that need no robot motion, checked BEFORE any posture change: enablement, mode and the one-use
    authorization of the turn whose plan runs this. Taking the authorization consumes it whatever happens next.
    Returns (refusal, None) or (None, authorization)."""
    turn = plan_turn()
    auth = ex.take_follow_authorization(turn)
    if not _positively_simulator(ex.link) and not bool(getattr(ex.config, "follow_physical_enabled", False)):
        return await _refuse(ex, "follow_disabled",
                             "Follow on the physical robot is off until its supervised hardware check (BENI_FOLLOW_PHYSICAL=1).",
                             subtitle="Follow is off for now"), None
    _, why = follow_mode(args.get("mode"))
    if why:
        return await _refuse(ex, "follow_mode_refused", why, subtitle="I can only follow behind you"), None
    why = authorization_problem(auth, turn_id=turn)
    if why:
        return await _refuse(ex, "follow_not_authorized", f"{why}: say 'follow me' — staying put.",
                             subtitle="Say 'follow me' to start", emotion="curious"), None
    return None, auth


async def run_follow(ex: Any, args: dict[str, Any], auth: FollowAuthorization) -> dict[str, Any]:
    """Bind the authorized adult caller (in view, no turning), confirm it visually, stand, and trail them through
    MotionCore until stop/loss/limit. `follow_preflight` must have passed (it returns `auth`)."""
    from beni_droid.caller_binding import bind_caller

    stop_gen = ex._stop_gen
    standoff = clamp_standoff(args.get("distance_m", FOLLOW_STANDOFF_M))
    who = canonical_person_id(auth.speaker_id)
    refusal = follow_refusal(who)
    if refusal:  # unreachable (minted only for household adults); fail closed
        return await _refuse(ex, "follow_refused", refusal, subtitle="I only follow grown-ups")
    binding = await bind_caller(ex, spk_id=str(who), transcript_default="follow me", allow_turn=False)
    person = ex._target_by_id(binding.target_id) if binding.bound else None
    if person is None:
        return await _refuse(ex, "caller_not_identified", f"{binding.why_not or 'caller no longer in view'} — staying safely in place.",
                             subtitle="Who should I follow?", emotion="curious")
    target_id = binding.target_id
    ev, ev_age, ev_why = visual_identity_evidence(ex, target_id)
    why = ev_why or evidence_problem(ev, ev_age, target_id=target_id, identity=who)
    if why:
        return await _refuse(ex, "no_visual_identity", f"Can't confirm by sight who to follow: {why} — staying safely in place.",
                             subtitle="I can't see it's you")
    if ex._stop_gen != stop_gen:
        return {"ok": False, "reason": "stopped"}
    if not await ex._ensure_standing():  # the first posture change: every gate above has passed
        return await _refuse(ex, "not_standing", "Could not stand up to follow.", subtitle="Can't stand up")
    if ex._stop_gen != stop_gen:
        return {"ok": False, "reason": "stopped"}
    lease = ex._motion_lease("follow")
    if lease is None:
        return await _refuse(ex, "motion_owner_busy", ex.motion_core.owner_reason() or "no motion lease", subtitle="Busy right now")
    client = ex.link.client
    machine = FollowMachine(target_id, who, standoff_m=standoff)
    log_path = None
    if bool(getattr(ex.link, "is_physical", False)) or bool(getattr(ex.config, "flight_log_sim", False)):
        log_path = Path(getattr(ex.config, "data_dir", Path("data"))) / "nav_logs" / f"follow_{int(time.time() * 1000)}.jsonl"
    rec = FollowRecorder(ex, target_id, log_path)
    ex._follow_status = {"state": BINDING, "target_id": target_id, "identity": who, "standoff_m": standoff, "reason": "",
                         "evidence": ev.source if ev is not None else None, "authorized_turn": auth.turn_id,
                         "neutral_confirmed": None, "log": str(log_path) if log_path else None, "ts": time.time()}
    lease.follow_lost, lease.follow_lost_at = "", -math.inf
    lease.follow_target, lease.follow_identity = target_id, who
    ex._follow_recorder = rec
    use_visual = ex._visual_guard_active()
    if use_visual:
        ex.visual_reflex.reset(ex.link.get_latest_jpeg())
    last_vis_ts = 0.0
    guard_hold = ""
    step = FollowStep(BINDING)
    name = HOUSEHOLD_MEMBERS[who]["display_name"] if who in HOUSEHOLD_MEMBERS else "you"
    await ex.emit_beep("happy", subtitle=f"Following you, {name}!", expression="cool")
    try:
        while True:
            t = client.telemetry
            tilted = ex.update_safety_interlock(float(getattr(t, "pitch_deg", 0.0) or 0.0), float(getattr(t, "roll_deg", 0.0) or 0.0))
            cur = ex._target_by_id(target_id)
            now = time.monotonic()
            if use_visual and now - last_vis_ts >= 0.09:
                last_vis_ts = now
                _, cl = ex.visual_reflex.update(ex.link.get_latest_jpeg(), commanding_motion=step.v_mps > 0.0)
                guard_hold = guard_verdict(cl, ex.visual_reflex.stalled_s)
            ev, ev_age, _ = visual_identity_evidence(ex, target_id)
            obs = Observation(target=cur, targets_age_s=ex._motion_targets_age(), obstacle_cm=getattr(t, "obstacle_cm", None),
                              tilted=bool(tilted), lease_ok=lease.valid, stop=ex._stop_gen != stop_gen, guard_hold=guard_hold,
                              vetoed=_vetoed(ex.motion_core.last_frame), evidence=ev, evidence_age_s=ev_age,
                              core_lost=bool(lease.follow_lost))
            step = machine.step(obs)
            if step.rearm:  # MotionCore re-checks that this evidence post-dates ITS latest loss tick
                why = ex.motion_core.rearm_follow(lease, evidence_at=getattr(ev, "observed_at", math.nan))
                if why:
                    step = machine.end(f"reacquired without visual identity: {why}")
            rec.state = step.state
            ex._follow_status.update(state=step.state, reason=step.reason or machine.end_reason, range_m=step.range_m)
            if step.ended:
                break
            if not ex.drive_target(step.v_mps, step.omega_dps, owner="follow", lease=lease, source=FOLLOW_SOURCE):
                machine.end("revoked")
                break
            rec.drain()
            await asyncio.sleep(LOOP_PERIOD_S)
    finally:
        lease.follow_target = None  # the exemption never outlives the follow (the lease is shared with nested moves)
        lease.follow_identity = None
        lease.follow_lost, lease.follow_lost_at = "", -math.inf
        ex._follow_recorder = None
        ex.safety.mark_commanded_motion()
        ex.active_cmd = (0.0, 0.0, 16.0 / 31.0)
        ex.motion_hold()
        if machine.state != ENDED:
            machine.end("cancelled")
        ex._follow_status.update(state=ENDED, reason=machine.end_reason)
        rec.note(ended=machine.end_reason)
        rec.close()
    neutral = await confirm_neutral(ex, lease)
    ex._follow_status["neutral_confirmed"] = neutral
    reason = machine.end_reason
    if reason in ("lost", "not in view"):
        await ex.emit_beep("sheepish", subtitle="Lost sight of you — where'd you go?", expression="wink")
        await ex._emit_event({"type": "action_blocked", "cmd": "follow_me", "reason": "target_lost", "detail": "Lost the person I was following"})
    elif reason == "identity changed":
        await ex.emit_beep("curious", subtitle="That's not who I was following!", expression="wink")
        await ex._emit_event({"type": "action_blocked", "cmd": "follow_me", "reason": "identity_changed", "detail": reason})
    elif reason.startswith(("no visual identity", "reacquired without visual identity")):
        await ex.emit_beep("curious", subtitle="I can't see it's you — stopping.", expression="wink")
        await ex._emit_event({"type": "action_blocked", "cmd": "follow_me", "reason": "identity_unconfirmed", "detail": reason})
    elif reason.startswith("blocked") or reason == "time limit":
        await ex.emit_beep("sheepish", subtitle="I'll stop following here.", expression="wink")
        await ex._emit_event({"type": "action_blocked", "cmd": "follow_me", "reason": "follow_ended", "detail": reason})
    return {"ok": True, "ended": reason, "neutral_confirmed": neutral}


async def confirm_neutral(ex: Any, lease: Any) -> bool | None:
    """One neutral frame under `lease` (still valid) and whether the transport delivered it; None when the lease is
    gone (STOP/revocation: MotionCore already went neutral and `confirm_stop` reports it)."""
    if lease is None or not lease.valid:
        return None
    res = await ex.motion_core.submit_sticks(lease=lease, timeout=0.5)
    return bool(res.get("delivered"))
