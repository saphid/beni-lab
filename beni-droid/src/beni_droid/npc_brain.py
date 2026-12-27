"""Video-Game NPC Brain Layer for Beni: Shared Blackboard, Interruptible Goal Stack & SQLite Memory.

Treats Beni like a persistent autonomous game NPC (Sims Utility AI + Behavior-Tree Goal Stack +
Radiant-AI Blackboard & Per-Person Memory) so the deterministic runtime loop owns spatial beliefs,
interruptible multi-minute quests, and per-person relationships — while the local MLX LLM stays
fast (<150 ms) as a quest parser & summarizer rather than the real-time loop.

Four core pieces:
  1. `NpcMemoryStore` (SQLite WAL):
       - `npc_people`: per-person sheets (every household roster member, guests) with
         affinity, preferred speed/stunt policy, last-known location, and interaction counts.
       - `npc_episodes`: bounded rolling episodic log (newest 120 notable events with salience).
       - `npc_facts`: distilled compact semantic facts (e.g. room quirks, favorite spots).
       - `npc_goals`: persisted quest history & resumable state.
  2. `NpcBlackboard`:
       - Canonical live belief state (`pose`, `battery`, `quiet_mode`, `tilt_interlock`,
         `person_beliefs` with exponential time-decay confidence).
  3. `NpcGoalStack`:
       - Priority lanes (`P0_SURVIVAL=100`, `P2_INTERRUPT=80`, `P1_QUEST=70`, `P3_SOCIAL=40`,
         `P4_ROUTINE=15`) with real `PAUSE -> RESUME` semantics: a brief interrupt (e.g. petting,
         `jump`, `emote`, `look`) pauses an active quest (`follow_person`, `stay_near`, `patrol`)
         and cleanly resumes it afterward, whereas explicit `stop`/`estop` cancels all active quests.
  4. `NpcDirector`:
       - Facade uniting Blackboard + GoalStack + MemoryStore, exposing `snapshot()` for `/api/npc`
         and `compact_prompt_context()` (<180 tokens) for `DroidBrain`.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beni_droid.household import HOUSEHOLD_MEMBERS, KNOWN_VOICE_TIERS, canonical_person_id

P0_SURVIVAL = 100
P2_INTERRUPT = 80
P1_QUEST = 70
P3_SOCIAL = 40
P4_ROUTINE = 15

def default_family_seed() -> tuple[dict[str, Any], ...]:
    """Per-person sheets seeded into `npc_people` from the household roster (`household.py`)."""
    return tuple(
        {
            "person_id": m["person_id"],
            "display_name": m["display_name"],
            "role": m["role"],
            "affinity": m["affinity"],
            "preferred_speed": m["preferred_speed"],
            "stunt_policy": m["stunt_policy"],
            "notes": m["notes"],
        }
        for m in HOUSEHOLD_MEMBERS.values()
    )


def _wrap_angle_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


@dataclass
class PersonBelief:
    """Game-AI + POMDP spatio-temporal belief about one known person.

    States:
      - VISIBLE: currently seen in camera frame
      - ASSUMED_AT_LKP: outside camera FOV; assumed still at Last Known Position unless proven otherwise
      - UNKNOWN: LKP fell inside Beni's unoccluded camera frustum and the person wasn't there (falsified!)
    """

    person_id: str
    display_name: str
    role: str = "family_adult"
    room: str = "living room"
    x_m: float = 0.0
    y_m: float = 0.0
    bearing_x: float = 0.0
    world_bearing_deg: float = 0.0
    approx_dist_m: float = 2.0
    target_id: int | None = None
    belief_state: str = "VISIBLE"  # VISIBLE | ASSUMED_AT_LKP | UNKNOWN
    activity: str = ""
    posture: str = ""
    base_confidence: float = 0.85
    source: str = "voice+vision"
    updated_ts: float = field(default_factory=time.time)
    last_heard_ts: float = 0.0
    falsified_ts: float = 0.0
    negative_obs_streak: int = 0
    half_life_s: float = 180.0  # Freshness confidence half-life (state stays ASSUMED_AT_LKP until falsified!)

    def confidence_at(self, now: float | None = None) -> float:
        if self.belief_state == "UNKNOWN":
            return 0.0
        t = time.time() if now is None else now
        age = max(0.0, t - self.updated_ts)
        return round(self.base_confidence * math.exp(-math.log(2.0) * age / max(10.0, self.half_life_s)), 3)

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        t = time.time() if now is None else now
        return {
            "person_id": self.person_id,
            "display_name": self.display_name,
            "role": self.role,
            "room": self.room,
            "x_m": round(self.x_m, 2),
            "y_m": round(self.y_m, 2),
            "bearing_x": round(self.bearing_x, 3),
            "world_bearing_deg": round(self.world_bearing_deg, 1),
            "approx_dist_m": round(self.approx_dist_m, 2),
            "target_id": self.target_id,
            "state": self.belief_state,
            "activity": self.activity,
            "posture": self.posture,
            "confidence": self.confidence_at(t),
            "age_s": round(max(0.0, t - self.updated_ts), 1),
            "source": self.source,
            "updated_ts": round(self.updated_ts, 2),
            "last_heard_ts": round(self.last_heard_ts, 2),
            "falsified_ts": round(self.falsified_ts, 2),
            "falsified": self.belief_state == "UNKNOWN" and self.falsified_ts > 0.0,
        }


@dataclass
class NpcGoal:
    """One persistent or interruptible NPC goal/quest on the priority stack."""

    goal_id: str
    kind: str  # e.g. "follow_person", "find_person", "come_to_person", "patrol", "short_command", "bedtime"
    priority: int = P1_QUEST
    owner_person_id: str = ""
    target_person_id: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "PENDING"  # PENDING | RUNNING | PAUSED | SUCCEEDED | FAILED | CANCELLED
    resumable: bool = True
    created_ts: float = field(default_factory=time.time)
    updated_ts: float = field(default_factory=time.time)
    expires_ts: float | None = None
    detail: str = ""

    def is_expired(self, now: float | None = None) -> bool:
        if self.expires_ts is None:
            return False
        t = time.time() if now is None else now
        return t >= self.expires_ts

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "kind": self.kind,
            "priority": self.priority,
            "owner_person_id": self.owner_person_id,
            "target_person_id": self.target_person_id,
            "params": dict(self.params),
            "status": self.status,
            "resumable": self.resumable,
            "created_ts": round(self.created_ts, 2),
            "updated_ts": round(self.updated_ts, 2),
            "expires_ts": round(self.expires_ts, 2) if self.expires_ts is not None else None,
            "detail": self.detail,
        }


class NpcMemoryStore:
    """Thread-safe SQLite WAL persistence for per-person NPC sheets, episodes, facts & goals."""

    def __init__(self, db_path: Path, *, max_episodes: int = 120) -> None:
        self.db_path = Path(db_path)
        self.max_episodes = int(max_episodes)
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS npc_people (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'family_adult',
                    affinity REAL NOT NULL DEFAULT 0.70,
                    interactions_count INTEGER NOT NULL DEFAULT 0,
                    preferred_speed TEXT NOT NULL DEFAULT 'standard',
                    stunt_policy TEXT NOT NULL DEFAULT 'full',
                    last_room TEXT NOT NULL DEFAULT 'living room',
                    last_x_m REAL NOT NULL DEFAULT 0.0,
                    last_y_m REAL NOT NULL DEFAULT 0.0,
                    last_seen_ts REAL NOT NULL DEFAULT 0.0,
                    last_heard_ts REAL NOT NULL DEFAULT 0.0,
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS npc_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    person_id TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL,
                    room TEXT NOT NULL DEFAULT 'living room',
                    x_m REAL NOT NULL DEFAULT 0.0,
                    y_m REAL NOT NULL DEFAULT 0.0,
                    salience REAL NOT NULL DEFAULT 0.5
                );
                CREATE INDEX IF NOT EXISTS idx_npc_episodes_ts ON npc_episodes(ts DESC);

                CREATE TABLE IF NOT EXISTS npc_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.8,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS npc_goals (
                    goal_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    owner_person_id TEXT NOT NULL DEFAULT '',
                    target_person_id TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL,
                    resumable INTEGER NOT NULL DEFAULT 1,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    expires_ts REAL,
                    detail TEXT NOT NULL DEFAULT ''
                );
                """
            )
            # Safe idempotent schema migrations for Game-AI belief state & activity tracking
            existing_cols = {
                str(r[1]) for r in self._conn.execute("PRAGMA table_info(npc_people)").fetchall()
            }
            for col_name, col_def in (
                ("belief_state", "TEXT NOT NULL DEFAULT 'UNKNOWN'"),
                ("last_activity", "TEXT NOT NULL DEFAULT ''"),
                ("last_posture", "TEXT NOT NULL DEFAULT ''"),
                ("last_world_bearing_deg", "REAL NOT NULL DEFAULT 0.0"),
                ("falsified_ts", "REAL NOT NULL DEFAULT 0.0"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE npc_people ADD COLUMN {col_name} {col_def}")
            self._conn.commit()

    def _seed_defaults(self) -> None:
        with self._lock:
            for item in default_family_seed():
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO npc_people
                    (person_id, display_name, role, affinity, preferred_speed, stunt_policy, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["person_id"],
                        item["display_name"],
                        item["role"],
                        item["affinity"],
                        item["preferred_speed"],
                        item["stunt_policy"],
                        item["notes"],
                    ),
                )
            # Migrate existing DB rows so family_child speed policy stays synced with canonical household.py ("soft")!
            self._conn.execute(
                "UPDATE npc_people SET preferred_speed = 'soft' WHERE role = 'family_child' AND preferred_speed = 'standard'"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_person(
        self,
        person_id: str,
        *,
        display_name: str | None = None,
        role: str | None = None,
        affinity_delta: float = 0.0,
        interaction_inc: int = 0,
        last_room: str | None = None,
        last_x_m: float | None = None,
        last_y_m: float | None = None,
        last_seen_ts: float | None = None,
        last_heard_ts: float | None = None,
        notes: str | None = None,
        belief_state: str | None = None,
        last_activity: str | None = None,
        last_posture: str | None = None,
        last_world_bearing_deg: float | None = None,
        falsified_ts: float | None = None,
        return_row: bool = True,
    ) -> dict[str, Any]:
        """Return the saved profile, or an empty dict for write-only callers."""
        pid = person_id.strip().lower()
        with self._lock:
            row = self._conn.execute("SELECT * FROM npc_people WHERE person_id = ?", (pid,)).fetchone()
            if row is None:
                self._conn.execute(
                    """
                    INSERT INTO npc_people (
                        person_id, display_name, role, affinity, interactions_count,
                        last_room, last_x_m, last_y_m, last_seen_ts, last_heard_ts, notes,
                        belief_state, last_activity, last_posture, last_world_bearing_deg, falsified_ts
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        display_name or pid.title(),
                        role or "guest",
                        max(0.0, min(1.0, 0.55 + affinity_delta)),
                        max(0, interaction_inc),
                        last_room or "living room",
                        float(last_x_m or 0.0),
                        float(last_y_m or 0.0),
                        float(last_seen_ts or 0.0),
                        float(last_heard_ts or 0.0),
                        notes or "",
                        belief_state or "UNKNOWN",
                        (last_activity or "")[:120],
                        (last_posture or "")[:40],
                        float(last_world_bearing_deg or 0.0),
                        float(falsified_ts or 0.0),
                    ),
                )
            else:
                new_aff = max(0.0, min(1.0, float(row["affinity"]) + affinity_delta))
                new_cnt = int(row["interactions_count"]) + max(0, interaction_inc)
                self._conn.execute(
                    """
                    UPDATE npc_people SET
                        display_name = ?,
                        role = ?,
                        affinity = ?,
                        interactions_count = ?,
                        last_room = ?,
                        last_x_m = ?,
                        last_y_m = ?,
                        last_seen_ts = ?,
                        last_heard_ts = ?,
                        notes = ?,
                        belief_state = ?,
                        last_activity = ?,
                        last_posture = ?,
                        last_world_bearing_deg = ?,
                        falsified_ts = ?
                    WHERE person_id = ?
                    """,
                    (
                        display_name or row["display_name"],
                        role or row["role"],
                        round(new_aff, 3),
                        new_cnt,
                        last_room if last_room is not None else row["last_room"],
                        float(last_x_m) if last_x_m is not None else float(row["last_x_m"]),
                        float(last_y_m) if last_y_m is not None else float(row["last_y_m"]),
                        float(last_seen_ts) if last_seen_ts is not None else float(row["last_seen_ts"]),
                        float(last_heard_ts) if last_heard_ts is not None else float(row["last_heard_ts"]),
                        notes if notes is not None else row["notes"],
                        belief_state if belief_state is not None else row["belief_state"],
                        last_activity[:120] if last_activity is not None else row["last_activity"],
                        last_posture[:40] if last_posture is not None else row["last_posture"],
                        float(last_world_bearing_deg) if last_world_bearing_deg is not None else float(row["last_world_bearing_deg"]),
                        float(falsified_ts) if falsified_ts is not None else float(row["falsified_ts"]),
                        pid,
                    ),
                )
            self._conn.commit()
            if not return_row:
                return {}
            updated = self._conn.execute("SELECT * FROM npc_people WHERE person_id = ?", (pid,)).fetchone()
            return dict(updated) if updated else {}

    def get_person(self, person_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM npc_people WHERE person_id = ?", (person_id.strip().lower(),)).fetchone()
            return dict(row) if row else None

    def list_people(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM npc_people ORDER BY affinity DESC, person_id ASC").fetchall()
            return [dict(r) for r in rows]

    def add_episode(
        self,
        kind: str,
        summary: str,
        *,
        person_id: str = "",
        room: str = "living room",
        x_m: float = 0.0,
        y_m: float = 0.0,
        salience: float = 0.5,
        ts: float | None = None,
    ) -> None:
        t = time.time() if ts is None else ts
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO npc_episodes (ts, kind, person_id, summary, room, x_m, y_m, salience)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (t, kind, person_id.strip().lower(), summary[:220], room, float(x_m), float(y_m), float(salience)),
            )
            # Prune oldest beyond rolling cap
            self._conn.execute(
                """
                DELETE FROM npc_episodes WHERE id NOT IN (
                    SELECT id FROM npc_episodes ORDER BY ts DESC LIMIT ?
                )
                """,
                (self.max_episodes,),
            )
            self._conn.commit()

    def recent_episodes(self, limit: int = 10, *, person_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if person_id:
                rows = self._conn.execute(
                    "SELECT * FROM npc_episodes WHERE person_id = ? ORDER BY ts DESC LIMIT ?",
                    (person_id.strip().lower(), int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM npc_episodes ORDER BY ts DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def set_fact(self, key: str, value: str, *, confidence: float = 0.85) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO npc_facts (key, value, confidence, updated_ts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    confidence = excluded.confidence,
                    updated_ts = excluded.updated_ts
                """,
                (key.strip().lower(), value[:220], float(confidence), time.time()),
            )
            self._conn.commit()

    def list_facts(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM npc_facts ORDER BY confidence DESC, updated_ts DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_goal(self, goal: NpcGoal) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO npc_goals (goal_id, kind, priority, owner_person_id, target_person_id, params_json, status, resumable, created_ts, updated_ts, expires_ts, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(goal_id) DO UPDATE SET
                    status = excluded.status,
                    updated_ts = excluded.updated_ts,
                    detail = excluded.detail
                """,
                (
                    goal.goal_id,
                    goal.kind,
                    int(goal.priority),
                    goal.owner_person_id,
                    goal.target_person_id,
                    json.dumps(goal.params),
                    goal.status,
                    1 if goal.resumable else 0,
                    goal.created_ts,
                    goal.updated_ts,
                    goal.expires_ts,
                    goal.detail[:200],
                ),
            )
            self._conn.commit()

    def expire_stale_goals(self) -> int:
        """Cancel any RUNNING/PAUSED goals from a previous process run so boot never auto-moves Beni."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE npc_goals SET status='CANCELLED', updated_ts=?, detail='Expired across restart' WHERE status IN ('RUNNING', 'PAUSED')",
                (now,),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def load_resumable_goals(self) -> list[NpcGoal]:
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM npc_goals WHERE status IN ('RUNNING', 'PAUSED') AND resumable = 1 AND (expires_ts IS NULL OR expires_ts > ?) ORDER BY priority DESC, updated_ts DESC LIMIT 5",
                (now,),
            ).fetchall()
        out: list[NpcGoal] = []
        for r in rows:
            exp = r["expires_ts"]
            out.append(
                NpcGoal(
                    goal_id=r["goal_id"],
                    kind=r["kind"],
                    priority=int(r["priority"]),
                    owner_person_id=r["owner_person_id"],
                    target_person_id=r["target_person_id"],
                    params=json.loads(r["params_json"] or "{}"),
                    status="PAUSED",
                    resumable=True,
                    created_ts=float(r["created_ts"]),
                    updated_ts=float(r["updated_ts"]),
                    expires_ts=float(exp) if exp is not None else None,
                    detail=r["detail"],
                )
            )
        return out


class NpcBlackboard:
    """Shared real-time NPC belief state (pose, safety, drives, decaying person positions)."""

    def __init__(self, memory: NpcMemoryStore) -> None:
        self.memory = memory
        self.pose_x_m: float = 0.0
        self.pose_y_m: float = 0.0
        self.pose_yaw_deg: float = 0.0
        self.battery_soc: int = 100
        self.charging: bool = False
        self.tilt_interlock: bool = False
        self.quiet_mode: bool = False
        self.person_beliefs: dict[str, PersonBelief] = {}
        self._last_db_upsert_ts: dict[str, float] = {}

    def update_robot_state(
        self,
        *,
        x_m: float | None = None,
        y_m: float | None = None,
        yaw_deg: float | None = None,
        battery_soc: int | None = None,
        charging: bool | None = None,
        tilt_interlock: bool | None = None,
        quiet_mode: bool | None = None,
    ) -> None:
        if x_m is not None:
            self.pose_x_m = float(x_m)
        if y_m is not None:
            self.pose_y_m = float(y_m)
        if yaw_deg is not None:
            self.pose_yaw_deg = float(yaw_deg)
        if battery_soc is not None:
            self.battery_soc = int(battery_soc)
        if charging is not None:
            self.charging = bool(charging)
        if tilt_interlock is not None:
            self.tilt_interlock = bool(tilt_interlock)
        if quiet_mode is not None:
            self.quiet_mode = bool(quiet_mode)

    def update_person_belief(
        self,
        person_id: str,
        *,
        display_name: str = "",
        role: str = "",
        room: str = "living room",
        x_m: float = 0.0,
        y_m: float = 0.0,
        bearing_x: float = 0.0,
        world_bearing_deg: float | None = None,
        approx_dist_m: float = 2.0,
        target_id: int | None = None,
        confidence: float = 0.88,
        source: str = "voice+vision",
        activity: str | None = None,
        posture: str | None = None,
        belief_state: str = "VISIBLE",
        heard: bool = False,
        now: float | None = None,
    ) -> PersonBelief | None:
        canon = canonical_person_id(person_id)
        if canon is None:
            return None
        pid = canon
        t = time.time() if now is None else now
        sheet = None if display_name and role else self.memory.get_person(pid)
        disp = display_name or (sheet["display_name"] if sheet else pid.title())
        rl = role or (sheet["role"] if sheet else "guest")
        prev = self.person_beliefs.get(pid)

        # Compute world-frame compass bearing (works reliably even on LZ110 when pose XY freezes at 0,0!)
        if world_bearing_deg is not None:
            wb_deg = _wrap_angle_deg(float(world_bearing_deg))
        elif abs(x_m - self.pose_x_m) > 0.05 or abs(y_m - self.pose_y_m) > 0.05:
            wb_deg = _wrap_angle_deg(math.degrees(math.atan2(y_m - self.pose_y_m, x_m - self.pose_x_m)))
        else:
            wb_deg = _wrap_angle_deg(self.pose_yaw_deg - float(bearing_x) * 34.0)

        act_txt = (activity or "").strip()
        if not act_txt and prev is not None and prev.belief_state != "UNKNOWN":
            act_txt = prev.activity
        pos_txt = (posture or "").strip()
        if not pos_txt and prev is not None and prev.belief_state != "UNKNOWN":
            pos_txt = prev.posture

        st = belief_state if belief_state in ("VISIBLE", "ASSUMED_AT_LKP", "UNKNOWN") else "VISIBLE"
        belief = PersonBelief(
            person_id=pid,
            display_name=disp,
            role=rl,
            room=room,
            x_m=x_m,
            y_m=y_m,
            bearing_x=bearing_x,
            world_bearing_deg=wb_deg,
            approx_dist_m=approx_dist_m,
            target_id=target_id,
            belief_state=st,
            activity=act_txt[:120],
            posture=pos_txt[:40],
            base_confidence=0.0 if st == "UNKNOWN" else max(0.1, min(1.0, confidence)),
            source=source,
            updated_ts=t,
            last_heard_ts=t if heard else (prev.last_heard_ts if prev else 0.0),
            falsified_ts=0.0 if st != "UNKNOWN" else t,
            negative_obs_streak=0,
        )
        self.person_beliefs[pid] = belief
        # Throttle SQLite persistence to state/room/activity changes or >=10s intervals (avoids 6.7 Hz commit storm!)
        last_db = self._last_db_upsert_ts.get(pid, 0.0)
        state_changed = (
            prev is None
            or prev.belief_state != st
            or prev.room != room
            or prev.activity != belief.activity
            or heard
            or (t - last_db) >= 10.0
        )
        if state_changed:
            self._last_db_upsert_ts[pid] = t
            self.memory.upsert_person(
                pid,
                return_row=False,
                display_name=disp,
                role=rl,
                last_room=room,
                last_x_m=x_m,
                last_y_m=y_m,
                last_seen_ts=t,
                last_heard_ts=t if heard else None,
                belief_state=st,
                last_activity=act_txt[:120] if act_txt else None,
                last_posture=pos_txt[:40] if pos_txt else None,
                last_world_bearing_deg=wb_deg,
                falsified_ts=0.0 if st != "UNKNOWN" else t,
            )
        return belief

    def mark_person_unknown(
        self,
        person_id: str,
        *,
        reason: str = "Checked last known spot — not there anymore",
        record_episode: bool = False,
        now: float | None = None,
    ) -> PersonBelief | None:
        """Explicitly transition a person to UNKNOWN (LKP falsified)."""
        pid = person_id.strip().lower()
        t = time.time() if now is None else now
        b = self.person_beliefs.get(pid)
        if b is None:
            row = self.memory.get_person(pid)
            if row is None:
                return None
            b = PersonBelief(
                person_id=pid,
                display_name=row["display_name"],
                role=row["role"],
                room=row["last_room"],
                belief_state="UNKNOWN",
                base_confidence=0.0,
                updated_ts=t,
                falsified_ts=t,
            )
            self.person_beliefs[pid] = b
        else:
            b.belief_state = "UNKNOWN"
            b.base_confidence = 0.0
            b.target_id = None
            b.falsified_ts = t
            b.negative_obs_streak = 0
            b.source = "frustum_falsified"
        self._last_db_upsert_ts[pid] = t
        self.memory.upsert_person(pid, return_row=False, belief_state="UNKNOWN", falsified_ts=t)
        if record_episode:
            self.memory.add_episode(
                "location_falsified",
                f"{b.display_name}: {reason} (now UNKNOWN)",
                person_id=pid,
                room=b.room,
                x_m=b.x_m,
                y_m=b.y_m,
                salience=0.60,
                ts=t,
            )
        return b

    def observe_camera_frustum(
        self,
        *,
        visible_person_ids: set[str] | list[str],
        robot_x_m: float | None = None,
        robot_y_m: float | None = None,
        robot_yaw_deg: float | None = None,
        camera_hfov_deg: float = 68.0,
        inner_fov_ratio: float = 0.72,
        front_blocked: bool = False,
        min_obstacle_m: float = 9.0,
        required_streak: int = 3,
        confirm_grace_s: float = 1.2,
        now: float | None = None,
    ) -> list[str]:
        """POMDP Negative Information + Game-AI Visibility-Cone Falsification.

        - People in `visible_person_ids`: stay VISIBLE (streak=0).
        - People outside inner camera frustum: stay ASSUMED_AT_LKP (assumed still there!).
        - People whose LKP falls cleanly inside Beni's unoccluded inner camera frustum and are
          NOT detected for `required_streak` consecutive frames: falsified -> UNKNOWN!
        """
        t = time.time() if now is None else float(now)
        rx = self.pose_x_m if robot_x_m is None else float(robot_x_m)
        ry = self.pose_y_m if robot_y_m is None else float(robot_y_m)
        ryaw = self.pose_yaw_deg if robot_yaw_deg is None else float(robot_yaw_deg)
        vis_set = {str(p).strip().lower() for p in visible_person_ids if str(p).strip()}
        inner_half_fov = max(12.0, 0.5 * float(camera_hfov_deg) * float(inner_fov_ratio))
        falsified: list[str] = []

        for pid, b in list(self.person_beliefs.items()):
            if pid in vis_set:
                if b.belief_state != "VISIBLE":
                    b.belief_state = "VISIBLE"
                    self.memory.upsert_person(pid, return_row=False, belief_state="VISIBLE", last_seen_ts=t)
                b.updated_ts = t
                b.negative_obs_streak = 0
                continue
            if b.belief_state == "UNKNOWN":
                continue

            # Expected bearing from Beni to person's Last Known Position (handles both live VIO and frozen XY!)
            dx = b.x_m - rx
            dy = b.y_m - ry
            dist_xy = math.hypot(dx, dy)
            if dist_xy >= 0.25 and (abs(rx) > 0.05 or abs(ry) > 0.05 or abs(b.x_m) > 0.05 or abs(b.y_m) > 0.05):
                expected_bearing = math.degrees(math.atan2(dy, dx))
                expected_dist = dist_xy
            else:
                expected_bearing = b.world_bearing_deg
                expected_dist = max(0.5, b.approx_dist_m)

            ang_err = abs(_wrap_angle_deg(expected_bearing - ryaw))
            if ang_err > inner_half_fov:
                # Looking away from LKP -> assume person is STILL THERE unless proven otherwise!
                if b.belief_state == "VISIBLE":
                    b.belief_state = "ASSUMED_AT_LKP"
                    self.memory.upsert_person(pid, return_row=False, belief_state="ASSUMED_AT_LKP")
                b.negative_obs_streak = 0
                continue

            # Inside inner camera frustum, yet person is NOT detected!
            # Occlusion check: never falsify if a closer obstacle/wall blocks our view of the LKP
            if front_blocked or (0.0 < float(min_obstacle_m) < expected_dist - 0.35):
                if b.belief_state == "VISIBLE":
                    b.belief_state = "ASSUMED_AT_LKP"
                b.negative_obs_streak = 0
                continue

            # Brief confirmation grace window prevents single-frame detector flicker from falsifying immediately
            if (t - b.updated_ts) < float(confirm_grace_s):
                continue

            b.negative_obs_streak += 1
            if b.negative_obs_streak >= max(1, int(required_streak)):
                self.mark_person_unknown(
                    pid,
                    reason=f"Looked back toward LKP ({expected_bearing:.0f}°, ~{expected_dist:.1f}m) — spot is empty",
                    now=t,
                )
                falsified.append(pid)
            elif b.belief_state == "VISIBLE":
                b.belief_state = "ASSUMED_AT_LKP"

        return falsified

    def persons_needing_glance(self, *, min_age_s: float = 90.0, now: float | None = None) -> list[dict[str, Any]]:
        """Return household members currently ASSUMED_AT_LKP who haven't been visually checked recently."""
        t = time.time() if now is None else float(now)
        due: list[dict[str, Any]] = []
        for b in self.person_beliefs.values():
            if b.belief_state != "ASSUMED_AT_LKP":
                continue
            age = max(0.0, t - b.updated_ts)
            if age >= min_age_s:
                due.append(b.to_dict(t))
        due.sort(key=lambda d: -float(d.get("age_s", 0.0)))
        return due

    def all_person_beliefs(
        self, *, now: float | None = None, people: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Complete household roster with live VISIBLE / ASSUMED_AT_LKP / UNKNOWN states & activities."""
        t = time.time() if now is None else float(now)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        if people is None:
            people = self.memory.list_people()
        for row in people:
            pid = str(row["person_id"]).strip().lower()
            seen.add(pid)
            if pid in self.person_beliefs:
                out.append(self.person_beliefs[pid].to_dict(t))
            else:
                st = str(row.get("belief_state") or "UNKNOWN")
                seen_ts = float(row.get("last_seen_ts") or 0.0)
                if st != "UNKNOWN" and seen_ts > 0.0:
                    age = max(0.0, t - seen_ts)
                    conf = round(0.75 * math.exp(-math.log(2.0) * age / 1200.0), 3)
                    eff_state = "ASSUMED_AT_LKP"
                else:
                    age = max(0.0, t - seen_ts) if seen_ts > 0.0 else 0.0
                    conf = 0.0
                    eff_state = "UNKNOWN"
                out.append({
                    "person_id": pid,
                    "display_name": row["display_name"],
                    "role": row["role"],
                    "room": row["last_room"],
                    "x_m": round(float(row["last_x_m"]), 2),
                    "y_m": round(float(row["last_y_m"]), 2),
                    "world_bearing_deg": round(float(row.get("last_world_bearing_deg") or 0.0), 1),
                    "state": eff_state,
                    "activity": str(row.get("last_activity") or ""),
                    "posture": str(row.get("last_posture") or ""),
                    "confidence": conf,
                    "age_s": round(age, 1),
                    "falsified_ts": round(float(row.get("falsified_ts") or 0.0), 2),
                    "falsified": eff_state == "UNKNOWN" and float(row.get("falsified_ts") or 0.0) > 0.0,
                    "source": "persisted_memory",
                })
        for pid, b in self.person_beliefs.items():
            if pid not in seen:
                out.append(b.to_dict(t))
        order = {"VISIBLE": 0, "ASSUMED_AT_LKP": 1, "UNKNOWN": 2}
        out.sort(key=lambda d: (order.get(str(d.get("state")), 3), -float(d.get("confidence", 0.0)), str(d.get("person_id"))))
        return out

    def where_is(self, person_id: str, *, now: float | None = None) -> dict[str, Any] | None:
        pid = person_id.strip().lower()
        b = self.person_beliefs.get(pid)
        if b is not None:
            return b.to_dict(now)
        row = self.memory.get_person(pid)
        if row and float(row.get("last_seen_ts") or 0.0) > 0.0:
            t = time.time() if now is None else now
            st = str(row.get("belief_state") or "ASSUMED_AT_LKP")
            if st == "UNKNOWN":
                return {
                    "person_id": pid,
                    "display_name": row["display_name"],
                    "role": row["role"],
                    "room": row["last_room"],
                    "x_m": round(float(row["last_x_m"]), 2),
                    "y_m": round(float(row["last_y_m"]), 2),
                    "world_bearing_deg": round(float(row.get("last_world_bearing_deg") or 0.0), 1),
                    "state": "UNKNOWN",
                    "activity": str(row.get("last_activity") or ""),
                    "posture": str(row.get("last_posture") or ""),
                    "confidence": 0.0,
                    "age_s": round(max(0.0, t - float(row["last_seen_ts"])), 1),
                    "falsified": True,
                    "source": "persisted_memory",
                }
            age = max(0.0, t - float(row["last_seen_ts"]))
            conf = round(0.75 * math.exp(-math.log(2.0) * age / 1200.0), 3)
            return {
                "person_id": pid,
                "display_name": row["display_name"],
                "role": row["role"],
                "room": row["last_room"],
                "x_m": round(float(row["last_x_m"]), 2),
                "y_m": round(float(row["last_y_m"]), 2),
                "world_bearing_deg": round(float(row.get("last_world_bearing_deg") or 0.0), 1),
                "state": "ASSUMED_AT_LKP",
                "activity": str(row.get("last_activity") or ""),
                "posture": str(row.get("last_posture") or ""),
                "confidence": conf,
                "age_s": round(age, 1),
                "falsified": False,
                "source": "persisted_memory",
            }
        return None


class NpcGoalStack:
    """Interruptible priority goal stack with PAUSE -> RESUME semantics (game-AI Behavior Stack)."""

    def __init__(self, memory: NpcMemoryStore, *, restore_persisted: bool = False) -> None:
        self.memory = memory
        self._stack: list[NpcGoal] = []
        self._history: list[NpcGoal] = []
        # Expire stale RUNNING/PAUSED quests from previous runs by default so reboot never causes
        # surprise autonomous movement after a short command finishes!
        if restore_persisted:
            for g in self.memory.load_resumable_goals():
                self._stack.append(g)
        else:
            self.memory.expire_stale_goals()

    @property
    def active_goal(self) -> NpcGoal | None:
        for g in self._stack:
            if g.status == "RUNNING":
                return g
        return None

    @property
    def paused_goals(self) -> list[NpcGoal]:
        return [g for g in self._stack if g.status == "PAUSED"]

    def push_goal(
        self,
        kind: str,
        *,
        priority: int = P1_QUEST,
        owner_person_id: str = "",
        target_person_id: str = "",
        params: dict[str, Any] | None = None,
        resumable: bool = True,
        ttl_s: float | None = None,
        detail: str = "",
        now: float | None = None,
    ) -> NpcGoal:
        t = time.time() if now is None else now
        goal = NpcGoal(
            goal_id=f"goal_{uuid.uuid4().hex[:8]}",
            kind=kind,
            priority=int(priority),
            owner_person_id=owner_person_id.strip().lower(),
            target_person_id=target_person_id.strip().lower(),
            params=dict(params or {}),
            status="PENDING",
            resumable=resumable,
            created_ts=t,
            updated_ts=t,
            expires_ts=(t + ttl_s) if ttl_s is not None else None,
            detail=detail,
        )

        # If a same-priority or lower-priority quest is currently RUNNING:
        # - Higher-priority short interrupt (e.g. P2_INTERRUPT over P1_QUEST) PAUSES the resumable quest!
        # - Equal-priority new P1_QUEST replaces the old P1_QUEST cleanly.
        cur = self.active_goal
        if cur is not None:
            if goal.priority > cur.priority:
                if cur.resumable:
                    cur.status = "PAUSED"
                    cur.updated_ts = t
                    cur.detail = f"Paused by {goal.kind}"
                    self.memory.save_goal(cur)
                else:
                    self._finish(cur, "CANCELLED", f"Preempted by {goal.kind}", t)
            elif goal.priority == cur.priority:
                self._finish(cur, "CANCELLED", f"Replaced by newer {goal.kind}", t)
            else:
                # Lower priority than current running goal -> park as PAUSED if resumable
                if resumable:
                    goal.status = "PAUSED"
                    self._stack.append(goal)
                    self.memory.save_goal(goal)
                    return goal
                goal.status = "CANCELLED"
                goal.detail = f"Ignored (lower priority than {cur.kind})"
                self._history.append(goal)
                return goal

        goal.status = "RUNNING"
        self._stack.append(goal)
        self.memory.save_goal(goal)
        return goal

    def complete_active(
        self, status: str = "SUCCEEDED", detail: str = "", *, resume: bool = True, now: float | None = None
    ) -> NpcGoal | None:
        """Finish current RUNNING goal and optionally RESUME the highest-priority PAUSED quest!"""
        t = time.time() if now is None else now
        cur = self.active_goal
        if cur is not None:
            self._finish(cur, status, detail, t)
        return self.resume_next(now=t) if resume else None

    def resume_next(self, *, now: float | None = None) -> NpcGoal | None:
        t = time.time() if now is None else now
        # Drop expired goals first
        for g in list(self._stack):
            if g.is_expired(t):
                self._finish(g, "CANCELLED", "Expired", t)
        if self.active_goal is not None:
            return self.active_goal
        paused = sorted(self.paused_goals, key=lambda g: (-g.priority, -g.updated_ts))
        if not paused:
            return None
        nxt = paused[0]
        nxt.status = "RUNNING"
        nxt.updated_ts = t
        nxt.detail = "Resumed after interrupt"
        self.memory.save_goal(nxt)
        return nxt

    def cancel_all(self, reason: str = "Explicit stop", *, now: float | None = None) -> int:
        """Hard stop (explicit 'stop' / 'estop'): cancels ALL running & paused goals."""
        t = time.time() if now is None else now
        count = 0
        for g in list(self._stack):
            self._finish(g, "CANCELLED", reason, t)
            count += 1
        return count

    def _finish(self, goal: NpcGoal, status: str, detail: str, t: float) -> None:
        goal.status = status
        goal.updated_ts = t
        if detail:
            goal.detail = detail
        if goal in self._stack:
            self._stack.remove(goal)
        self._history.append(goal)
        self._history = self._history[-30:]
        self.memory.save_goal(goal)

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": self.active_goal.to_dict() if self.active_goal else None,
            "paused": [g.to_dict() for g in self.paused_goals],
            "recent": [g.to_dict() for g in self._history[-8:]],
        }


class NpcDirector:
    """High-level facade uniting Beni's Blackboard, Interruptible Goal Stack & SQLite NPC Memory."""

    QUEST_CMDS = frozenset({"follow_me", "find_person", "go_to", "come_here", "survey_room"})
    # Note: `sit` & `dock` intentionally cancel active follow/patrol quests instead of pausing & auto-standing!
    SHORT_INTERRUPT_CMDS = frozenset({"jump", "flip", "dance", "emote", "look", "beep", "stand", "turn", "turn_around", "identify_speaker", "where_is"})

    def __init__(self, data_dir: Path) -> None:
        self.memory = NpcMemoryStore(Path(data_dir) / "npc_memory.sqlite3")
        self.blackboard = NpcBlackboard(self.memory)
        self.goals = NpcGoalStack(self.memory)

    def get_person_policy(self, person_id: str | None) -> dict[str, str]:
        """Return per-person interaction safety/speed policy from SQLite NPC sheet."""
        if not person_id:
            return {"preferred_speed": "standard", "stunt_policy": "full"}
        row = self.memory.get_person(person_id)
        if not row:
            return {"preferred_speed": "standard", "stunt_policy": "full"}
        return {
            "preferred_speed": str(row.get("preferred_speed") or "standard"),
            "stunt_policy": str(row.get("stunt_policy") or "full"),
        }

    def close(self) -> None:
        self.memory.close()

    def on_voice_turn(
        self,
        transcript: str,
        actions: list[dict[str, Any]],
        *,
        voice_identity: dict[str, Any] | None = None,
        turn_id: int | None = None,
        now: float | None = None,
    ) -> NpcGoal | None:
        """Record speaker interaction in NPC memory and push/pause/cancel goals cleanly."""
        t = time.time() if now is None else now
        vid = voice_identity or {}
        sid = str(vid.get("speaker_id") or vid.get("identity") or "").strip().lower()
        sname = str(vid.get("speaker_name") or "").strip()
        srole = str(vid.get("speaker_role") or "").strip()
        tier = str(vid.get("tier") or "")

        if sid and sid not in ("other", "unknown") and tier in KNOWN_VOICE_TIERS:
            self.memory.upsert_person(
                sid,
                return_row=False,
                display_name=sname or sid.title(),
                role=srole or "family_adult",
                affinity_delta=0.01,
                interaction_inc=1,
                last_heard_ts=t,
            )

        cmds = [str(a.get("cmd") or "") for a in actions]
        if any(c in ("stop", "estop", "stop_follow", "stop_patrol", "sit", "dock") for c in cmds):
            self.goals.cancel_all(f"Voice {cmds[0]} ({sid or 'user'})", now=t)
            self.memory.add_episode("goal", f"{sname or sid or 'Someone'} issued {cmds[0]}", person_id=sid, salience=0.6, ts=t)
            return None

        if not cmds:
            return None

        # Prefer any trailing quest command in multi-step plans (e.g. ["come_here", "follow_me"])
        quest_idx = next((i for i in range(len(cmds) - 1, -1, -1) if cmds[i] in self.QUEST_CMDS), None)
        if quest_idx is not None:
            primary = cmds[quest_idx]
            ttl = 600.0 if primary == "follow_me" else 180.0
            target_p = (
                str((actions[quest_idx].get("args") or {}).get("person") or "").strip().lower()
                if primary == "find_person"
                else (sid if primary in ("follow_me", "come_here") else "")
            )
            g = self.goals.push_goal(
                primary,
                priority=P1_QUEST,
                owner_person_id=sid,
                target_person_id=target_p,
                params={"actions": actions, "transcript": transcript[:120], "turn_id": turn_id},
                resumable=(primary in ("follow_me", "find_person")),
                ttl_s=ttl,
                detail=f"{sname or sid or 'User'}: {transcript[:80]}",
                now=t,
            )
            self.memory.add_episode("quest", f"Started {primary} for {sname or sid or 'user'}", person_id=sid, salience=0.75, ts=t)
            return g

        primary = cmds[0]
        if primary in self.SHORT_INTERRUPT_CMDS:
            # Short command pauses an active follow/patrol quest cleanly instead of destroying it!
            return self.goals.push_goal(
                f"short:{primary}",
                priority=P2_INTERRUPT,
                owner_person_id=sid,
                params={"actions": actions, "transcript": transcript[:120], "turn_id": turn_id},
                resumable=False,
                ttl_s=30.0,
                detail=f"Short interrupt {primary} from {sname or sid or 'user'}",
                now=t,
            )

        return None

    def on_speaker_located(self, match: dict[str, Any], *, now: float | None = None) -> None:
        """Update spatial belief & episodic memory whenever voice-to-person matching succeeds."""
        if not match or not match.get("found"):
            return
        sid = str(match.get("voice_speaker_id") or "").strip().lower()
        if not sid or sid in ("other", "unknown"):
            return
        t = time.time() if now is None else now
        bearing_x = float(match.get("bearing_x", 0.0))
        dist_m = float(match.get("approx_dist_m", 2.0))
        rel_deg = -bearing_x * 39.0
        rad = math.radians(self.blackboard.pose_yaw_deg + rel_deg)
        wx = self.blackboard.pose_x_m + dist_m * math.cos(rad)
        wy = self.blackboard.pose_y_m + dist_m * math.sin(rad)
        b = self.blackboard.update_person_belief(
            sid,
            display_name=str(match.get("voice_speaker_name") or sid.title()),
            x_m=wx,
            y_m=wy,
            bearing_x=bearing_x,
            approx_dist_m=dist_m,
            target_id=match.get("target_id"),
            confidence=0.92 if match.get("matched_by") == "voice_identity_exact" else 0.72,
            source=str(match.get("matched_by") or "voice+vision"),
            heard=True,
            now=t,
        )
        if b is None:
            return
        self.memory.add_episode(
            "location",
            f"Located {b.display_name} at ({b.x_m:.1f}m, {b.y_m:.1f}m), {b.approx_dist_m:.1f}m away ({b.source})",
            person_id=sid,
            x_m=b.x_m,
            y_m=b.y_m,
            salience=0.65,
            ts=t,
        )

    def on_turn_finished(self, status: str, detail: str = "", *, now: float | None = None) -> NpcGoal | None:
        """Finish short interrupts and auto-resume any paused P1 quest (like follow_me)."""
        cur = self.goals.active_goal
        if cur is None:
            return None
        # Only auto-complete short interrupts or non-continuous quests; continuous `follow_me` stays RUNNING until stopped
        if cur.kind == "follow_me" and status == "succeeded":
            return cur
        st = "SUCCEEDED" if status == "succeeded" else "FAILED"
        # Only auto-resume paused quests on a clean succeeded interrupt; a blocked/failed interrupt
        # (e.g. tilt interlock) must NOT promote paused follow_me to a phantom RUNNING state!
        return self.goals.complete_active(status=st, detail=detail, resume=(st == "SUCCEEDED"), now=now)

    def compact_prompt_context(self, *, now: float | None = None) -> dict[str, Any]:
        """Lean (<180 tokens) NPC context for DroidBrain's fast local MLX LLM."""
        t = time.time() if now is None else now
        beliefs = [
            {
                "id": b.person_id,
                "name": b.display_name,
                "state": b.belief_state,
                "activity": b.activity,
                "dist_m": round(b.approx_dist_m, 1),
                "xy": [round(b.x_m, 1), round(b.y_m, 1)],
                "conf": b.confidence_at(t),
            }
            for b in self.blackboard.person_beliefs.values()
            if b.belief_state != "UNKNOWN" and b.confidence_at(t) >= 0.15
        ]
        return {
            "active_goal": self.goals.active_goal.kind if self.goals.active_goal else None,
            "paused_goals": [g.kind for g in self.goals.paused_goals[:2]],
            "people_beliefs": beliefs[:5],
            "recent_episodes": [e["summary"] for e in self.memory.recent_episodes(4)],
            "facts": {f["key"]: f["value"] for f in self.memory.list_facts(5)},
        }

    def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        t = time.time() if now is None else now
        people = self.memory.list_people()
        return {
            "goals": self.goals.snapshot(),
            "beliefs": {pid: b.to_dict(t) for pid, b in self.blackboard.person_beliefs.items()},
            "household_beliefs": self.blackboard.all_person_beliefs(now=t, people=people),
            "people": people,
            "recent_episodes": self.memory.recent_episodes(10),
            "facts": self.memory.list_facts(10),
        }
