"""Follow-me authorization: who may START a follow, and from what.

Every follow start needs a ONE-USE `FollowAuthorization` minted from the CURRENT spoken turn:

  * the utterance itself is an explicit first-person request (`explicit_follow_request`: "follow me", "come with me",
    "follow me please", optionally with the wake word); stop/cancel wording, negations, questions and third-person
    requests ("follow the child", "follow <name>", "who should I follow", "don't follow me", "stop follow me") never
    authorize motion, whatever plan the reflex parser or an LLM produced for them;
  * the voiceprint identifies the speaker as a household ADULT on a confident tier (`adult_speaker`);
  * it is bound to that turn's id and expires after FOLLOW_AUTH_TTL_S.

`app.DroidRuntime.process_text_command` mints (or clears) it for every accepted voice turn; the executor takes it at
the start of `follow_me` (taking it consumes it, whatever happens next) and refuses unless it was minted for the turn
whose plan is running (`plan_turn()`). So a quest resume (its own new turn id), a deck/direct action (no turn id), a
cached voice identity or an LLM plan for a non-explicit utterance can never start or restart follow motion.
"""

from __future__ import annotations

import contextvars
import time
from dataclasses import dataclass
from typing import Any

from beni_droid.household import FAMILY_TIER, HOUSEHOLD_MEMBERS, OWNER_HIGH_TIER, OWNER_ID, canonical_person_id
from beni_droid.utterance import clean_utterance, normalize_utterance, stop_positions, stop_tokens

FOLLOW_AUTH_TTL_S = 15.0  # the follow must start within this of the utterance that asked for it
ADULT_VOICE_TIERS = frozenset({OWNER_HIGH_TIER, FAMILY_TIER})  # confident voiceprint tiers ("owner_maybe" is doubt: refused)
VOICE_SOURCES = frozenset({"robot_mic", "browser_mic"})
SIM_SOURCE = "sim"  # the simulator-only test hook (`/api/action` `sim_speaker`, refused off the simulator)

_WAKE_OR_FILLER = frozenset({
    "hey", "hi", "hello", "ok", "okay", "yo", "alright", "so", "now", "please", "beni", "benny", "bennie", "benji",
    "droid", "robot", "buddy", "pal",
})
_EXPLICIT_CORES = frozenset({"follow me", "come with me", "follow me around", "come along with me"})

_PLAN_TURN: contextvars.ContextVar[int | None] = contextvars.ContextVar("beni_follow_plan_turn", default=None)


def explicit_follow_request(transcript: Any) -> str:
    """"" when the utterance is an explicit first-person follow request; otherwise why it is not.

    Strict on purpose: after stripping a wake word and politeness fillers, the words must be exactly one of
    `_EXPLICIT_CORES`. Any word of the shared stop/cancel/negation vocabulary (`utterance.STOP_WORDS`, the same one
    that plans follow cancellation) refuses; a question mark refuses. The text is normalized first
    (`utterance.normalize_utterance`: curly apostrophes, fullwidth "？", ASR contraction splits)."""
    raw = str(transcript or "")
    if not raw.strip():
        return "no utterance"
    if raw.lstrip().startswith("["):  # synthetic transcripts: "[Deck] follow_me", "[NPC Resume] follow_me"
        return "not a spoken request"
    if "?" in normalize_utterance(raw):
        return "a question, not a request"
    words = clean_utterance(raw).split()
    if stop_positions(stop_tokens(raw)):
        return "stop, cancel or negated wording"
    while words and words[0] in _WAKE_OR_FILLER:
        words.pop(0)
    while words and words[-1] in _WAKE_OR_FILLER:
        words.pop()
    core = " ".join(words)
    if core in _EXPLICIT_CORES:
        return ""
    return f"not an explicit first-person follow request ({core!r})"


def adult_speaker(voice_identity: Any) -> tuple[str | None, str]:
    """(household adult id, "") when the voiceprint confidently identifies a household adult; else (None, why)."""
    vid = voice_identity if isinstance(voice_identity, dict) else {}
    tier = str(vid.get("tier") or "").strip().lower()
    if tier not in ADULT_VOICE_TIERS:
        return None, f"speaker not confidently identified (voice tier {tier or 'none'!r})"
    pid = canonical_person_id(str(vid.get("speaker_id") or vid.get("identity") or ""))
    if pid is None:
        return None, "speaker is not a household member"
    if str(HOUSEHOLD_MEMBERS[pid].get("age_group")) != "adult":
        return None, f"{HOUSEHOLD_MEMBERS[pid]['display_name']} is not an adult"
    if tier == OWNER_HIGH_TIER and pid != OWNER_ID:
        return None, "voice tier and speaker disagree"
    return pid, ""


@dataclass(frozen=True)
class FollowAuthorization:
    turn_id: int
    speaker_id: str
    transcript: str
    minted_at: float  # time.monotonic()
    source: str


def mint_follow_authorization(*, transcript: Any, voice_identity: Any, turn_id: Any, source: str,
                              now: float | None = None) -> tuple[FollowAuthorization | None, str]:
    """A one-use authorization for this spoken turn, or (None, why not)."""
    if source not in VOICE_SOURCES and source != SIM_SOURCE:
        return None, f"not a spoken turn (source {source!r})"
    if not isinstance(turn_id, int) or isinstance(turn_id, bool):
        return None, "no turn id"
    why = explicit_follow_request(transcript)
    if why:
        return None, why
    pid, why = adult_speaker(voice_identity)
    if pid is None:
        return None, why
    t = time.monotonic() if now is None else float(now)
    return FollowAuthorization(turn_id=turn_id, speaker_id=pid, transcript=str(transcript)[:120], minted_at=t, source=source), ""


def authorization_problem(auth: FollowAuthorization | None, *, turn_id: Any, now: float | None = None) -> str:
    """Why `auth` does not authorize the plan running for `turn_id` ("" = it does)."""
    if auth is None:
        return "no explicit 'follow me' from an identified adult in this turn"
    if turn_id is None or auth.turn_id != turn_id:
        return "the follow request belongs to another turn"
    t = time.monotonic() if now is None else float(now)
    if not 0.0 <= t - auth.minted_at <= FOLLOW_AUTH_TTL_S:
        return f"the follow request expired ({t - auth.minted_at:.1f} s old)"
    return ""


def set_plan_turn(turn_id: int | None) -> None:
    """The turn whose plan this task runs (set by `DroidExecutor._run_sequence`, per task)."""
    _PLAN_TURN.set(turn_id)


def plan_turn() -> int | None:
    return _PLAN_TURN.get()
