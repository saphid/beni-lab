"""Ultra-fast hybrid Star Wars Droid AI Brain with high-accuracy STT & fuzzy wake word.

Architecture for noisy living-room reliability + low latency:
  - STT: OpenAI `gpt-4o-transcribe` (when configured, best far-field noisy room accuracy)
    with instant fallback to Groq `whisper-large-v3` (`verbose_json`, ~140 ms + `no_speech_prob` gate)
  - Wake Word: matches "Beni/Benny/Buddy/Droid" + phonetic noisy-mic variants anywhere in the
    sentence (start, middle, or end), plus a 12-second active conversation window for natural follow-ups
  - Tier 0 (Local Reflex Router): deterministic regex/phrase matcher (<1 ms) for instant
    safety stops, stunts, eye brightness, volume, carpet-climb reverse, and room scans
  - Tier 1 (Groq `qwen/qwen3.8-27b`, `reasoning_effort="none"`, JSON mode): ~95-180 ms
    receives live World Model context (room, objects, people, hazards) and can explicitly ignore
    unrelated background chatter
  - Tier 2 (Fallback): OpenAI `gpt-4o-mini` -> local `edge-model-router` -> curious chirp
"""

from __future__ import annotations

import json
import logging
import math
import copy
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from beni_droid.config import DroidConfig
from beni_droid.follow_auth import explicit_follow_request
from beni_droid.household import EXTRA_WAKE_WORDS, SEARCH_NAME_PATTERN, person_id_choices, search_person_id
from beni_droid.utterance import (
    clean_utterance,
    follow_cancel,
    has_stop_intent,
    normalize_utterance,
    stop_positions,
    utterance_clauses,
)
from beni_droid.voice_gate import apply_voice_gate

logger = logging.getLogger(__name__)

# Minimal name-only hint: avoids biasing STT into hallucinating stunt commands on ambient room speech!
STT_PROMPT_HINT = "Beni"

# Common STT hallucinations / non-speech fillers on room fan noise (do NOT include "" — empty is handled separately!).
_STT_HALLUCINATIONS = {
    ".",
    "..",
    "...",
    "thank you",
    "thank you.",
    "thank you very much",
    "thanks for watching",
    "thanks for watching.",
    "thanks",
    "you",
    "bye",
    "bye.",
    "bye bye",
    "goodbye",
    "subtitles by",
    "amara org",
    "mbc",
    "oh",
    "um",
    "uh",
    "hmm",
    "hm",
    "mm",
    "mhm",
    "ah",
    "shh",
    "cough",
    "sigh",
    "music",
    "applause",
}

# Phonetic lookalikes that noisy robot-mic STT frequently outputs for "Beni" / "Benny".
# Excludes common living-room words ("bunny", "penny", "finn", "bitty", "ben", "danny", etc.)!
_WAKE_PHONETIC_ALIASES = (
    "beni",
    "benny",
    "benni",
    "bennie",
    "benne",
    *EXTRA_WAKE_WORDS,  # roster `extra_wake_words`
    "benji",
    "binny",
    "bini",
    "bemi",
    "benin",
)

# The strict wake words (non-family / noisy-room voices must use one of these).
_STRICT_WAKE_WORDS = tuple(dict.fromkeys(("beni", "benny", "benni", "bennie", *EXTRA_WAKE_WORDS, "droid")))
_STRICT_WAKE_ALT = "|".join(re.escape(w) for w in _STRICT_WAKE_WORDS)
_STRICT_WAKE_RE = re.compile(r"\b(" + _STRICT_WAKE_ALT + r")\b")
_STRICT_WAKE_START_RE = re.compile(r"^(?:hey|hi|hello|ok|okay|yo)?\s*(?:" + _STRICT_WAKE_ALT + r")\b")

VALID_CMDS = {
    "stop",
    "estop",
    "stand",
    "sit",
    "move",
    "turn",
    "turn_around",
    "jump",
    "flip",
    "follow_me",
    "stop_follow",
    "come_here",
    "go_to",
    "save_place",
    "look",
    "height",
    "speed",
    "nav_mode",
    "emote",
    "dance",
    "dock",
    "undock",
    "beep",
    "volume",
    "eyes",
    "scan_room",
    "survey_room",
    "identify_speaker",
    "face_speaker",
    "find_person",
    "where_is",
    "climb_reverse",
    "escape_stuck",
}

SYSTEM_PROMPT = """You are BENI, a loyal, expressive Star Wars astromech droid (like R2-D2 / BB-8 / BD-1) controlling a real physical quadruped robot dog inside a home.
You DO NOT speak long English sentences — you respond in Star Wars droid beeps/whistles/chirps plus immediate physical robot actions!

Respond ONLY with compact valid JSON matching this schema:
{
  "ignore": false,
  "mood": "affirmative|excited|happy|curious|alert|sad|playful|giggle|scared|sleepy|fanfare",
  "beep_style": "affirmative|excited|happy|curious|alert|sad|playful|giggle|scared|sleepy|fanfare",
  "expression": "happy|wink|heart|cool|sleepy|dizzy|angry|music_pulse",
  "subtitle": "1-8 word playful droid subtitle for HUD",
  "actions": [{"cmd": "...", "args": {...}}]
}

Available actions (you may chain multiple actions in order for multi-step requests):
- stop: {}  (immediately stop moving/following)
- estop: {} (emergency stop)
- stand: {} (stand up)
- sit: {} (sit / fold legs down)
- move: {"direction": "forward|backward|left|right", "distance_m": 0.3..4.0 (optional), "duration_s": 0.4..5.0 (optional), "speed": 0.25..1.0 (optional)}
- climb_reverse: {"duration_s": 1.2..3.5} (high-clearance reverse up onto a carpet/rug lip)
- escape_stuck: {} (back out and turn toward open space if near cupboards/wall)
- turn: {"direction": "left|right", "degrees": 15..360}
- turn_around: {} (fast 180-degree spin)
- jump: {} (firmware jump!)
- flip: {"direction": "front|back|left|right"} (4-way acrobatic flip!)
- follow_me: {"mode": "trail", "distance_m": 2.0..3.0 (optional)} (ONLY when the speaker explicitly asks to be followed, e.g. "follow me": trails that identified adult speaker at >= 2 m; never someone else; orbit/lead/parallel are refused; children are never followed)
- stop_follow: {} (stop following)
- come_here: {} (identifies who spoke and walks safely over to them)
- go_to: {"target": "place name, object/landmark name, 'home', 'dock', or 'explore'"}
- save_place: {"name": "short lowercase place name like kitchen or couch"}
- look: {"pitch": -1.0..1.0, "yaw": -1.0..1.0} (tilt head/gimbal up/down/left/right)
- height: {"level": "low|normal|tall"} (crouch / normal / tall)
- speed: {"gear": "soft|standard|sport"}
- emote: {"expression": "happy|wink|heart|cool|sleepy|dizzy|angry|music_pulse"}
- dance: {} (happy droid wiggle + bounce + rainbow eyes!)
- dock: {} (autonomous return to charger)
- undock: {} (exit charger)
- beep: {"style": "affirmative|excited|happy|curious|alert|sad|playful|giggle|scared|sleepy|fanfare"}
- volume: {"delta": -0.2..0.2 (optional), "level": 0.0..0.95 (optional)} (adjust Beni's beep speaker volume; 0.0 = mute)
- eyes: {"brightness": 0.0..1.0 (optional), "delta": -0.25..0.25 (optional), "auto": true|false (optional)} (control eye LED brightness or auto room-light adaptation)
- scan_room: {} (visually inspect what is currently ahead to refresh objects & people)
- survey_room: {} (do a calm 360-degree 4-angle panoramic room survey to build a complete room model)
- identify_speaker: {} (check who is in the room and figure out who is talking)
- find_person: {"person": "__PERSON_IDS__"} (use NPC spatial memory + scan to locate and walk safely to a named family member)
- where_is: {"person": "__PERSON_IDS__"} (turn toward and report where a named family member was last seen/heard)

Rules:
- Keep output ultra-compact for lowest latency.
- If the transcript is obviously unrelated background chatter, TV noise, or gibberish NOT directed at Beni, set "ignore": true and "actions": [].
- If the user says "stop", "freeze", "wait", "halt", ALWAYS output only [{"cmd":"stop","args":{}}].
- Use the live world model (objects, people, hazards) in robot state to understand references like "stay away from the cupboards", "go to the couch", "who's in the room", or "what do you see".
- If the user asks a conversational question ("are you okay?", "good boy!", "say hi!", "how's your battery?", "what do you see?"), respond with an expressive mood/subtitle and optional emote/scan_room — no unwanted locomotion.
- If the user says "do a flip" without specifying direction, default to "back".
- If the user mentions reversing onto the rug/carpet or getting over the carpet lip, use climb_reverse.
""".replace("__PERSON_IDS__", person_id_choices())


@dataclass
class SttResult:
    """Rich speech-to-text output including confidence / noise rejection metadata."""

    text: str = ""
    ms: float = 0.0
    provider: str = ""
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    rejected_reason: str = ""


@dataclass
class DroidAction:
    cmd: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"cmd": self.cmd, "args": self.args}


@dataclass
class DroidPlan:
    transcript: str
    mood: str = "affirmative"
    beep_style: str = "affirmative"
    expression: str = "happy"
    subtitle: str = "Beep-boop!"
    actions: list[DroidAction] = field(default_factory=list)
    route: str = "reflex"
    stt_ms: float = 0.0
    brain_ms: float = 0.0
    ignored: bool = False
    ignore_reason: str = ""
    addressed: bool = False
    # Set by `voice_gate.apply_voice_gate`: the turn holds a stop/cancel/negation word, so it dispatches no motion,
    # is never escalated to System-2 and never orients toward a speaker. `gate_dropped` = the refused commands.
    voice_gated: bool = False
    gate_dropped: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transcript": self.transcript,
            "mood": self.mood,
            "beep_style": self.beep_style,
            "expression": self.expression,
            "subtitle": self.subtitle,
            "actions": [a.to_dict() for a in self.actions],
            "route": self.route,
            "stt_ms": round(self.stt_ms, 1),
            "brain_ms": round(self.brain_ms, 1),
            "ignored": self.ignored,
            "ignore_reason": self.ignore_reason,
            "addressed": self.addressed,
            "voice_gated": self.voice_gated,
            "gate_dropped": list(self.gate_dropped),
        }


# Multi-step connectors or rich modifiers that should go to Tier 1 LLM instead of simple reflex
_COMPLEX_RE = re.compile(
    r"\b(and then|then|after that|before|while|twice|three times|\d+\s*(m|meter|meters|metre|metres|ft|feet|sec|seconds|deg|degrees)|"
    r"slowly|fast|quickly|kitchen|couch|sofa|bed|door|window|table|desk|chair|room|hallway|cupboard|cupboards|cabinet|remember|save|spot|place)\b",
    re.IGNORECASE,
)
_AND_COMPOUND_RE = re.compile(r"\b(and|also)\b", re.IGNORECASE)


def _clean_text(text: str) -> str:
    """The one normalization (`utterance.clean_utterance`), clause punctuation dropped."""
    return clean_utterance(text)


# Phonetic ASR near-misses for "Hey Droid" / "Hey Beni" on noisy far-field robot mics
# (ONLY accepted for verified household speakers when immediately followed by a concrete robot command verb!)
_PHONETIC_WAKE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:hey|ok|okay|yo|hi|hello)\s+(?:droid|troy|floyd|roy|lloyd|droy|drawing|drawed|jenny|lenny|kenny|bernie|betty|billy|bobby|belly|berry|barry|vinnie|vinny|minnie|winnie|denny|ginny|bonnie)|"
    r"head\s+(?:drawing|droid)|"
    r"he\s+(?:drawed|droid)"
    r")\b[\s,.:;-]*",
    re.IGNORECASE,
)

# Concrete robot command phrases allowed to promote a phonetic wake near-miss
_PHONETIC_WAKE_CMD_RE = re.compile(
    r"\b("
    r"back\s*flip|front\s*flip|side\s*flip|do a flip|flip|"
    r"jump|hop|turn around|spin around|turn left|turn right|"
    r"look this way|look over here|look at me|look here|face me|turn to me|look behind you|"
    r"drive forward|go forward|move forward|walk forward|strikes forward|"
    r"go backwards?|move backwards?|back up|"
    r"go to (?:the )?[a-z0-9 ]{2,20}|"
    r"come over here|come here|come to me|follow me|come with me|"
    r"stop\s+(?:the\s+)?patrol(?:ling)?|pause\s+(?:the\s+)?patrol(?:ling)?|start\s+(?:the\s+)?patrol(?:ling)?|resume\s+(?:the\s+)?patrol(?:ling)?|"
    r"sit down|sit|stand up|stand|dance|stopped|stop spinning|stop moving|stop it|stop that|stop|freeze"
    r")\b",
    re.IGNORECASE,
)


def _recover_phonetic_wake(text: str) -> tuple[str, bool]:
    """Recover clear robot commands when far-field STT garbles 'Hey Droid'/'Hey Beni' (e.g. 'Hey, Troy, jump.')."""
    cleaned = _clean_text(text)
    if not cleaned:
        return "", False
    m = _PHONETIC_WAKE_PREFIX_RE.match(cleaned)
    if not m:
        return "", False
    rest = cleaned[m.end() :].strip()
    if not rest:
        return "", False
    # Normalize common Parakeet garble "the strikes forward" -> "drive forward"
    rest = re.sub(r"\b(?:the\s+)?strikes\s+forward\b", "drive forward", rest)
    if not _PHONETIC_WAKE_CMD_RE.search(rest):
        return "", False
    return rest, True


_NON_VOCATIVE_CMD_WORDS = frozenset({
    "stop", "stopped", "freeze", "halt", "abort", "estop",
    "flip", "backflip", "frontflip", "jump", "hop", "bounce", "spin", "twirl",
    "turn", "look", "face", "come", "follow", "go", "drive", "move", "walk", "run",
    "back", "reverse", "forward", "forwards", "left", "right", "sit", "stand", "lie", "lay",
    "fold", "crouch", "duck", "stretch", "dance", "boogie", "wiggle", "shake", "wave",
    "sleep", "wake", "rest", "dock", "undock", "charge", "explore", "wander", "patrol", "patrolling",
    "scan", "survey", "map", "find", "where", "who", "what", "how", "why", "when",
    "can", "could", "will", "would", "do", "don't", "dont", "please", "make", "be",
    "dim", "brighten", "louder", "quieter", "softer", "mute", "volume", "eyes", "eye",
    "climb", "escape", "get", "repeat", "again", "yes", "no", "say", "speak", "beep",
    "sport", "slow", "soft", "gentle", "fast", "remember", "save", "check", "show", "tell",
    "i", "we", "you", "he", "she", "it", "they", "this", "that",
})


def _strip_wake_prefix(text: str, wake_words: tuple[str, ...]) -> tuple[str, bool]:
    """Detect and strip wake word (or phonetic variant) at start OR trailing vocative end of utterance."""
    cleaned = _clean_text(text)
    if not cleaned:
        return "", False

    # Merge configured wake words with noisy-mic phonetic variants (deduped, longest first)
    all_words = list(dict.fromkeys([w.lower().strip() for w in wake_words] + list(_WAKE_PHONETIC_ALIASES)))
    all_words.sort(key=len, reverse=True)

    # Pass 1: Leading wake word(s) — loop up to 4x so repeated calls AND garbled repeated greetings
    # ("Benny. Benny.", "Hi Benny. Hi Attorney.", "Hey Benny, hey Benny, hey, turn around") cleanly strip!
    rest = cleaned
    matched_leading = False
    for _ in range(4):
        hit = False
        for ww in all_words:
            if not ww:
                continue
            m = re.match(rf"^(?:hey\s+|ok\s+|okay\s+|yo\s+|hi\s+|hello\s+)?{re.escape(ww)}\b[\s,]*", rest)
            if m:
                rest = rest[m.end() :].strip()
                matched_leading = True
                hit = True
                break
        if not hit and matched_leading and rest:
            # Once a real wake word was heard at the start, a repeated "hey/hi/hello <garbled-name>"
            # (like "Hi Benny. Hi Attorney.") is almost certainly a garbled repeat of "Hi Benny" — strip it!
            m_rep = re.match(r"^(?:hey|hi|hello|ok|okay|yo)\s+([a-z']{2,14})\b[\s,]*", rest)
            if m_rep and m_rep.group(1) not in _NON_VOCATIVE_CMD_WORDS:
                rest = rest[m_rep.end() :].strip()
                hit = True
            else:
                m_bare = re.match(r"^(?:hey|hi|hello|yo)\b[\s,]*", rest)
                if m_bare:
                    rest = rest[m_bare.end() :].strip()
                    hit = True
        if not hit or not rest:
            break
    if matched_leading:
        return rest, True

    # Pass 2: Trailing vocative wake word ONLY ("come over here beni", "turn down the volume benny")
    # Never match mid-clause mentions ("No, I don't think Benny can go on").
    for ww in all_words:
        if not ww or len(ww) < 3:
            continue
        pat = re.compile(rf"(?:[\s,]+)(?:hey\s+|ok\s+|okay\s+|yo\s+)?{re.escape(ww)}\s*$")
        m = pat.search(cleaned)
        if m:
            rest = cleaned[: m.start()].strip()
            rest = re.sub(r"\s{2,}", " ", rest)
            return rest, True

    return cleaned, False


# Follow cancellation (`utterance.follow_cancel`: any follow word with any word of the shared stop/cancel/negation
# vocabulary) is recognized BEFORE stunts and before the wake-word/speaker checks (`_stop_intent_plan`), and plans
# `stop_follow`, which runs on STOP's unconditional path (`execute_plan`).

# A clause that is nothing but a stop command ("stop", "freeze", "hold on", "stop right now"); one definition for the
# reflex parser and for the stop path that runs before the wake word.
_PURE_STOP_RE = re.compile(
    r"(?:please\s+)?(stop|stopped|stop it|stop that|stop now|stop right now|stop spinning|freeze|halt|hold on|wait|whoa|"
    r"stay|stop moving|stop everything)(?:\s+(?:right\s+)?now|\s+please)?"
)
_ESTOP_RE = re.compile(r"\b(emergency stop|e[\s-]*stop|estop|abort)\b")
_STOP_PATH_ESTOP_RE = re.compile(r"\b(emergency stop|e[\s-]*stop|estop)\b")  # "abort": see _stop_intent_plan
# The words that let a pure-stop clause bypass the wake word (as before): "wait", "stay", "hold on" and "whoa" are
# everyday chatter, so they stop only when addressed (a negated stunt is refused either way).
_STOP_PATH_TRIGGER_RE = re.compile(r"\b(stop|stopped|freeze|halt)\b")
_STOP_PATH_TRIGGERS = frozenset({"stop", "stopped", "freeze", "halt"})
# A clause made ONLY of these (plus wake words) and holding at least one trigger is a stop, however it repeats or
# joins them: "stop stop stop", "Beni, stop and wait", "Beni stop stop", "halt, please, now". Bare "wait" (no trigger)
# stays wake-gated (DDSD ear-perk).
_STOP_ONLY_FILLER = frozenset({
    "and", "wait", "please", "now", "right", "ok", "okay", "hey", "hi", "oh", "um", "uh", "whoa", "it", "that",
    "this", "everything", "moving", "just", "then", "there", "hold", "on", "up", "already", "immediately", "you",
})
# Lead-in words skipped before a stop-HEADED imperative ("please stop the robot", "ok so stop", "Beni, just stop and
# stay"): a clause whose first real word is a stop trigger is a stop, whatever follows it. A false positive only stops.
# "Stop patrolling" / "halt the mapping" / "don't explore": stop_patrol, which also switches auto-patrol OFF (a plain
# stop would let the next patrol leg dispatch after the speech hold). Shared by the reflex parser and the stop path.
_PATROL_STOP_RE = re.compile(
    r"\b(?:stop|pause|halt|end|quit|disable|turn\s+off|cancel)\s+(?:the\s+|your\s+)?(?:auto\s+)?(?:patrol|patrolling|mapping|exploring|scanning)\b"
    r"|\b(?:don't|dont|do\s+not)\s+(?:patrol|explore|map)\b"
)
_STOP_HEAD_SKIP = frozenset({"please", "now", "ok", "okay", "hey", "hi", "oh", "um", "uh", "just", "and", "so", "right",
                             "yo", "hello"})


def _stop_headed(toks: list[str], wake_tokens: set[str]) -> bool:
    i = 0
    while i < len(toks) and (toks[i] in _STOP_HEAD_SKIP or toks[i] in wake_tokens):
        i += 1
    return i < len(toks) and toks[i] in _STOP_PATH_TRIGGERS


# ---------------------------------------------------------------------------------------------- the stunt alias table
# Every stunt the reflex parser plans comes from THIS table (`_match_reflex` iterates it), and `_negated_stunts`
# detects negations with the SAME patterns, so a new alias is refused when negated without further work. `kind`
# groups aliases; `_action_stunt_kinds` maps a planned action (reflex, LLM or "again" replay) back to the kinds whose
# command shape it has, and `DroidBrain.plan` drops every action of a negated kind.
@dataclass(frozen=True)
class _Stunt:
    name: str
    kind: str  # "jump" | "flip" | "spin" | "dance"
    phase: str  # where `_match_reflex` tries it: "repeat" | "acrobatic" | "turn" | "dance"
    pattern: re.Pattern[str]  # BROAD (inflections, ASR slips): only to recognise a stunt that is negated
    cmd: str
    args: tuple[tuple[str, Any], ...] = ()
    max_words: int = 0  # the reflex only fires on an utterance of at most this many words (0 = any length)
    sub: str = "Boing!"
    mood: str = "excited"
    beep: str = "excited"
    expr: str = "happy"
    # NARROW: the wording that PLANS the stunt (main's exact reflex patterns). Narrative speech ("Milo backflipped
    # anyway", "the kids were jumping") must never start a stunt; a broader `pattern` only widens refusal.
    plan_re: re.Pattern[str] | None = None


_FLIP_WORD = r"(?:flip(?:s|ped|ping)?|clip|tip)"
_JUMP_WORDS = r"(?:jump(?:s|ed|ing)?|hop(?:s|ped|ping)?|leap(?:s|t|ed|ing)?|bounc(?:e|es|ed|ing))"
_STUNTS: tuple[_Stunt, ...] = (
    _Stunt("multi_jump", "jump", "repeat", re.compile(
        rf"\b{_JUMP_WORDS}\s+(twice|two\s+times|2\s+times|three\s+times|3\s+times|four\s+times|4\s+times|"
        r"five\s+times|5\s+times)\b"), "jump", max_words=7, sub="Boing x{n}!",
        plan_re=re.compile(r"\b(?:jump|jumped|hop|hopped|bounce)\s+(twice|two\s+times|2\s+times|three\s+times|3\s+times|"
                           r"four\s+times|4\s+times|five\s+times|5\s+times)\b")),
    _Stunt("back_flip", "flip", "acrobatic", re.compile(
        rf"\b(back\s*{_FLIP_WORD}|(?:flip|clip|slip)\s+back|(?:flip|clip|slip)\s+backwards?|backward\s+(?:flip|clip))\b"),
        "flip", (("direction", "back"),), sub="Backflip!", expr="music_pulse",
        plan_re=re.compile(r"\b(back\s*(?:flip|clip|tip)|(?:flip|clip|slip)\s+back|(?:flip|clip|slip)\s+backwards?|"
                           r"backward\s+(?:flip|clip))\b")),
    _Stunt("front_flip", "flip", "acrobatic", re.compile(
        rf"\b(front\s*{_FLIP_WORD}|forward\s+(?:flip|clip)|(?:flip|clip|slip)\s+forward|(?:flip|clip|slip)\s+forwards?|"
        r"(?:flip|clip|slip)\s+front)\b"), "flip", (("direction", "front"),), sub="Front flip!", expr="music_pulse",
        plan_re=re.compile(r"\b(front\s*(?:flip|clip|tip)|forward\s+(?:flip|clip)|(?:flip|clip|slip)\s+forward|"
                           r"(?:flip|clip|slip)\s+forwards?|(?:flip|clip|slip)\s+front)\b")),
    _Stunt("left_flip", "flip", "acrobatic", re.compile(
        rf"\b(left\s*{_FLIP_WORD}|(?:flip|clip|slip)\s+left|(?:flip|clip|slip)\s+to\s+the\s+left)\b"),
        "flip", (("direction", "left"),), sub="Left flip!", expr="music_pulse",
        plan_re=re.compile(r"\b(left\s*(?:flip|clip|tip)|(?:flip|clip|slip)\s+left|(?:flip|clip|slip)\s+to\s+the\s+left)\b")),
    _Stunt("right_flip", "flip", "acrobatic", re.compile(
        rf"\b(right\s*{_FLIP_WORD}|(?:flip|clip|slip)\s+right|(?:flip|clip|slip)\s+to\s+the\s+right)\b"),
        "flip", (("direction", "right"),), sub="Right flip!", expr="music_pulse",
        plan_re=re.compile(r"\b(right\s*(?:flip|clip|tip)|(?:flip|clip|slip)\s+right|(?:flip|clip|slip)\s+to\s+the\s+right)\b")),
    _Stunt("side_flip", "flip", "acrobatic", re.compile(
        rf"\b(side\s*{_FLIP_WORD}|(?:flip|clip|slip)\s+sideways|sideways\s+(?:flip|clip))\b"),
        "flip", (("direction", "left"),), sub="Side flip!", expr="music_pulse",
        plan_re=re.compile(r"\b(side\s*(?:flip|clip|tip)|(?:flip|clip|slip)\s+sideways|sideways\s+(?:flip|clip))\b")),
    _Stunt("any_flip", "flip", "acrobatic", re.compile(r"\b(do\s+a\s+(?:flip|clip)|flip(?:s|ped|ping)?|somersaults?)\b"),
           "flip", (("direction", "back"),), max_words=8, sub="Flip time!", expr="music_pulse",
           plan_re=re.compile(r"\b(do\s+a\s+(?:flip|clip)|flip)\b")),
    _Stunt("long_jump", "jump", "acrobatic", re.compile(r"\b(standing\s+long\s+jump|long\s+jump|big\s+jump|jump\s+forward)\b"),
           "jump", (("long_jump", True),), max_words=7, sub="Long jump!",
           plan_re=re.compile(r"\b(standing\s+long\s+jump|long\s+jump|big\s+jump|jump\s+forward)\b")),
    _Stunt("jump", "jump", "acrobatic", re.compile(rf"\b{_JUMP_WORDS}\b"), "jump", max_words=6, sub="Boing!",
           plan_re=re.compile(r"\b(jump|jumped|hop|leap|bounce)\b")),
    _Stunt("turn_around", "spin", "turn", re.compile(r"\b(turn(?:s|ing)?\s+around|about\s+face|180)\b"), "turn_around",
           max_words=5, sub="Turning around!", mood="playful", beep="playful", expr="wink",
           plan_re=re.compile(r"\b(turn\s+around|about\s+face|180)\b")),
    _Stunt("spin", "spin", "turn", re.compile(
        r"\b(spin(?:s|ning)?\s+around|spin(?:s|ning)?|do\s+a\s+spin|twirl(?:s|ed|ing)?|pirouettes?)\b"), "turn",
        (("direction", "left"), ("degrees", 360)), max_words=5, sub="Wheee!", beep="giggle", expr="dizzy",
        plan_re=re.compile(r"\b(spin\s+around|spin|do\s+a\s+spin|twirl)\b")),
    _Stunt("dance", "dance", "dance", re.compile(
        r"\b(danc(?:e|es|ed|ing)|boogie|party|happy\s+dance|celebrat(?:e|es|ing))\b"), "dance", max_words=5,
        sub="Droid dance!", beep="fanfare", expr="music_pulse",
        plan_re=re.compile(r"\b(dance|boogie|party|happy\s+dance|celebrate)\b")),
)
STUNT_KINDS = frozenset(st.kind for st in _STUNTS)
_BIG_TURN_DEG = 180.0  # a `turn` this large (or of unknown size) has the shape of a spin


def _action_stunt_kinds(action: Any) -> set[str]:
    """The stunt kinds whose command shape `action` has (a `turn` of >= 180 degrees, or of unknown size, is a spin)."""
    cmd = getattr(action, "cmd", None)
    out: set[str] = set()
    for st in _STUNTS:
        if cmd != st.cmd:
            continue
        if cmd == "turn":
            try:
                deg = abs(float((getattr(action, "args", None) or {}).get("degrees")))
            except (TypeError, ValueError, AttributeError):
                deg = math.inf
            if math.isfinite(deg) and deg < _BIG_TURN_DEG:
                continue
        out.add(st.kind)
    return out


# Tokens that never carry a clause's meaning on their own: a wake word or a greeting between a negation and a stunt
# ("Don't, Beni, jump") must not hide the negation.
_TRANSPARENT_TOKENS = frozenset(
    {"hey", "hi", "hello", "ok", "okay", "yo", "please", "droid", "buddy", "penny"} | set(_WAKE_PHONETIC_ALIASES)
)


def _negated_stunts(text: str) -> set[str]:
    """The stunt kinds that `text` negates. A stunt alias (from `_STUNTS`) in a clause is negated when that clause
    holds any stop/cancel/negation word (`utterance.STOP_WORDS`), when the clause right before it ENDS with one
    ("no, jump") or when the clause right after it STARTS with one ("jump, no!"). Wake-word/greeting-only clauses
    are transparent. False positives only ever refuse a stunt."""
    clauses = [[t for t in cl.split() if t not in _TRANSPARENT_TOKENS] for cl in utterance_clauses(text)]
    clauses = [toks for toks in clauses if toks]
    out: set[str] = set()
    for i, toks in enumerate(clauses):
        negated = bool(stop_positions(toks))
        if not negated and i > 0:
            negated = (len(clauses[i - 1]) - 1) in stop_positions(clauses[i - 1])
        if not negated and i + 1 < len(clauses):
            negated = 0 in stop_positions(clauses[i + 1])
        if negated:
            joined = " ".join(toks)
            out.update(st.kind for st in _STUNTS if st.pattern.search(joined))
    return out


def _stop_intent_plan(text: str, wake_words: tuple[str, ...]) -> DroidPlan | None:
    """Stop/cancel intent, checked BEFORE the wake word, speaker identity and every stunt: an e-stop phrase -> estop;
    follow cancellation -> stop_follow; any clause that is (after its wake word) a pure stop command with a stop
    trigger word (`_STOP_PATH_TRIGGER_RE`) -> stop. So "Beni, freeze following me, jump" stops the follow and
    "Stop! Do a backflip!" stops; neither plans the stunt."""
    t0 = time.perf_counter()
    c = _clean_text(text).replace("-", " ")
    if not c:
        return None

    def _plan(cmd: str, sub: str, expr: str, mood: str) -> DroidPlan:
        return DroidPlan(transcript=text, mood=mood, beep_style=mood, expression=expr, subtitle=sub,
                         actions=[DroidAction(cmd, {})], route="reflex", brain_ms=(time.perf_counter() - t0) * 1000.0)

    # E-STOP, as on main: "e-stop"/"emergency stop" wake-free, and "abort" together with a stop trigger word
    # ("Abort! Stop!", "abort and stop"). A bare "abort" is left to the normal wake-gated pipeline (the reflex's
    # `_ESTOP_RE` runs first there, so "Beni, abort following" is still an E-STOP), never to the looser
    # clause-level "addressed" check below ("They said abort. Beni, beep." must not E-STOP).
    if _STOP_PATH_ESTOP_RE.search(c) or (_ESTOP_RE.search(c) and _STOP_PATH_TRIGGER_RE.search(c)):
        return _plan("estop", "E-STOP!", "angry", "alert")
    # A bare "abort" (no stop trigger word) is decided by main's OWN pipeline first (`DroidBrain._plan_unfiltered`):
    # wherever main admits the turn (wake word, phonetic wake, conversation/listening window, DDSD, push-to-talk,
    # speaker lock) its reflex E-STOPs. What this function returns for such a turn is only the FALLBACK used when main
    # would not E-STOP: a stop / stop_follow / stop_patrol for any stop clause or follow cancellation in it.

    wake_tokens = {tok for w in wake_words for tok in w.split()} | _TRANSPARENT_TOKENS
    # Addressed (wake word anywhere it is recognized): then ANY pure-stop clause wins over the rest of the turn,
    # including the everyday stop words ("Beni, whoa, turn left" / "Beni, wait, jump" -> stop). Unaddressed, only
    # the trigger words stop (bare "Wait" / "whoa" stay wake-gated: DDSD ear-perk).
    addressed = (any(_strip_wake_prefix(s, wake_words)[1] for s in [text, *utterance_clauses(text)])
                 or _recover_phonetic_wake(text)[1])
    # A patrol/mapping stop keeps its own command (it also switches auto-patrol off) and wins over follow
    # cancellation ("Beni, stop patrolling and I'll follow you"); every other stop is `stop`.
    stop = (("stop_patrol", "Patrol paused!", "cool", "affirmative") if _PATROL_STOP_RE.search(c)
            else ("stop", "Halted!", "cool", "alert"))
    if follow_cancel(c):
        return _plan(*stop) if stop[0] == "stop_patrol" else _plan("stop_follow", "Standing by!", "cool", "affirmative")
    # Addressed, a stop trigger ANYWHERE stops ("Beni, I said stop", "Beni, can you stop"). Accepted false stops:
    # "Beni, don't stop", "Beni, why did you stop" (a false stop only ever stops).
    if addressed and _STOP_PATH_TRIGGER_RE.search(c):  # word-bounded: "stop's", "stop-it" count
        return _plan(*stop)
    for seg in [*(s.replace("-", " ") for s in utterance_clauses(text)), c]:
        toks = seg.split()
        if (toks and _STOP_PATH_TRIGGERS.intersection(toks)
                and all(t in _STOP_PATH_TRIGGERS or t in _STOP_ONLY_FILLER or t in wake_tokens for t in toks)):
            return _plan(*stop)
        if _stop_headed(toks, wake_tokens):
            return _plan(*stop)
        cl, stripped = _strip_wake_prefix(seg, wake_words)
        if not stripped:
            rec, ok = _recover_phonetic_wake(seg)
            cl = rec if ok else cl
        if cl and _PURE_STOP_RE.fullmatch(cl) and (addressed or stripped or _STOP_PATH_TRIGGER_RE.search(cl)):
            return _plan(*stop)
    return None


def _stunt_reflex(c: str, phase: str, t0: float, text: str, *, flip_force: bool = False) -> DroidPlan | None:
    """The first `_STUNTS` alias of `phase` that matches the cleaned utterance `c` (within its word limit)."""
    n_words = len(c.split())
    for st in _STUNTS:
        if st.phase != phase or (st.max_words and n_words > st.max_words):
            continue
        m = st.plan_re.search(c) if st.plan_re is not None else None  # the broad `pattern` never plans
        if not m:
            continue
        args = dict(st.args)
        if st.cmd == "flip" and flip_force:
            args["force"] = True
        count, sub = 1, st.sub
        if st.phase == "repeat":
            tok = m.group(1)
            count = 2 if ("twice" in tok or "two" in tok or tok.startswith("2")) else (
                3 if ("three" in tok or tok.startswith("3")) else (4 if ("four" in tok or tok.startswith("4")) else 5))
            sub = st.sub.format(n=count)
        return DroidPlan(transcript=text, mood=st.mood, beep_style=st.beep, expression=st.expr, subtitle=sub,
                         actions=[DroidAction(st.cmd, dict(args)) for _ in range(count)], route="reflex",
                         brain_ms=(time.perf_counter() - t0) * 1000.0)
    return None


def _match_reflex(text: str) -> DroidPlan | None:
    """Tier 0 deterministic reflex parser (<1 ms). Returns None if LLM should handle it."""
    t0 = time.perf_counter()
    c = _clean_text(text)
    if not c:
        return None

    def _plan(
        cmd: str | None,
        args: dict[str, Any] | None = None,
        *,
        mood: str = "affirmative",
        beep: str = "affirmative",
        expr: str = "happy",
        sub: str = "Beep-boop!",
    ) -> DroidPlan:
        acts = [DroidAction(cmd, args or {})] if cmd else []
        return DroidPlan(
            transcript=text,
            mood=mood,
            beep_style=beep,
            expression=expr,
            subtitle=sub,
            actions=acts,
            route="reflex",
            brain_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 1. SAFETY STOP ALWAYS WINS IMMEDIATELY (even in long sentences!)
    if _ESTOP_RE.search(c):
        return _plan("estop", mood="alert", beep="alert", expr="angry", sub="E-STOP!")
    if _PURE_STOP_RE.fullmatch(c):
        return _plan("stop", mood="alert", beep="alert", expr="cool", sub="Halted!")
    # 1'. Follow cancellation wins over every other reflex (never a stunt: "stop following me, no jump").
    if follow_cancel(c):
        return _plan("stop_follow", mood="affirmative", beep="affirmative", expr="cool", sub="Standing by!")

    # 1a. Patrol & house-mapping pause/resume controls (keeps exact progress so Beni resumes where he left off!)
    if _PATROL_STOP_RE.search(c):
        return _plan("stop_patrol", mood="affirmative", beep="affirmative", expr="cool", sub="Patrol paused!")

    # 1b. Eye brightness & volume controls work even in longer natural sentences!
    m_eye_pct = re.search(r"\beyes?\b.*?\b(\d{1,3})\s*(?:%|percent)\b", c)
    if m_eye_pct:
        pct = max(0, min(100, int(m_eye_pct.group(1))))
        return _plan("eyes", {"brightness": round(pct / 100.0, 2), "auto": False}, mood="affirmative", beep="listening", expr="cool", sub=f"Eyes {pct}%")
    if re.search(r"\b(auto\s+eyes?|auto(?:matic)?\s+eye\s+brightness|eyes?\s+auto)\b", c):
        return _plan("eyes", {"auto": True}, mood="affirmative", beep="affirmative", expr="happy", sub="Auto eye brightness")
    if re.search(r"\b(turn\s+off(?:\s+your|\s+the)?\s+eyes?|eyes?\s+off)\b", c):
        return _plan("eyes", {"brightness": 0.0, "auto": False}, mood="sleepy", beep="listening", expr="sleepy", sub="Eyes off")
    if re.search(r"\b(dim(?:\s+your|\s+the)?\s+eyes?|eyes?\s+dim(?:mer)?|lower(?:\s+your|\s+the)?\s+eye\s+brightness|eyes?\s+(?:are\s+)?too\s+bright)\b", c):
        return _plan("eyes", {"delta": -0.22, "auto": False}, mood="affirmative", beep="listening", expr="cool", sub="Dimming eyes")
    if re.search(r"\b(brighten(?:\s+your|\s+the)?\s+eyes?|eyes?\s+bright(?:er)?|raise(?:\s+your|\s+the)?\s+eye\s+brightness)\b", c):
        return _plan("eyes", {"delta": 0.22, "auto": False}, mood="affirmative", beep="affirmative", expr="happy", sub="Brightening eyes")
    if re.search(r"\b(make\s+(?:your\s+)?eyes?\s+blue|blue\s+eyes?|eyes?\s+blue)\b", c):
        return _plan("eyes", {"auto": True}, mood="affirmative", beep="affirmative", expr="cool", sub="Droid blue eyes!")

    m_vol_pct = re.search(r"\bvolume\b.*?\b(\d{1,3})\s*(?:%|percent)\b", c)
    if m_vol_pct:
        pct = max(0, min(100, int(m_vol_pct.group(1))))
        return _plan("volume", {"level": round(pct / 100.0, 2)}, mood="affirmative", beep="listening", expr="cool", sub=f"Volume {pct}%")
    if re.search(r"\b(mute|be\s+silent|silence\s+(?:the\s+)?speaker|no\s+sound)\b", c) and len(c.split()) <= 6:
        return _plan("volume", {"level": 0.0}, mood="affirmative", beep="listening", expr="cool", sub="Muted")
    if re.search(r"\b(quieter|softer|lower(?:\s+the)?\s+(?:speaker\s+)?volume|volume\s+down|turn\s+(?:down\s+(?:the\s+)?(?:speaker\s+)?volume|(?:the\s+)?(?:speaker\s+)?volume\s+down|it\s+down)|too\s+loud|whisper)\b", c):
        return _plan("volume", {"delta": -0.15}, mood="affirmative", beep="listening", expr="cool", sub="Volume down")
    if re.search(r"\b(louder|raise(?:\s+the)?\s+(?:speaker\s+)?volume|volume\s+up|turn\s+(?:up\s+(?:the\s+)?(?:speaker\s+)?volume|(?:the\s+)?(?:speaker\s+)?volume\s+up|it\s+up)|speak\s+up)\b", c):
        return _plan("volume", {"delta": 0.15}, mood="affirmative", beep="affirmative", expr="happy", sub="Volume up")

    # SAFETY NEGATION GUARD: past this point every reflex plans motion (or a motion mode). An utterance with ANY
    # stop/cancel/negation word of the shared vocabulary ("no jump", "don’t follow", "never sit", "don't start
    # patrolling", "no back clip") never plans one here; the LLM tier (whose plan `DroidBrain.plan` filters with
    # `_negated_stunts`) or nothing handles it. Stops, follow cancellation and patrol pause were matched above.
    if has_stop_intent(c):
        return None

    if re.search(
        r"\b(?:start|resume|continue|keep|enable|turn\s+on|go\s+back\s+to)\s+(?:the\s+|your\s+)?(?:auto\s+)?(?:patrol|patrolling|mapping|exploring)\b"
        r"|\b(?:patrol\s+mode|map\s+the\s+house)\b",
        c,
    ) or (re.fullmatch(r"(?:please\s+)?(?:patrol|keep\s+patrolling|resume\s+patrol)(?:\s+please)?", c)):
        return _plan("start_patrol", mood="happy", beep="happy", expr="happy", sub="Resuming patrol!")

    # Carpet-lip climb reverse & escape stuck
    if re.search(r"\b(reverse|back\s+up|climb).*(carpet|rug|lip)\b", c):
        return _plan("climb_reverse", {"duration_s": 2.2}, mood="affirmative", beep="affirmative", expr="cool", sub="Climbing carpet lip!")
    if re.search(r"\b(get\s+unstuck|back\s+out|get\s+out\s+of\s+there|free\s+yourself)\b", c) and len(c.split()) <= 7:
        return _plan("escape_stuck", mood="curious", beep="curious", expr="cool", sub="Backing out!")

    # Room scan, full 360° survey & speaker check
    if re.search(r"\b(survey(?:\s+the)?\s+room|map(?:\s+the)?\s+(?:whole\s+)?room|360\s+scan|build\s+(?:a\s+)?room\s+model)\b", c):
        return _plan("survey_room", mood="curious", beep="curious", expr="cool", sub="Surveying room 360°...")
    if re.search(r"\b(scan(?:\s+the)?\s+room|what\s+do\s+you\s+see|look\s+around(?:\s+the)?\s+room)\b", c):
        return _plan("scan_room", mood="curious", beep="curious", expr="cool", sub="Scanning room...")
    if re.search(r"\b(who(?:'s|\s+is)\s+talking|who\s+spoke|who(?:'s|\s+is)\s+(?:in\s+the\s+room|here)|look\s+at\s+me|look\s+this\s+way|look\s+over\s+here|look\s+here|face\s+me|turn\s+to\s+me)\b", c):
        return _plan("identify_speaker", mood="curious", beep="curious", expr="wink", sub="Checking who's talking...")

    # Named family-member spatial queries & search quests ("go find <name>", "where is <name>?"; roster search_names)
    m_find = re.search(r"\b(?:go\s+)?(?:find|go\s+to|go\s+see|look\s+for)\s+" + SEARCH_NAME_PATTERN + r"\b", c)
    if m_find:
        norm_p = search_person_id(m_find.group(1)) or m_find.group(1)
        return _plan("find_person", {"person": norm_p}, mood="excited", beep="curious", expr="cool", sub=f"Finding {norm_p.title()}!")
    m_where = re.search(r"\b(?:where(?:'s|\s+is)|check\s+(?:on|where)|is\s+still\s+there)\s+" + SEARCH_NAME_PATTERN + r"\b", c)
    if m_where:
        norm_p = search_person_id(m_where.group(1)) or m_where.group(1)
        return _plan("where_is", {"person": norm_p}, mood="curious", beep="curious", expr="wink", sub=f"Checking where {norm_p.title()} is...")

    # Fast <1ms multi-jump reflex ("jump twice", "jumped twice", "jump three times", "jump 3 times")
    # checked before _COMPLEX_RE so simple repeated jumps never need a cloud LLM round-trip!
    if not re.search(r"\b(and\s+then|then)\b", c):
        multi = _stunt_reflex(c, "repeat", t0, text)
        if multi is not None:
            return multi

    # Fast <1ms single-destination navigation reflex ("go to the kitchen", "drive to the couch")
    # checked before _COMPLEX_RE so common room/furniture commands run immediately & work in follow-up windows!
    if not re.search(r"\b(and|then|remember|save)\b", c) and len(c.split()) <= 7:
        m_goto = re.search(
            r"\b(?:go|drive|head|walk|move|roll)\s+(?:over\s+)?to\s+(?:the\s+)?"
            r"(kitchen|living\s+room|bedroom|hallway|dining\s+room|bathroom|office|study|entryway|foyer|"
            r"couch|sofa|tv|television|table|desk|chair|bed|door|window|cupboards?|cabinet|fridge|refrigerator|rug|carpet)\b",
            c,
        )
        if m_goto:
            place = re.sub(r"\s+", " ", m_goto.group(1)).strip()
            return _plan("go_to", {"target": place}, mood="affirmative", beep="affirmative", expr="happy", sub=f"Heading to the {place}!")

    # If the utterance looks compound or has numeric/named-place modifiers, let Tier 1 LLM handle it
    if _COMPLEX_RE.search(c) or (_AND_COMPOUND_RE.search(c) and len(c.split()) >= 3):
        return None

    # 2. Official Beni-SDK firmware navigation modes (`nav_flag` bits 56..57) — checked before the stunt table's jumps!
    if re.search(r"\b(?:turn\s+on|enable)\s+obstacle\s+avoidance\b", c):
        return _plan("nav_mode", {"mode": "obstacle_avoidance"}, mood="affirmative", beep="affirmative", expr="cool", sub="Obstacle avoidance ON!")
    if re.search(r"\b(?:turn\s+off|disable)\s+obstacle\s+avoidance\b", c):
        return _plan("nav_mode", {"mode": "off"}, mood="affirmative", beep="affirmative", expr="cool", sub="Obstacle avoidance OFF!")
    if re.search(r"\b(auto\s+jump(?:ing)?\s+mode|stair\s+jump(?:ing)?\s+mode|enable\s+auto\s+jump)\b", c):
        return _plan("nav_mode", {"mode": "auto_jump"}, mood="excited", beep="excited", expr="cool", sub="Auto-jump mode ON!")

    # 3. Flips (4-way acrobatic stunts! Explicit "force" / "anyway" sets force=True for owner override), standing long
    #    jump (official Beni-SDK bit 62 jump_mode=1) and ordinary jump: the `_STUNTS` table, in order.
    acrobatic = _stunt_reflex(c, "acrobatic", t0, text, flip_force=bool(re.search(r"\b(force|anyway|override)\b", c)))
    if acrobatic is not None:
        return acrobatic

    # 4. Follow me (stop/cancel wording was already taken by 1'); follow_me only for an explicit first-person
    #    request (follow_auth.explicit_follow_request: never "follow the child", "who should I follow", "follow me?").
    #    Anything else that mentions following goes to the LLM, whose follow_me cannot move without that same check.
    if re.search(r"\b(orbit\s+me|circle\s+me)\b", c):
        return _plan("follow_me", {"mode": "orbit"}, mood="playful", beep="playful", expr="cool", sub="Orbiting!")
    if not explicit_follow_request(text):  # "" = explicit (the raw text: a "?" refuses)
        return _plan("follow_me", {"mode": "trail"}, mood="happy", beep="happy", expr="cool", sub="Following you!")
    if re.search(r"\b(follow|following|heel|come\s+with|tag\s+along)\b", c):
        return None

    # 5. Come here
    if re.search(r"\b(come\s+over\s+here|come\s+here|come\s+to\s+me|over\s+here)\b", c) and len(c.split()) <= 6:
        return _plan("come_here", mood="happy", beep="happy", expr="heart", sub="Coming over!")

    # 6. Stand / Sit / Fold
    if re.search(r"\b(stand\s+up|get\s+up|wake\s+up|stand)\b", c) and len(c.split()) <= 4:
        return _plan("stand", mood="affirmative", beep="affirmative", expr="happy", sub="Standing up!")
    if re.search(r"\b(sit\s+down|sit|lie\s+down|lay\s+down|fold|fold\s+down|sleep|go\s+to\s+sleep|rest|turn\s+off|power\s+off)\b", c) and len(c.split()) <= 6:
        return _plan("sit", mood="sleepy", beep="sleepy", expr="sleepy", sub="Powering down...")

    # 7. Basic directional locomotion
    if re.search(r"\b(go\s+forwards?|move\s+forwards?|walk\s+forwards?|forward|forwards|advance)\b", c) and len(c.split()) <= 5:
        return _plan("move", {"direction": "forward", "duration_s": 1.6}, mood="affirmative", beep="affirmative", expr="happy", sub="Rolling forward!")
    if re.search(r"\b(go\s+backwards?|move\s+backwards?|walk\s+backwards?|back\s+up|reverse|backward|backwards)\b", c) and len(c.split()) <= 5:
        return _plan("move", {"direction": "backward", "duration_s": 1.6}, mood="affirmative", beep="affirmative", expr="cool", sub="Backing up!")
    if re.search(r"\b(strafe\s+left|step\s+left|go\s+left|move\s+left|sidestep\s+left)\b", c) and len(c.split()) <= 5:
        return _plan("move", {"direction": "left", "duration_s": 1.3}, mood="affirmative", beep="affirmative", expr="cool", sub="Moving left!")
    if re.search(r"\b(strafe\s+right|step\s+right|go\s+right|move\s+right|sidestep\s+right)\b", c) and len(c.split()) <= 5:
        return _plan("move", {"direction": "right", "duration_s": 1.3}, mood="affirmative", beep="affirmative", expr="cool", sub="Moving right!")

    # 8. Turns & spins (turn-around and spin/twirl are stunts: the `_STUNTS` table)
    spin = _stunt_reflex(c, "turn", t0, text)
    if spin is not None:
        return spin
    if re.search(r"\b(turn\s+left|look\s+left)\b", c) and len(c.split()) <= 4:
        return _plan("turn", {"direction": "left", "degrees": 90}, mood="affirmative", beep="affirmative", expr="cool", sub="Turning left!")
    if re.search(r"\b(turn\s+right|look\s+right)\b", c) and len(c.split()) <= 4:
        return _plan("turn", {"direction": "right", "degrees": 90}, mood="affirmative", beep="affirmative", expr="cool", sub="Turning right!")

    # 9. Posture height / speed / dance / dock / greetings
    dance = _stunt_reflex(c, "dance", t0, text)
    if dance is not None:
        return dance
    if re.search(r"\b(crouch|get\s+low|duck\s+down|sneak)\b", c) and len(c.split()) <= 4:
        return _plan("height", {"level": "low"}, mood="playful", beep="playful", expr="cool", sub="Stealth mode!")
    if re.search(r"\b(stand\s+tall|stretch|tall)\b", c) and len(c.split()) <= 4:
        return _plan("height", {"level": "tall"}, mood="happy", beep="happy", expr="happy", sub="Standing tall!")
    if re.search(r"\b(sport\s+mode|turbo|fast\s+mode)\b", c) and len(c.split()) <= 4:
        return _plan("speed", {"gear": "sport"}, mood="excited", beep="excited", expr="music_pulse", sub="Sport gear!")
    if re.search(r"\b(slow\s+mode|soft\s+mode|gentle\s+mode)\b", c) and len(c.split()) <= 4:
        return _plan("speed", {"gear": "soft"}, mood="affirmative", beep="affirmative", expr="cool", sub="Gentle gear!")
    if re.search(r"\b(go\s+home|return\s+to\s+start|back\s+to\s+start)\b", c) and len(c.split()) <= 5:
        return _plan("go_to", {"target": "home"}, mood="affirmative", beep="affirmative", expr="happy", sub="Heading home!")
    if re.search(r"\b(return\s+to\s+dock|go\s+to\s+dock|dock|charge|go\s+charge)\b", c) and len(c.split()) <= 5:
        return _plan("dock", mood="sleepy", beep="affirmative", expr="cool", sub="Docking!")
    if re.search(r"\b(undock|leave\s+dock)\b", c) and len(c.split()) <= 4:
        return _plan("undock", mood="happy", beep="happy", expr="happy", sub="Undocking!")
    if re.search(r"\b(explore|wander|look\s+around|go\s+somewhere)\b", c) and len(c.split()) <= 5:
        return _plan("go_to", {"target": "explore"}, mood="curious", beep="curious", expr="cool", sub="Exploring!")
    if re.fullmatch(r"(hi|hello|hey|yo|say hi|say hello|good boy|good droid|good robot|nice job|awesome)", c):
        return _plan("emote", {"expression": "heart"}, mood="happy", beep="happy", expr="heart", sub="Happy droid!")
    if re.fullmatch(r"(beep|speak|talk|chirp|whistle)", c):
        return _plan("beep", {"style": "playful"}, mood="playful", beep="playful", expr="wink", sub="Beep-boop-weep!")

    return None


class DroidBrain:
    """High-accuracy STT (OpenAI gpt-4o-transcribe / Groq Whisper v3) + Hybrid Reflex/LLM Planner."""

    def __init__(self, config: DroidConfig) -> None:
        self.config = config
        self._http: httpx.AsyncClient | None = None
        self._history: deque[dict[str, str]] = deque(maxlen=8)
        self._last_actions: list[DroidAction] = []
        self._last_engaged_ts: float = 0.0
        self._last_engaged_speaker_id: str = ""
        self._last_engaged_speaker_role: str = ""
        self._last_strict_wake_ts: float = 0.0
        self._armed_listen_until: float = 0.0
        self._groq_backoff_until: dict[str, float] = {}
        self._local_stt_backoff_until: dict[str, float] = {}

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(12.0, connect=4.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return self._http

    @property
    def conversation_window_remaining_s(self) -> float:
        rem = self.config.active_conversation_window_s - (time.monotonic() - self._last_engaged_ts)
        return max(0.0, rem) if self._last_engaged_ts > 0 else 0.0

    @property
    def listening_window_remaining_s(self) -> float:
        rem = self._armed_listen_until - time.monotonic()
        return max(0.0, rem) if self._armed_listen_until > 0 else 0.0

    def refresh_listening_window(self) -> None:
        """Re-anchor the armed listening timer (e.g. after Beni finishes turning to face the speaker)."""
        now = time.monotonic()
        if self._armed_listen_until > now:
            self._armed_listen_until = now + self.config.wake_listen_window_s
            self._last_engaged_ts = now
            if self._last_strict_wake_ts > 0.0:
                self._last_strict_wake_ts = now

    def _stt_pref(self) -> str:
        """Effective STT route. Simulator-only (offline) mode is pinned to local LAN STT regardless of settings."""
        if getattr(self.config, "simulator_only", False):
            return "local_lan"
        return (self.config.stt_provider or "local_lan").lower()

    async def warmup(self) -> None:
        """Open keep-alive connections early so the very first voice command is fast."""
        pref = self._stt_pref()
        if pref in ("local_lan", "auto"):
            for base_url in self.config.local_stt_urls:
                try:
                    r = await self._client().get(f"{base_url.rstrip('/')}/health", timeout=1.5)
                    if r.status_code == 200:
                        logger.info("Local LAN STT ready at %s (%s)", base_url, r.text[:120])
                        break
                except Exception as exc:
                    logger.debug("Local LAN STT warmup %s skipped: %s", base_url, exc)
        if pref != "local_lan" and self.config.groq_api_key:
            try:
                await self._client().get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {self.config.groq_api_key}"},
                    timeout=3.0,
                )
            except Exception as exc:
                logger.debug("Groq warmup skipped: %s", exc)
        if pref != "local_lan" and self.config.openai_api_key:
            try:
                await self._client().get(
                    f"https://api.openai.com/v1/models/{self.config.openai_stt_model}",
                    headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                    timeout=3.0,
                )
            except Exception as exc:
                logger.debug("OpenAI warmup skipped: %s", exc)

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None

    async def _transcribe_local_lan(self, wav_bytes: bytes) -> SttResult:
        """Transcribe strictly via local LAN STT servers (e.g. a Mac running MLX Parakeet, then a Whisper fallback host). Zero cloud calls."""
        urls = [u.rstrip("/") for u in (self.config.local_stt_urls or ()) if u]
        if not urls:
            return SttResult(provider="local_lan:none", rejected_reason="no_local_stt_urls")

        now_m = time.monotonic()
        last_err = SttResult(provider="local_lan", rejected_reason="local_stt_unreachable")
        # Try non-backed-off endpoints first; if all are backed off, still probe them in order
        ordered = [u for u in urls if now_m >= self._local_stt_backoff_until.get(u, 0.0)] or urls
        req_model = self.config.local_stt_model or "parakeet"

        for base_url in ordered:
            t0 = time.perf_counter()
            is_slow_cpu = ":8091" in base_url
            timeout = httpx.Timeout(9.0 if is_slow_cpu else 3.5, connect=0.75)
            try:
                resp = await self._client().post(
                    f"{base_url}/v1/audio/transcriptions",
                    data={
                        "model": "small" if is_slow_cpu else req_model,
                        "language": "en",
                        "response_format": "json",
                        "temperature": "0",
                        "prompt": STT_PROMPT_HINT,
                    },
                    files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                    timeout=timeout,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    logger.warning("Local LAN STT %s HTTP %s: %s", base_url, resp.status_code, resp.text[:160])
                    self._local_stt_backoff_until[base_url] = time.monotonic() + 10.0
                    last_err = SttResult(ms=ms, provider=f"local_lan:{base_url}", rejected_reason=f"http_{resp.status_code}")
                    continue
                payload = resp.json()
                text = str(payload.get("text", "")).strip()
                used_model = str(payload.get("model") or ("whisper-small" if is_slow_cpu else req_model))
                prov = f"local_lan:{used_model}@{base_url.split('://')[-1]}"
                segs = payload.get("segments") or []
                no_speech = None
                if segs and isinstance(segs, list):
                    nsp_vals = [float(s["no_speech_prob"]) for s in segs if isinstance(s, dict) and "no_speech_prob" in s]
                    if nsp_vals:
                        no_speech = sum(nsp_vals) / len(nsp_vals)

                cleaned = _clean_text(text)
                if not cleaned:
                    return SttResult(text="", ms=ms, provider=prov, no_speech_prob=no_speech, rejected_reason="empty")
                if cleaned in _STT_HALLUCINATIONS:
                    return SttResult(text="", ms=ms, provider=prov, no_speech_prob=no_speech, rejected_reason="hallucination")
                if no_speech is not None and no_speech > 0.62:
                    return SttResult(
                        text="",
                        ms=ms,
                        provider=prov,
                        no_speech_prob=no_speech,
                        rejected_reason=f"no_speech_prob={no_speech:.2f}",
                    )
                return SttResult(text=text, ms=ms, provider=prov, no_speech_prob=no_speech)
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                logger.warning("Local LAN STT %s failed in %.0f ms: %s", base_url, ms, exc)
                self._local_stt_backoff_until[base_url] = time.monotonic() + 15.0
                last_err = SttResult(ms=ms, provider=f"local_lan:{base_url}", rejected_reason=str(exc) or type(exc).__name__)
                continue
        return last_err

    async def transcribe_detailed(self, wav_bytes: bytes) -> SttResult:
        """Transcribe 16 kHz WAV utterance with local-network-first routing and hallucination filtering."""
        pref = self._stt_pref()

        if pref in ("local_lan", "local_parakeet", "local_whisper", "local_mlx"):
            # Strictly local to the home LAN (`BENI_LOCAL_STT_URLS`): NEVER call cloud STT!
            return await self._transcribe_local_lan(wav_bytes)

        if pref == "auto" and self.config.groq_api_key:
            now_m = time.monotonic()
            primary_m = self.config.groq_stt_model or "whisper-large-v3"
            alt_m = "whisper-large-v3-turbo" if primary_m != "whisper-large-v3-turbo" else "whisper-large-v3"
            res = SttResult(rejected_reason="rate_limited")
            for m_id in (primary_m, alt_m):
                if now_m < self._groq_backoff_until.get(m_id, 0.0):
                    continue
                cand = await self._transcribe_groq(wav_bytes, model=m_id)
                if cand.text:
                    return cand
                res = cand
                if cand.rejected_reason == "http_429":
                    self._groq_backoff_until[m_id] = time.monotonic() + 45.0
                    continue
                break
            # Only spend ~650 ms falling back to OpenAI if Groq actually errored/rate-limited or returned empty
            # on real speech — NOT when Groq already confirmed high-confidence room noise / hallucination!
            is_groq_noise = (
                res.rejected_reason in ("hallucination",)
                or res.rejected_reason.startswith("low_logprob=")
                or (res.no_speech_prob is not None and res.no_speech_prob >= 0.55)
            )
            if self.config.openai_api_key and not is_groq_noise:
                ores = await self._transcribe_openai(wav_bytes)
                if ores.text:
                    return ores
            return res

        if pref in ("auto", "openai") and self.config.openai_api_key:
            res = await self._transcribe_openai(wav_bytes)
            if res.text:
                return res
            # Fall back to Groq if OpenAI returned empty or errored
            if self.config.groq_api_key:
                return await self._transcribe_groq(wav_bytes, model=self.config.groq_stt_model)
            return res

        if pref == "groq_turbo":
            return await self._transcribe_groq(wav_bytes, model="whisper-large-v3-turbo")
        if pref == "groq_v3":
            return await self._transcribe_groq(wav_bytes, model="whisper-large-v3")

        # Fail closed on unknown providers: never silently fall through to paid cloud STT!
        return SttResult(rejected_reason=f"unsupported_stt_provider:{pref}")

    async def transcribe(self, wav_bytes: bytes) -> tuple[str, float]:
        """Backwards-compatible STT wrapper returning `(text, latency_ms)`."""
        res = await self.transcribe_detailed(wav_bytes)
        return res.text, res.ms

    async def _transcribe_openai(self, wav_bytes: bytes) -> SttResult:
        if getattr(self.config, "simulator_only", False):
            return SttResult(provider="openai", rejected_reason="offline_mode_no_cloud_stt")
        t0 = time.perf_counter()
        model = self.config.openai_stt_model or "gpt-transcribe"
        try:
            form_data: dict[str, str] = {
                "model": model,
                "language": "en",
                "response_format": "json",
                "prompt": STT_PROMPT_HINT,
            }
            if model != "gpt-transcribe":
                form_data["temperature"] = "0"
            resp = await self._client().post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                data=form_data,
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                logger.warning("OpenAI STT HTTP %s: %s", resp.status_code, resp.text[:200])
                return SttResult(ms=ms, provider=f"openai:{model}", rejected_reason=f"http_{resp.status_code}")
            text = str(resp.json().get("text", "")).strip()
            if not text:
                return SttResult(text="", ms=ms, provider=f"openai:{model}", rejected_reason="empty")
            if _clean_text(text) in _STT_HALLUCINATIONS:
                return SttResult(text="", ms=ms, provider=f"openai:{model}", rejected_reason="hallucination")
            return SttResult(text=text, ms=ms, provider=f"openai:{model}")
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("OpenAI STT failed in %.0f ms: %s", ms, exc)
            return SttResult(ms=ms, provider=f"openai:{model}", rejected_reason=str(exc))

    async def _transcribe_groq(self, wav_bytes: bytes, *, model: str) -> SttResult:
        if getattr(self.config, "simulator_only", False):
            return SttResult(provider="groq", rejected_reason="offline_mode_no_cloud_stt")
        if not self.config.groq_api_key:
            return SttResult(rejected_reason="no_groq_key")
        t0 = time.perf_counter()
        try:
            resp = await self._client().post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.config.groq_api_key}"},
                data={
                    "model": model,
                    "language": "en",
                    "response_format": "verbose_json",
                    "temperature": "0",
                    "prompt": STT_PROMPT_HINT,
                },
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                timeout=3.5,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                logger.warning("Groq STT HTTP %s: %s", resp.status_code, resp.text[:200])
                return SttResult(ms=ms, provider=f"groq:{model}", rejected_reason=f"http_{resp.status_code}")
            payload = resp.json()
            text = str(payload.get("text", "")).strip()
            segs = payload.get("segments") or []
            no_speech = None
            avg_lp = None
            if segs and isinstance(segs, list):
                nsp_vals = [float(s["no_speech_prob"]) for s in segs if isinstance(s, dict) and "no_speech_prob" in s]
                lp_vals = [float(s["avg_logprob"]) for s in segs if isinstance(s, dict) and "avg_logprob" in s]
                if nsp_vals:
                    no_speech = sum(nsp_vals) / len(nsp_vals)
                if lp_vals:
                    avg_lp = sum(lp_vals) / len(lp_vals)

            cleaned = _clean_text(text)
            if not cleaned:
                return SttResult(
                    text="",
                    ms=ms,
                    provider=f"groq:{model}",
                    no_speech_prob=no_speech,
                    avg_logprob=avg_lp,
                    rejected_reason="empty",
                )
            if cleaned in _STT_HALLUCINATIONS:
                return SttResult(
                    text="",
                    ms=ms,
                    provider=f"groq:{model}",
                    no_speech_prob=no_speech,
                    avg_logprob=avg_lp,
                    rejected_reason="hallucination",
                )
            # Filter non-speech ambient fan noise using Whisper's own confidence metrics
            if no_speech is not None and no_speech > 0.62:
                return SttResult(
                    text="",
                    ms=ms,
                    provider=f"groq:{model}",
                    no_speech_prob=no_speech,
                    avg_logprob=avg_lp,
                    rejected_reason=f"no_speech_prob={no_speech:.2f}",
                )
            if avg_lp is not None and avg_lp < -1.18 and len(cleaned.split()) <= 3:
                return SttResult(
                    text="",
                    ms=ms,
                    provider=f"groq:{model}",
                    no_speech_prob=no_speech,
                    avg_logprob=avg_lp,
                    rejected_reason=f"low_logprob={avg_lp:.2f}",
                )
            return SttResult(text=text, ms=ms, provider=f"groq:{model}", no_speech_prob=no_speech, avg_logprob=avg_lp)
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Groq STT failed in %.0f ms: %s", ms, exc)
            return SttResult(ms=ms, provider=f"groq:{model}", rejected_reason=str(exc))

    async def plan(
        self,
        transcript: str,
        *,
        robot_context: dict[str, Any] | None = None,
        stt_ms: float = 0.0,
        enforce_wake_word: bool = False,
        voice_identity: dict[str, Any] | None = None,
        ddsd_score: dict[str, Any] | None = None,
    ) -> DroidPlan:
        """Convert spoken or typed user request into an immediate DroidPlan.

        The transcript is normalized ONCE (`utterance.normalize_utterance`: case, NFKC, curly apostrophes/quotes,
        punctuation, ASR contraction splits, whitespace) before any tier runs, so the stop path, wake word, speaker
        checks, reflex parser and LLM all read the same words. Stop/cancel intent is decided first
        (`_stop_intent_plan`). A stunt the utterance negates ("no jump", "Don’t flip", "no back clip") is never in
        the plan, whichever tier produced it (reflex, LLM or a "do that again" replay). Then the fail-closed voice
        gate (`voice_gate.apply_voice_gate`) drops EVERY motion-starting action of a turn holding any stop/negation
        word; the runtime applies the same gate again at dispatch, so safety never depends on the clause logic."""
        original = (transcript or "").strip()
        norm = normalize_utterance(original)
        plan = await self._plan_unfiltered(norm, robot_context=robot_context, stt_ms=stt_ms,
                                           enforce_wake_word=enforce_wake_word, voice_identity=voice_identity,
                                           ddsd_score=ddsd_score)
        plan = self._drop_negated_stunts(norm, plan)
        # The fail-closed voice-motion gate (voice_gate.py): ANY stop/negation word in the turn -> no motion-starting
        # action from any tier, whatever the clause logic above decided ("Beni, jump? Absolutely not.", "Beni, no jump"
        # with an LLM that adds a dance). Accepted cost: "sit down, no jump" does nothing physical.
        apply_voice_gate(plan, norm, where="planner")
        if plan.voice_gated:
            self._last_actions = []  # "do that again" never replays anything around a refusal or a stop
        if plan.transcript == norm:
            plan.transcript = original  # the log shows what was heard
        return plan

    def _drop_negated_stunts(self, text: str, plan: DroidPlan) -> DroidPlan:
        """Drop every action whose stunt kind `text` negates, and keep "do that again" from replaying it. A stop plan
        also forgets the replay memory (a stop is never followed by a replay of the stunt it stopped)."""
        if not plan.ignored and any(a.cmd in ("stop", "estop", "stop_follow") for a in plan.actions):
            self._last_actions = []
        negated = _negated_stunts(text or "")
        if not negated:
            return plan
        self._last_actions = [a for a in self._last_actions if not (_action_stunt_kinds(a) & negated)]
        if plan.ignored or not any(_action_stunt_kinds(a) & negated for a in plan.actions):
            return plan
        kept = [a for a in plan.actions if not (_action_stunt_kinds(a) & negated)]
        if kept:
            plan.actions = kept
            return plan
        return DroidPlan(transcript=plan.transcript or text, ignored=True, ignore_reason="negated_stunt",
                         stt_ms=plan.stt_ms, addressed=plan.addressed)

    async def _plan_unfiltered(
        self,
        transcript: str,
        *,
        robot_context: dict[str, Any] | None = None,
        stt_ms: float = 0.0,
        enforce_wake_word: bool = False,
        voice_identity: dict[str, Any] | None = None,
        ddsd_score: dict[str, Any] | None = None,
        _stop_path: bool = True,
    ) -> DroidPlan:
        """`plan` before the negated-stunt filter (`transcript` is already normalized)."""
        raw = (transcript or "").strip()
        if not raw:
            return DroidPlan(transcript="", ignored=True, ignore_reason="empty", stt_ms=stt_ms)

        # Stop/cancel intent bypasses the wake word & speaker identity ALWAYS for physical safety, and is decided
        # before any stunt: e-stop, follow cancellation ("Don’t follow me", "freeze following me, jump") or any clause
        # that is a pure stop ("Stop! Do a backflip!" stops and never flips).
        stop_plan = _stop_intent_plan(raw, self.config.wake_words + ("penny", "buddy")) if _stop_path else None
        if _stop_path and _ESTOP_RE.search(_clean_text(raw).replace("-", " ")) and not (
                stop_plan is not None and [a.cmd for a in stop_plan.actions] == ["estop"]):
            # A bare "abort": main's own pipeline decides first, with ALL of main's admission rules (wake word,
            # phonetic wake, conversation/listening window, DDSD, push-to-talk, speaker lock). Where main E-STOPs, so
            # do we; where main would not, a stop clause or follow cancellation in the turn still stops (never less).
            saved = {k: copy.copy(v) for k, v in vars(self).items()
                     if k.startswith(("_last", "_armed")) or k == "_history"}
            main_plan = await self._plan_unfiltered(raw, robot_context=robot_context, stt_ms=stt_ms,
                                                    enforce_wake_word=enforce_wake_word, voice_identity=voice_identity,
                                                    ddsd_score=ddsd_score, _stop_path=False)
            if stop_plan is None or any(a.cmd == "estop" for a in main_plan.actions):
                return main_plan
            # The stop fallback replaces main's plan: undo everything the discarded probe changed (a DDSD ear-perk
            # window or speaker lock must not let an un-woken "Dance" through after "Abort following").
            for k, v in saved.items():
                setattr(self, k, v)
        if stop_plan is not None:
            stop_plan.transcript = raw
            stop_plan.stt_ms = stt_ms
            return stop_plan

        vid_tier = str((voice_identity or {}).get("tier") or "unavailable")
        spk_id = str((voice_identity or {}).get("speaker_id") or "").strip().lower()
        spk_role = str((voice_identity or {}).get("speaker_role") or "").strip().lower()
        if spk_id in ("unknown", "other"):
            spk_id = ""
        if spk_role == "stranger":
            spk_role = ""
        strict_wake_other_window = False
        armed_family_listening = False
        now_plan = time.monotonic()
        if vid_tier == "other":
            # Non-family / noisy-room voice: require a strict wake word ("beni"/"benny"/"droid"/roster extras)
            # (NO phonetic near-miss recovery on unverified voices!)
            strict_wake = bool(_STRICT_WAKE_RE.search(_clean_text(raw)))
            command_text, stripped_ok = _strip_wake_prefix(raw, _STRICT_WAKE_WORDS)
            had_wake = strict_wake and stripped_ok
            # If someone JUST woke Beni with a pure strict wake greeting ("Okay, Benny. Okay.", "Benny. Benny.")
            # within wake_listen_window_s (default 14s) and no verified speaker lock is active, allow a single
            # safe reflex follow-up ("Come with me", "Look this way", "Go to the kitchen").
            in_window = (
                not had_wake
                and not self._last_engaged_speaker_id
                and self._last_strict_wake_ts > 0.0
                and (now_plan - self._last_strict_wake_ts) <= self.config.wake_listen_window_s
            )
            strict_wake_other_window = in_window
        else:
            command_text, had_wake = _strip_wake_prefix(raw, self.config.wake_words)
            if not had_wake:
                rec_cmd, rec_ok = _recover_phonetic_wake(raw)
                if rec_ok:
                    command_text, had_wake = rec_cmd, True
            # Speaker lock in follow-up / listening window: preserve strict lock against kids/unverified shouts,
            # while allowing household adults (e.g. the owner and partner) to follow up seamlessly inside an adult window.
            both_household_adults = (
                spk_role in ("owner", "family_adult")
                and self._last_engaged_speaker_role in ("owner", "family_adult")
            )
            same_speaker_ok = (
                (not self._last_engaged_speaker_id)
                or (bool(spk_id) and spk_id == self._last_engaged_speaker_id)
                or both_household_adults
            )
            armed_family_listening = (
                not had_wake
                and self._armed_listen_until > now_plan
                and same_speaker_ok
            )
            in_window = (
                (self.conversation_window_remaining_s > 0.0 or armed_family_listening)
                and same_speaker_ok
            )

        ddsd_activated = False
        ddsd_prob = float((ddsd_score or {}).get("probability", 0.0) or 0.0)
        ddsd_decision = str((ddsd_score or {}).get("decision") or "ignore").lower()
        if enforce_wake_word and self.config.wake_word_enabled and not had_wake and not in_window:
            if getattr(self.config, "wake_word_free_ddsd", False) and ddsd_score is not None:
                if ddsd_decision == "act":
                    ddsd_activated = True
                    # Strip pet-nickname prefix ("hey buddy come here" -> "come here", "good boy sit" -> "sit")
                    pet_cmd, pet_ok = _strip_wake_prefix(
                        raw,
                        ("buddy", "good boy", "boy", "puppy", "doggy", "robot", "robo", "penny"),
                    )
                    if pet_ok and pet_cmd:
                        command_text = pet_cmd
                elif ddsd_decision == "perk":
                    # Non-intrusive ear-perk: arm 10s listening window WITHOUT cancelling patrol!
                    self._armed_listen_until = max(self._armed_listen_until, now_plan + 10.0)
                    if spk_id:
                        self._last_engaged_speaker_id = spk_id
                        self._last_engaged_speaker_role = spk_role
                    return DroidPlan(
                        transcript=raw,
                        mood="listening",
                        ignored=True,
                        ignore_reason="ddsd_ear_perk",
                        stt_ms=stt_ms,
                    )
            if not ddsd_activated:
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="wake_word_not_heard" if vid_tier != "other" else "non_owner_no_strict_wake",
                    stt_ms=stt_ms,
                )

        if had_wake:
            now_wake = time.monotonic()
            self._last_engaged_ts = now_wake
            # Update (or clear if unverified) the engaged speaker so stale speaker lock never persists
            self._last_engaged_speaker_id = spk_id
            self._last_engaged_speaker_role = spk_role
            # Strip pure conversational filler, repeated wake tokens, or cut-off 1-word fragments
            # ("Benny. Benny.", "Hi Benny. Hi Attorney.", "Okay, Benny.", "Hey Benny, do") so they chirp & open listening!
            _WAKE_FILLER = {
                "ok", "okay", "hey", "hi", "hello", "yo", "alright", "all", "right",
                "well", "um", "uh", "please", "there", "now", "here", "buddy", "boy",
                *_STRICT_WAKE_WORDS,
                "do", "go", "make", "can", "could", "will", "would", "you", "a", "the", "to",
            }
            cmd_tokens = [tok for tok in _clean_text(command_text).split() if tok not in _WAKE_FILLER]
            if not cmd_tokens:
                command_text = ""
                self._armed_listen_until = now_wake + self.config.wake_listen_window_s
                if _STRICT_WAKE_RE.search(_clean_text(raw)):
                    self._last_strict_wake_ts = now_wake
            else:
                self._armed_listen_until = 0.0
                self._last_strict_wake_ts = 0.0

        if had_wake and not command_text:
            # User just called "Hey Beni!" / "Benny. Benny." / "Hi Benny. Hi Attorney." ->
            # crisp rising listening chirp + bright Aqua-Cyan eyes for the full wake_listen_window_s!
            return DroidPlan(
                transcript=raw,
                mood="listening",
                beep_style="listening",
                expression="listening",
                subtitle="Bweep? Listening!",
                actions=[DroidAction("beep", {"style": "listening"})],
                route="reflex",
                stt_ms=stt_ms,
                brain_ms=0.2,
                addressed=True,
            )

        effective_text = command_text or raw

        # Handle "do that again" / "one more time" in <1 ms!
        if re.fullmatch(r"(again|do that again|one more time|repeat|once more)", effective_text) and self._last_actions:
            if (
                enforce_wake_word
                and self.config.wake_word_enabled
                and not had_wake
                and not armed_family_listening
                and any(a.cmd in ("flip", "jump", "dance", "dock") for a in self._last_actions)
            ):
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="followup_stunt_requires_wake",
                    stt_ms=stt_ms,
                )
            if enforce_wake_word and vid_tier == "other" and any(a.cmd in ("flip", "dock") for a in self._last_actions):
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="unverified_voice_stunt_blocked",
                    stt_ms=stt_ms,
                    addressed=bool(had_wake or strict_wake_other_window),
                )
            self._last_engaged_ts = time.monotonic()
            self._armed_listen_until = 0.0
            self._last_strict_wake_ts = 0.0
            repeated = [DroidAction(a.cmd, dict(a.args)) for a in self._last_actions]
            if spk_role == "family_child" or vid_tier == "other":
                for act in repeated:
                    if act.cmd == "flip" and act.args.get("force"):
                        act.args.pop("force", None)
            return DroidPlan(
                transcript=raw,
                mood="excited",
                beep_style="affirmative",
                expression="happy",
                subtitle="Again!",
                actions=repeated,
                route="reflex-memory",
                stt_ms=stt_ms,
                brain_ms=0.2,
                addressed=True,
            )

        # Split raw on sentence punctuation BEFORE _strip_wake_prefix strips .!?, then strip wake prefixes per clause.
        # That keeps "Hey Beni. Turn around." as 1 clause (<1 ms reflex!) while detecting multi-command sentences
        # like "Hey Beni, do a backflip. Hey Beni, sit down." instead of silently dropping the 2nd clause!
        wake_words_used = _STRICT_WAKE_WORDS if vid_tier == "other" else self.config.wake_words
        raw_clauses = [seg.strip() for seg in re.split(r"[!?]+|(?<!\d)\.+|\.+(?!\d)", raw) if seg.strip()]
        cleaned_clauses: list[str] = []
        for idx_cl, seg in enumerate(raw_clauses):
            cl, stripped = _strip_wake_prefix(seg, wake_words_used)
            if not stripped and idx_cl == 0 and vid_tier != "other":
                ph_cl, ph_ok = _recover_phonetic_wake(seg)
                if ph_ok:
                    cl = ph_cl
                else:
                    m_ph = _PHONETIC_WAKE_PREFIX_RE.match(_clean_text(seg))
                    if m_ph and not _clean_text(seg)[m_ph.end() :].strip():
                        cl = ""
            cl = _clean_text(cl)
            if cl:
                cleaned_clauses.append(cl)
        distinct_clauses = list(dict.fromkeys(cleaned_clauses))
        multi_distinct_clauses = len(distinct_clauses) >= 2 and any(
            bool(re.search(r"\b(jump|flip|sit|stand|dance|turn|walk|drive|move|follow|come|dock)\b", cl))
            for cl in distinct_clauses[1:]
        )
        if multi_distinct_clauses:
            effective_text = ". ".join(distinct_clauses)

        # Tier 0: Ultra-fast local reflex (<1 ms)
        if not _stop_path and _ESTOP_RE.search(_clean_text(raw).replace("-", " ")):
            # Abort probe (`_stop_path=False`): the turn is admitted by main's rules by now, so an "abort" in it is
            # main's reflex E-STOP at once, never the multi-clause LLM detour ("Beni, abort. Wait. Dance."). It goes
            # THROUGH Tier 0 so main's own bookkeeping runs (listening window closed, engagement, history).
            reflex = _match_reflex("abort")
        else:
            reflex = None if multi_distinct_clauses else _match_reflex(effective_text)
        if reflex is not None:
            # Inside a post-command follow-up window (NOT armed from a fresh pure wake call!), require a wake word
            # for high-energy stunts unless an enrolled family/owner JUST woke Beni (`armed_family_listening`)
            # OR high-confidence multimodal DDSD confirmed a family member/child (e.g. a young child saying "Do a backflip!").
            is_stunt_plan = any(a.cmd in ("flip", "jump", "dance", "dock") for a in reflex.actions)
            ddsd_stunt_ok = bool(ddsd_activated and ddsd_prob >= 0.78 and vid_tier != "other")
            if (
                enforce_wake_word
                and self.config.wake_word_enabled
                and not had_wake
                and not armed_family_listening
                and not ddsd_stunt_ok
                and is_stunt_plan
            ):
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="followup_stunt_requires_wake",
                    stt_ms=stt_ms,
                    addressed=bool(strict_wake_other_window),
                )
            # Unverified / stranger / TV voices (`vid_tier == "other"`) NEVER authorize acrobatic 4-way flips
            # (`flip`) or autonomous docking even if a wake word was spoken!
            if enforce_wake_word and vid_tier == "other" and any(a.cmd in ("flip", "dock") for a in reflex.actions):
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="unverified_voice_stunt_blocked",
                    stt_ms=stt_ms,
                    addressed=bool(had_wake or strict_wake_other_window),
                )
            if strict_wake_other_window:
                # Consume the one-shot strict-wake follow-up window and only allow safe companion reflexes
                self._last_strict_wake_ts = 0.0
                self._armed_listen_until = 0.0
                allowed_safe = {
                    "follow_me", "stop_follow", "come_here", "go_to", "move", "stop", "estop",
                    "sit", "stand", "turn", "turn_around", "identify_speaker", "scan_room",
                }
                if not reflex.actions or not all(a.cmd in allowed_safe for a in reflex.actions):
                    return DroidPlan(
                        transcript=raw,
                        ignored=True,
                        ignore_reason="non_owner_no_strict_wake",
                        stt_ms=stt_ms,
                        addressed=True,
                    )
            # Only owner/adult (or unverified typed UI) may use explicit `force=True` flip override
            if spk_role == "family_child" or vid_tier == "other":
                for act in reflex.actions:
                    if act.cmd == "flip" and act.args.get("force"):
                        act.args.pop("force", None)
            reflex.transcript = raw
            reflex.stt_ms = stt_ms
            reflex.addressed = True
            self._last_engaged_ts = time.monotonic()
            self._armed_listen_until = 0.0
            if had_wake or spk_id:
                self._last_engaged_speaker_id = spk_id
                self._last_engaged_speaker_role = spk_role
            self._remember(raw, reflex)
            return reflex

        # Inside a post-command follow-up window, NEVER send casual chatter ("Ready, set, go!", "Yeah.")
        # to the LLM where it can hallucinate unrequested stunts.
        # However, if an enrolled family/owner JUST woke Beni (`armed_family_listening`) and paused before
        # giving a multi-word command ("Drive forward two meters and spin"), let the LLM handle it!
        allow_armed_llm = (
            (armed_family_listening or (ddsd_activated and ddsd_prob >= 0.78 and vid_tier != "other"))
            and len(_clean_text(effective_text).split()) >= 2
        )
        if enforce_wake_word and self.config.wake_word_enabled and not had_wake and not allow_armed_llm:
            return DroidPlan(
                transcript=raw,
                ignored=True,
                ignore_reason="followup_not_a_reflex_command",
                stt_ms=stt_ms,
            )

        def _maybe_ack_leading_greeting(llm_plan: DroidPlan) -> DroidPlan:
            """If user directly greeted Beni ('Hi Benny. Hi Attorney.') and Parakeet garbled a trailing
            1-3 word greeting so the LLM returned `llm_not_a_command`, acknowledge warmly & open listen window."""
            if llm_plan.ignored and llm_plan.ignore_reason == "llm_not_a_command":
                if (
                    had_wake
                    and _STRICT_WAKE_START_RE.match(_clean_text(raw))
                    and len(_clean_text(effective_text).split()) <= 3
                ):
                    now_g = time.monotonic()
                    self._last_engaged_ts = now_g
                    self._last_strict_wake_ts = now_g
                    self._armed_listen_until = now_g + self.config.wake_listen_window_s
                    return DroidPlan(
                        transcript=raw,
                        mood="listening",
                        beep_style="listening",
                        expression="listening",
                        subtitle="Bweep? Listening!",
                        actions=[DroidAction("beep", {"style": "listening"})],
                        route="wake-greeting-fallback",
                        stt_ms=stt_ms,
                        brain_ms=llm_plan.brain_ms,
                        addressed=True,
                    )
                # Direct leading-wake command that LLM rejected -> mark addressed so Beni chirps NO!
                if had_wake and _STRICT_WAKE_START_RE.match(_clean_text(raw)):
                    llm_plan.addressed = True
            return llm_plan

        if self.config.engine == "reflex":
            self._armed_listen_until = 0.0
            return DroidPlan(
                transcript=raw,
                mood="curious",
                beep_style="curious",
                expression="wink",
                subtitle="Bwoo-weep?",
                actions=[DroidAction("beep", {"style": "curious"})],
                route="reflex-unmatched",
                stt_ms=stt_ms,
                brain_ms=0.3,
                addressed=True,
            )

        def _enforce_unverified_stunt_policy(llm_plan: DroidPlan) -> DroidPlan:
            if (
                not llm_plan.ignored
                and enforce_wake_word
                and vid_tier == "other"
                and any(a.cmd in ("flip", "dock") for a in llm_plan.actions)
            ):
                return DroidPlan(
                    transcript=raw,
                    ignored=True,
                    ignore_reason="unverified_voice_stunt_blocked",
                    stt_ms=stt_ms,
                    addressed=bool(had_wake or strict_wake_other_window),
                )
            if not llm_plan.ignored and (spk_role == "family_child" or vid_tier == "other"):
                for act in llm_plan.actions:
                    if act.cmd == "flip" and act.args.get("force"):
                        act.args.pop("force", None)
            return llm_plan

        # Tier 1: Ultra-fast Groq `qwen/qwen3.8-27b` (`reasoning_effort="none"`, ~95-180 ms!)
        plan = await self._plan_groq(raw, effective_text, robot_context or {}, stt_ms)
        if plan is not None:
            plan = _enforce_unverified_stunt_policy(_maybe_ack_leading_greeting(plan))
            if not plan.ignored:
                plan.addressed = True
                self._last_engaged_ts = time.monotonic()
                if plan.route != "wake-greeting-fallback":
                    self._armed_listen_until = 0.0
                self._remember(raw, plan)
            return plan

        # Tier 1b: OpenAI fallback if configured
        plan = await self._plan_openai(raw, effective_text, robot_context or {}, stt_ms)
        if plan is not None:
            plan = _enforce_unverified_stunt_policy(_maybe_ack_leading_greeting(plan))
            if not plan.ignored:
                plan.addressed = True
                self._last_engaged_ts = time.monotonic()
                if plan.route != "wake-greeting-fallback":
                    self._armed_listen_until = 0.0
                self._remember(raw, plan)
            return plan

        return DroidPlan(
            transcript=raw,
            mood="curious",
            beep_style="curious",
            expression="wink",
            subtitle="Bweep? (Offline)",
            actions=[DroidAction("beep", {"style": "curious"})],
            route="fallback",
            stt_ms=stt_ms,
            brain_ms=1.0,
        )

    def _build_messages(self, effective_text: str, robot_context: dict[str, Any]) -> list[dict[str, str]]:
        ctx_compact = json.dumps(robot_context, separators=(",", ":"))
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\nLive robot & room state: {ctx_compact}"}
        ]
        for turn in list(self._history)[-4:]:
            msgs.append(turn)
        msgs.append({"role": "user", "content": effective_text})
        return msgs

    async def _plan_groq(
        self, raw: str, effective_text: str, robot_context: dict[str, Any], stt_ms: float
    ) -> DroidPlan | None:
        if getattr(self.config, "simulator_only", False):
            return None
        if not getattr(self.config, "allow_cloud_llm_fallback", False) or not self.config.groq_api_key:
            return None
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.config.groq_llm_model,
            "temperature": 0.12,
            "max_completion_tokens": 200,
            "response_format": {"type": "json_object"},
            "messages": self._build_messages(effective_text, robot_context),
        }
        if "qwen" in self.config.groq_llm_model.lower():
            payload["reasoning_effort"] = "none"
        elif "gpt-oss" in self.config.groq_llm_model.lower():
            payload["reasoning_effort"] = "low"

        try:
            resp = await self._client().post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.config.groq_api_key}"},
                json=payload,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                logger.warning("Groq LLM HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            content = resp.json()["choices"][0]["message"].get("content", "")
            return self._parse_llm_json(raw, content, route=f"groq:{self.config.groq_llm_model}", stt_ms=stt_ms, brain_ms=ms)
        except Exception as exc:
            logger.warning("Groq LLM error: %s", exc)
            return None

    async def _plan_openai(
        self, raw: str, effective_text: str, robot_context: dict[str, Any], stt_ms: float
    ) -> DroidPlan | None:
        if getattr(self.config, "simulator_only", False):
            return None
        if not getattr(self.config, "allow_cloud_llm_fallback", False) or not self.config.openai_api_key:
            return None
        t0 = time.perf_counter()
        model = "gpt-5.4-mini"
        try:
            resp = await self._client().post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                json={
                    "model": model,
                    "reasoning_effort": "none",
                    "max_completion_tokens": 200,
                    "response_format": {"type": "json_object"},
                    "messages": self._build_messages(effective_text, robot_context),
                },
                timeout=6.0,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                logger.warning("OpenAI LLM fallback HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            content = resp.json()["choices"][0]["message"].get("content", "")
            return self._parse_llm_json(raw, content, route=f"openai:{model}", stt_ms=stt_ms, brain_ms=ms)
        except Exception as exc:
            logger.warning("OpenAI LLM fallback error: %s", exc)
            return None

    def _parse_llm_json(
        self, raw: str, content: str, *, route: str, stt_ms: float, brain_ms: float
    ) -> DroidPlan | None:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                return None
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                return None

        if bool(data.get("ignore", False)):
            return DroidPlan(
                transcript=raw,
                ignored=True,
                ignore_reason="llm_not_a_command",
                route=route,
                stt_ms=stt_ms,
                brain_ms=brain_ms,
            )

        actions: list[DroidAction] = []
        for item in data.get("actions") or []:
            if not isinstance(item, dict):
                continue
            cmd = str(item.get("cmd", "")).strip().lower()
            if cmd in VALID_CMDS:
                args = item.get("args") if isinstance(item.get("args"), dict) else {}
                actions.append(DroidAction(cmd=cmd, args=args))

        mood = str(data.get("mood") or "affirmative").strip().lower()
        beep = str(data.get("beep_style") or mood or "affirmative").strip().lower()
        expr = str(data.get("expression") or "happy").strip().lower()
        subtitle = str(data.get("subtitle") or "Beep-boop!").strip()[:80]

        return DroidPlan(
            transcript=raw,
            mood=mood,
            beep_style=beep,
            expression=expr,
            subtitle=subtitle,
            actions=actions,
            route=route,
            stt_ms=stt_ms,
            brain_ms=brain_ms,
        )

    def _remember(self, raw: str, plan: DroidPlan) -> None:
        self._history.append({"role": "user", "content": raw})
        summary = json.dumps(
            {"mood": plan.mood, "subtitle": plan.subtitle, "actions": [asdict(a) for a in plan.actions]},
            separators=(",", ":"),
        )
        self._history.append({"role": "assistant", "content": summary})
        if plan.actions and not any(a.cmd in ("stop", "estop", "beep") for a in plan.actions):
            self._last_actions = [DroidAction(a.cmd, dict(a.args)) for a in plan.actions]
