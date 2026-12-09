"""Household roster: who lives with Beni, loaded from a JSON file (never hardcoded in the code).

Resolution order (first hit wins):
  1. `BENI_HOUSEHOLD_FILE` (must exist; a missing or malformed file is an error, never a fallback);
  2. `<data dir>/household.json` (data dir: `BENI_DATA_DIR`, else the runtime's default `beni-droid/data`);
  3. the bundled fictional `household.example.json`. It is for the simulator, offline dev and tests ONLY:
     `require_roster_for_mode` refuses to start the live (physical robot) runtime on it.

Every module derives people, roles, names and prompt enums from this module (`OWNER_ID`, `ADULT_PERSON_IDS`,
`CHILD_PERSON_IDS`, `ALL_NAMES`, `person_id_choices()`, ...). The roster is loaded once, at import.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ROSTER_ENV = "BENI_HOUSEHOLD_FILE"
ROSTER_FILENAME = "household.json"
EXAMPLE_ROSTER_PATH = Path(__file__).with_name("household.example.json")

ROLES = ("owner", "family_adult", "family_child")
AGE_GROUPS = ("adult", "child")
# Persisted/hand-written family_group values renamed since; accepted on read.
_LEGACY_FAMILY_GROUPS = {"boys": "children"}
# Kinship words are aliases (they resolve to a person) but not that person's NAME: a vocative "dad" is already in the
# addressee detector's generic list, and "go find mum" is not a named search.
GENERIC_KIN_TERMS = frozenset(
    {"dad", "daddy", "mum", "mom", "mummy", "mommy", "nanna", "nana", "nan", "grandma", "granny", "grandmother",
     "grandad", "grandpa", "granddad", "grandfather", "papa", "mama"}
)

# Voiceprint tiers (voice_identity.VoiceIdentityResult.tier). Not persisted (only written to audit logs).
OWNER_HIGH_TIER = "owner_high"
OWNER_MAYBE_TIER = "owner_maybe"
FAMILY_TIER = "family"
KNOWN_VOICE_TIERS = frozenset({OWNER_HIGH_TIER, OWNER_MAYBE_TIER, FAMILY_TIER})

_BOGUS_IDS: frozenset[str] = frozenset(
    {"", "none", "null", "unknown", "other", "stranger", "guest", "empty", "empty string", "n/a", "unsure"}
)
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_NAME_RE = re.compile(r"^[a-z][a-z' -]*[a-z]$|^[a-z]$")


class HouseholdRosterError(RuntimeError):
    """The household roster is missing, malformed, or not allowed in this mode."""


@dataclass(frozen=True)
class ChildVoiceTiebreak:
    """Acoustic brightness tie-break between two children whose voiceprints score close together.

    When the top two voiceprint matches are exactly `person_ids`, within `max_score_gap`, and the runner-up clears the
    family threshold, a median spectral rolloff >= `rolloff_split_hz` prefers `bright_person_id`, else the other one.
    """

    person_ids: tuple[str, str]
    max_score_gap: float
    rolloff_split_hz: float
    bright_person_id: str

    @property
    def dark_person_id(self) -> str:
        a, b = self.person_ids
        return b if a == self.bright_person_id else a


@dataclass(frozen=True)
class Roster:
    members: dict[str, dict[str, Any]]  # person_id -> member, in file order
    child_voice_tiebreak: ChildVoiceTiebreak | None
    path: Path
    source: str  # "env" | "data_dir" | "example"
    is_example: bool = False  # the document says `"example": true` (the bundled fictional roster, or a copy of it)
    extra_wake_words: tuple[str, ...] = ()  # household-specific STT mishearings of "Beni" that also wake it


def default_data_dir() -> Path:
    """The runtime's default data dir (same as `DroidConfig.data_dir`)."""
    return Path(__file__).resolve().parents[2] / "data"


def resolve_roster_path(env: Mapping[str, str] | None = None, data_dir: Path | None = None) -> tuple[Path, str]:
    """Return `(path, source)` for the roster to load; `source` is "env", "data_dir" or "example"."""
    env = os.environ if env is None else env
    explicit = str(env.get(ROSTER_ENV, "") or "").strip()
    if explicit:
        return Path(explicit).expanduser(), "env"
    if data_dir is None:
        env_dir = str(env.get("BENI_DATA_DIR", "") or "").strip()
        data_dir = Path(env_dir).expanduser() if env_dir else default_data_dir()
    candidate = Path(data_dir) / ROSTER_FILENAME
    if candidate.is_file():
        return candidate, "data_dir"
    return EXAMPLE_ROSTER_PATH, "example"


# Apostrophe look-alikes, the same set `utterance.normalize_utterance` straightens.
_APOSTROPHES = "\u2018\u2019\u201a\u201b\u02bc\u02bb\u02b9\u2032\u2035`\u00b4\uff07"
_STRAIGHTEN = str.maketrans({c: "'" for c in _APOSTROPHES})
# Every Unicode dash (the Unicode 16 Dash property) plus the minus signs. A literal, so importing stays cheap.
_DASHES = (
    "-֊־᐀᠆‐‑‒–—―⁻₋−⸗⸚⸺⸻⹀⹝〜〰゠︱︲﹘﹣－\U00010d6e\U00010ead\u2053"
)
_DASH_CLASS = "[" + re.escape(_DASHES) + "]"
_SEP_RUN = re.compile(
    # The lookahead checks the run holds an apostrophe or dash; the run itself is one greedy class, so a long run
    # that never reaches a letter fails in linear time (two stars around a required char backtrack quadratically).
    r"(?<=\w)(?=[\s'" + re.escape(_DASHES) + r"]*['" + re.escape(_DASHES) + r"])[\s'" + re.escape(_DASHES) + r"]+(?=\w)"
)


def _straighten(raw: Any) -> str:
    """Lowercase, apostrophe look-alikes straightened, runs of whitespace collapsed. Nothing else changes."""
    return re.sub(r"\s+", " ", str(raw or "").translate(_STRAIGHTEN).strip().lower())


def _variant_key(raw: Any) -> str:
    """`_straighten`, plus any dash between two letters as an ASCII hyphen ("jean\u2013luc" -> "jean-luc"). A dash
    before or after a name stays, so a decorated plain name ("-kit") never resolves."""
    # A run of spaces, apostrophes and dashes between two letters, holding at least one apostrophe or dash, is one
    # separator: an apostrophe if the run has one ("o '-brien", "d '' arcy"), else a hyphen ("mary \u2013 jane").
    return _SEP_RUN.sub(lambda m: "'" if "'" in m.group(0) else "-", _straighten(raw))


def normalize_name(raw: Any) -> str:
    """Canonical form of a roster name: `_straighten`, then hyphens as spaces ("Mary-Jane" -> "mary jane",
    "D\u2019Arcy" -> "d'arcy")."""
    return re.sub(r"\s+", " ", re.sub(_DASH_CLASS, " ", _straighten(raw))).strip()


def spelling_variants(name: str) -> tuple[str, ...]:
    """How a transcript may spell a roster name that has separators: a space (from a hyphen) as space, hyphen or
    nothing; an apostrophe as apostrophe, space or nothing ("d'arcy" -> "d'arcy", "d arcy", "darcy"). A name without
    separators has only itself, so plain names resolve exactly as before."""
    tokens = re.split(r"([ '])", normalize_name(name))
    out = [""]
    for t in tokens:
        opts = {" ": (" ", "-", ""), "'": ("'", "' ", " ", "-", "")}.get(t, (t,))
        out = [o + x for o in out for x in opts]
    return tuple(dict.fromkeys(out))


def name_alternation(words: Any) -> str:
    """Regex alternation of names that matches each name however a transcript spells its separators: a space or
    hyphen may be any run of spaces/hyphens or none, an apostrophe may be any look-alike, a space or none."""
    apos = r"[\s'" + re.escape(_APOSTROPHES + _DASHES) + r"]*"  # any run of apostrophes, dashes and spaces
    gap = r"[\s" + re.escape(_DASHES) + r"]*"  # where the name has a space or hyphen: any run of spaces/dashes
    out = []
    # Longest first, so "anne marie" is not cut short at "anne".
    for w in sorted(words, key=lambda w: -len(normalize_name(w))):
        parts = [re.escape(p).replace("'", apos) for p in normalize_name(w).split(" ")]
        out.append(gap.join(parts))
    return "|".join(out)


def _words(values: Any, *, field: str, pid: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)):
        raise HouseholdRosterError(f"{pid}: {field} must be a list of names")
    out: list[str] = []
    for v in values:
        s = normalize_name(v)
        if not _NAME_RE.match(s):
            raise HouseholdRosterError(f"{pid}: bad {field} entry {v!r}")
        if s not in out:
            out.append(s)
    return tuple(out)


def _float(raw: Any, *, field: str, pid: str, lo: float, hi: float) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise HouseholdRosterError(f"{pid}: {field} must be a number") from None
    if not math.isfinite(v) or not lo <= v <= hi:
        raise HouseholdRosterError(f"{pid}: {field}={v} outside {lo}..{hi}")
    return v


def _parse_member(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise HouseholdRosterError("each roster member must be an object")
    pid = str(raw.get("person_id") or "").strip().lower()
    if not _ID_RE.match(pid) or pid in _BOGUS_IDS:
        raise HouseholdRosterError(f"bad person_id {raw.get('person_id')!r}")
    role = str(raw.get("role") or "").strip()
    if role not in ROLES:
        raise HouseholdRosterError(f"{pid}: role must be one of {ROLES}")
    age_group = str(raw.get("age_group") or "").strip().lower()
    if age_group not in AGE_GROUPS:
        raise HouseholdRosterError(f"{pid}: age_group must be one of {AGE_GROUPS}")
    if (role == "family_child") != (age_group == "child"):
        raise HouseholdRosterError(f"{pid}: role {role} does not match age_group {age_group}")
    default_group = {"owner": "owner", "family_adult": "adults", "family_child": "children"}[role]
    group = str(raw.get("family_group") or default_group).strip().lower()
    group = _LEGACY_FAMILY_GROUPS.get(group, group)
    display = str(raw.get("display_name") or pid.title()).strip()
    height = _float(raw.get("height_m"), field="height_m", pid=pid, lo=0.3, hi=2.5)
    ref_height = raw.get("reference_height_m")
    aliases = _words(raw.get("aliases"), field="aliases", pid=pid)
    if pid not in aliases:
        aliases = (pid, *aliases)
    names = tuple(a for a in aliases if a not in GENERIC_KIN_TERMS)
    vocative = _words(raw.get("vocative_names"), field="vocative_names", pid=pid) if "vocative_names" in raw else names
    search = _words(raw.get("search_names"), field="search_names", pid=pid) if "search_names" in raw else names
    speed = str(raw.get("preferred_speed") or ("soft" if age_group == "child" else "standard")).strip().lower()
    return {
        "person_id": pid,
        "display_name": display,
        "full_name": str(raw.get("full_name") or "").strip(),
        "role": role,
        "family_group": group,
        "age_group": age_group,
        "gender": str(raw.get("gender") or "unknown").strip().lower(),
        "height_m": height,
        "reference_height_m": (
            height if ref_height is None else _float(ref_height, field="reference_height_m", pid=pid, lo=0.1, hi=3.0)
        ),
        "preferred_speed": speed,
        "aliases": aliases,
        "vocative_names": vocative,
        "search_names": search,
        "affinity": _float(raw.get("affinity", 0.85), field="affinity", pid=pid, lo=0.0, hi=1.0),
        "stunt_policy": str(raw.get("stunt_policy") or ("safe_clearance" if age_group == "child" else "full")).strip(),
        "notes": str(raw.get("notes") or "").strip(),
        "description": str(raw.get("description") or "").strip(),
    }


def _parse_tiebreak(raw: Any, members: dict[str, dict[str, Any]]) -> ChildVoiceTiebreak | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise HouseholdRosterError("child_voice_tiebreak must be an object")
    ids = tuple(str(p or "").strip().lower() for p in (raw.get("person_ids") or ()))
    if len(ids) != 2 or ids[0] == ids[1] or any(members.get(p, {}).get("age_group") != "child" for p in ids):
        raise HouseholdRosterError("child_voice_tiebreak.person_ids must name two different children of the roster")
    bright = str(raw.get("bright_person_id") or "").strip().lower()
    if bright not in ids:
        raise HouseholdRosterError("child_voice_tiebreak.bright_person_id must be one of its person_ids")
    return ChildVoiceTiebreak(
        person_ids=(ids[0], ids[1]),
        max_score_gap=_float(raw.get("max_score_gap"), field="max_score_gap", pid="child_voice_tiebreak", lo=0.0, hi=1.0),
        rolloff_split_hz=_float(
            raw.get("rolloff_split_hz"), field="rolloff_split_hz", pid="child_voice_tiebreak", lo=1.0, hi=8000.0
        ),
        bright_person_id=bright,
    )


def parse_roster(doc: Any, *, path: Path, source: str) -> Roster:
    """Validate a roster document. Exactly one owner (an adult); ids and names unique across members."""
    if not isinstance(doc, dict) or not isinstance(doc.get("members"), list) or not doc["members"]:
        raise HouseholdRosterError(f"{path}: roster needs a non-empty 'members' list")
    members: dict[str, dict[str, Any]] = {}
    owner_of: dict[str, str] = {}
    for raw in doc["members"]:
        m = _parse_member(raw)
        pid = m["person_id"]
        if pid in members:
            raise HouseholdRosterError(f"{path}: duplicate person_id {pid!r}")
        for name in m["aliases"]:
            if name in owner_of or (name in members and name != pid):
                raise HouseholdRosterError(f"{path}: name {name!r} belongs to two members")
            owner_of[name] = pid
        members[pid] = m
    owners = [pid for pid, m in members.items() if m["role"] == "owner"]
    if len(owners) != 1:
        raise HouseholdRosterError(f"{path}: roster needs exactly one member with role 'owner' (found {len(owners)})")
    wake = _words(doc.get("extra_wake_words"), field="extra_wake_words", pid="roster")
    clash = [w for w in wake if w in owner_of]
    if clash:
        raise HouseholdRosterError(f"{path}: extra_wake_words {clash} are also household names")
    return Roster(
        members,
        _parse_tiebreak(doc.get("child_voice_tiebreak"), members),
        path,
        source,
        doc.get("example") is True,
        wake,
    )


def load_roster(path: Path, *, source: str = "env") -> Roster:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HouseholdRosterError(f"household roster {path} does not exist (check {ROSTER_ENV})") from None
    except (OSError, ValueError) as exc:
        raise HouseholdRosterError(f"cannot read household roster {path}: {exc}") from None
    return parse_roster(doc, path=Path(path), source=source)


def require_roster_for_mode(*, simulator_only: bool, source: str | None = None, is_example: bool | None = None) -> None:
    """Fail closed: the live (physical robot) runtime never runs on the bundled fictional example roster, whether it
    was picked as the last-resort fallback or pointed at / copied unedited (its document says `"example": true`)."""
    src = ROSTER_SOURCE if source is None else source
    example = ROSTER_IS_EXAMPLE if is_example is None else is_example
    if (src == "example" or example) and not simulator_only:
        raise HouseholdRosterError(
            f"no household roster: set {ROSTER_ENV} to your household.json (or put {ROSTER_FILENAME} in the data "
            f"dir). The bundled example roster ({EXAMPLE_ROSTER_PATH.name}) is for the simulator only (--offline)."
        )


_path, _source = resolve_roster_path()
ROSTER: Roster = load_roster(_path, source=_source)
ROSTER_PATH: Path = ROSTER.path
ROSTER_SOURCE: str = ROSTER.source
ROSTER_IS_EXAMPLE: bool = ROSTER.is_example
# Extra words that wake Beni (roster `extra_wake_words`): mishearings of "Beni" particular to this household's STT.
EXTRA_WAKE_WORDS: tuple[str, ...] = ROSTER.extra_wake_words

HOUSEHOLD_MEMBERS: dict[str, dict[str, Any]] = ROSTER.members
PERSON_IDS: tuple[str, ...] = tuple(HOUSEHOLD_MEMBERS)
CANONICAL_PERSON_IDS: frozenset[str] = frozenset(PERSON_IDS)
OWNER_ID: str = next(pid for pid, m in HOUSEHOLD_MEMBERS.items() if m["role"] == "owner")
ADULT_PERSON_IDS: tuple[str, ...] = tuple(pid for pid, m in HOUSEHOLD_MEMBERS.items() if m["age_group"] == "adult")
CHILD_PERSON_IDS: tuple[str, ...] = tuple(pid for pid, m in HOUSEHOLD_MEMBERS.items() if m["age_group"] == "child")
CHILD_VOICE_TIEBREAK: ChildVoiceTiebreak | None = ROSTER.child_voice_tiebreak

_ALIAS_MAP: dict[str, str] = {alias: pid for pid, m in HOUSEHOLD_MEMBERS.items() for alias in m["aliases"]}
# Separator spellings of names that have separators ("mary jane" also as "mary-jane", "maryjane").
_ALIAS_VARIANTS: dict[str, str] = {v: pid for alias, pid in _ALIAS_MAP.items() for v in spelling_variants(alias)}
# Every word that names (or is an alias of) a household member: ids, names, nicknames, kinship aliases.
ALL_NAMES: frozenset[str] = frozenset(_ALIAS_MAP)
# Names that, used as a vocative ("Hey <name>, stop!"), address that PERSON rather than Beni (roster order).
VOCATIVE_NAMES: tuple[str, ...] = tuple(dict.fromkeys(n for m in HOUSEHOLD_MEMBERS.values() for n in m["vocative_names"]))
# Names recognized in named searches ("go find <name>", "where is <name>"), mapped to their person id.
SEARCH_NAMES: dict[str, str] = {n: pid for pid, m in HOUSEHOLD_MEMBERS.items() for n in m["search_names"]}
_SEARCH_VARIANTS: dict[str, str] = {v: pid for n, pid in SEARCH_NAMES.items() for v in spelling_variants(n)}


_NEVER = "(?!)"  # an alternation of no names must match nothing, not the empty string


def _alternation(words: Any) -> str:
    return name_alternation(words) or _NEVER


# Any household name as a whole word, e.g. for redaction or mention detection.
NAME_RE = re.compile(r"\b(?:" + _alternation(sorted(ALL_NAMES, key=lambda w: (-len(w), w))) + r")\b", re.IGNORECASE)
# Capturing alternation of the named-search names (for building search regexes).
SEARCH_NAME_PATTERN = "(" + _alternation(SEARCH_NAMES) + ")"


def person_id_choices(sep: str = "|") -> str:
    """Roster ids for prompt enums, e.g. `"sam|rose|pat|kit|milo"`."""
    return sep.join(PERSON_IDS)


def display_name(pid: str) -> str:
    m = HOUSEHOLD_MEMBERS.get(pid)
    return str(m["display_name"]) if m else pid.title()


def canonical_person_id(raw: str | None) -> str | None:
    """Resolve raw VLM/voice person identifier to a canonical roster ID, or None if invalid/bogus."""
    s = re.sub(r"\s+", " ", str(raw or "").strip().lower())
    if not s or s in _BOGUS_IDS:
        return None
    if s in CANONICAL_PERSON_IDS:
        return s
    if s in _ALIAS_MAP:
        return _ALIAS_MAP[s]
    if _variant_key(s) in _ALIAS_VARIANTS:  # a separator name spelled another way ("D\u2019Arcy", "maryjane")
        return _ALIAS_VARIANTS[_variant_key(s)]
    compact = s.replace(" ", "")
    if compact in CANONICAL_PERSON_IDS:
        return compact
    return None


def search_person_id(name: str) -> str | None:
    """Person id for a name heard in a named search ("go find <name>"), or None."""
    s = _variant_key(name)
    return SEARCH_NAMES.get(s) or _SEARCH_VARIANTS.get(s)


def speaker_role(pid: str) -> str:
    """Voice-identity `speaker_role` for a roster member (non-members count as household adults)."""
    m = HOUSEHOLD_MEMBERS.get(pid)
    return str(m["role"]) if m else "family_adult"


def family_group(pid: str) -> str:
    m = HOUSEHOLD_MEMBERS.get(pid)
    return str(m["family_group"]) if m else "adults"


def is_child_group(group: str) -> bool:
    """True for the children's family_group (current or legacy spelling)."""
    g = str(group or "").strip().lower()
    return _LEGACY_FAMILY_GROUPS.get(g, g) == "children"


# Before the roster split the owner tiers were named after the owner's person id ("<owner_id>_high"/"_maybe"); audit
# logs written then (e.g. `utterance_log.jsonl`) still carry them.
_LEGACY_VOICE_TIERS = {f"{OWNER_ID}_high": OWNER_HIGH_TIER, f"{OWNER_ID}_maybe": OWNER_MAYBE_TIER}


def normalize_voice_tier(tier: str) -> str:
    """A voice tier read back from disk, with the pre-split owner tier names mapped to the current ones."""
    t = str(tier or "").strip().lower()
    return _LEGACY_VOICE_TIERS.get(t, t)


def synthetic_voice_identity(pid: str) -> dict[str, Any]:
    """A voice-identity dict for a known member (resumed quests, simulator hooks, targeted searches)."""
    return {
        "identity": pid,
        "tier": OWNER_HIGH_TIER if pid == OWNER_ID else FAMILY_TIER,
        "speaker_id": pid,
        "speaker_name": pid.title(),
        "speaker_role": speaker_role(pid),
        "family_group": family_group(pid),
    }
