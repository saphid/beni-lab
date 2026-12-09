"""Household roster: loaded from JSON (never hardcoded), derived sets, legacy values, and the live fail-closed rule."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from beni_droid import household
from beni_droid.household import (
    EXAMPLE_ROSTER_PATH,
    ROSTER_ENV,
    HouseholdRosterError,
    load_roster,
    require_roster_for_mode,
    resolve_roster_path,
)

# A roster in the full on-disk format the live service uses (every optional field present), with fictional people.
REAL_FORMAT_ROSTER = {
    "schema": "beni-household/1",
    "members": [
        {"person_id": "ana", "display_name": "Ana", "full_name": "Ana Sample", "role": "owner", "family_group": "owner",
         "age_group": "adult", "gender": "female", "height_m": 1.7, "reference_height_m": 1.68, "preferred_speed": "standard",
         "aliases": ["ana", "annie", "mum"], "vocative_names": ["ana"], "search_names": ["ana"], "affinity": 0.95,
         "stunt_policy": "full", "notes": "Owner.", "description": "Adult female owner (mum)"},
        {"person_id": "ben", "display_name": "Ben", "full_name": "Ben Sample", "role": "family_adult",
         "family_group": "adults", "age_group": "adult", "gender": "male", "height_m": 1.82, "preferred_speed": "standard",
         "aliases": ["ben", "benjamin", "dad"], "vocative_names": ["ben", "benjamin"], "search_names": ["ben"],
         "affinity": 0.88, "stunt_policy": "full", "notes": "Partner.", "description": "Adult male partner (dad)"},
        {"person_id": "cat", "display_name": "Cat", "role": "family_child", "family_group": "boys", "age_group": "child",
         "gender": "female", "height_m": 1.1, "reference_height_m": 1.08, "preferred_speed": "soft",
         "aliases": ["cat", "cathy"], "vocative_names": ["cat", "cathy"], "search_names": ["cat", "cathy"],
         "affinity": 0.88, "stunt_policy": "safe_clearance", "notes": "Child.", "description": "Young girl"},
        {"person_id": "dot", "display_name": "Dot", "role": "family_child", "family_group": "children",
         "age_group": "child", "gender": "female", "height_m": 0.95, "preferred_speed": "soft",
         "aliases": ["dot", "dottie"], "vocative_names": ["dot", "dottie"], "search_names": ["dot"],
         "affinity": 0.88, "stunt_policy": "safe_clearance", "notes": "Younger child.", "description": "Toddler girl"},
    ],
    "child_voice_tiebreak": {"person_ids": ["cat", "dot"], "max_score_gap": 0.1, "rolloff_split_hz": 3300.0,
                             "bright_person_id": "dot"},
}

_DERIVED_PROBE = """
import json
from beni_droid import household as h
print(json.dumps({
    "source": h.ROSTER_SOURCE, "owner": h.OWNER_ID, "ids": list(h.PERSON_IDS), "adults": list(h.ADULT_PERSON_IDS),
    "children": list(h.CHILD_PERSON_IDS), "all_names": sorted(h.ALL_NAMES), "vocative": list(h.VOCATIVE_NAMES),
    "search": h.SEARCH_NAMES, "groups": {p: h.family_group(p) for p in h.PERSON_IDS},
    "ref_heights": {p: m["reference_height_m"] for p, m in h.HOUSEHOLD_MEMBERS.items()},
    "choices": h.person_id_choices(), "alias": {a: h.canonical_person_id(a) for a in ("annie", "Dad", "cathy", "x")},
    "tiebreak": None if h.CHILD_VOICE_TIEBREAK is None else [list(h.CHILD_VOICE_TIEBREAK.person_ids),
        h.CHILD_VOICE_TIEBREAK.max_score_gap, h.CHILD_VOICE_TIEBREAK.rolloff_split_hz,
        h.CHILD_VOICE_TIEBREAK.bright_person_id, h.CHILD_VOICE_TIEBREAK.dark_person_id],
}))
"""


def _probe(env_updates: dict[str, str], *, drop: tuple[str, ...] = ()) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_updates)
    out = subprocess.run([sys.executable, "-c", _DERIVED_PROBE], check=False, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_real_format_roster_file_reproduces_the_derived_sets(tmp_path: Path) -> None:
    roster = tmp_path / "household.json"
    roster.write_text(json.dumps(REAL_FORMAT_ROSTER), encoding="utf-8")
    d = _probe({ROSTER_ENV: str(roster)})
    assert d["source"] == "env"
    assert d["owner"] == "ana"
    assert d["ids"] == ["ana", "ben", "cat", "dot"]
    assert d["adults"] == ["ana", "ben"]
    assert d["children"] == ["cat", "dot"]  # roster order (the flip clearance check walks them in this order)
    assert d["all_names"] == sorted({"ana", "annie", "mum", "ben", "benjamin", "dad", "cat", "cathy", "dot", "dottie"})
    assert d["vocative"] == ["ana", "ben", "benjamin", "cat", "cathy", "dot", "dottie"]  # explicit lists win
    assert d["search"] == {"ana": "ana", "ben": "ben", "cat": "cat", "cathy": "cat", "dot": "dot"}
    assert d["groups"] == {"ana": "owner", "ben": "adults", "cat": "children", "dot": "children"}  # legacy "boys" read
    assert d["ref_heights"] == {"ana": 1.68, "ben": 1.82, "cat": 1.08, "dot": 0.95}  # default: height_m
    assert d["choices"] == "ana|ben|cat|dot"
    assert d["alias"] == {"annie": "ana", "Dad": "ben", "cathy": "cat", "x": None}
    assert d["tiebreak"] == [["cat", "dot"], 0.1, 3300.0, "dot", "cat"]


def test_data_dir_roster_is_used_and_example_is_the_last_resort(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_roster_path(env={}, data_dir=empty) == (EXAMPLE_ROSTER_PATH, "example")
    (empty / "household.json").write_text(json.dumps(REAL_FORMAT_ROSTER), encoding="utf-8")
    assert resolve_roster_path(env={}, data_dir=empty) == (empty / "household.json", "data_dir")
    assert resolve_roster_path(env={"BENI_DATA_DIR": str(empty)}) == (empty / "household.json", "data_dir")
    assert resolve_roster_path(env={ROSTER_ENV: "/nowhere/h.json"}, data_dir=empty) == (Path("/nowhere/h.json"), "env")
    d = _probe({"BENI_DATA_DIR": str(empty)}, drop=(ROSTER_ENV,))
    assert d["source"] == "data_dir" and d["owner"] == "ana"


def test_live_mode_without_a_roster_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(HouseholdRosterError, match=ROSTER_ENV):
        require_roster_for_mode(simulator_only=False, source="example")
    require_roster_for_mode(simulator_only=True, source="example")  # simulator/offline: the example is fine
    require_roster_for_mode(simulator_only=False, source="env", is_example=False)
    require_roster_for_mode(simulator_only=False, source="data_dir", is_example=False)
    # The example pointed at by BENI_HOUSEHOLD_FILE, or copied unedited into the data dir, is still the example.
    for src in ("env", "data_dir"):
        with pytest.raises(HouseholdRosterError, match=ROSTER_ENV):
            require_roster_for_mode(simulator_only=False, source=src, is_example=True)

    # The service itself: a live runtime on the fallback example refuses to construct, before anything starts.
    from beni_droid.app import DroidRuntime
    from beni_droid.config import DroidConfig

    monkeypatch.setattr(household, "ROSTER_SOURCE", "example")
    with pytest.raises(HouseholdRosterError, match=ROSTER_ENV):
        DroidRuntime(DroidConfig(data_dir=tmp_path, skip_startup_warmup=True))

    # And end to end in a fresh interpreter: no BENI_HOUSEHOLD_FILE and an empty data dir.
    empty = tmp_path / "empty"
    empty.mkdir()
    probe = (
        "from pathlib import Path\nfrom beni_droid import household as h\nassert h.ROSTER_SOURCE == 'example'\n"
        "from beni_droid.app import DroidRuntime\nfrom beni_droid.config import DroidConfig\n"
        f"DroidRuntime(DroidConfig(data_dir=Path({str(empty)!r}), skip_startup_warmup=True))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != ROSTER_ENV}
    env["BENI_DATA_DIR"] = str(empty)
    out = subprocess.run([sys.executable, "-c", probe], check=False, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode != 0
    assert "HouseholdRosterError" in out.stderr and ROSTER_ENV in out.stderr


@pytest.mark.parametrize(
    "mutate, why",
    [
        (lambda d: d["members"][1].update(role="owner"), "exactly one"),
        (lambda d: d["members"][1]["aliases"].append("annie"), "two members"),
        (lambda d: d["members"][2].update(age_group="adult"), "does not match"),
        (lambda d: d["members"][0].update(height_m="tall"), "height_m"),
        (lambda d: d["child_voice_tiebreak"].update(person_ids=["ana", "dot"]), "two different children"),
        (lambda d: d.update(members=[]), "non-empty"),
    ],
)
def test_malformed_rosters_are_refused(tmp_path: Path, mutate, why: str) -> None:
    doc = json.loads(json.dumps(REAL_FORMAT_ROSTER))
    mutate(doc)
    p = tmp_path / "household.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HouseholdRosterError, match=why):
        load_roster(p)
    with pytest.raises(HouseholdRosterError, match="does not exist"):
        load_roster(tmp_path / "missing.json")


def test_tests_run_on_the_fictional_example_roster() -> None:
    # conftest points tests at an unmarked copy of the bundled example: same people, not flagged as the example.
    assert household.ROSTER_SOURCE == "env" and household.ROSTER_IS_EXAMPLE is False
    example = household.load_roster(EXAMPLE_ROSTER_PATH, source="env")
    assert household.HOUSEHOLD_MEMBERS == example.members
    assert household.OWNER_ID == "sam"
    assert household.ADULT_PERSON_IDS == ("sam", "rose", "pat")
    assert household.CHILD_PERSON_IDS == ("kit", "milo")
    assert household.synthetic_voice_identity("milo") == {
        "identity": "milo", "tier": "family", "speaker_id": "milo", "speaker_name": "Milo",
        "speaker_role": "family_child", "family_group": "children",
    }
    assert household.synthetic_voice_identity("sam")["tier"] == household.OWNER_HIGH_TIER == "owner_high"


def test_legacy_persisted_values_still_read(tmp_path: Path) -> None:
    from beni_droid.voice_identity import owner_centroid_path

    # Owner tiers in old audit logs were named after the owner's id; family groups used "boys".
    assert household.normalize_voice_tier(f"{household.OWNER_ID}_high") == "owner_high"
    assert household.normalize_voice_tier(f"{household.OWNER_ID}_maybe".upper()) == "owner_maybe"
    assert household.normalize_voice_tier("family") == "family"
    assert household.is_child_group("boys") and household.is_child_group("children") and not household.is_child_group("adults")
    # The owner's voice centroid keeps loading from its pre-split file name until the new one exists.
    assert owner_centroid_path(tmp_path) == tmp_path / "owner_voice_centroid.npy"
    legacy = tmp_path / f"{household.OWNER_ID}_voice_centroid.npy"
    np.save(legacy, np.ones(4, dtype=np.float32))
    assert owner_centroid_path(tmp_path) == legacy
    np.save(tmp_path / "owner_voice_centroid.npy", np.ones(4, dtype=np.float32))
    assert owner_centroid_path(tmp_path) == tmp_path / "owner_voice_centroid.npy"


def _two_child_verifier(tmp_path: Path, tiebreak):
    from beni_droid.voice_identity import OwnerVoiceVerifier

    root = tmp_path / "gallery_root"
    basis = np.eye(8, dtype=np.float32)
    doc = {"speakers": {}}
    for i, sid in enumerate(("kit", "milo")):
        (root / "gallery" / sid).mkdir(parents=True)
        np.save(root / "gallery" / sid / "wespeaker_centroid.npy", basis[i])
        doc["speakers"][sid] = {"id": sid, "display_name": sid.title(), "role": "son"}
    (root / "profiles.json").write_text(json.dumps(doc), encoding="utf-8")
    emb = 0.60 * basis[0] + 0.55 * basis[1]
    emb[7] = np.sqrt(1.0 - float(np.dot(emb, emb)))
    return OwnerVoiceVerifier(household_gallery_dir=root, family_embedder=lambda _x, _sr: emb, child_voice_tiebreak=tiebreak)


def test_child_voice_tiebreak_is_roster_driven(tmp_path: Path) -> None:
    sr = 16_000
    rng = np.random.default_rng(7)
    bright = (rng.standard_normal(sr) * 0.3).astype(np.float32)  # white noise: rolloff ~6.8 kHz
    t = np.arange(sr, dtype=np.float32) / sr
    dark = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)  # rolloff ~220 Hz
    tb = household.CHILD_VOICE_TIEBREAK
    assert tb is not None and set(tb.person_ids) == {"kit", "milo"} and tb.bright_person_id == "milo"

    v = _two_child_verifier(tmp_path / "a", tb)
    assert v._match_household(bright, sr)[0]["id"] == "milo"  # close scores + bright voice: the younger child
    assert v._match_household(dark, sr)[0]["id"] == "kit"
    # No tie-break configured: the raw voiceprint ranking stands.
    v_none = _two_child_verifier(tmp_path / "b", None)
    assert v_none._match_household(bright, sr)[0]["id"] == "kit"


def test_home_room_signatures_come_from_the_data_dir(tmp_path: Path) -> None:
    from beni_droid.config import DroidConfig
    from beni_droid.world_model import ROOM_SIGNATURES_FILENAME, RoomWorldModel

    wm = RoomWorldModel(DroidConfig(data_dir=tmp_path, skip_startup_warmup=True), scans_root=tmp_path / "no_scans")
    wm.rooms["r1"] = {"name": "living room"}
    assert wm._home_room_signatures_hint() == ""  # no file: no house description in any prompt
    (tmp_path / ROOM_SIGNATURES_FILENAME).write_text("- living room: grey sofa, wall TV\n", encoding="utf-8")
    hint = wm._home_room_signatures_hint()
    assert hint.endswith("- living room: grey sofa, wall TV") and "room_type" in hint


def test_legacy_owner_greet_style_name_still_plays_owner_greet():
    """The owner-greet beep used to be named `<owner id>_greet`; old clients sending it get the same sound."""
    from beni_droid.droid_voice import StarWarsDroidSynth
    from beni_droid.household import OWNER_ID

    synth = StarWarsDroidSynth()
    legacy = synth.synthesize(f"{OWNER_ID}_greet", seed=7)
    current = synth.synthesize("owner_greet", seed=7)
    assert legacy.style == current.style == "owner_greet"


def test_bundled_example_is_marked_and_a_real_format_roster_is_not(tmp_path: Path) -> None:
    assert household.load_roster(EXAMPLE_ROSTER_PATH, source="env").is_example is True
    real = tmp_path / "household.json"
    real.write_text(json.dumps(REAL_FORMAT_ROSTER), encoding="utf-8")
    assert household.load_roster(real, source="env").is_example is False


def _members(*names_per_member: tuple[str, ...]) -> dict:
    roles = ["owner", "family_adult", "family_child"]
    return {
        "members": [
            {"person_id": pid, "role": roles[min(i, 2)], "age_group": "child" if i >= 2 else "adult",
             "height_m": 1.7 if i < 2 else 1.1, "aliases": list(aliases)}
            for i, (pid, *aliases) in enumerate(names_per_member)
        ]
    }


def test_names_match_whatever_separators_the_transcript_uses(tmp_path: Path) -> None:
    """A hyphenated or apostrophe name in the roster must still veto "Hey <name>, ..." and resolve in searches."""
    path = tmp_path / "household.json"
    path.write_text(json.dumps(_members(("ana",), ("ben",), ("mj", "Mary-Jane"), ("da", "D'Arcy"))), encoding="utf-8")
    code = (
        "from beni_droid.addressee_detector import _HUMAN_VOCATIVE_START_RE as S, _HUMAN_VOCATIVE_END_RE as E, "
        "_clean_utterance as c\n"
        "from beni_droid.household import canonical_person_id as cp, search_person_id as sp\n"
        "for t in ('Hey Mary-Jane, stop!', 'Mary Jane, come here', 'come here, mary-jane', "
        "'D\u2019Arcy, come here', 'darcy come here', 'Hey D Arcy, stop', 'Hey D\u02bcArcy, come here', "
        "'D\u02bbArcy, sit down', 'Hey D\u02b9Arcy, jump', 'Hey Maryjane, stop!'):\n"
        "    assert S.search(c(t)) or E.search(c(t)), t\n"
        "assert cp('Mary Jane') == cp('mary-jane') == 'mj' and cp('D\u2019Arcy') == 'da'\n"
        "assert sp('mary jane') == 'mj' and sp('d arcy') == 'da' and sp('darcy') == 'da' and sp('maryjane') == 'mj'\n"
        "assert cp('darcy') == 'da' and cp('D\u02bcArcy') == 'da' and cp('maryjane') == 'mj'\n"
        "assert cp('k i t') is None and cp(\"ana'\") is None and cp('-ana') is None and cp('ana-') is None\n"
        "from beni_droid.brain import _match_reflex\n"
        "assert _match_reflex('go find darcy').actions[0].args == {'person': 'da'}\n"
        "print('ok')\n"
    )
    env = {**os.environ, ROSTER_ENV: str(path)}
    out = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_roster_without_search_names_never_hijacks_go_to_or_find(tmp_path: Path) -> None:
    """Only kinship-word aliases leave no searchable names; "go to the kitchen" must stay a go_to."""
    path = tmp_path / "household.json"
    path.write_text(json.dumps(_members(("dad",), ("mum",))), encoding="utf-8")
    code = (
        "import re\n"
        "from beni_droid.household import SEARCH_NAMES, SEARCH_NAME_PATTERN as P\n"
        "assert not SEARCH_NAMES\n"
        "for t in ('go to the kitchen', 'find the ball', 'where is the remote', 'go find '):\n"
        "    assert not re.search(r'\\b(?:go\\s+)?(?:find|go\\s+to)\\s+' + P + r'\\b', t), t\n"
        "    assert not re.search(r'\\bwhere\\s+is\\s+' + P + r'\\b', t), t\n"
        "print('ok')\n"
    )
    env = {**os.environ, ROSTER_ENV: str(path)}
    out = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_named_search_prefers_the_longer_name(tmp_path: Path) -> None:
    """"go find Anne-Marie" must find Anne-Marie, not the member called Anne; joined spellings still veto."""
    path = tmp_path / "household.json"
    path.write_text(json.dumps(_members(("ana",), ("anne",), ("am", "Anne-Marie"), ("ob", "O'Brien"))),
                    encoding="utf-8")
    code = (
        "from beni_droid.brain import _match_reflex as m\n"
        "from beni_droid.addressee_detector import _HUMAN_VOCATIVE_START_RE as S, _HUMAN_VOCATIVE_END_RE as E, "
        "_clean_utterance as c\n"
        "from beni_droid.household import canonical_person_id as cp, search_person_id as sp\n"
        "for t in ('go find Anne-Marie', 'go find anne marie', 'where is Annemarie'):\n"
        "    assert m(t).actions[0].args == {'person': 'am'}, (t, m(t).actions[0].args)\n"
        "assert m('go find anne').actions[0].args == {'person': 'anne'}\n"
        "for t in ('OBrien, come here', \"O' Brien, come here\", 'O-Brien, come here', 'Annemarie, come here', "
        "\"O 'Brien, come here\", \"O ' Brien, come here\", 'O \u02bcBrien, come here', \"come here, O 'Brien\"):\n"
        "    assert S.search(c(t)) or E.search(c(t)), t\n"
        "for t in (\"O 'Brien\", \"o ' brien\", 'o \u2019 brien', 'O \u02bcBrien'):\n"
        "    assert cp(t) == 'ob' and sp(t) == 'ob', t\n"
        "for t in ():\n"
        "    assert S.search(c(t)), t\n"
        "assert cp('o-brien') == 'ob' and cp('obrien') == 'ob' and cp('anne – marie') == 'am'\n"
        "print('ok')\n"
    )
    env = {**os.environ, ROSTER_ENV: str(path)}
    out = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_extra_wake_words_come_from_the_roster(tmp_path: Path) -> None:
    """Household-specific mishearings of "Beni" live in the roster, not the code; they may not be household names."""
    assert household.EXTRA_WAKE_WORDS == ("beanie",)
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({**_members(("ana",), ("ben",)), "extra_wake_words": ["Beanz", "beeny"]}), encoding="utf-8")
    assert household.load_roster(ok, source="env").extra_wake_words == ("beanz", "beeny")
    clash = tmp_path / "clash.json"
    clash.write_text(json.dumps({**_members(("ana",), ("ben",)), "extra_wake_words": ["ben"]}), encoding="utf-8")
    with pytest.raises(HouseholdRosterError, match="extra_wake_words"):
        household.load_roster(clash, source="env")
