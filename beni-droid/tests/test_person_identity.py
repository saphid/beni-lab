"""Tests for Cross-Modal Voice <-> Video Person Identity Binding (`person_identity.py`)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from beni_droid.app import DroidRuntime
from beni_droid.config import DroidConfig
from beni_droid.npc_brain import NpcDirector
from beni_droid.person_identity import (
    PersonIdentityBinder,
    extract_torso_signature,
    torso_similarity,
)
from beni_droid.world_model import RoomWorldModel


def _make_scene_jpeg(people_rects: list[tuple[tuple[float, float, float, float], tuple[int, int, int]]]) -> bytes:
    """Create a synthetic 320x240 JPEG with colored rectangular person torsos at normalized [cx, cy, w, h]."""
    img = Image.new("RGB", (320, 240), (35, 38, 44))
    draw = ImageDraw.Draw(img)
    for (cx, cy, bw, bh), color in people_rects:
        x0 = int((cx - bw / 2) * 320)
        y0 = int((cy - bh / 2) * 240)
        x1 = int((cx + bw / 2) * 320)
        y1 = int((cy + bh / 2) * 240)
        draw.rectangle([x0, y0, x1, y1], fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def test_torso_signature_distinguishes_outfits() -> None:
    """Orange shirt vs teal shirt torso signatures should separate cleanly while same shirt matches high."""
    jpg_orange_1 = _make_scene_jpeg([((0.5, 0.5, 0.30, 0.60), (235, 110, 20))])
    jpg_orange_2 = _make_scene_jpeg([((0.25, 0.52, 0.28, 0.58), (225, 105, 25))])
    jpg_teal = _make_scene_jpeg([((0.75, 0.50, 0.30, 0.60), (20, 140, 155))])

    s_o1 = extract_torso_signature(jpg_orange_1, [0.5, 0.5, 0.30, 0.60])
    s_o2 = extract_torso_signature(jpg_orange_2, [0.25, 0.52, 0.28, 0.58])
    s_t = extract_torso_signature(jpg_teal, [0.75, 0.50, 0.30, 0.60])

    assert s_o1 is not None and s_o2 is not None and s_t is not None
    assert torso_similarity(s_o1, s_o2) >= 0.94
    assert torso_similarity(s_o1, s_t) < 0.72


def test_voice_to_video_bind_and_silent_visual_reid(tmp_path: Path) -> None:
    """Binding Rose (teal) and Milo (orange) via voice+video enables silent video re-ID on new target_ids."""
    import time

    t0 = time.time() - 5.0
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0)
    binder = PersonIdentityBinder(tmp_path)
    wm = RoomWorldModel(cfg, person_binder=binder)
    npc = NpcDirector(tmp_path)
    try:
        # Two people in the room: Rose (left, adult woman, teal) and Milo (right, toddler boy, orange)
        frame = _make_scene_jpeg(
            [
                ((0.25, 0.50, 0.26, 0.64), (20, 145, 160)),
                ((0.75, 0.55, 0.22, 0.45), (240, 115, 20)),
            ]
        )
        wm.people = [
            {
                "person_id": "person_1",
                "target_id": 10,
                "label": "Person 1",
                "appearance": "woman in teal top sitting on couch",
                "age_group": "adult",
                "bbox": [0.25, 0.50, 0.26, 0.64],
                "bearing_x": -0.50,
                "approx_dist_m": 1.8,
                "facing_beni": True,
                "looking_at_beni": True,
                "mouth_speaking": False,
                "gesture": "none",
                "last_seen_ts": t0,
            },
            {
                "person_id": "person_2",
                "target_id": 11,
                "label": "Person 2",
                "appearance": "toddler boy in orange shirt",
                "age_group": "child",
                "bbox": [0.75, 0.55, 0.22, 0.45],
                "bearing_x": 0.50,
                "approx_dist_m": 1.3,
                "facing_beni": True,
                "looking_at_beni": True,
                "mouth_speaking": False,
                "gesture": "none",
                "last_seen_ts": t0,
            },
        ]

        # 1. Milo speaks -> must bind to target 11 (toddler boy in orange), NOT the adult woman!
        m_bind = binder.bind_voice_to_video(
            voice_identity={"speaker_id": "milo", "speaker_name": "Milo", "speaker_role": "family_child", "tier": "family"},
            world_people=wm.people,
            current_jpeg=frame,
            npc_director=npc,
            world_model=wm,
            now=t0 + 1.0,
        )
        assert m_bind is not None
        assert m_bind["person_id"] == "milo"
        assert m_bind["target_id"] == 11

        # 2. Rose speaks -> must bind to target 10 (woman in teal), NOT Milo!
        l_bind = binder.bind_voice_to_video(
            voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "speaker_role": "family_adult", "tier": "family"},
            world_people=wm.people,
            current_jpeg=frame,
            npc_director=npc,
            world_model=wm,
            now=t0 + 2.0,
        )
        assert l_bind is not None
        assert l_bind["person_id"] == "rose"
        assert l_bind["target_id"] == 10

        # Both profiles now have reference portraits & build a valid VLM contact sheet!
        assert binder.get_portrait_path("rose") is not None
        sheet = binder.build_reference_contact_sheet()
        assert sheet is not None and len(sheet) > 500

        # 3. Later, a brand-new silent onboard target_id=99 appears wearing Milo's orange shirt -> visual_reid matches Milo!
        wm.people = []
        frame_later = _make_scene_jpeg([((0.42, 0.55, 0.24, 0.46), (236, 112, 22))])
        wm.sync_onboard_targets(
            [{"id": 99, "label": "person", "cx": 0.42, "cy": 0.55, "w": 0.24, "h": 0.46, "distance_m": 1.4}],
            jpeg_bytes=frame_later,
            npc_director=npc,
        )
        assert len(wm.people) == 1
        assert wm.people[0]["person_id"] == "milo"
        assert wm.people[0]["display_name"] == "Milo"
        assert wm.people[0]["match_source"] == "visual_reid"
        # NPC spatial blackboard was passively updated with Milo's new sighting!
        where_m = npc.blackboard.where_is("milo")
        assert where_m is not None and where_m["display_name"] == "Milo"
    finally:
        npc.close()


def test_vlm_reconcile_unique_demographics_and_one_to_one(tmp_path: Path) -> None:
    """VLM 'man in dark hoodie' auto-resolves to unique adult male Sam; one-to-one assignment prevents duplicates."""
    binder = PersonIdentityBinder(tmp_path)
    people = [
        {
            "person_id": "person_1",
            "matched_person_id": "",
            "match_confidence": 0.0,
            "age_group": "adult",
            "appearance": "adult man in dark hoodie on couch",
            "bbox": [0.3, 0.5, 0.25, 0.55],
            "bearing_x": -0.4,
            "approx_dist_m": 2.0,
        },
        {
            "person_id": "person_2",
            "matched_person_id": "rose",
            "match_confidence": 0.86,
            "age_group": "adult",
            "appearance": "woman in grey sweater",
            "bbox": [0.7, 0.5, 0.24, 0.55],
            "bearing_x": 0.4,
            "approx_dist_m": 1.9,
        },
    ]
    binder.reconcile_vlm_people(people)
    assert people[0]["person_id"] == "sam"
    assert people[0]["match_source"] == "vlm_household_unique"
    assert people[1]["person_id"] == "rose"
    assert people[1]["match_source"] == "vlm_identity"


@pytest.mark.asyncio
async def test_runtime_binds_ambient_voice_to_video_and_supports_manual_bind(tmp_path: Path) -> None:
    """Ambient household voice turn automatically binds voice -> video and records video_match on the turn."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, wake_word_enabled=True)
    rt = DroidRuntime(cfg)
    try:
        jpg = _make_scene_jpeg([((0.50, 0.50, 0.28, 0.60), (35, 130, 180))])
        fake_tg = SimpleNamespace(target_id=5, label="person", cx=0.50, cy=0.50, width=0.28, height=0.60, distance_m=1.5)
        rt.link = SimpleNamespace(
            connected=True,
            is_physical=True,
            direct_ucp_plaintext=False,
            client=SimpleNamespace(telemetry=SimpleNamespace(targets=[fake_tg], robot_state=0, charging=False)),
            get_latest_jpeg=lambda: jpg,
            telemetry_summary=lambda: {"connected": True, "targets": []},
            status=lambda: {"connected": True, "physical": True},
            shutdown=lambda: asyncio.sleep(0),
        )
        rt.executor.link = rt.link
        rt.executor.start_social_orient = lambda **_kw: False  # type: ignore[method-assign]

        res = await rt.process_text_command(
            "Oh look at him",
            source="robot_mic",
            enforce_wake_word=True,
            utterance_ms=800,
            voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "speaker_role": "family_adult", "tier": "family"},
        )
        assert res["ignored"] is True
        assert res["turn"]["video_match"] is not None
        assert res["turn"]["video_match"]["person_id"] == "rose"
        assert res["turn"]["video_match"]["target_id"] == 5

        # Manual bind updates another person cleanly
        mb = rt.person_binder.manual_bind("sam", world_people=rt.world_model.people, jpeg_bytes=jpg, target_id=5)
        assert mb["ok"] is True and mb["person_id"] == "sam" and mb["saved_portrait"] is True
    finally:
        await rt.shutdown()
