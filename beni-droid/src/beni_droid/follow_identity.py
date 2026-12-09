"""Independent VISUAL identity evidence for follow-me (binding and every reacquisition).

A follow may bind to (or, after a loss, resume on) a visible target only with evidence, obtained WITHOUT the voice
match, that this target is the authorized adult: who it is (`person_id`) and that it looks like an adult
(`age_group`, judged from the image, never copied from the household profile). Voice-derived fields never count:
the speaker locator's attribution, its solo-candidate bonus, and the profile fields `person_identity` writes into a
candidate after a voice match (`_apply_identity_to_person_dict` copies the profile age into it) are all ignored here.

Backends today:
  * simulator: a SIMULATOR-ONLY injected identity (`DroidExecutor.set_sim_visual_identity`, from the
    `/api/action` `sim_visual_identity` hook, which is refused off the simulator). It is read only while the link is
    positively the simulator, so it can never apply on the physical robot.
  * physical robot: NONE. nebi's detections carry no identity (`known_identity` is never set); the VLM speaker
    analysis is off by default (`allow_cloud_vlm_fallback` False, no custom analyzer), and when on, the reference
    portraits it compares against are auto-captured from voice binds, so its face match is not voice-independent
    either. With no evidence, follow refuses to start and ends on any reacquisition.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

EVIDENCE_MAX_AGE_S = 0.5  # as fresh as the target observation MotionCore accepts for the follow exemption
NO_PHYSICAL_EVIDENCE = ("no voice-independent visual identity on this robot (nebi reports no identity; the VLM face "
                        "match is off and its portraits come from voice binds)")


@dataclass(frozen=True)
class VisualIdentityEvidence:
    target_id: Any
    person_id: str
    age_group: str  # judged from the image: "adult" | "child" | "unknown"
    source: str
    observed_at: float = math.nan  # time.monotonic() of THIS identity observation (NaN = undated: never re-arms a follow)


def _positively_simulator(link: Any) -> bool:
    return getattr(link, "simulator", None) is not None and getattr(link, "is_physical", True) is False


def visual_identity_evidence(ex: Any, target_id: Any) -> tuple[VisualIdentityEvidence | None, float, str]:
    """(evidence, its age in seconds, why none) for the live target `target_id`.

    The age is that of the identity OBSERVATION itself (the simulator: when it was injected, while the target was in
    view), never that of the latest target list: a cached identity must not look fresh just because detections are."""
    if target_id is None:
        return None, math.inf, "no target"
    if not _positively_simulator(getattr(ex, "link", None)):
        return None, math.inf, NO_PHYSICAL_EVIDENCE
    inj = (getattr(ex, "_sim_visual_identity", None) or {}).get(target_id)
    if not isinstance(inj, dict):
        return None, math.inf, "no simulated visual identity for this target"
    if ex._target_by_id(target_id) is None:
        return None, math.inf, "target not in view"
    try:
        observed_at = float(inj.get("observed_at"))
    except (TypeError, ValueError):
        observed_at = math.nan
    if not math.isfinite(observed_at):
        return None, math.inf, "simulated visual identity observation is undated"
    age = time.monotonic() - observed_at
    ev = VisualIdentityEvidence(target_id, str(inj.get("person_id") or "").strip().lower(),
                                str(inj.get("age_group") or "unknown").strip().lower(), "sim", observed_at)
    return ev, age if math.isfinite(age) and age >= 0.0 else math.inf, ""


def evidence_problem(ev: VisualIdentityEvidence | None, age_s: Any, *, target_id: Any, identity: str | None,
                     max_age_s: float = EVIDENCE_MAX_AGE_S) -> str:
    """Why `ev` does not show that `target_id` is the authorized adult `identity` ("" = it does)."""
    if ev is None:
        return "no visual identity evidence"
    if ev.target_id != target_id:
        return f"visual evidence is for target {ev.target_id!r}, not {target_id!r}"
    want = str(identity or "").strip().lower()
    if not want or ev.person_id != want:
        return f"the visible person is not recognized as {want or 'the caller'!r} ({ev.person_id or 'unrecognized'!r})"
    if ev.age_group != "adult":
        return f"the visible person is not visually confirmed adult ({ev.age_group!r})"
    try:
        age = float(age_s)
    except (TypeError, ValueError):
        return "visual evidence age unknown"
    if not math.isfinite(age) or age < 0.0 or age > max_age_s:
        return f"visual evidence stale ({age:.2f} s)"
    return ""
