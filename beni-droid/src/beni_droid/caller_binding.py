"""Bind a voice command to ONE identified caller (come-here and follow-me share it).

Moved verbatim from `DroidExecutor._come_here`: never fall back to "the biggest detection". If the speaker match failed or
is ambiguous (or, without a speaker locator, more than one person is visible) the caller is not bound and the command
refuses. Callers then look the bound target id up again (`_target_by_id`) and refuse when it is gone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CallerBinding:
    target_id: int | None
    identity: str | None  # who the caller is (speaker match person id / voice id), lower case, None if unknown
    why_not: str  # "" when bound
    match: Any = None  # the SpeakerMatch, when a locator ran

    @property
    def bound(self) -> bool:
        return self.target_id is not None and not self.why_not

    def candidate(self) -> dict[str, Any]:
        """The speaker-match candidate dict for the bound target ({} when none)."""
        for c in list(getattr(self.match, "candidates", None) or []):
            if isinstance(c, dict) and c.get("target_id") == self.target_id:
                return c
        return {}


async def bind_caller(ex: Any, *, spk_id: str, transcript_default: str, allow_turn: bool = True) -> CallerBinding:
    """Identify the caller among visible people (`ex` is the DroidExecutor). With `allow_turn` (come-here) the locator may
    scan-turn to find them and Beni turns toward them; without it (follow-me, whose gates must pass before any motion or
    posture change) nothing moves: only people already in view can be bound."""
    # Bind to ONE identified caller. Never fall back to "the biggest detection": if the speaker match failed or is
    # ambiguous (or, without a locator, more than one person is visible) Beni stays put and says so.
    preferred_id: int | None = None
    identity = spk_id or None
    why_not = ""
    match: Any = None
    if ex.speaker_locator is not None:
        match = await ex.speaker_locator.locate_speaker(
            ex.link,
            utterance_ms=ex._last_utterance_ms,
            transcript=ex._last_transcript or transcript_default,
            voice_identity=ex._last_voice_identity,
            turn_step_fn=ex._drive_turn if allow_turn else None,
        )
        await ex._emit_event({"type": "speaker_identified", "speaker": match.to_dict()})
        if ex.world_model is not None:
            await ex._emit_event({"type": "world_updated", "world": ex.world_model.snapshot()})
        if not match.found or match.target_id is None:
            why_not = f"caller not identified ({match.reason or 'no speaker match'})"
        elif match.ambiguous:
            why_not = f"caller ambiguous ({match.reason or 'several candidates'})"
        else:
            preferred_id = match.target_id
            identity = (match.person_id or match.voice_speaker_id or identity or "").strip().lower() or None
            if allow_turn and abs(match.bearing_x) > 0.25:
                await ex._drive_turn(-match.bearing_x * 36.0)
    else:
        people = [tg for tg in ex._live_targets() if str(getattr(tg, "label", "")).lower() == "person"]
        if len(people) == 1:
            preferred_id = getattr(people[0], "target_id", None)
        else:
            why_not = "nobody visible" if not people else f"{len(people)} people visible and no speaker match"
    return CallerBinding(preferred_id, identity, why_not, match)
