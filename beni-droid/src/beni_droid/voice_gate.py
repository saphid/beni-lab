"""The fail-closed voice-motion gate: ONE rule that makes every negated or stop-bearing turn non-moving.

Rule: if the normalized words of a turn hold ANY stop/cancel/negation token or phrase of the shared vocabulary
(`utterance.STOP_WORDS` / `STOP_PHRASES`, matched on whole words after `utterance.normalize_utterance`), the only
actions that may dispatch are the ones in `VOICE_GATE_ALLOWED` (stop, estop, stop_follow, stop_patrol and the
motion-free beep/volume/eyes). Every other action (stunts, turns, drives, come here, go to, follow, posture,
height, look, emote wiggle, face_speaker, ...) is dropped and logged as a safety refusal. A turn the gate marks is
never escalated to the secondary (System-2) planner and never triggers ambient or addressed speaker orientation.

Where it runs (each layer alone is enough; the others are defense in depth):
  * `brain.DroidBrain.plan` (so the plan, its reply and "do that again" never hold a refused action),
  * `app.DroidRuntime.process_text_command`, the voice/text turn chokepoint, right after the planner returns and
    before System-2 escalation, ambient orientation, auto-face and dispatch,
  * `actions.DroidExecutor.execute_plan` (by the plan's transcript: every plan any source dispatches),
  * `actions.DroidExecutor.start_social_orient` (by its transcript).

The planner's clause logic (`brain._negated_stunts`) still decides nicer replies, but safety never depends on it.

ACCEPTED COST (deliberate, around small children refusing is the safe failure; the user can rephrase): mixed
commands such as "sit down, no jump", "turn left, not right", "follow me, don't lose me", "go to the end of the
hall" or "stay close" do nothing physical. False positives only ever refuse motion or stop it.
"""

from __future__ import annotations

import logging
from typing import Any

from beni_droid.utterance import has_stop_intent

logger = logging.getLogger(__name__)

# Motion-stopping commands, strongest first. A gated plan that holds any of them keeps ONLY the strongest, so the
# executor takes its unconditional preempting path (a stop mixed with a beep would otherwise queue like a task).
STOP_COMMANDS: tuple[str, ...] = ("estop", "stop_follow", "stop", "stop_patrol")
# Commands that never start motion: the stops above plus sound and eye light. An allowlist, so a new command is
# refused on a negated turn until someone adds it here.
VOICE_GATE_ALLOWED: frozenset[str] = frozenset(STOP_COMMANDS) | frozenset({"beep", "volume", "eyes"})
REFUSAL_REASON = "negation_refusal"


def negation_present(*texts: object) -> bool:
    """Any stop/cancel/negation word or phrase (shared vocabulary, whole normalized words) in any of `texts`."""
    return any(has_stop_intent(t) for t in texts if t)


def gate_actions(actions: list[Any]) -> tuple[list[Any], list[Any]]:
    """(kept, dropped) for a gated turn: only `VOICE_GATE_ALLOWED` commands survive (`dropped` = the refused
    motion-starting ones), and a stop collapses the kept list to the single strongest stop command."""
    kept = [a for a in actions if getattr(a, "cmd", None) in VOICE_GATE_ALLOWED]
    dropped = [a for a in actions if getattr(a, "cmd", None) not in VOICE_GATE_ALLOWED]
    for cmd in STOP_COMMANDS:
        stop = next((a for a in kept if a.cmd == cmd), None)
        if stop is not None:
            return [stop], dropped
    return kept, dropped


def apply_voice_gate(plan: Any, *texts: object, where: str = "") -> Any:
    """Gate `plan` in place (and return it) when its transcript or any of `texts` carries a stop/negation token.

    Marks the plan `voice_gated` (never escalated, never orients). A plan whose every action is dropped becomes an
    ignored plan with `ignore_reason="negation_refusal"` (it keeps `addressed`, so the runtime still plays its
    motion-free "no" chirp). Idempotent."""
    if not negation_present(getattr(plan, "transcript", ""), *texts):
        return plan
    plan.voice_gated = True
    if getattr(plan, "ignored", False):
        plan.actions = []
        return plan
    actions = list(getattr(plan, "actions", None) or [])
    kept, dropped = gate_actions(actions)
    if not dropped:
        plan.actions = kept  # a stop mixed with chirps keeps only the stop (unconditional preempting path)
        return plan
    plan.gate_dropped = [*getattr(plan, "gate_dropped", []), *(a.cmd for a in dropped)]
    logger.warning("Voice gate%s: safety refusal of %s on a stop/negation turn %r (kept %s)",
                   f" [{where}]" if where else "", [a.cmd for a in dropped], getattr(plan, "transcript", ""),
                   [a.cmd for a in kept])
    plan.actions = kept
    if not kept:
        plan.ignored = True
        plan.ignore_reason = REFUSAL_REASON
    return plan
