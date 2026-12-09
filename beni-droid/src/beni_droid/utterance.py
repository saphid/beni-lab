"""Spoken-command text: ONE normalization and ONE stop/cancel/negation vocabulary for every voice tier.

`brain.DroidBrain.plan` normalizes every transcript once (`normalize_utterance`) before any tier runs (stop path,
wake word, speaker identity, reflex, LLM), and `follow_auth` uses the same functions, so "Don’t follow me" (curly
apostrophe), "DON'T follow me" and "dont follow me" are the same words everywhere.

`STOP_WORDS` / `STOP_PHRASES` are the one vocabulary of stop, cancel and negation intent. It decides:
  * follow cancellation (`follow_cancel`: any follow word with any of them, recognized before every other check),
  * follow authorization (`follow_auth.explicit_follow_request`: any of them refuses),
  * negated stunts (`brain._negated_stunts`: any of them in the stunt's clause, ending the clause before it or
    opening the clause after it),
  * the reflex tier's negation guard (`brain._match_reflex`: an utterance with any of them never plans a motion
    reflex other than stop/cancel/patrol-pause),
  * the fail-closed voice-motion gate (`voice_gate.apply_voice_gate`: a turn with any of them dispatches no
    motion-starting action from any planner, is never escalated to System-2 and never orients toward a speaker).
Adding a word here changes all of them at once. False positives only ever refuse motion or stop it.
"""

from __future__ import annotations

import re
import unicodedata

# Apostrophe look-alikes (curly, modifier letters, primes, backtick, acute, fullwidth) -> "'".
_APOSTROPHES = "‘’‚‛ʼʻʹ′‵`´＇"
# Double-quote look-alikes -> '"' (then dropped as punctuation).
_QUOTES = "“”„‟«»″‶「」＂"
_TRANSLATE = str.maketrans({**{c: "'" for c in _APOSTROPHES}, **{c: '"' for c in _QUOTES},
                            "…": ".", "¡": " ", "¿": " ", "–": ",", "—": ",", "―": ","})
_CLAUSE_PUNCT = ".,;:!?"
# ASR splits of contractions: "don t", "do n't", "can t" -> "don't", "can't".
_NT_STEMS = "do|does|did|is|are|was|were|ca|wo|could|would|should|must|have|has|had|ai|sha|need"
_SPLIT_NT_RE = re.compile(rf"\b({_NT_STEMS})\s+n't\b")
_BARE_T_RE = re.compile(
    r"\b(don|doesn|didn|isn|aren|wasn|weren|can|won|couldn|wouldn|shouldn|mustn|haven|hasn|hadn|ain|shan|needn)\s+t\b")


def normalize_utterance(text: object) -> str:
    """Lowercase, NFKC, ASCII apostrophes/quotes, punctuation canonicalized, whitespace collapsed.

    Keeps ONLY clause punctuation (`.,;:!?`, so clauses and questions stay visible) and apostrophes inside words;
    every other symbol (quotes, brackets, emoji, a hyphen that is not inside a word, ...) becomes a space. A hyphen
    inside a word ("turn-around", "long-jump") is kept, as main's command matching saw it. A decimal point between digits
    ("2.5 meters") is kept; "%" reads "percent". Idempotent."""
    t = unicodedata.normalize("NFKC", str(text or "")).translate(_TRANSLATE).lower()
    t = t.replace("%", " percent ")
    t = re.sub(r"[^\w\s'.,;:!?-]|_", " ", t)
    t = re.sub(r"(?<=\w)-+(?=\w)", "-", t)  # a word-internal hyphen run is one hyphen ("turn--around")
    t = re.sub(r"(?<!\w)-|-(?!\w)", " ", t)  # any other hyphen is a space
    t = re.sub(r"(?<!\w)'+|'+(?!\w)", " ", t)  # quote marks, not apostrophes inside a word
    t = _SPLIT_NT_RE.sub(r"\1n't", t)  # "ca n't" -> "can't", "wo n't" -> "won't", "do n't" -> "don't"
    t = _BARE_T_RE.sub(r"\1't", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r" ([.,;:!?])", r"\1", t)  # clause marks glue to the word before ...
    t = re.sub(r"([,;:!?]|(?<!\d)\.|\.(?!\d))(?=[^\s.,;:!?])", r"\1 ", t)  # ... and a space follows (not "2.5")
    return t.strip().lstrip(_CLAUSE_PUNCT + " ")


def clean_utterance(text: object) -> str:
    """`normalize_utterance` with the clause punctuation dropped too: lowercase words separated by single spaces."""
    t = normalize_utterance(text)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)|[,;:!?]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def utterance_clauses(text: object) -> list[str]:
    """The cleaned clauses of an utterance, split at `.,;:!?` (empty clauses dropped)."""
    norm = normalize_utterance(text)
    return [c for c in (clean_utterance(seg) for seg in re.split(r"(?<!\d)\.|\.(?!\d)|[,;:!?]", norm)) if c]


# ---------------------------------------------------------------------------- the stop/cancel/negation vocabulary

STOP_WORDS: frozenset[str] = frozenset({
    # stop / cancel
    "stop", "stopped", "stopping", "stops", "cancel", "cancelled", "canceled", "cancelling", "halt", "halted",
    "freeze", "frozen", "quit", "quitting", "abort", "enough", "end", "unfollow", "nevermind", "wait", "stay",
    "estop", "skip", "avoid", "without", "pause", "paused", "whoa", "woah",
    # negation
    "no", "not", "never", "nope", "nah", "nothing", "don't", "dont", "donot", "doesn't", "doesnt", "didn't", "didnt",
    "won't", "wont",
    "can't", "cant", "cannot", "shouldn't", "shouldnt", "mustn't", "mustnt", "isn't", "isnt", "aren't", "arent",
    "wasn't", "wasnt", "weren't", "werent", "couldn't", "couldnt", "wouldn't", "wouldnt", "haven't", "havent",
    "hasn't", "hasnt", "hadn't", "hadnt", "ain't", "aint", "shan't", "needn't", "neednt",
})
STOP_PHRASES: tuple[tuple[str, ...], ...] = (
    ("do", "not"), ("never", "mind"), ("no", "more"), ("hold", "on"), ("hold", "up"), ("knock", "it", "off"),
    ("cut", "it", "out"), ("that's", "enough"), ("e", "stop"),
)


def stop_positions(tokens: list[str]) -> set[int]:
    """Indices of the tokens that carry stop/cancel/negation intent (every token of a matched phrase)."""
    # A hyphenated token counts when any part does ("e-stop", "don't-jump", "stop-stop").
    out = {i for i, tok in enumerate(tokens) if tok in STOP_WORDS or ("-" in tok and any(p in STOP_WORDS for p in tok.split("-")))}
    for phrase in STOP_PHRASES:
        n = len(phrase)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i : i + n]) == phrase:
                out.update(range(i, i + n))
    return out


def stop_tokens(text: object) -> list[str]:
    """The words stop/negation matching reads: `clean_utterance`, with hyphen parts as words and the ASR contraction
    splits that hyphens hid rejoined ("knock-it-off" -> knock it off, "do-n't" -> don't). Command matching keeps the
    hyphenated tokens (as main did); only stop detection splits them, so a false positive only ever refuses or stops."""
    t = clean_utterance(text).replace("-", " ")
    t = _BARE_T_RE.sub(r"\1't", _SPLIT_NT_RE.sub(r"\1n't", t))
    return re.sub(r"\s+", " ", t).strip().split()


def has_stop_intent(text: object) -> bool:
    """Any stop, cancel or negation word or phrase anywhere in the utterance."""
    return bool(stop_positions(stop_tokens(text)))


FOLLOW_WORD_RE = re.compile(r"\b(follow|follows|following|followed|unfollow)\b")


def follow_cancel(text: object) -> bool:
    """Follow cancellation: any follow word together with any stop/cancel/negation word ("stop following me",
    "Don’t follow me", "freeze following me, jump", "cancel follow")."""
    c = clean_utterance(text)
    return bool(FOLLOW_WORD_RE.search(c)) and has_stop_intent(c)
