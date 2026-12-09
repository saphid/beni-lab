"""Pure scan-tag -> room name mapping (zero heavy ML/OpenCV dependencies)."""

from __future__ import annotations


def infer_room_from_scan_tag(tag: str, x_m: float = 0.0, y_m: float = 0.0) -> str:
    """Infer a canonical room name from a recorded capture tag."""
    low = str(tag or "").lower()
    if "dining" in low or "nook" in low:
        return "dining nook"
    if "kitchen" in low and "archway" not in low:
        return "kitchen"
    if "bath" in low:
        return "main bathroom"
    if "to_bed2" in low or "corridor" in low:
        return "bedroom corridor"
    if "bed2" in low or "bedroom_2" in low or "bedroom2" in low:
        return "bedroom 2"
    if "bed1" in low or "bedroom_1" in low or "bedroom1" in low or "bedroom" in low:
        return "bedroom 1"
    if "hallway_tiles" in low or "entry" in low or "foyer" in low:
        return "front entry"
    if "hall" in low:
        return "main hallway"
    return "living room"
