#!/usr/bin/env python3
"""
BeniDock v18 r3 — eFuse Stage-1 "Dumb Safe Base" (88.0 x 60.0 mm, 2-layer)
PCB generator, RS-274X/Excellon exporter and independent Gerber re-verifier.

r2/r3 changes (Astra R1-R3 4/10 HOLD + Fable oracle consult, reconciled 2026-11-28):
  - Q_REV (CJQ13P04, -40 V P-FET, gate divider 100k/100k) blocks a reversed/centre-negative brick so U1.IN never
    goes negative, even with a live robot holding OUT (TI abs max IN >= max(-15 V, VOUT - 21 V)).
  - Two independent belly-interlock channels: channel A (Q_UVN NPN + Q_UVP 150 V PNP) feeds the UVLO divider only
    while BELLY_OK is high (structurally fail-dead); channel B (Q_BELLY/Q_EN_SHUNT veto) is unchanged. 10k series
    resistors on both BELLY_OK gate/base drives.
  - OVLO 20.0k/(2.70k||3.00k) taken straight off VBUS_15V (no Schottky VF term); bottom legs split.
  - U1 IN/OUT 0.30 mm necks flare at 45 deg into top rings + bottom spreaders (10 + 10 thermal vias); C_IN, C_OUT,
    D_OUT on the flares with direct GND vias; dVdt/ILM/OVLO/UVLO parts in the pockets beside U1; GND planes on both
    layers (small pads relieved, via-dropped).
  - U1 mask expansion 0.04 mm (>= 0.12 mm webs), full 0.60 x 0.25 mm paste on signal pins, explicit G01 in every
    Gerber, verifier re-checks paste count/position and mask webs from disk.
  - VPAD_SNS reaches the expansion header only through 10k (R_VPAD_ISO).
Electrical claims are in verify_electrical_math_v18(); anything labelled *_estimate is not a guarantee.
"""

from __future__ import annotations
import csv
import heapq
import itertools
import json
import math
import os
import re
import zipfile
from dataclasses import dataclass, field
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PCB_DIR = os.path.join(ROOT, "pcb")
RENDER_DIR = os.path.join(ROOT, "renders")
os.makedirs(PCB_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------- Minimal 5x7 Stroke Vector Font (Legible Silkscreen Text, >=0.15 mm stroke) --------
FONT_5X7: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "0": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0)),((0,0),(1,1))],
    "1": [((0.5,0),(0.5,1)),((0.2,0.8),(0.5,1)),((0.2,0),(0.8,0))],
    "2": [((0,0.8),(0.2,1)),((0.2,1),(0.8,1)),((0.8,1),(1,0.8)),((1,0.8),(1,0.6)),((1,0.6),(0,0)),((0,0),(1,0))],
    "3": [((0,1),(1,1)),((1,1),(1,0)),((1,0),(0,0)),((0.2,0.5),(1,0.5))],
    "4": [((0,1),(0,0.4)),((0,0.4),(1,0.4)),((0.8,1),(0.8,0))],
    "5": [((1,1),(0,1)),((0,1),(0,0.5)),((0,0.5),(0.8,0.5)),((0.8,0.5),(1,0.3)),((1,0.3),(1,0.1)),((1,0.1),(0.8,0)),((0.8,0),(0,0))],
    "6": [((1,1),(0,1)),((0,1),(0,0)),((0,0),(1,0)),((1,0),(1,0.5)),((1,0.5),(0,0.5))],
    "7": [((0,1),(1,1)),((1,1),(0.3,0))],
    "8": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0)),((0,0.5),(1,0.5))],
    "9": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0.5)),((0,0.5),(1,0.5))],
    "A": [((0,0),(0.5,1)),((0.5,1),(1,0)),((0.2,0.4),(0.8,0.4))],
    "B": [((0,0),(0,1)),((0,1),(0.8,1)),((0.8,1),(1,0.75)),((1,0.75),(0.8,0.5)),((0,0.5),(0.8,0.5)),((0.8,0.5),(1,0.25)),((1,0.25),(0.8,0)),((0.8,0),(0,0))],
    "C": [((1,1),(0,1)),((0,1),(0,0)),((0,0),(1,0))],
    "D": [((0,0),(0,1)),((0,1),(0.7,1)),((0.7,1),(1,0.7)),((1,0.7),(1,0.3)),((1,0.3),(0.7,0)),((0.7,0),(0,0))],
    "E": [((1,1),(0,1)),((0,1),(0,0)),((0,0),(1,0)),((0,0.5),(0.8,0.5))],
    "F": [((1,1),(0,1)),((0,1),(0,0)),((0,0.5),(0.8,0.5))],
    "G": [((1,1),(0,1)),((0,1),(0,0)),((0,0),(1,0)),((1,0),(1,0.5)),((1,0.5),(0.5,0.5))],
    "H": [((0,0),(0,1)),((1,0),(1,1)),((0,0.5),(1,0.5))],
    "I": [((0.2,1),(0.8,1)),((0.5,1),(0.5,0)),((0.2,0),(0.8,0))],
    "J": [((0.2,1),(1,1)),((0.8,1),(0.8,0.2)),((0.8,0.2),(0.5,0)),((0.5,0),(0,0.2))],
    "K": [((0,0),(0,1)),((1,1),(0,0.5)),((0,0.5),(1,0))],
    "L": [((0,1),(0,0)),((0,0),(1,0))],
    "M": [((0,0),(0,1)),((0,1),(0.5,0.4)),((0.5,0.4),(1,1)),((1,1),(1,0))],
    "N": [((0,0),(0,1)),((0,1),(1,0)),((1,0),(1,1))],
    "O": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0))],
    "P": [((0,0),(0,1)),((0,1),(1,1)),((1,1),(1,0.5)),((1,0.5),(0,0.5))],
    "Q": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0)),((0.6,0.4),(1.0,0.0))],
    "R": [((0,0),(0,1)),((0,1),(1,1)),((1,1),(1,0.5)),((1,0.5),(0,0.5)),((0.4,0.5),(1,0))],
    "S": [((1,1),(0,1)),((0,1),(0,0.5)),((0,0.5),(1,0.5)),((1,0.5),(1,0)),((1,0),(0,0))],
    "T": [((0,1),(1,1)),((0.5,1),(0.5,0))],
    "U": [((0,1),(0,0)),((0,0),(1,0)),((1,0),(1,1))],
    "V": [((0,1),(0.5,0)),((0.5,0),(1,1))],
    "W": [((0,1),(0.2,0)),((0.2,0),(0.5,0.5)),((0.5,0.5),(0.8,0)),((0.8,0),(1,1))],
    "X": [((0,1),(1,0)),((0,0),(1,1))],
    "Y": [((0,1),(0.5,0.5)),((1,1),(0.5,0.5)),((0.5,0.5),(0.5,0))],
    "Z": [((0,1),(1,1)),((1,1),(0,0)),((0,0),(1,0))],
    "+": [((0.5,0.2),(0.5,0.8)),((0.2,0.5),(0.8,0.5))],
    "-": [((0.15,0.5),(0.85,0.5))],
    "_": [((0,0),(1,0))],
    ".": [((0.45,0),(0.55,0))],
    "/": [((0,0),(1,1))],
    ":": [((0.45,0.7),(0.55,0.7)),((0.45,0.3),(0.55,0.3))],
    "=": [((0.15,0.65),(0.85,0.65)),((0.15,0.35),(0.85,0.35))],
}


assert all(0.0 <= v <= 1.0 for segs_ in FONT_5X7.values() for pt in segs_ for xy_ in pt for v in xy_), \
    "every glyph stroke must stay inside its unit box (silk letter spacing is computed from the box)"


def text_strokes(text: str, x: float, y: float, h: float = 0.90, w: float = 0.58, spacing: float = 0.22) -> list[tuple[float, float, float, float]]:
    out = []
    cx = x
    for ch in text.upper():
        segs = FONT_5X7.get(ch, [])
        for (ax, ay), (bx, by) in segs:
            out.append((cx + ax * w, y + ay * h, cx + bx * w, y + by * h))
        cx += w + spacing
    return out


# ---------------- Data Structures -------------------------------------------------------------------
@dataclass
class Pad:
    ref: str
    pin: str
    x: float
    y: float
    w: float
    h: float
    shape: str          # "rect" | "circle"
    layer: str          # "top" | "both"
    drill: float = 0.0
    slot_dx: float = 0.0
    slot_dy: float = 0.0
    net: str = ""
    plated: bool = True
    is_fiducial: bool = False
    is_subpad: bool = False       # True for secondary L-pad rect on RPW0010A corners (skip duplicate routing!)
    paste_scale: float = 1.0      # -1.0 -> TI RPW0010A exact TWO split 0.28x1.06 mm paste apertures @ dy=±0.61 mm
    paste_exact: bool = False     # True -> paste aperture == copper pad (TI RPW0010A signal pins 0.60 x 0.25 mm)
    mask_exp: float | None = None # Per-pad solder-mask expansion override (U1: 0.04 mm <= TI 0.05 mm max)


@dataclass
class Component:
    ref: str
    value: str
    mpn: str
    lcsc: str
    tier: str           # "BASIC" | "PREFERRED" | "EXTENDED" | "THT_USER" | "MECH"
    package: str
    x: float
    y: float
    rot: float          # Board copper placement CCW deg
    cpl_offset: float   # Additive offset to convert copper angle -> JLCPCB/EasyEDA reel 0-deg convention
    assembly: str       # "SMT" | "THT_USER" | "MECH"
    pads: list[Pad] = field(default_factory=list)
    courtyard: tuple[float, float] = (2.0, 2.0)
    cy_off: tuple[float, float] = (0.0, 0.0)
    polarized: str = ""  # "" | "DIODE" | "IC" | "CONN"
    label_pos: tuple[float, float] | None = None


@dataclass
class Segment:
    net: str
    layer: str          # "top" | "bot"
    x0: float
    y0: float
    x1: float
    y1: float
    w: float
    pour: bool = False  # Hatched copper-pour stroke (overlapping 0.30 mm strokes on 0.20 mm pitch = solid copper)


@dataclass
class Via:
    net: str
    x: float
    y: float
    od: float = 0.60
    drill: float = 0.30


def rot_xy(dx: float, dy: float, deg: float) -> tuple[float, float]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (dx * c - dy * s, dx * s + dy * c)


def add_comp(comps: list[Component], ref: str, value: str, mpn: str, lcsc: str, tier: str,
             pkg: str, cx: float, cy: float, rot: float, cpl_offset: float, assembly: str,
             pin_defs: list[tuple], courtyard: tuple[float, float],
             cy_off: tuple[float, float] = (0.0, 0.0), polarized: str = "",
             label_pos: tuple[float, float] | None = None) -> Component:
    c = Component(ref, value, mpn, lcsc, tier, pkg, cx, cy, rot, cpl_offset, assembly, [],
                  courtyard, cy_off, polarized, label_pos)
    for pd in pin_defs:
        pin, dx, dy, pw, ph, shp, lyr, drl, net = pd[:9]
        sdx = pd[9] if len(pd) > 9 else 0.0
        sdy = pd[10] if len(pd) > 10 else 0.0
        is_fid = pd[11] if len(pd) > 11 else False
        is_sub = pd[12] if len(pd) > 12 else False
        pscale = pd[13] if len(pd) > 13 else 1.0
        rx, ry = rot_xy(dx, dy, rot)
        rsdx, rsdy = rot_xy(sdx, sdy, rot)
        if int(round(rot)) % 180 == 90:
            pw, ph = ph, pw
        c.pads.append(Pad(
            ref, pin, round(cx + rx, 4), round(cy + ry, 4), pw, ph, shp, lyr, drl,
            round(rsdx, 4), round(rsdy, 4), net,
            plated=(net != "NPTH"), is_fiducial=is_fid, is_subpad=is_sub, paste_scale=pscale
        ))
    comps.append(c)
    return c


# ---------------- Verified Standard Footprints (Quadrant-I Ready) -----------------------------------
def fp_2pad(p1_net: str, p2_net: str, pitch: float, pw: float, ph: float):
    return [
        ("1", -pitch / 2.0, 0.0, pw, ph, "rect", "top", 0.0, p1_net),
        ("2", +pitch / 2.0, 0.0, pw, ph, "rect", "top", 0.0, p2_net),
    ]


def fp_0603(n1: str, n2: str):   return fp_2pad(n1, n2, 1.60, 0.90, 0.95)
def fp_1206(n1: str, n2: str):   return fp_2pad(n1, n2, 3.00, 1.15, 1.75)
def fp_2410(n1: str, n2: str):   return fp_2pad(n1, n2, 5.40, 2.00, 2.70)
def fp_sod123(nk: str, na: str): return fp_2pad(nk, na, 3.24, 0.95, 1.15)  # 1=K (-X), 2=A (+X)
def fp_sma(nk: str, na: str):    return fp_2pad(nk, na, 4.40, 2.00, 2.00)  # EasyEDA C8678 SS34: 1=K (-2.2), 2=A (+2.2)
def fp_smb(n1: str, n2: str):    return fp_2pad(n1, n2, 4.30, 2.10, 2.30)


def fp_sot23_3(n1: str, n2: str, n3: str):
    # Top view: 1=Bottom-Left, 2=Bottom-Right, 3=Top-Center
    return [
        ("1", -0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n1),
        ("2", +0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n2),
        ("3",  0.00, +1.10, 0.65, 0.90, "rect", "top", 0.0, n3),
    ]


def fp_sot89_3(n1: str, n2: str, n3: str):
    # Holtek HT7533-1 SOT-89-3 (Top view, leads down: 1=GND left, 2=VIN center+top tab, 3=VOUT right)
    return [
        ("1",   -1.50, -1.80, 0.70, 1.30, "rect", "top", 0.0, n1),
        ("2",    0.00, -1.80, 0.70, 1.30, "rect", "top", 0.0, n2),
        ("3",   +1.50, -1.80, 0.70, 1.30, "rect", "top", 0.0, n3),
        ("TAB",  0.00, +1.65, 1.90, 1.60, "rect", "top", 0.0, n2),
    ]


def fp_sop8(nets: list[str]):
    """
    SOP-8 1.27 mm pitch, EXACT EasyEDA C504129 (CJQ13P04) library 0-deg geometry: pins 1-4 bottom row
    (y = -2.683) left->right, pins 5-8 top row (y = +2.683) right->left, 0.63 x 1.865 mm pads.
    Pin 1 (-1.905, -2.683) -> cpl_offset = 0.0.
    """
    assert len(nets) == 8
    out = []
    for i in range(4):
        out.append((str(i + 1), -1.905 + i * 1.27, -2.683, 0.63, 1.865, "rect", "top", 0.0, nets[i]))
    for i in range(4):
        out.append((str(8 - i), -1.905 + i * 1.27, +2.683, 0.63, 1.865, "rect", "top", 0.0, nets[7 - i]))
    return out


def fp_vqfn10_rpw(nets: list[str]):
    """
    EXACT TI TPS259470LRPWR (VQFN-HR-10, RPW0010A, 2.0 x 2.0 mm, TI SLVSFC9C drawing 4225183/A).
    NO center GND pad! Pins 5 (IN) and 6 (OUT) are parallel 0.30 x 2.40 mm center vertical power lands
    at x = -0.25 and x = +0.25 (0.20 mm gap). Corner pins 1, 4, 7, 10 are exact TI L-shaped lands:
    outer leg 0.60x0.30 at Y=±0.700 mm + inner vertical tab 0.25x0.65 at (±0.725, ±0.875) (exact 0.20 mm
    clear of both Pins 5/6 and 2/3/8/9). Paste per TI SLVSFC9C: TWO split 0.28 x 1.06 mm windows per
    power bar (dy=±0.61 mm, 82.4% area), 93% area on corners.
    Matches EasyEDA C3662793 0-deg Pin-1 (-0.915, +0.900) -> cpl_offset = 0.0!
    """
    assert len(nets) == 10
    ps_pwr = -1.0  # Sentinel -> TWO split 0.28 x 1.06 mm paste windows @ dy = ±0.61 mm
    ps_cor = math.sqrt(0.93)
    return [
        # Pin 1 (EN/UVLO) — Top-Left L-pad
        ("1",  -0.900, +0.700, 0.60, 0.30, "rect", "top", 0.0, nets[0], 0.0, 0.0, False, False, ps_cor),
        ("1",  -0.725, +0.875, 0.25, 0.65, "rect", "top", 0.0, nets[0], 0.0, 0.0, False, True,  ps_cor),
        # Pin 2 (OVLO) & Pin 3 (AUXOFF) — Left middle pads
        ("2",  -0.900, +0.225, 0.60, 0.25, "rect", "top", 0.0, nets[1], 0.0, 0.0, False, False, 1.0),
        ("3",  -0.900, -0.225, 0.60, 0.25, "rect", "top", 0.0, nets[2], 0.0, 0.0, False, False, 1.0),
        # Pin 4 (FLT#) — Bottom-Left L-pad
        ("4",  -0.900, -0.700, 0.60, 0.30, "rect", "top", 0.0, nets[3], 0.0, 0.0, False, False, ps_cor),
        ("4",  -0.725, -0.875, 0.25, 0.65, "rect", "top", 0.0, nets[3], 0.0, 0.0, False, True,  ps_cor),
        # Pin 5 (IN) & Pin 6 (OUT) — Parallel 0.30 x 2.40 mm vertical power bars
        ("5",  -0.250,  0.000, 0.30, 2.40, "rect", "top", 0.0, nets[4], 0.0, 0.0, False, False, ps_pwr),
        ("6",  +0.250,  0.000, 0.30, 2.40, "rect", "top", 0.0, nets[5], 0.0, 0.0, False, False, ps_pwr),
        # Pin 7 (DVDT) — Bottom-Right L-pad
        ("7",  +0.900, -0.700, 0.60, 0.30, "rect", "top", 0.0, nets[6], 0.0, 0.0, False, False, ps_cor),
        ("7",  +0.725, -0.875, 0.25, 0.65, "rect", "top", 0.0, nets[6], 0.0, 0.0, False, True,  ps_cor),
        # Pin 8 (GND) & Pin 9 (ILM) — Right middle pads
        ("8",  +0.900, -0.225, 0.60, 0.25, "rect", "top", 0.0, nets[7], 0.0, 0.0, False, False, 1.0),
        ("9",  +0.900, +0.225, 0.60, 0.25, "rect", "top", 0.0, nets[8], 0.0, 0.0, False, False, 1.0),
        # Pin 10 (ITIMER) — Top-Right L-pad
        ("10", +0.900, +0.700, 0.60, 0.30, "rect", "top", 0.0, nets[9], 0.0, 0.0, False, False, ps_cor),
        ("10", +0.725, +0.875, 0.25, 0.65, "rect", "top", 0.0, nets[9], 0.0, 0.0, False, True,  ps_cor),
    ]


# ---------------- Board: 88.0 x 60.0 mm Stage-1 eFuse Modular Dumb Safe Base (v18) ------------------
def build_modular_base_v18():
    """
    Quadrant I board coordinates: X in [0.0, 88.0], Y in [0.0, 60.0].
    Matches ctrl_box.stl 4x M3 mounting posts at (4,4), (84,4), (4,56), (84,56) (80.0 x 52.0 mm pitch).
    """
    BW, BH = 88.0, 60.0
    comps: list[Component] = []

    # 1. 4x M3 Mounting Holes (NPTH Ø3.20 mm, enforced R>=3.6 mm copper/via keepout)
    for idx, (mx, my) in enumerate([(4.0, 4.0), (84.0, 4.0), (4.0, 56.0), (84.0, 56.0)], 1):
        add_comp(comps, f"H{idx}", "M3_MOUNT", "NPTH_3.2MM", "", "MECH", "M3_HOLE",
                 mx, my, 0.0, 0.0, "MECH",
                 [("1", 0.0, 0.0, 3.2, 3.2, "circle", "both", 3.2, "NPTH")], (6.4, 6.4))

    # 2. 3x Asymmetric Optical Fiducials (1.0 mm exposed Cu pad, 2.0 mm mask opening, >=5 mm from edges)
    for idx, (fx, fy) in enumerate([(10.0, 53.0), (78.0, 53.0), (78.0, 7.0)], 1):
        add_comp(comps, f"FID{idx}", "FIDUCIAL_1MM", "FIDUCIAL", "", "MECH", "FID_1MM",
                 fx, fy, 0.0, 0.0, "MECH",
                 [("1", 0.0, 0.0, 1.0, 1.0, "circle", "top", 0.0, f"NC_FID{idx}", 0.0, 0.0, True)],
                 (2.0, 2.0))

    # 3. THT Connectors (User-soldered — ALL live-verified LCSC MPNs in bom_tht_user.csv; ZERO shorting plug needed!)
    # J1: XKB DC-005-5A-2.0 (C381116, 5A/24V) — EXACT XKB drawing (front face @ X=88.0, 1.0x3.5 mm G85 plated slots)
    add_comp(comps, "J1", "DC-005-5A-2.0 (5A/24V)", "DC-005-5A-2.0", "C381116", "THT_USER", "BarrelJack_DC005_5A_XKB",
             74.40, 20.00, 180.0, 0.0, "THT_USER", [
                 ("1",  0.00,  0.00, 3.2, 4.7, "rect", "both", 1.0, "VBUS_IN",  0.0, 2.5),
                 ("2", -5.90,  0.00, 3.0, 4.7, "rect", "both", 1.0, "GND",      0.0, 2.5),
                 ("3", -3.00, -4.70, 4.7, 3.0, "rect", "both", 1.0, "NC_DC_SW", 2.5, 0.0),
             ], (14.5, 9.0), cy_off=(+6.35, 0.0), polarized="CONN", label_pos=(73.0, 11.8))

    # J2: AMASS XT30PW-M30.G.Y (C431092) — EXACT AMASS 2025V0 drawing (centered Ø1.15/Ø1.85 mm drills; Pin 1 directly GND!)
    add_comp(comps, "J2", "AMASS XT30PW-M30.G.Y", "XT30PW-M30.G.Y", "C431092", "THT_USER", "XT30PW-M30",
             12.00, 22.00, 0.0, 0.0, "THT_USER", [
                 ("1",    0.00, +2.50, 3.50, 3.50, "circle", "both", 1.85, "GND"),
                 ("2",    0.00, -2.50, 3.50, 3.50, "rect",   "both", 1.85, "VPOGO_PLUS"),
                 ("MP1", -10.00, -5.50, 2.00, 2.00, "circle", "both", 1.15, "NC_XT30_MP1"),
                 ("MP2", -10.00, +5.50, 2.00, 2.00, "circle", "both", 1.15, "NC_XT30_MP2"),
             ], (14.2, 13.3), cy_off=(-5.2, 0.0), polarized="CONN", label_pos=(8.5, 12.8))

    # J3: 5-Pin JST S5B-XH-A(LF)(SN) (C263757) — Rejects 6-pin v16 plug; BELLY_OK ONLY neighbor is GND!
    xh_nets = ["BELLY_OK", "GND", "+3V3_SW", "SW_WL", "SW_WR"]
    add_comp(comps, "J3", "JST S5B-XH-A(LF)(SN) 5P", "S5B-XH-A(LF)(SN)", "C263757", "THT_USER", "JST-XH-5P-RA",
             9.0, 42.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), 0.0, 5.00 - i * 2.50, 1.75, 1.75, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(xh_nets)
             ], (11.5, 14.9), cy_off=(-3.45, 0.0), polarized="CONN", label_pos=(6.5, 51.0))

    # Keyed Perpendicular 2.54mm Female Expansion Headers (13.6 mm mated stack < 17.9 mm ctrl_box lid headroom!)
    #   J_EXP_A (1x7 horiz): 1=VBUS_EXP(PTC), 2=NC_KEY, 3=GND, 4=SMART_DISABLE(HI=off), 5=BELLY_TEL_N(1-way OC), 6=SW_WL_1K, 7=SW_WR_1K
    #   J_EXP_B (1x5 vert):  1=EFUSE_PG (open-drain, 10k pull-up), 2=VBUS_SNS(16:1), 3=VPAD_SNS_EXP(10k iso), 4=IMON_ADC(33k iso), 5=GND
    #   NOTE: +3V3_SYS stays 100% internal to Stage-1 Base (Stage-2 cannot short or back-feed base logic rail!)
    exp_a_nets = ["VBUS_EXP", "NC_EXPA_KEY", "GND", "SMART_DISABLE", "BELLY_TEL_N", "SW_WL_1K", "SW_WR_1K"]
    add_comp(comps, "J_EXP_A", "PM254-1-07-Z-8.5 (1x7F)", "PM254-1-07-Z-8.5", "C2897370", "THT_USER", "HDR_1x7_2.54",
             39.0, 52.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), -7.62 + i * 2.54, 0.0, 1.70, 1.70, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(exp_a_nets)
             ], (18.4, 2.8), polarized="CONN", label_pos=(31.0, 55.0))

    exp_b_nets = ["EFUSE_PG", "VBUS_SNS", "VPAD_SNS_EXP", "IMON_ADC", "GND"]
    add_comp(comps, "J_EXP_B", "2.54mm 1x5 female 8.5mm", "2.54-1*5PFemale", "C50950", "THT_USER", "HDR_1x5_2.54",
             59.0, 45.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), 0.0, +5.08 - i * 2.54, 1.70, 1.70, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(exp_b_nets)
             ], (2.8, 13.4), polarized="CONN", label_pos=(62.2, 50.0))

    # 4. Input Path: J1 -> F1 (fuse) -> D1 (TVS, fused side) -> Q_REV (40 V P-FET reverse blocker) -> U1 IN
    #    Q_REV keeps U1.IN >= 0 V for a reversed/centre-negative brick even with a live robot holding OUT high
    #    (TI SLVSFC9C abs max IN >= max(-15 V, VOUT - 21 V)). Gate divider 100k/100k: Vgs = -VIN/2 (|Vgs| <= 17.9 V
    #    at the 35.5 V TVS clamp, < 20 V CJQ13P04 limit).
    add_comp(comps, "F1", "5.0A Fast Fuse", "0451005.MRL", "C48467", "EXTENDED", "2410",
             65.5, 20.0, 0.0, 0.0, "SMT", fp_2410("VBUS_FUSED", "VBUS_IN"), (7.6, 3.2), label_pos=(64.0, 22.6))
    add_comp(comps, "D1", "SMBJ22CA Bidir TVS", "SMBJ22CA", "C19077577", "PREFERRED", "DO-214AA_SMB",
             63.0, 12.5, 0.0, 0.0, "SMT", fp_smb("VBUS_FUSED", "GND"), (6.6, 3.0), label_pos=(61.5, 15.0))
    add_comp(comps, "Q_REV", "CJQ13P04 -40V P-FET", "CJQ13P04", "C504129", "EXTENDED", "SOP-8",
             57.5, 23.0, 270.0, 0.0, "SMT",
             fp_sop8(["VBUS_15V", "VBUS_15V", "VBUS_15V", "QREV_G",
                      "VBUS_FUSED", "VBUS_FUSED", "VBUS_FUSED", "VBUS_FUSED"]),
             (7.6, 5.4), polarized="IC", label_pos=(55.5, 27.9))
    add_comp(comps, "R_QG1", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             56.0, 16.6, 0.0, 0.0, "SMT", fp_0603("VBUS_15V", "QREV_G"), (2.8, 1.4), label_pos=(54.6, 14.4))
    add_comp(comps, "R_QG2", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             59.0, 16.6, 0.0, 0.0, "SMT", fp_0603("QREV_G", "GND"), (2.8, 1.4), label_pos=(58.0, 14.4))

    # U1: TI TPS259474LRPWR (C2864845, circuit-breaker LATCH-OFF; VQFN-HR-10 RPW0010A, rot=180° -> CPL=180°).
    #   Copper is variant-agnostic: TPS259470A/L also fit (pin 3 AUXOFF/PG and pin 4 FLT/PGTH are both pulled up,
    #   pin 10 ITIMER has C_ITIMER in every variant). Pin 4 PGTH = OUT/10.4 (on a 470x it is the open-drain FLT).
    #   Pin 5 (IN=VBUS_15V) bar at x=45.25 (right), Pin 6 (OUT=VPOGO_PLUS) bar at x=44.75 (left).
    #   Right side: 1=EN_NODE (y 19.30), 2=OVLO_NODE (19.775), 3=EFUSE_PG (20.225), 4=EFUSE_PGTH (20.70).
    #   Left side:  7=DVDT_NODE (20.70), 8=GND (20.225), 9=ILM_NODE (19.775), 10=ITIMER_NODE (19.30).
    u1 = add_comp(comps, "U1", "TPS259474LRPWR eFuse", "TPS259474LRPWR", "C2864845", "EXTENDED", "VQFN-10_RPW0010A",
                  45.0, 20.0, 180.0, 0.0, "SMT",
                  fp_vqfn10_rpw(["EN_NODE", "OVLO_NODE", "EFUSE_PG", "EFUSE_PGTH",
                                 "VBUS_15V", "VPOGO_PLUS",
                                 "DVDT_NODE", "GND", "ILM_NODE", "ITIMER_NODE"]),
                  (2.8, 2.8), polarized="IC", label_pos=(43.9, 28.2))
    for p in u1.pads:
        p.mask_exp = 0.04                      # TI SLVSFC9C: <= 0.05 mm; leaves >= 0.12 mm mask webs on 0.20 mm gaps
        if p.pin in ("2", "3", "8", "9"):
            p.paste_exact = True               # TI example stencil: full 0.60 x 0.25 mm on signal pins

    add_comp(comps, "D_INCL", "SS34 40V/3A Schottky", "SS34", "C8678", "BASIC", "DO-214AC_SMA",
             52.3, 13.3, 270.0, 0.0, "SMT", fp_sma("VBUS_15V", "GND"), (2.8, 6.8), polarized="DIODE", label_pos=(53.9, 9.3))

    # Local decoupling / clamps directly on the U1 IN/OUT flares (TI §8.4.1), GND ends via-stitched to the bottom plane
    add_comp(comps, "C_IN", "2.2uF/50V X7R", "CL31B225KBHNNNE", "C50254", "BASIC", "1206",
             48.5, 13.9, 270.0, 0.0, "SMT", fp_1206("VBUS_15V", "GND"), (2.4, 4.5), label_pos=(49.9, 11.2))
    add_comp(comps, "C_OUT", "2.2uF/50V X7R", "CL31B225KBHNNNE", "C50254", "BASIC", "1206",
             41.5, 13.2, 270.0, 0.0, "SMT", fp_1206("VPOGO_PLUS", "GND"), (2.4, 4.5), label_pos=(42.6, 11.2))
    add_comp(comps, "D_OUT", "SS34 40V/3A Schottky", "SS34", "C8678", "BASIC", "DO-214AC_SMA",
             37.0, 13.6, 270.0, 0.0, "SMT", fp_sma("VPOGO_PLUS", "GND"), (2.8, 6.8), polarized="DIODE", label_pos=(32.8, 12.2))
    add_comp(comps, "D2", "SMBJ22CA Bidir TVS", "SMBJ22CA", "C19077577", "PREFERRED", "DO-214AA_SMB",
             19.5, 16.0, 270.0, 0.0, "SMT", fp_smb("VPOGO_PLUS", "GND"), (3.0, 6.6), label_pos=(21.6, 15.0))
    add_comp(comps, "R_BLEED", "33.0k 1%", "0603WAF3302T5E", "C4216", "BASIC", "0603",
             14.0, 12.0, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "GND"), (2.8, 1.4), label_pos=(11.5, 9.8))
    add_comp(comps, "R_LED", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             14.0, 8.5, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "LED_A"), (2.8, 1.4), label_pos=(11.8, 6.2))
    add_comp(comps, "LED_LIVE", "Red LED 0603", "KT-0603R", "C2286", "BASIC", "0603",
             26.5, 7.0, 0.0, 0.0, "SMT",
             [("2", -0.80, 0.0, 0.90, 0.95, "rect", "top", 0.0, "GND"),       # K (EasyEDA C2286 pad 2, -X)
              ("1", +0.80, 0.0, 0.90, 0.95, "rect", "top", 0.0, "LED_A")],    # A (EasyEDA C2286 pad 1, +X)
             (2.8, 1.4), polarized="DIODE", label_pos=(24.5, 4.4))

    # 5. U1 OUT-side pocket (inside the OUT copper ring, TI §8.4.1 "close to the pins"): dVdt, ILM, IMON isolation
    add_comp(comps, "C_DVDT", "1.0nF/50V X7R", "CL10B102KB8NNNC", "C1588", "BASIC", "0603",
             40.4, 22.1, 0.0, 0.0, "SMT", fp_0603("GND", "DVDT_NODE"), (2.8, 1.4))
    add_comp(comps, "R_IMON_S", "33.0k 1%", "0603WAF3302T5E", "C4216", "BASIC", "0603",
             40.4, 20.6, 0.0, 0.0, "SMT", fp_0603("IMON_ADC", "ILM_NODE"), (2.8, 1.4))
    add_comp(comps, "R_ILM1", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             40.4, 19.1, 0.0, 0.0, "SMT", fp_0603("GND", "ILM_NODE"), (2.8, 1.4))
    add_comp(comps, "R_ILM2", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             40.4, 17.6, 0.0, 0.0, "SMT", fp_0603("GND", "ILM_NODE"), (2.8, 1.4))
    # ITIMER 10 nF: overcurrent blanking 4.6..16 ms (TI Eq. 6) before the 474L breaker trips / 470x limits
    add_comp(comps, "C_ITIMER", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             40.4, 16.18, 0.0, 0.0, "SMT", fp_0603("GND", "ITIMER_NODE"), (2.8, 1.4))

    # 6. U1 IN-side pocket: OVLO 20.0k / (2.70k || 3.00k) straight off VBUS_15V (no diode term) + UVLO bottom leg.
    #    Bottom legs are split in parallel so one open resistor cannot drag EN/OVLO above the 6.5 V pin limit.
    add_comp(comps, "R_OV1", "20.0k 1%", "0603WAF2002T5E", "C4184", "BASIC", "0603",
             49.8, 22.1, 0.0, 0.0, "SMT", fp_0603("OVLO_NODE", "VBUS_15V"), (2.8, 1.4))
    add_comp(comps, "R_OV2A", "2.70k 1%", "0603WAF2701T5E", "C13167", "BASIC", "0603",
             49.8, 20.6, 0.0, 0.0, "SMT", fp_0603("OVLO_NODE", "GND"), (2.8, 1.4))
    add_comp(comps, "R_OV2B", "3.00k 1%", "0603WAF3001T5E", "C4211", "BASIC", "0603",
             49.8, 19.1, 0.0, 0.0, "SMT", fp_0603("OVLO_NODE", "GND"), (2.8, 1.4))
    add_comp(comps, "R_UV2A", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             49.8, 17.6, 0.0, 0.0, "SMT", fp_0603("EN_NODE", "GND"), (2.8, 1.4))
    add_comp(comps, "R_UV2B", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             48.5, 29.0, 0.0, 0.0, "SMT", fp_0603("EN_NODE", "GND"), (2.8, 1.4), label_pos=(46.8, 27.9))
    add_comp(comps, "C_UV", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             40.0, 31.0, 0.0, 0.0, "SMT", fp_0603("EN_NODE", "GND"), (2.8, 1.4), label_pos=(38.4, 32.4))

    # 7. Two independent belly-interlock channels (both must agree before U1 can enable):
    #    Channel A (structurally fail-dead, NEW): BELLY_OK -> R_UVN -> Q_UVN (NPN) -> R_UVP_B -> Q_UVP (PNP, 150 V)
    #      high-side switch that FEEDS the UVLO divider (R_UV1). Any open/missing part or dead +3V3 -> EN = 0 V.
    #    Channel B (veto): Q_BELLY / Q_EN_SHUNT shunt EN to GND unless BELLY_OK is high (unchanged topology).
    #    Stage-2 SMART_DISABLE (Q_INH) is a third wired-OR pull-down on EN.
    add_comp(comps, "R_UV1", "47.0k 1%", "0603WAF4702T5E", "C25819", "BASIC", "0603",
             48.5, 31.0, 0.0, 0.0, "SMT", fp_0603("EN_NODE", "UV_FEED"), (2.8, 1.4), label_pos=(47.0, 32.4))
    add_comp(comps, "Q_UVP", "MMBT5401 PNP 150V", "MMBT5401", "C8326", "BASIC", "SOT-23",
             53.0, 31.5, 0.0, 270.0, "SMT", fp_sot23_3("UVP_B", "VBUS_15V", "UV_FEED"), (3.2, 3.2), polarized="IC", label_pos=(51.4, 33.6))
    add_comp(comps, "R_UVP_BE", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             53.0, 35.5, 0.0, 0.0, "SMT", fp_0603("UVP_B", "VBUS_15V"), (2.8, 1.4), label_pos=(51.4, 36.9))
    add_comp(comps, "R_UVP_B", "47.0k 1%", "0603WAF4702T5E", "C25819", "BASIC", "0603",
             48.5, 35.0, 0.0, 0.0, "SMT", fp_0603("UVN_C", "UVP_B"), (2.8, 1.4), label_pos=(47.0, 36.4))
    add_comp(comps, "Q_UVN", "MMBT3904 NPN", "MMBT3904", "C20526", "BASIC", "SOT-23",
             40.5, 38.5, 0.0, 270.0, "SMT", fp_sot23_3("UVN_B", "GND", "UVN_C"), (3.2, 3.2), polarized="IC", label_pos=(39.0, 40.6))
    add_comp(comps, "R_UVN", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             40.5, 42.5, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "UVN_B"), (2.8, 1.4), label_pos=(39.0, 43.9))

    add_comp(comps, "R_EN_PU", "47.0k 1%", "0603WAF4702T5E", "C25819", "BASIC", "0603",
             44.0, 35.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "EN_SHUNT_G"), (2.8, 1.4), label_pos=(42.6, 36.4))
    add_comp(comps, "R_EN_PD", "15.0k 1%", "0603WAF1502T5E", "C22809", "BASIC", "0603",
             40.0, 35.0, 0.0, 0.0, "SMT", fp_0603("EN_SHUNT_G", "GND"), (2.8, 1.4), label_pos=(38.6, 33.0))
    add_comp(comps, "Q_BELLY", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             36.5, 38.5, 0.0, 270.0, "SMT", fp_sot23_3("QB_G", "GND", "EN_SHUNT_G"), (3.2, 3.2), polarized="IC", label_pos=(33.5, 41.2))
    add_comp(comps, "R_QB", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             36.5, 42.5, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "QB_G"), (2.8, 1.4), label_pos=(35.0, 43.9))
    add_comp(comps, "Q_EN_SHUNT", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             44.0, 31.0, 0.0, 270.0, "SMT", fp_sot23_3("EN_SHUNT_G", "GND", "EN_NODE"), (3.2, 3.2), polarized="IC", label_pos=(40.6, 32.0))
    add_comp(comps, "Q_INH", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             44.5, 42.0, 0.0, 270.0, "SMT", fp_sot23_3("SMART_DISABLE", "GND", "EN_NODE"), (3.2, 3.2), polarized="IC", label_pos=(42.2, 44.8))
    add_comp(comps, "R_INH_PD", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             49.5, 45.5, 0.0, 0.0, "SMT", fp_0603("SMART_DISABLE", "GND"), (2.8, 1.4), label_pos=(47.0, 47.1))
    add_comp(comps, "C_INH", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             49.5, 42.0, 0.0, 0.0, "SMT", fp_0603("SMART_DISABLE", "GND"), (2.8, 1.4), label_pos=(47.2, 40.0))

    # 8. Expansion-side isolation: PG pull-up, PGTH pull-up, IMON filter, VPAD_SNS 10k series isolation
    add_comp(comps, "R_PG", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             54.5, 49.5, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "EFUSE_PG"), (2.8, 1.4), label_pos=(53.0, 51.0))
    # PGTH divider from OUT (TI §8.2.2.4): PG asserts only once VPOGO_PLUS > ~12.5 V (47k / (10k || 10k))
    add_comp(comps, "R_PGTH_T", "47.0k 1%", "0603WAF4702T5E", "C25819", "BASIC", "0603",
             37.0, 28.9, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "EFUSE_PGTH"), (2.8, 1.4), label_pos=(35.2, 29.9))
    # bottom leg split (10k || 10k) so one open resistor keeps PGTH < 6.5 V even at the 35.5 V TVS clamp
    add_comp(comps, "R_PGTH_B1", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             40.2, 28.9, 0.0, 0.0, "SMT", fp_0603("EFUSE_PGTH", "GND"), (2.8, 1.4), label_pos=(39.0, 30.0))
    add_comp(comps, "R_PGTH_B2", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             40.2, 27.35, 0.0, 0.0, "SMT", fp_0603("EFUSE_PGTH", "GND"), (2.8, 1.4))
    add_comp(comps, "C_IMON", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             54.5, 43.0, 0.0, 0.0, "SMT", fp_0603("IMON_ADC", "GND"), (2.8, 1.4), label_pos=(53.0, 44.4))
    add_comp(comps, "R_VPAD_ISO", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             54.5, 46.2, 0.0, 0.0, "SMT", fp_0603("VPAD_SNS", "VPAD_SNS_EXP"), (2.8, 1.4), label_pos=(53.0, 47.6))

    # 9. Isolated Short-Proof LDO Feed + PTC-Protected Expansion Supply + VBUS_SNS (16:1 Divider)
    add_comp(comps, "D_LDO", "B5819W 40V/1A", "B5819W SL", "C8598", "BASIC", "SOD-123",
             69.0, 29.2, 0.0, 0.0, "SMT", fp_sod123("VBUS_PROT", "VBUS_15V"), (4.4, 1.8), polarized="DIODE", label_pos=(67.0, 30.6))
    # RCD peak clamp on VBUS_15V: D_BULK (SS34) charges C_BULK 47 uF / 35 V low-Z (Panasonic FT, 0.36 Ohm) on the
    # first hot-plug edge and on every overshoot (cable ring, fast-trip kick), so U1.IN stays well under 28 V.
    # The diode blocks discharge into a reversed input: Panasonic forbids any reverse voltage on the electrolytic.
    # EasyEDA C193627: pad 1 = '+' at -X (silk '+' on the -X side).
    add_comp(comps, "D_BULK", "SS34 40V/3A Schottky", "SS34", "C8678", "BASIC", "DO-214AC_SMA",
             64.5, 25.0, 270.0, 0.0, "SMT", fp_sma("BULK_P", "VBUS_15V"), (2.8, 6.8), polarized="DIODE",
             label_pos=(62.0, 28.6))
    add_comp(comps, "C_BULK", "47uF/35V Alu low-Z", "EEE-FT1V470AR", "C193627", "EXTENDED", "CAP-SMD_D5.0",
             69.65, 25.0, 0.0, 0.0, "SMT",
             [("1", -2.10, 0.0, 2.80, 1.10, "rect", "top", 0.0, "BULK_P"),
              ("2", +2.10, 0.0, 2.80, 1.10, "rect", "top", 0.0, "GND")],
             (7.4, 5.8), polarized="CAP", label_pos=(67.2, 22.4))
    # R_BULK bleeds C_BULK to GND: keeps it at VIN - VF (clamp level resets within ~1 s, no peak ratchet on repeat
    # plugs) and holds it near 0 V when the input is reversed (diode leakage x 10k << 0.1 V).
    add_comp(comps, "R_BULK", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             72.65, 28.7, 0.0, 0.0, "SMT", fp_0603("BULK_P", "GND"), (2.8, 1.4), label_pos=(72.0, 26.4))
    add_comp(comps, "D_EXP", "B5819W 40V/1A", "B5819W SL", "C8598", "BASIC", "SOD-123",
             63.0, 31.0, 0.0, 0.0, "SMT", fp_sod123("EXP_PROT", "VBUS_15V"), (4.4, 1.8), polarized="DIODE", label_pos=(61.0, 33.0))
    add_comp(comps, "PTC_EXP", "30V 250mA PTC", "1206L025/30V", "C49318349", "EXTENDED", "1206",
             65.5, 36.5, 0.0, 0.0, "SMT", fp_1206("EXP_PROT", "VBUS_EXP"), (4.5, 2.4), label_pos=(63.0, 38.8))
    add_comp(comps, "R_LDO1", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             72.0, 31.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "LDO_IN"), (2.8, 1.4), label_pos=(70.0, 29.2))
    add_comp(comps, "R_LDO2", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             72.0, 34.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "LDO_IN"), (2.8, 1.4), label_pos=(70.0, 35.6))
    add_comp(comps, "U_LDO", "HT7533-1 30V->3.3V", "HT7533-1", "C14289", "BASIC", "SOT-89-3",
             78.5, 34.5, 0.0, 270.0, "SMT", fp_sot89_3("GND", "LDO_IN", "+3V3_SYS"), (5.0, 5.2), polarized="IC", label_pos=(76.5, 38.5))
    add_comp(comps, "C_LDO_IN", "2.2uF/50V X7R", "CL31B225KBHNNNE", "C50254", "BASIC", "1206",
             78.5, 42.5, 0.0, 0.0, "SMT", fp_1206("LDO_IN", "GND"), (4.5, 2.4), label_pos=(76.0, 44.8))
    add_comp(comps, "C_LDO_OUT", "10uF/50V X5R", "CL31A106KBHNNNE", "C13585", "BASIC", "1206",
             78.5, 47.5, 0.0, 0.0, "SMT", fp_1206("+3V3_SYS", "GND"), (4.5, 2.4), label_pos=(76.0, 49.8))

    # VBUS_SNS (16:1 divider on VBUS_PROT -> J_EXP_B.2)
    add_comp(comps, "R_VIN1", "150k 1%", "0603WAF1503T5E", "C22807", "BASIC", "0603",
             67.0, 42.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "VBUS_SNS"), (2.8, 1.4), label_pos=(64.8, 43.6))
    add_comp(comps, "R_VIN2", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             67.0, 45.5, 0.0, 0.0, "SMT", fp_0603("VBUS_SNS", "GND"), (2.8, 1.4), label_pos=(64.8, 47.1))
    add_comp(comps, "C_VIN", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             67.0, 49.0, 0.0, 0.0, "SMT", fp_0603("VBUS_SNS", "GND"), (2.8, 1.4), label_pos=(64.8, 50.6))

    # 10. Switch Conditioning (5-Pin J3) + Unilateral Open-Collector Belly Telemetry (Q_TEL_BELLY)
    add_comp(comps, "R_J3_3V3", "220R 1%", "0603WAF2200T5E", "C22962", "BASIC", "0603",
             15.5, 48.0, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "+3V3_SW"), (2.8, 1.4), label_pos=(13.5, 49.8))
    add_comp(comps, "R_PD_BELLY", "2.20k 1%", "0603WAF2201T5E", "C4190", "BASIC", "0603",
             15.5, 44.0, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "GND"), (2.8, 1.4), label_pos=(13.0, 45.6))
    add_comp(comps, "C_F_BELLY", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             20.5, 44.0, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "GND"), (2.8, 1.4), label_pos=(18.5, 45.6))
    add_comp(comps, "R_TEL_B", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             25.5, 44.0, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "BELLY_TB"), (2.8, 1.4), label_pos=(23.5, 45.6))
    add_comp(comps, "Q_TEL_BELLY", "MMBT3904 NPN", "MMBT3904", "C20526", "BASIC", "SOT-23",
             26.5, 48.5, 0.0, 270.0, "SMT", fp_sot23_3("BELLY_TB", "GND", "BELLY_TEL_N"), (3.2, 3.2), polarized="IC", label_pos=(23.0, 51.2))

    add_comp(comps, "R_PD_WL", "2.20k 1%", "0603WAF2201T5E", "C4190", "BASIC", "0603",
             15.5, 40.5, 0.0, 0.0, "SMT", fp_0603("SW_WL", "GND"), (2.8, 1.4), label_pos=(13.5, 38.8))
    add_comp(comps, "C_F_WL", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             20.5, 40.5, 0.0, 0.0, "SMT", fp_0603("SW_WL", "GND"), (2.8, 1.4), label_pos=(18.5, 38.8))
    add_comp(comps, "R_S_WL", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             25.5, 40.5, 0.0, 0.0, "SMT", fp_0603("SW_WL", "SW_WL_1K"), (2.8, 1.4), label_pos=(23.5, 38.8))

    add_comp(comps, "R_PD_WR", "2.20k 1%", "0603WAF2201T5E", "C4190", "BASIC", "0603",
             15.5, 36.5, 0.0, 0.0, "SMT", fp_0603("SW_WR", "GND"), (2.8, 1.4), label_pos=(13.5, 34.8))
    add_comp(comps, "C_F_WR", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             20.5, 36.5, 0.0, 0.0, "SMT", fp_0603("SW_WR", "GND"), (2.8, 1.4), label_pos=(18.5, 34.8))
    add_comp(comps, "R_S_WR", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             25.5, 36.5, 0.0, 0.0, "SMT", fp_0603("SW_WR", "SW_WR_1K"), (2.8, 1.4), label_pos=(23.5, 34.8))

    # 11. Biased Kirchhoff VPAD_SNS Divider (1.0M / 150k / 100k + BAV99 Basic + 10nF)
    add_comp(comps, "R_VP1", "1.00M 1%", "0603WAF1004T5E", "C22935", "BASIC", "0603",
             27.8, 32.0, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "VPAD_SNS"), (2.8, 1.4), label_pos=(25.5, 30.2))
    add_comp(comps, "R_VP2", "150k 1%", "0603WAF1503T5E", "C22807", "BASIC", "0603",
             27.8, 29.0, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "VPAD_SNS"), (2.8, 1.4), label_pos=(25.5, 27.2))
    add_comp(comps, "R_VP3", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             27.8, 26.0, 0.0, 0.0, "SMT", fp_0603("VPAD_SNS", "GND"), (2.8, 1.4), label_pos=(25.5, 24.2))
    add_comp(comps, "D_VP_CL", "BAV99 Clamp", "BAV99,215", "C2500", "BASIC", "SOT-23",
             31.5, 35.5, 0.0, 270.0, "SMT", fp_sot23_3("GND", "+3V3_SYS", "VPAD_SNS"), (3.2, 3.2), polarized="IC", label_pos=(29.2, 38.4))
    add_comp(comps, "C_VP", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             21.0, 32.5, 0.0, 0.0, "SMT", fp_0603("VPAD_SNS", "GND"), (2.8, 1.4), label_pos=(19.0, 30.6))

    return BW, BH, comps


# ---------------- Exact Continuous Geometry Distance Primitives -------------------------------------
def dist_pt_seg(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def dist_pt_pad(px: float, py: float, p: Pad) -> float:
    if p.shape == "circle":
        return max(0.0, math.hypot(px - p.x, py - p.y) - p.w / 2.0)
    dx = max(0.0, abs(px - p.x) - p.w / 2.0)
    dy = max(0.0, abs(py - p.y) - p.h / 2.0)
    return math.hypot(dx, dy)


def dist_seg_rect_centerline(x0: float, y0: float, x1: float, y1: float,
                             rx: float, ry: float, hw: float, hh: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p_, q_ in [(-dx, x0 - (rx - hw)), (dx, (rx + hw) - x0),
                   (-dy, y0 - (ry - hh)), (dy, (ry + hh) - y0)]:
        if abs(p_) < 1e-12:
            if q_ < 0.0:
                break
        else:
            r = q_ / p_
            if p_ < 0.0:
                if r > t1:
                    break
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    break
                if r < t1:
                    t1 = r
    else:
        if t0 <= t1:
            return 0.0
    d = min(
        math.hypot(max(0.0, abs(x0 - rx) - hw), max(0.0, abs(y0 - ry) - hh)),
        math.hypot(max(0.0, abs(x1 - rx) - hw), max(0.0, abs(y1 - ry) - hh)),
    )
    for cx in (rx - hw, rx + hw):
        for cy in (ry - hh, ry + hh):
            d = min(d, dist_pt_seg(cx, cy, x0, y0, x1, y1))
    return d


def dist_seg_pad_copper(s: Segment, p: Pad) -> float:
    if p.shape == "circle":
        return max(0.0, dist_pt_seg(p.x, p.y, s.x0, s.y0, s.x1, s.y1) - p.w / 2.0 - s.w / 2.0)
    return max(0.0, dist_seg_rect_centerline(s.x0, s.y0, s.x1, s.y1, p.x, p.y, p.w / 2.0, p.h / 2.0) - s.w / 2.0)


def dist_seg_seg_centerline(ax0: float, ay0: float, ax1: float, ay1: float,
                            bx0: float, by0: float, bx1: float, by1: float) -> float:
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    o1 = orient(ax0, ay0, ax1, ay1, bx0, by0)
    o2 = orient(ax0, ay0, ax1, ay1, bx1, by1)
    o3 = orient(bx0, by0, bx1, by1, ax0, ay0)
    o4 = orient(bx0, by0, bx1, by1, ax1, ay1)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return 0.0
    return min(
        dist_pt_seg(ax0, ay0, bx0, by0, bx1, by1),
        dist_pt_seg(ax1, ay1, bx0, by0, bx1, by1),
        dist_pt_seg(bx0, by0, ax0, ay0, ax1, ay1),
        dist_pt_seg(bx1, by1, ax0, ay0, ax1, ay1),
    )


def dist_seg_seg_copper(a: Segment, b: Segment) -> float:
    return max(0.0, dist_seg_seg_centerline(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0, b.x1, b.y1) - (a.w + b.w) / 2.0)


# ---------------- 2-Layer Quadrant-I Router + 10-Way Exact DRC --------------------------------------
# ---------------- Raster-Clipped Hatched Copper Pour Engine (exact-DRC-checked afterwards) -------------
POUR_CLR = 0.25        # pour-to-foreign-copper clearance (> 0.20 mm router clearance, > JLC 0.127 mm minimum)
POUR_HW = 0.15         # hatch stroke half-width (0.30 mm strokes)
POUR_PITCH = 0.20      # stroke pitch (0.10 mm overlap -> solid copper)
POUR_RES = 0.025       # raster resolution


def pour_direct_pad(p: Pad, extra: set[tuple[str, str]]) -> bool:
    """Pads the pour may merge into directly. Small SMT pads stay relieved (connected by their routed trace only)."""
    if (p.ref, p.pin) in extra:
        return True
    if p.drill > 0.0:
        return True
    return p.w * p.h >= 1.0


def pour_fill(net: str, layer: str, poly: list[tuple[float, float]], bw: float, bh: float,
              pads: list[Pad], segs: list[Segment], vias: list[Via],
              direct_extra: set[tuple[str, str]] | None = None, min_island_mm2: float = 0.6,
              relief: set[tuple[str, str]] | None = None, spoke_log: dict | None = None) -> list[Segment]:
    """relief: same-net pads joined to this pour only through 4x 0.50 mm thermal spokes (hand-solderable THT)."""
    import numpy as np
    direct_extra = direct_extra or set()
    relief = relief or set()
    relief_pads: list[Pad] = []
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, x1 = max(0.0, min(xs) - 0.2), min(bw, max(xs) + 0.2)
    y0, y1 = max(0.0, min(ys) - 0.2), min(bh, max(ys) + 0.2)
    r = POUR_RES
    nxp, nyp = int(math.ceil((x1 - x0) / r)) + 1, int(math.ceil((y1 - y0) / r)) + 1

    def ij(x: float, y: float) -> tuple[float, float]:
        return ((x - x0) / r, (y - y0) / r)

    inside = Image.new("L", (nxp, nyp), 0)
    ImageDraw.Draw(inside).polygon([ij(x, y) for x, y in poly], fill=255)
    forb = Image.new("L", (nxp, nyp), 0)
    fd = ImageDraw.Draw(forb)
    same = Image.new("L", (nxp, nyp), 0)
    sd = ImageDraw.Draw(same)
    frel = Image.new("L", (nxp, nyp), 0)
    fr = ImageDraw.Draw(frel)
    d = POUR_CLR + POUR_HW + 0.04  # raster safety margin; exact DRC re-verifies every stroke afterwards

    def draw_seg(dr: ImageDraw.ImageDraw, sx0, sy0, sx1, sy1, half):
        a, b = ij(sx0, sy0), ij(sx1, sy1)
        rr = half / r
        dr.line([a, b], fill=255, width=max(1, int(math.ceil(2.0 * rr)) + 1))
        for (cx, cy) in (a, b):
            dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)

    for p in pads:
        if not (p.layer == "both" or p.layer == layer):
            continue
        if p.drill > 0.0 and not p.plated:
            rr = (max(p.drill / 2.0 + 1.85, 4.0) + POUR_HW) / r   # >= 4.0 mm radius: M3 washer/standoff keepout
            cx, cy = ij(p.x, p.y)
            fd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
            continue
        if p.is_fiducial:
            # keep ALL pour copper outside the 2.0 mm fiducial mask opening (+0.25 registration allowance)
            rr = (1.0 + 0.25 + POUR_HW + 0.04) / r
            cx, cy = ij(p.x, p.y)
            fd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
            continue
        is_same = (p.net == net)
        if is_same and (p.ref, p.pin) in relief:
            relief_pads.append(p)
            tgt, dd = fr, d
        elif is_same and pour_direct_pad(p, direct_extra):
            tgt, dd = sd, 0.0
        else:
            tgt, dd = fd, d
        if p.shape == "circle":
            rr = (p.w / 2.0 + dd) / r
            cx, cy = ij(p.x, p.y)
            tgt.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
        else:
            a = ij(p.x - p.w / 2.0 - dd, p.y - p.h / 2.0 - dd)
            b = ij(p.x + p.w / 2.0 + dd, p.y + p.h / 2.0 + dd)
            tgt.rectangle([a[0], a[1], b[0], b[1]], fill=255)
    for s in segs:
        if s.layer != layer:
            continue
        if s.net == net:
            draw_seg(sd, s.x0, s.y0, s.x1, s.y1, s.w / 2.0)
        else:
            draw_seg(fd, s.x0, s.y0, s.x1, s.y1, s.w / 2.0 + d)
    for v in vias:
        cx, cy = ij(v.x, v.y)
        if v.net == net:
            rr = (v.od / 2.0) / r
            sd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
        else:
            rr = (v.od / 2.0 + d) / r
            fd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)

    ins = np.array(inside, dtype=bool)
    fb = np.array(forb, dtype=bool)
    sm = np.array(same, dtype=bool)
    allowed = ins & ~fb & ~np.array(frel, dtype=bool)
    # Board-edge keepout (centreline >= 0.5 mm + stroke half-width from the routed outline)
    gx = x0 + np.arange(nxp) * r
    gy = y0 + np.arange(nyp) * r
    edge_ok_x = (gx >= 0.5 + POUR_HW) & (gx <= bw - 0.5 - POUR_HW)
    edge_ok_y = (gy >= 0.5 + POUR_HW) & (gy <= bh - 0.5 - POUR_HW)
    allowed &= edge_ok_y[:, None] & edge_ok_x[None, :]

    # Thermal-relief spokes: centreline must stay >= d from foreign copper (=> >= 0.19 mm copper gap at 0.50 mm width)
    SPOKE_W = 0.50
    spokes: list[Segment] = []
    for p in relief_pads:
        n_ok = 0
        for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ext = (p.w / 2.0 if ux else p.h / 2.0) if p.shape != "circle" else p.w / 2.0
            ex, ey = p.x + ux * (ext + d + 0.30), p.y + uy * (ext + d + 0.30)
            bx_, by_ = p.x + ux * (ext - 0.05), p.y + uy * (ext - 0.05)
            n_chk = 40
            clear = True
            for k_ in range(n_chk + 1):
                qx = bx_ + (ex - bx_) * k_ / n_chk
                qy = by_ + (ey - by_) * k_ / n_chk
                for ox_ in (-(SPOKE_W / 2.0 - POUR_HW), 0.0, SPOKE_W / 2.0 - POUR_HW):
                    px_ = qx + (0 if ux else ox_)
                    py_ = qy + (ox_ if ux else 0)
                    ii, jj = int(round((px_ - x0) / r)), int(round((py_ - y0) / r))
                    if not (0 <= ii < nxp and 0 <= jj < nyp) or fb[jj, ii]:
                        clear = False
                        break
                if not clear:
                    break
            if not clear:
                continue
            ii, jj = int(round((ex - x0) / r)), int(round((ey - y0) / r))
            if not (0 <= ii < nxp and 0 <= jj < nyp and allowed[jj, ii]):
                continue
            spokes.append(Segment(net, layer, round(p.x, 4), round(p.y, 4), round(ex, 4), round(ey, 4), SPOKE_W, pour=True))
            sd.line([ij(p.x, p.y), ij(ex, ey)], fill=255, width=int(SPOKE_W / r))
            n_ok += 1
        if spoke_log is not None:
            spoke_log[f"{p.ref}.{p.pin}:{layer}"] = n_ok
    sm = np.array(same, dtype=bool)

    runs: list[tuple[int, float, float]] = []
    row_step = int(round(POUR_PITCH / r))
    k = 0
    for jy in range(0, nyp, row_step):
        row = allowed[jy]
        if row.any():
            idx = np.flatnonzero(row)
            brk = np.flatnonzero(np.diff(idx) > 1)
            starts = np.concatenate(([idx[0]], idx[brk + 1]))
            ends = np.concatenate((idx[brk], [idx[-1]]))
            for a, b in zip(starts, ends):
                runs.append((k, float(gx[a]), float(gx[b]), jy))
        k += 1

    # Island connectivity: union runs on adjacent rows overlapping by >= one stroke width
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    by_row: dict[int, list[int]] = {}
    for i, (kr, a, b, _) in enumerate(runs):
        by_row.setdefault(kr, []).append(i)
    for kr, lst in by_row.items():
        for i in lst:
            for j in by_row.get(kr + 1, []):
                _, a0, b0, _ = runs[i]
                _, a1, b1, _ = runs[j]
                if min(b0, b1) - max(a0, a1) >= 2.0 * POUR_HW - 1e-6:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
    hw_px = int(math.ceil(POUR_HW / r))
    seeded: set[int] = set()
    for i, (kr, a, b, jy) in enumerate(runs):
        ia, ib = int(round((a - x0) / r)), int(round((b - x0) / r))
        j0, j1 = max(0, jy - hw_px), min(nyp, jy + hw_px + 1)
        if sm[j0:j1, max(0, ia - hw_px):min(nxp, ib + hw_px + 1)].any():
            seeded.add(find(i))
    area: dict[int, float] = {}
    for i, (kr, a, b, _) in enumerate(runs):
        area[find(i)] = area.get(find(i), 0.0) + (b - a + 2.0 * POUR_HW) * POUR_PITCH
    out: list[Segment] = []
    for i, (kr, a, b, jy) in enumerate(runs):
        root = find(i)
        if root in seeded and area[root] >= min_island_mm2:
            yv = round(float(gy[jy]), 4)
            out.append(Segment(net, layer, round(a, 4), yv, round(b, 4), yv, 2.0 * POUR_HW, pour=True))
    return out + spokes


def route_board_2layer(bw: float, bh: float, comps: list[Component]) -> tuple[list[Segment], list[Via], dict]:
    all_pads = [p for c in comps for p in c.pads]
    npth_holes = [p for p in all_pads if not p.plated and p.drill > 0.0]

    # 1. Zero pad collisions & zero SMT/THT courtyard collisions check
    min_pad_pad_clr = 999.0
    for i, a in enumerate(all_pads):
        for b in all_pads[i + 1:]:
            if a.ref == b.ref and (a.pin == b.pin or (a.net and a.net == b.net)):
                continue
            if a.layer != "both" and b.layer != "both" and a.layer != b.layer:
                continue
            if a.shape == "circle" and b.shape == "circle":
                dist = max(0.0, math.hypot(a.x - b.x, a.y - b.y) - (a.w + b.w) / 2.0)
            else:
                dx = max(0.0, abs(a.x - b.x) - (a.w + b.w) / 2.0)
                dy = max(0.0, abs(a.y - b.y) - (a.h + b.h) / 2.0)
                dist = math.hypot(dx, dy)
            min_pad_pad_clr = min(min_pad_pad_clr, dist)
            require(dist >= 0.195, f"Pad collision {a.ref}.{a.pin} vs {b.ref}.{b.pin}: {dist:.3f} mm")

    min_cy_clr = 999.0
    for i, ca in enumerate(comps):
        if ca.assembly == "MECH":
            continue
        ax, ay = ca.x + ca.cy_off[0], ca.y + ca.cy_off[1]
        ahw, ahh = ca.courtyard[0] / 2.0, ca.courtyard[1] / 2.0
        for cb in comps[i + 1:]:
            if cb.assembly == "MECH":
                continue
            bx, by = cb.x + cb.cy_off[0], cb.y + cb.cy_off[1]
            bhw, bhh = cb.courtyard[0] / 2.0, cb.courtyard[1] / 2.0
            dx = abs(ax - bx) - (ahw + bhw)
            dy = abs(ay - by) - (ahh + bhh)
            if dx < 0.0 and dy < 0.0:
                require(False, f"Courtyard overlap {ca.ref} vs {cb.ref}: overlap=({-dx:.2f}, {-dy:.2f}) mm")
            min_cy_clr = min(min_cy_clr, math.hypot(max(0.0, dx), max(0.0, dy)))

    nets_to_pads: dict[str, list[Pad]] = {}
    for p in all_pads:
        if p.is_subpad or not p.net or p.net == "NPTH" or p.net.startswith("NC_"):
            continue
        nets_to_pads.setdefault(p.net, []).append(p)

    g = 0.25
    nx = int(round(bw / g)) + 1
    ny = int(round(bh / g)) + 1

    def to_grid(x: float, y: float) -> tuple[int, int]:
        return (max(4, min(nx - 5, int(round(x / g)))), max(4, min(ny - 5, int(round(y / g)))))

    def from_grid(gx: int, gy: int) -> tuple[float, float]:
        return (round(gx * g, 3), round(gy * g, 3))

    CLR_MM = 0.18
    NPTH_KEEPOUT_R = 3.60
    segments: list[Segment] = []
    vias: list[Via] = []
    tr_occ: list[list[list[str | None]]] = [[[None] * ny for _ in range(nx)] for _ in range(2)]
    tr_hw:  list[list[list[float]]]      = [[[0.0]  * ny for _ in range(nx)] for _ in range(2)]
    placed_vias: list[Via] = []

    nbx = nx // 4 + 3
    nby = ny // 4 + 3
    pad_grid_bins: list[list[list[list[Pad]]]] = [[[[] for _ in range(nby)] for _ in range(nbx)] for _ in range(2)]
    for p in all_pads:
        layers = [0, 1] if p.layer == "both" else [0]
        bx0 = max(0, int((p.x - p.w / 2.0 - 1.5) / (g * 4)))
        bx1 = min(nbx - 1, int((p.x + p.w / 2.0 + 1.5) / (g * 4)))
        by0 = max(0, int((p.y - p.h / 2.0 - 1.5) / (g * 4)))
        by1 = min(nby - 1, int((p.y + p.h / 2.0 + 1.5) / (g * 4)))
        for l in layers:
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    pad_grid_bins[l][bx][by].append(p)

    via_bins: list[list[list[Via]]] = [[[] for _ in range(nby)] for _ in range(nbx)]

    def register_via(v: Via):
        placed_vias.append(v)
        bx0 = max(0, int((v.x - 2.0) / (g * 4)))
        bx1 = min(nbx - 1, int((v.x + 2.0) / (g * 4)))
        by0 = max(0, int((v.y - 2.0) / (g * 4)))
        by1 = min(nby - 1, int((v.y + 2.0) / (g * 4)))
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                via_bins[bx][by].append(v)

    def paint_pre_seg(net: str, layer_s: str, x0: float, y0: float, x1: float, y1: float, w: float):
        segments.append(Segment(net, layer_s, x0, y0, x1, y1, w))
        l = 0 if layer_s == "top" else 1
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist / (g * 0.5))))
        for st in range(steps + 1):
            t = st / steps
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            gx, gy = to_grid(px, py)
            rad = int(math.ceil((w / 2.0) / g))
            for ox in range(-rad, rad + 1):
                for oy in range(-rad, rad + 1):
                    tx, ty = gx + ox, gy + oy
                    if 0 <= tx < nx and 0 <= ty < ny:
                        if dist_pt_seg(tx * g, ty * g, x0, y0, x1, y1) <= w / 2.0 + 0.05:
                            if tr_occ[l][tx][ty] is None or tr_occ[l][tx][ty] == net:
                                tr_occ[l][tx][ty] = net
                                tr_hw[l][tx][ty] = max(tr_hw[l][tx][ty], w / 2.0)

    def pad_pos(ref: str, pin: str) -> tuple[float, float]:
        for p in all_pads:
            if p.ref == ref and p.pin == pin and not p.is_subpad:
                return (p.x, p.y)
        raise KeyError(f"Pad {ref}.{pin} not found")

    # ===== Pre-route: power trunks, U1 necks/escapes, thermal vias, then pre-route copper pours =====
    def add_via(net: str, x: float, y: float, od: float, drl: float):
        vo = Via(net, x, y, od, drl)
        vias.append(vo); register_via(vo)
        gx_, gy_ = to_grid(x, y)
        for l_ in (0, 1):
            if tr_occ[l_][gx_][gy_] is None or tr_occ[l_][gx_][gy_] == net:
                tr_occ[l_][gx_][gy_] = net
                tr_hw[l_][gx_][gy_] = max(tr_hw[l_][gx_][gy_], od / 2.0)
        return vo

    # 1) VBUS_IN: J1.1 -> F1.2 (2.0 mm top, 0 vias)
    j1_1, f1_2, f1_1 = pad_pos("J1", "1"), pad_pos("F1", "2"), pad_pos("F1", "1")
    paint_pre_seg("VBUS_IN", "top", j1_1[0], j1_1[1], f1_2[0], f1_2[1], 2.00)
    # 2) VBUS_FUSED: F1.1 -> D1.1 TVS (1.6 mm); F1.1 -> Q_REV drains via pour below
    d1_1 = pad_pos("D1", "1")
    paint_pre_seg("VBUS_FUSED", "top", f1_1[0], f1_1[1] - 1.0, d1_1[0], d1_1[1], 1.60)

    # 3) Bottom GND return bus J2.1 -> J1.2 (2.2 mm, 0 vias; both are PTH)
    j2_1, j1_2, j2_2 = pad_pos("J2", "1"), pad_pos("J1", "2"), pad_pos("J2", "2")
    bus_y = 9.00
    paint_pre_seg("GND", "bot", j2_1[0], j2_1[1], 16.50, j2_1[1], 2.20)
    paint_pre_seg("GND", "bot", 16.50, j2_1[1], 16.50, bus_y, 2.20)
    paint_pre_seg("GND", "bot", 16.50, bus_y, j1_2[0], bus_y, 2.20)
    paint_pre_seg("GND", "bot", j1_2[0], bus_y, j1_2[0], j1_2[1], 2.20)
    # Power-clamp GND ends: pad -> 0.8/0.4 via -> bus (shortest high-di/dt return)
    for ref, pin, vx_, vy_ in (("C_IN", "2", 48.50, 10.75), ("C_OUT", "2", 41.50, 10.05), ("D_INCL", "2", 52.30, 9.40),
                               ("D_OUT", "2", 37.00, 9.60), ("D1", "2", 65.15, 10.60), ("D2", "2", 19.50, 11.60)):
        pp = pad_pos(ref, pin)
        add_via("GND", vx_, vy_, 0.80, 0.40)
        paint_pre_seg("GND", "top", pp[0], pp[1], vx_, vy_, 0.80)
        if abs(vy_ - bus_y) > 1.0:
            paint_pre_seg("GND", "bot", vx_, vy_, vx_, bus_y, 1.00)

    # 4) U1 power-bar necks (0.30 mm, 0.20 mm from the neighbouring bar and corner tabs) -> pours flare from here
    u1_in_x, u1_out_x = 45.25, 44.75
    for nx_net, bx, outw in (("VBUS_15V", u1_in_x, +0.50), ("VPOGO_PLUS", u1_out_x, -0.50)):
        # straight 0.30 mm neck past the bar end + 45-deg outward flare starting 0.15 mm beyond the corner tabs
        paint_pre_seg(nx_net, "top", bx, 21.00, bx, 21.85, 0.30)
        paint_pre_seg(nx_net, "top", bx, 21.35, bx + outw, 21.85, 0.30)
        paint_pre_seg(nx_net, "top", bx, 19.00, bx, 18.15, 0.30)
        paint_pre_seg(nx_net, "top", bx, 18.65, bx + outw, 18.15, 0.30)

    # 5) U1 fine-pitch escapes straight into the pocket components (0.20 mm)
    esc = [
        ("EN_NODE",    [(45.90, 19.300), (46.65, 19.300), (47.45, 18.250), (49.00, 18.250), (49.00, 17.600)]),
        ("OVLO_NODE",  [(45.90, 19.775), (49.00, 19.775)]),
        ("OVLO_NODE",  [(49.00, 19.100), (49.00, 22.100)]),
        ("EFUSE_PG",   [(45.90, 20.225), (46.65, 20.225), (47.75, 20.500)]),
        ("EFUSE_PGTH", [(45.90, 20.700), (46.65, 20.700), (47.35, 21.450)]),
        ("DVDT_NODE",  [(44.10, 20.700), (43.35, 20.700), (41.95, 22.100), (41.20, 22.100)]),
        ("GND",        [(44.10, 20.225), (43.35, 20.225), (42.65, 20.400)]),
        ("ILM_NODE",   [(44.10, 19.775), (41.20, 19.775)]),
        ("ILM_NODE",   [(41.20, 17.600), (41.20, 20.600)]),
        ("ITIMER_NODE", [(44.10, 19.300), (43.35, 19.300), (42.15, 18.100), (42.15, 16.600), (41.70, 16.180), (41.20, 16.180)]),
        # C_ITIMER GND end -> pocket GND via
        ("GND",        [(39.60, 16.180), (38.85, 16.180), (38.25, 18.250)]),
    ]
    for net_s, pts in esc:
        for (ax, ay), (bx_, by_) in zip(pts, pts[1:]):
            paint_pre_seg(net_s, "top", ax, ay, bx_, by_, 0.20)
    u1_via_anchors: dict[str, tuple[float, float]] = {"EFUSE_PGTH": (47.35, 21.45), "EFUSE_PG": (47.75, 20.50),
                                                       "GND": (42.65, 20.40)}
    for net_s, (vx_, vy_) in u1_via_anchors.items():
        add_via(net_s, vx_, vy_, 0.60, 0.30)

    # 5b) Pocket vias on the 0.25 mm router grid (A* may change layer at an existing same-net via)
    pocket = [
        ("IMON_ADC", (38.25, 20.50), [(39.60, 20.60)]),
        ("GND",      (38.25, 22.25), [(39.60, 22.10)]),
        ("GND",      (38.25, 18.25), [(39.60, 19.10), (39.60, 17.60)]),
        ("GND",      (51.75, 18.25), [(50.60, 19.10), (50.60, 17.60)]),
        ("GND",      (51.75, 21.25), [(50.60, 20.60)]),
    ]
    for net_s, (vx_, vy_), tails in pocket:
        add_via(net_s, vx_, vy_, 0.60, 0.30)
        for tx_, ty_ in tails:
            paint_pre_seg(net_s, "top", tx_, ty_, vx_, vy_, 0.25)
    # R_OV1 top end straight into the IN ring (merged by the pour)
    paint_pre_seg("VBUS_15V", "top", 50.60, 22.10, 50.60, 23.70, 0.30)

    # 6) Q_REV gate escape under the SOP-8 body (pours then keep clear of it)
    qg = pad_pos("Q_REV", "4")
    rq1, rq2 = pad_pos("R_QG1", "2"), pad_pos("R_QG2", "1")
    paint_pre_seg("QREV_G", "top", qg[0], qg[1], 57.20, qg[1], 0.30)
    paint_pre_seg("QREV_G", "top", 57.20, qg[1], 57.20, rq1[1], 0.30)
    paint_pre_seg("QREV_G", "top", rq1[0], rq1[1], rq2[0], rq2[1], 0.30)

    # 7) OUT trunk to J2 (2.0 mm top) + D2 clamp sits on it
    paint_pre_seg("VPOGO_PLUS", "top", 35.00, j2_2[1], j2_2[0], j2_2[1], 2.00)

    # 8) Thermal vias (0.8/0.4 mm) tying the top IN/OUT flares to the bottom spreaders (TI §8.4.1)
    th_in = [(45.80, 22.50), (47.00, 23.70), (45.80, 23.90), (48.40, 24.60), (47.00, 25.20),
             (45.80, 17.50), (47.00, 16.30), (45.80, 16.10), (50.30, 15.40), (47.00, 14.80)]
    for vx_, vy_ in th_in:
        add_via("VBUS_15V", vx_, vy_, 0.80, 0.40)
        add_via("VPOGO_PLUS", round(90.0 - vx_, 3) if vx_ != 50.30 else 39.70, vy_ if vx_ != 50.30 else 14.40, 0.80, 0.40)

    # 9) Pre-route copper pours (top flares/rings + bottom spreaders). Router treats them as occupied copper.
    PRE_POURS = [
        ("VBUS_15V", "top", [(45.10, 21.00), (46.30, 21.00), (48.60, 23.30), (53.00, 23.30), (53.00, 18.90),
                             (56.00, 18.90), (56.00, 27.60), (45.10, 27.60)]),
        ("VBUS_15V", "top", [(45.10, 19.00), (46.30, 19.00), (48.60, 16.70), (53.00, 16.70), (53.00, 19.50),
                             (54.00, 19.50), (54.00, 13.60), (45.10, 13.60)]),
        ("VPOGO_PLUS", "top", [(44.90, 21.00), (43.70, 21.00), (41.40, 23.30), (37.00, 23.30), (37.00, 18.90),
                               (34.00, 18.90), (34.00, 27.60), (38.60, 27.60), (38.60, 26.55), (41.80, 26.55),
                               (41.80, 27.60), (44.90, 27.60)]),
        ("VPOGO_PLUS", "top", [(44.90, 19.00), (43.70, 19.00), (42.50, 17.80), (42.50, 15.30), (38.60, 15.30),
                               (38.60, 16.70), (37.00, 16.70), (37.00, 19.50), (35.50, 19.50), (35.50, 13.60),
                               (44.90, 13.60)]),
        ("VBUS_FUSED", "top", [(58.95, 18.30), (64.00, 18.30), (64.00, 25.70), (58.95, 25.70)]),
        ("VBUS_15V", "bot", [(45.10, 21.30), (46.30, 21.30), (48.60, 23.60), (56.00, 23.60), (56.00, 27.60), (45.10, 27.60)]),
        ("VBUS_15V", "bot", [(45.10, 18.70), (46.30, 18.70), (48.60, 16.40), (53.50, 16.40), (53.50, 12.00), (45.10, 12.00)]),
        ("VPOGO_PLUS", "bot", [(44.90, 21.30), (43.70, 21.30), (41.40, 23.60), (34.00, 23.60), (34.00, 27.60), (44.90, 27.60)]),
        ("VPOGO_PLUS", "bot", [(44.90, 18.70), (43.70, 18.70), (41.40, 16.40), (36.50, 16.40), (36.50, 12.00), (44.90, 12.00)]),
    ]
    pour_direct = {("U1", "5"), ("U1", "6")}
    pour_stats: dict[str, float] = {}
    for pnet, play, poly in PRE_POURS:
        strokes = pour_fill(pnet, play, poly, bw, bh, all_pads, segments, vias, pour_direct)
        require(len(strokes) > 0, f"Empty pre-route pour {pnet}/{play}")
        for s in strokes:
            paint_pre_seg(s.net, s.layer, s.x0, s.y0, s.x1, s.y1, s.w)
            segments[-1].pour = True
        key = f"{pnet}:{play}"
        pour_stats[key] = pour_stats.get(key, 0.0) + sum((s.x1 - s.x0 + s.w) * POUR_PITCH for s in strokes)

    # Pre-route check helpers for A* router
    # Bottom-layer keepout under U1 (between the IN/OUT spreaders): reserved for the U1 GND via's plane connection
    U1_BOT_KEEPOUT = (40.5, 18.4, 46.2, 21.6)   # west of the IN-side PG/PGTH escape vias

    def in_u1_keepout(xm: float, ym: float, net: str) -> bool:
        x0_, y0_, x1_, y1_ = U1_BOT_KEEPOUT
        return net != "GND" and x0_ <= xm <= x1_ and y0_ <= ym <= y1_

    def cell_clear(l: int, gx: int, gy: int, net: str, hw: float, target_pads: set[tuple[str, str]]) -> bool:
        if gx < 3 or gx > nx - 4 or gy < 3 or gy > ny - 4:
            return False
        xm, ym = gx * g, gy * g
        if l == 1 and in_u1_keepout(xm, ym, net):
            return False
        for h in npth_holes:
            if math.hypot(xm - h.x, ym - h.y) < NPTH_KEEPOUT_R + hw:
                return False
        rad = max(1, int(math.ceil((hw + CLR_MM + 1.15) / g)))
        for ox in range(-rad, rad + 1):
            tx = gx + ox
            if tx < 0 or tx >= nx:
                continue
            row_o, row_h = tr_occ[l][tx], tr_hw[l][tx]
            for oy in range(-rad, rad + 1):
                ty = gy + oy
                if ty < 0 or ty >= ny:
                    continue
                on = row_o[ty]
                if on is not None and on != net:
                    if math.hypot(ox * g, oy * g) < hw + row_h[ty] + CLR_MM:
                        return False
        bx, by = gx // 4, gy // 4
        for p in pad_grid_bins[l][bx][by]:
            if p.net == net and (p.ref, p.pin) in target_pads:
                continue
            if p.net == net:
                continue
            if dist_pt_pad(xm, ym, p) < hw + CLR_MM:
                return False
        for v in via_bins[bx][by]:
            if v.net == net:
                continue
            if math.hypot(xm - v.x, ym - v.y) < hw + v.od / 2.0 + CLR_MM:
                return False
        return True

    def via_clear(xm: float, ym: float, net: str, v_od: float, v_drl: float) -> bool:
        if xm < 1.2 or xm > bw - 1.2 or ym < 1.2 or ym > bh - 1.2:
            return False
        if in_u1_keepout(xm, ym, net):
            return False
        for h in npth_holes:
            if math.hypot(xm - h.x, ym - h.y) < NPTH_KEEPOUT_R + v_od / 2.0:
                return False
        bx, by = int(xm / g) // 4, int(ym / g) // 4
        for l in (0, 1):
            for p in pad_grid_bins[l][bx][by]:
                if p.drill == 0.0 and p.plated:
                    if dist_pt_pad(xm, ym, p) < v_od / 2.0 + 0.14:
                        return False
                if p.drill > 0.0:
                    eff_r = (p.drill + max(abs(p.slot_dx), abs(p.slot_dy))) / 2.0
                    if math.hypot(xm - p.x, ym - p.y) < eff_r + v_drl / 2.0 + 0.35:
                        return False
                if p.net != net and dist_pt_pad(xm, ym, p) < v_od / 2.0 + CLR_MM:
                    return False
        for v in via_bins[bx][by]:
            if math.hypot(xm - v.x, ym - v.y) < (v.drill + v_drl) / 2.0 + 0.35:
                return False
            if v.net != net and math.hypot(xm - v.x, ym - v.y) < (v.od + v_od) / 2.0 + CLR_MM:
                return False
        gx, gy = int(round(xm / g)), int(round(ym / g))
        rad = max(2, int(math.ceil((v_od / 2.0 + CLR_MM + 1.15) / g)))
        for l in (0, 1):
            for ox in range(-rad, rad + 1):
                tx = gx + ox
                if tx < 0 or tx >= nx:
                    continue
                for oy in range(-rad, rad + 1):
                    ty = gy + oy
                    if ty < 0 or ty >= ny:
                        continue
                    on = tr_occ[l][tx][ty]
                    if on is not None and on != net:
                        if math.hypot(ox * g, oy * g) < v_od / 2.0 + tr_hw[l][tx][ty] + CLR_MM:
                            return False
        return True

    # Route remaining nets via 2-layer A* (skip pre-connected U1 pin pads by using their escape vias as anchor pads!)
    def net_width(net: str) -> tuple[float, float, float]:
        if net in ("VBUS_IN", "VBUS_FUSED", "VBUS_15V", "VPOGO_PLUS", "GND", "BULK_P"):
            return (0.50, 0.70, 0.35)
        if net in ("VBUS_PROT", "EXP_PROT", "VBUS_EXP", "LDO_IN", "+3V3_SYS", "+3V3_SW"):
            return (0.35, 0.60, 0.30)
        return (0.25, 0.60, 0.30)

    # Groups of pads already joined by pre-route copper (pours, trunks, escapes)
    pre_groups: list[tuple[str, list[tuple[str, str]]]] = [
        ("VBUS_IN",    [("J1", "1"), ("F1", "2")]),
        ("VBUS_FUSED", [("F1", "1"), ("D1", "1"), ("Q_REV", "5"), ("Q_REV", "6"), ("Q_REV", "7"), ("Q_REV", "8")]),
        ("VBUS_15V",   [("Q_REV", "1"), ("Q_REV", "2"), ("Q_REV", "3"), ("U1", "5"), ("C_IN", "1"), ("R_OV1", "2"), ("D_INCL", "1")]),
        ("VPOGO_PLUS", [("U1", "6"), ("C_OUT", "1"), ("D_OUT", "1"), ("D2", "1"), ("J2", "2")]),
        ("GND",        [("J2", "1"), ("J1", "2"), ("C_IN", "2"), ("C_OUT", "2"), ("D_OUT", "2"), ("D1", "2"), ("D2", "2"), ("D_INCL", "2")]),
        ("EN_NODE",    [("U1", "1"), ("R_UV2A", "1")]),
        ("OVLO_NODE",  [("U1", "2"), ("R_OV2A", "1"), ("R_OV2B", "1"), ("R_OV1", "1")]),
        ("DVDT_NODE",  [("U1", "7"), ("C_DVDT", "2")]),
        ("ILM_NODE",   [("U1", "9"), ("R_ILM1", "2"), ("R_ILM2", "2"), ("R_IMON_S", "2")]),
        ("ITIMER_NODE", [("U1", "10"), ("C_ITIMER", "2")]),
        ("QREV_G",     [("Q_REV", "4"), ("R_QG1", "2"), ("R_QG2", "1")]),
    ]
    # GND via-drops: every small SMT GND pad gets its own 0.6/0.3 via to the GND planes (poured after routing);
    # this keeps GND out of the signal-routing congestion. Plane connectivity is re-proven from the Gerbers.
    pocket_gnd = {("C_DVDT", "1"), ("R_ILM1", "1"), ("R_ILM2", "1"), ("R_UV2A", "2"), ("R_OV2A", "2"), ("R_OV2B", "2"), ("U1", "8"), ("C_ITIMER", "1")}
    bus_gnd = {(r_, p_) for gnet, members in pre_groups if gnet == "GND" for r_, p_ in members}
    gnd_dropped: list[tuple[str, str]] = sorted(pocket_gnd)
    gnd_drop_fail: list[str] = []
    for p in all_pads:
        if (p.net != "GND" or p.drill > 0.0 or p.is_subpad or p.is_fiducial or p.ref == "U1"
                or (p.ref, p.pin) in bus_gnd or (p.ref, p.pin) in pocket_gnd):
            continue
        placed = False
        reach = max(p.w, p.h) / 2.0
        for dist_ in (reach + 0.50, reach + 0.75, reach + 1.00, reach + 1.25):
            for ang in (270, 90, 180, 0, 225, 315, 135, 45):
                cx_ = round((p.x + dist_ * math.cos(math.radians(ang))) / g) * g
                cy_ = round((p.y + dist_ * math.sin(math.radians(ang))) / g) * g
                if not via_clear(cx_, cy_, "GND", 0.60, 0.30):
                    continue
                n_st = max(2, int(math.hypot(cx_ - p.x, cy_ - p.y) / (g * 0.5)))
                ok_ = True
                for st in range(n_st + 1):
                    tx_ = p.x + (cx_ - p.x) * st / n_st
                    ty_ = p.y + (cy_ - p.y) * st / n_st
                    gx_, gy_ = to_grid(tx_, ty_)
                    if dist_pt_pad(tx_, ty_, p) <= 1e-6:
                        continue
                    if not cell_clear(0, gx_, gy_, "GND", 0.15, {(p.ref, p.pin)}):
                        ok_ = False; break
                if not ok_:
                    continue
                add_via("GND", cx_, cy_, 0.60, 0.30)
                paint_pre_seg("GND", "top", p.x, p.y, cx_, cy_, 0.30)
                gnd_dropped.append((p.ref, p.pin))
                placed = True
                break
            if placed:
                break
        if not placed:
            gnd_drop_fail.append(f"{p.ref}.{p.pin}")
    pre_groups.append(("GND", [("J2", "1")] + gnd_dropped))

    pre_connected_pairs: set[tuple[str, str, str, str, str]] = set()
    for gnet, members in pre_groups:
        for (ra, pa), (rb, pb) in itertools.combinations(members, 2):
            pre_connected_pairs.add((gnet, ra, pa, rb, pb))
    grouped = {(gnet, r_, p_) for gnet, members in pre_groups for r_, p_ in members}

    order_nets = sorted(
        [n for n, ps in nets_to_pads.items() if len(ps) >= 2],
        key=lambda n: (0 if n not in ("GND", "+3V3_SYS", "VBUS_PROT", "VBUS_15V", "VPOGO_PLUS") else 1,
                       -1 if n == "EFUSE_PGTH" else 0,   # both U1 pin-3/4 nets leave through the same corridor
                       len(nets_to_pads[n]))
    )

    grid_vias: dict[tuple[int, int], str] = {}
    for v_ in vias:
        gx_, gy_ = v_.x / g, v_.y / g
        if abs(gx_ - round(gx_)) < 1e-6 and abs(gy_ - round(gy_)) < 1e-6:
            grid_vias[(int(round(gx_)), int(round(gy_)))] = v_.net

    for net in order_nets:
        pads_raw = nets_to_pads[net]
        # U1 fine-pitch pins are never A* endpoints: either their escape via is the anchor, or a pre-connected
        # pocket component pad stands in for them.
        pads_eff: list[Pad] = []
        for p in pads_raw:
            if p.ref == "U1":
                if net in u1_via_anchors:
                    vx, vy = u1_via_anchors[net]
                    pads_eff.append(Pad(p.ref, p.pin, vx, vy, 0.60, 0.60, "circle", "both", 0.30, 0.0, 0.0, net))
                else:
                    require((net, p.ref, p.pin) in grouped, f"U1.{p.pin} ({net}) has no escape anchor")
            else:
                pads_eff.append(p)

        # Build MST edges, skipping pre-connected pairs
        parent = list(range(len(pads_eff)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj: parent[ri] = rj

        for i in range(len(pads_eff)):
            for j in range(i + 1, len(pads_eff)):
                a, b = pads_eff[i], pads_eff[j]
                if ((net, a.ref, a.pin, b.ref, b.pin) in pre_connected_pairs or
                        (net, b.ref, b.pin, a.ref, a.pin) in pre_connected_pairs):
                    union(i, j)

        cand_edges = []
        for i in range(len(pads_eff)):
            for j in range(i + 1, len(pads_eff)):
                d = math.hypot(pads_eff[i].x - pads_eff[j].x, pads_eff[i].y - pads_eff[j].y)
                cand_edges.append((d, i, j))
        cand_edges.sort()

        mst_edges = []
        for _, i, j in cand_edges:
            if find(i) != find(j):
                union(i, j)
                mst_edges.append((pads_eff[i], pads_eff[j]))

        base_w, v_od, v_drl = net_width(net)

        for pu, pv in mst_edges:
            sgx, sgy = to_grid(pu.x, pu.y)
            tgx, tgy = to_grid(pv.x, pv.y)
            tp_set = {(pu.ref, pu.pin), (pv.ref, pv.pin)}
            found = None
            used_w = base_w

            for try_w in (base_w, 0.25, 0.20):
                hw = try_w / 2.0
                start_layers = [1, 0] if pu.layer == "both" else [0]
                goal_layers = {0, 1} if pv.layer == "both" else {0}
                pq = []
                gscore: dict[tuple[int, int, int], int] = {}
                came: dict[tuple[int, int, int], tuple[int, int, int] | None] = {}

                for sl in start_layers:
                    st = (sl, sgx, sgy)
                    gscore[st] = 0
                    came[st] = None
                    heapq.heappush(pq, (10 * (abs(sgx - tgx) + abs(sgy - tgy)), 0, st))

                # Allow entering start/goal pad cells
                end_pts = {(sgx, sgy), (tgx, tgy)}
                steps_lim = 400000
                it = 0
                while pq and it < steps_lim:
                    it += 1
                    _, gc, cur = heapq.heappop(pq)
                    if gc > gscore.get(cur, 10**9):
                        continue
                    cl, cx, cy = cur
                    if cx == tgx and cy == tgy and cl in goal_layers:
                        found = cur
                        used_w = try_w
                        break

                    # 4-way grid moves + layer switch via
                    nbrs = [
                        (cl, cx + 1, cy, 10),
                        (cl, cx - 1, cy, 10),
                        (cl, cx, cy + 1, 10),
                        (cl, cx, cy - 1, 10),
                        (1 - cl, cx, cy, 45),
                    ]
                    for nl, nx_, ny_, cost in nbrs:
                        if nx_ < 3 or nx_ > nx - 4 or ny_ < 3 or ny_ > ny - 4:
                            continue
                        if nl != cl:
                            # Layer change: must be at PTH pad, an existing same-net grid via, OR a clear via spot
                            at_pth = ((cx == sgx and cy == sgy and pu.layer == "both") or
                                      (cx == tgx and cy == tgy and pv.layer == "both") or
                                      grid_vias.get((cx, cy)) == net)
                            if not at_pth and not via_clear(cx * g, cy * g, net, v_od, v_drl):
                                continue
                        else:
                            if (nx_, ny_) not in end_pts:
                                if not cell_clear(nl, nx_, ny_, net, hw, tp_set):
                                    continue
                        ng = gc + cost
                        nxt = (nl, nx_, ny_)
                        if ng < gscore.get(nxt, 10**9):
                            gscore[nxt] = ng
                            came[nxt] = cur
                            heapq.heappush(pq, (ng + 10 * (abs(nx_ - tgx) + abs(ny_ - tgy)), ng, nxt))
                if found is not None:
                    break
            if found is None:
                render_pcb_png("/tmp/v18_router_fail.png", f"ROUTER FAIL {net}", bw, bh, comps, segments, vias)
            require(found is not None, f"Router failed on {net} ({pu.ref}.{pu.pin} -> {pv.ref}.{pv.pin})")

            path = []
            cur = found
            while cur is not None:
                path.append(cur); cur = came[cur]
            path.reverse()

            for nl, cx, cy in path:
                if tr_occ[nl][cx][cy] is None or tr_occ[nl][cx][cy] == net:
                    tr_occ[nl][cx][cy] = net
                    tr_hw[nl][cx][cy] = max(tr_hw[nl][cx][cy], used_w / 2.0)

            sx0, sy0 = from_grid(path[0][1], path[0][2])
            if math.hypot(pu.x - sx0, pu.y - sy0) > 1e-3:
                segments.append(Segment(net, "top" if path[0][0] == 0 else "bot", pu.x, pu.y, sx0, sy0, used_w))

            run_s = path[0]
            prev = path[0]
            for nxt in path[1:]:
                if nxt[0] != prev[0]:
                    if run_s != prev:
                        x0, y0 = from_grid(run_s[1], run_s[2])
                        x1, y1 = from_grid(prev[1], prev[2])
                        segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, used_w))
                    at_pth = ((prev[1] == sgx and prev[2] == sgy and pu.layer == "both") or
                              (prev[1] == tgx and prev[2] == tgy and pv.layer == "both") or
                              grid_vias.get((prev[1], prev[2])) == net)
                    if not at_pth:
                        vx, vy = from_grid(prev[1], prev[2])
                        if not any(v_.net == net and abs(v_.x - vx) < 1e-3 and abs(v_.y - vy) < 1e-3 for v_ in placed_vias):
                            vo = Via(net, vx, vy, v_od, v_drl)
                            vias.append(vo); register_via(vo)
                        for l in (0, 1):
                            if tr_occ[l][prev[1]][prev[2]] is None or tr_occ[l][prev[1]][prev[2]] == net:
                                tr_occ[l][prev[1]][prev[2]] = net
                                tr_hw[l][prev[1]][prev[2]] = max(tr_hw[l][prev[1]][prev[2]], v_od / 2.0)
                    run_s = nxt
                else:
                    if run_s != prev and ((prev[1] - run_s[1] == 0) != (nxt[1] - prev[1] == 0) or
                                          (prev[2] - run_s[2] == 0) != (nxt[2] - prev[2] == 0)):
                        x0, y0 = from_grid(run_s[1], run_s[2])
                        x1, y1 = from_grid(prev[1], prev[2])
                        segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, used_w))
                        run_s = prev
                prev = nxt
            if run_s != prev:
                x0, y0 = from_grid(run_s[1], run_s[2])
                x1, y1 = from_grid(prev[1], prev[2])
                segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, used_w))
            ex0, ey0 = from_grid(found[1], found[2])
            if math.hypot(pv.x - ex0, pv.y - ey0) > 1e-3:
                segments.append(Segment(net, "top" if found[0] == 0 else "bot", ex0, ey0, pv.x, pv.y, used_w))

    # 1a. Prune unused pre-placed signal vias and dead-end trace stubs (iterate to a fixed point)
    def _touch_targets():
        bins: dict[tuple[str, int, int], list] = {}
        def put(layer_, xa, ya, xb, yb, obj):
            for ix in range(int(math.floor(xa)), int(math.floor(xb)) + 1):
                for iy in range(int(math.floor(ya)), int(math.floor(yb)) + 1):
                    bins.setdefault((layer_, ix, iy), []).append(obj)
        for i_, s in enumerate(segments):
            m = s.w / 2.0 + 0.1
            put(s.layer, min(s.x0, s.x1) - m, min(s.y0, s.y1) - m, max(s.x0, s.x1) + m, max(s.y0, s.y1) + m, ("S", i_))
        for p in all_pads:
            if not p.plated:
                continue
            for l_ in (("top", "bot") if p.layer == "both" else (p.layer,)):
                put(l_, p.x - p.w / 2 - 0.1, p.y - p.h / 2 - 0.1, p.x + p.w / 2 + 0.1, p.y + p.h / 2 + 0.1, ("P", p))
        for i_, v in enumerate(vias):
            for l_ in ("top", "bot"):
                put(l_, v.x - v.od / 2 - 0.1, v.y - v.od / 2 - 0.1, v.x + v.od / 2 + 0.1, v.y + v.od / 2 + 0.1, ("V", i_))
        return bins

    def _touching(bins, layer_, x, y, net, skip_seg=-1, skip_via=-1) -> bool:
        for kind, obj in bins.get((layer_, int(math.floor(x)), int(math.floor(y))), ()):
            if kind == "S":
                if obj == skip_seg or segments[obj].net != net:
                    continue
                s = segments[obj]
                if dist_pt_seg(x, y, s.x0, s.y0, s.x1, s.y1) <= s.w / 2.0 + 1e-3:
                    return True
            elif kind == "P":
                if obj.net == net and dist_pt_pad(x, y, obj) <= 1e-3:
                    return True
            else:
                if obj == skip_via or vias[obj].net != net:
                    continue
                v = vias[obj]
                if math.hypot(x - v.x, y - v.y) <= v.od / 2.0 + 1e-3:
                    return True
        return False

    def _via_layer_used(bins, vi, layer_) -> bool:
        v = vias[vi]
        for kind, obj in bins.get((layer_, int(math.floor(v.x)), int(math.floor(v.y))), ()):
            if kind == "S" and segments[obj].net == v.net:
                s = segments[obj]
                if dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) <= s.w / 2.0 + v.od / 2.0 - 0.05:
                    return True
            elif kind == "P" and obj.net == v.net and dist_pt_pad(v.x, v.y, obj) <= v.od / 2.0:
                return True
        return False

    pruned_vias, pruned_segs = 0, 0
    while True:
        bins = _touch_targets()
        dead_v = [i_ for i_, v in enumerate(vias) if v.net != "GND"
                  and not (_via_layer_used(bins, i_, "top") and _via_layer_used(bins, i_, "bot"))]
        dead_s = []
        for i_, s in enumerate(segments):
            if s.pour:
                continue
            for (ex, ey) in ((s.x0, s.y0), (s.x1, s.y1)):
                if not _touching(bins, s.layer, ex, ey, s.net, skip_seg=i_):
                    dead_s.append(i_)
                    break
        if not dead_v and not dead_s:
            break
        dv, ds = set(dead_v), set(dead_s)
        vias[:] = [v for i_, v in enumerate(vias) if i_ not in dv]
        segments[:] = [s for i_, s in enumerate(segments) if i_ not in ds]
        pruned_vias += len(dv)
        pruned_segs += len(ds)

    # 1b. Post-route GND planes (bottom first, then top). Small SMT pads stay relieved (joined by their trace).
    tht_gnd_relief = {(p.ref, p.pin) for p in all_pads if p.net == "GND" and p.drill > 0.0 and p.plated}
    spoke_log: dict[str, int] = {}
    for play in ("bot", "top"):
        strokes = pour_fill("GND", play, [(0.0, 0.0), (bw, 0.0), (bw, bh), (0.0, bh)], bw, bh,
                            all_pads, segments, vias, set(), min_island_mm2=1.5,
                            relief=tht_gnd_relief, spoke_log=spoke_log)
        segments.extend(strokes)
        pour_stats[f"GND:{play}"] = sum((s.x1 - s.x0 + s.w) * POUR_PITCH for s in strokes)

    # 2. COMPLETE 10-WAY EXACT GEOMETRIC DRC (spatially bucketed, exact distances)
    DRC_MIN = 0.14
    DRILL_EDGE_MIN = 0.30
    plated_pads = [p for p in all_pads if p.plated]
    min_ps, min_ss, min_vp, min_vs, min_vv = 999.0, 999.0, 999.0, 999.0, 999.0
    min_vip_clr = 999.0
    min_npth_cu = 999.0
    min_drill_edge = 999.0
    dup_drills = 0
    viols: list[str] = []
    CELL = 1.0

    def cells_for_box(xa, ya, xb, yb):
        for ix in range(int(math.floor(xa / CELL)), int(math.floor(xb / CELL)) + 1):
            for iy in range(int(math.floor(ya / CELL)), int(math.floor(yb / CELL)) + 1):
                yield ix, iy

    seg_bins: dict[tuple[str, int, int], list[int]] = {}
    for i, s in enumerate(segments):
        m = s.w / 2.0 + DRC_MIN
        for c in cells_for_box(min(s.x0, s.x1) - m, min(s.y0, s.y1) - m, max(s.x0, s.x1) + m, max(s.y0, s.y1) + m):
            seg_bins.setdefault((s.layer,) + c, []).append(i)

    def segs_near(layer_set, xa, ya, xb, yb) -> set[int]:
        out: set[int] = set()
        for c in cells_for_box(xa, ya, xb, yb):
            for l_ in layer_set:
                out.update(seg_bins.get((l_,) + c, ()))
        return out

    for p in plated_pads:
        lset = ("top", "bot") if p.layer == "both" else (p.layer,)
        for i in segs_near(lset, p.x - p.w / 2 - 1.5, p.y - p.h / 2 - 1.5, p.x + p.w / 2 + 1.5, p.y + p.h / 2 + 1.5):
            s = segments[i]
            if p.net == s.net:
                continue
            d = dist_seg_pad_copper(s, p)
            min_ps = min(min_ps, d)
            if d < DRC_MIN:
                viols.append(f"pad-seg {p.ref}.{p.pin} vs {s.net}{'(pour)' if s.pour else ''} d={d:.3f}")
    for h in npth_holes:
        rr = h.drill / 2.0 + 2.5
        for i in segs_near(("top", "bot"), h.x - rr, h.y - rr, h.x + rr, h.y + rr):
            s = segments[i]
            d = dist_pt_seg(h.x, h.y, s.x0, s.y0, s.x1, s.y1) - s.w / 2.0 - h.drill / 2.0
            min_npth_cu = min(min_npth_cu, d)
            if d < 1.80:
                viols.append(f"npth-seg {h.ref} vs {s.net} d={d:.3f}")

    seen_pairs: set[tuple[int, int]] = set()
    for key, idxs in seg_bins.items():
        n_ = len(idxs)
        for a_i in range(n_):
            ia = idxs[a_i]
            a = segments[ia]
            for b_i in range(a_i + 1, n_):
                ib = idxs[b_i]
                b = segments[ib]
                if a.net == b.net:
                    continue
                pk = (ia, ib) if ia < ib else (ib, ia)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                d = dist_seg_seg_copper(a, b)
                min_ss = min(min_ss, d)
                if d < DRC_MIN:
                    viols.append(f"seg-seg {a.net} vs {b.net} d={d:.3f}")

    for v in vias:
        for p in all_pads:
            if abs(p.x - v.x) > 6.0 or abs(p.y - v.y) > 6.0:
                continue
            if p.drill == 0.0 and p.plated:
                d_vip = dist_pt_pad(v.x, v.y, p) - v.od / 2.0
                min_vip_clr = min(min_vip_clr, d_vip)
                if d_vip < 0.10:
                    viols.append(f"via-in-smt-pad {v.net} vs {p.ref}.{p.pin} d={d_vip:.3f}")
            if p.net == v.net:
                continue
            d = dist_pt_pad(v.x, v.y, p) - v.od / 2.0
            min_vp = min(min_vp, d)
            if d < DRC_MIN:
                viols.append(f"via-pad {v.net} vs {p.ref}.{p.pin} d={d:.3f}")
        for h in npth_holes:
            d = math.hypot(v.x - h.x, v.y - h.y) - v.od / 2.0 - h.drill / 2.0
            min_npth_cu = min(min_npth_cu, d)
            if d < 1.80:
                viols.append(f"npth-via {h.ref} vs {v.net} d={d:.3f}")
        for i in segs_near(("top", "bot"), v.x - 2.0, v.y - 2.0, v.x + 2.0, v.y + 2.0):
            s = segments[i]
            if s.net == v.net:
                continue
            d = dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) - (v.od / 2.0 + s.w / 2.0)
            min_vs = min(min_vs, d)
            if d < DRC_MIN:
                viols.append(f"via-seg {v.net} vs {s.net} d={d:.3f}")

    for i, a in enumerate(vias):
        for b in vias[i + 1:]:
            if a.net == b.net:
                continue
            d = math.hypot(a.x - b.x, a.y - b.y) - (a.od + b.od) / 2.0
            min_vv = min(min_vv, d)
            if d < DRC_MIN:
                viols.append(f"via-via {a.net} vs {b.net} d={d:.3f}")

    # Board-edge copper clearance (>= 0.30 mm to the routed outline)
    min_edge_cu = 999.0
    for s in segments:
        e_ = min(min(s.x0, s.x1), min(s.y0, s.y1), bw - max(s.x0, s.x1), bh - max(s.y0, s.y1)) - s.w / 2.0
        min_edge_cu = min(min_edge_cu, e_)
        if e_ < 0.30:
            viols.append(f"edge-seg {s.net} d={e_:.3f}")

    all_holes = [(p.x, p.y, p.drill + max(abs(p.slot_dx), abs(p.slot_dy)), f"{p.ref}.{p.pin}") for p in all_pads if p.drill > 0.0] + \
                [(v.x, v.y, v.drill, f"VIA({v.net})") for v in vias]
    for i in range(len(all_holes)):
        x1, y1, d1, l1 = all_holes[i]
        for j in range(i + 1, len(all_holes)):
            x2, y2, d2, l2 = all_holes[j]
            dc = math.hypot(x1 - x2, y1 - y2)
            if dc < 1e-3:
                dup_drills += 1
                viols.append(f"dup-drill {l1} & {l2}")
            edge = dc - (d1 + d2) / 2.0
            min_drill_edge = min(min_drill_edge, edge)
            if edge < DRILL_EDGE_MIN:
                viols.append(f"drill-drill {l1} vs {l2} edge={edge:.3f}")

    # Dangling-copper checks on the final artwork: every routed segment end and both layers of every via must touch
    # same-net copper (GND vias must land in a GND plane, not inside another net's pour).
    bins = _touch_targets()
    for i_, s in enumerate(segments):
        if s.pour:
            continue
        for (ex, ey) in ((s.x0, s.y0), (s.x1, s.y1)):
            if not _touching(bins, s.layer, ex, ey, s.net, skip_seg=i_):
                viols.append(f"dangling-end {s.net} {s.layer} ({ex:.2f},{ey:.2f})")
    for i_, v in enumerate(vias):
        for l_ in ("top", "bot"):
            if not _via_layer_used(bins, i_, l_):
                viols.append(f"via-unconnected {v.net} {l_} ({v.x:.2f},{v.y:.2f})")
    for p in all_pads:
        if (p.ref, p.pin) in tht_gnd_relief:
            n_tot = spoke_log.get(f"{p.ref}.{p.pin}:top", 0) + spoke_log.get(f"{p.ref}.{p.pin}:bot", 0)
            if n_tot < 2:
                viols.append(f"relief-spokes {p.ref}.{p.pin} only {n_tot}")
    require(len(viols) == 0, f"10-Way DRC FAILED ({len(viols)}): " + "; ".join(viols[:12]))

    # 3. Power-path continuity on the intended layer (trunk segments >= min width, plus pour strokes)
    def check_trunk(net_name: str, sr: str, sp: str, dr: str, dp: str, min_w: float, layer_only: str | None) -> bool:
        w_segs = [s for s in segments if s.net == net_name and (s.pour or s.w >= min_w - 1e-3)
                  and (layer_only is None or s.layer == layer_only)]
        w_pads = [p for p in all_pads if p.net == net_name and not p.is_subpad]
        si = next(i for i, p in enumerate(w_pads) if p.ref == sr and p.pin == sp)
        di = next(i for i, p in enumerate(w_pads) if p.ref == dr and p.pin == dp)
        bins: dict[tuple[int, int], list[int]] = {}
        for i, s in enumerate(w_segs):
            m = s.w / 2.0 + 0.05
            for c in cells_for_box(min(s.x0, s.x1) - m, min(s.y0, s.y1) - m, max(s.x0, s.x1) + m, max(s.y0, s.y1) + m):
                bins.setdefault(c, []).append(i)
        q = [("P", si)]; vis = {("P", si)}
        while q:
            k, idx = q.pop()
            if k == "P" and idx == di:
                return True
            if k == "P":
                p = w_pads[idx]
                cand = set()
                for c in cells_for_box(p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2):
                    cand.update(bins.get(c, ()))
                for sj in cand:
                    s = w_segs[sj]
                    if ("S", sj) not in vis and (p.layer == "both" or p.layer == s.layer) and dist_seg_pad_copper(s, p) <= 0.03:
                        vis.add(("S", sj)); q.append(("S", sj))
            else:
                s = w_segs[idx]
                for pi, p in enumerate(w_pads):
                    if ("P", pi) not in vis and (p.layer == "both" or p.layer == s.layer) and dist_seg_pad_copper(s, p) <= 0.03:
                        vis.add(("P", pi)); q.append(("P", pi))
                cand = set()
                m = s.w / 2.0 + 0.05
                for c in cells_for_box(min(s.x0, s.x1) - m, min(s.y0, s.y1) - m, max(s.x0, s.x1) + m, max(s.y0, s.y1) + m):
                    cand.update(bins.get(c, ()))
                for sj in cand:
                    s2 = w_segs[sj]
                    if ("S", sj) not in vis and s.layer == s2.layer and dist_seg_seg_copper(s, s2) <= 0.03:
                        vis.add(("S", sj)); q.append(("S", sj))
        return False

    trunks = [
        ("VBUS_IN",    "J1", "1", "F1", "2", 1.80, "top"),
        ("VBUS_FUSED", "F1", "1", "Q_REV", "5", 1.50, "top"),
        ("VBUS_FUSED", "F1", "1", "D1", "1", 1.50, "top"),
        ("VBUS_15V",   "Q_REV", "1", "U1", "5", 0.30, "top"),
        ("VBUS_15V",   "Q_REV", "1", "C_IN", "1", 0.30, "top"),
        ("VPOGO_PLUS", "U1", "6", "J2", "2", 0.30, "top"),
        ("VPOGO_PLUS", "U1", "6", "D_OUT", "1", 0.30, "top"),
        ("VPOGO_PLUS", "U1", "6", "C_OUT", "1", 0.30, "top"),
        ("GND",        "J2", "1", "J1", "2", 2.00, "bot"),
    ]
    trunk_res = {}
    for nn, sr, sp, dr, dp, mw, lyr in trunks:
        ok = check_trunk(nn, sr, sp, dr, dp, mw, lyr)
        trunk_res[f"{nn}:{sr}.{sp}->{dr}.{dp}(>={mw}mm/pour,{lyr})"] = ok
        if not ok:
            render_pcb_png("/tmp/v18_trunk_fail.png", f"TRUNK FAIL {nn}", bw, bh, comps,
                           [s for s in segments if s.net == nn and s.layer == lyr], vias)
        require(ok, f"High-current path continuity FAILED: {nn} {sr}.{sp}->{dr}.{dp}")

    therm_vias_in = sum(1 for v in vias if v.net == "VBUS_15V" and v.drill >= 0.40 - 1e-3)
    therm_vias_out = sum(1 for v in vias if v.net == "VPOGO_PLUS" and v.drill >= 0.40 - 1e-3)
    gnd_pwr_vias = sum(1 for v in vias if v.net == "GND" and v.drill >= 0.40 - 1e-3)
    require(therm_vias_in >= 8 and therm_vias_out >= 8 and gnd_pwr_vias >= 5, "Insufficient thermal/GND stitching vias")

    drc = {
        "board_size_mm": [bw, bh],
        "coordinate_system": "Quadrant I (X=[0..88], Y=[0..60])",
        "smt_components": sum(1 for c in comps if c.assembly == "SMT"),
        "tht_user_connectors": sum(1 for c in comps if c.assembly == "THT_USER"),
        "fiducials": sum(1 for c in comps if c.ref.startswith("FID")),
        "routed_nets_count": len([n for n, ps in nets_to_pads.items() if len(ps) >= 2]),
        "copper_segments_routed": sum(1 for s in segments if not s.pour),
        "copper_pour_strokes": sum(1 for s in segments if s.pour),
        "pour_area_mm2": {k: round(v, 1) for k, v in sorted(pour_stats.items())},
        "vias": len(vias),
        "u1_in_out_thermal_vias_0p4mm": [therm_vias_in, therm_vias_out],
        "gnd_stitching_0p4mm_vias": gnd_pwr_vias,
        "min_pad_to_pad_mm": round(min_pad_pad_clr, 3),
        "min_courtyard_clearance_mm": round(min_cy_clr, 3),
        "min_pad_to_trace_mm": round(min_ps, 3),
        "min_trace_to_trace_mm": round(min_ss, 3),
        "min_via_to_pad_mm": round(min_vp, 3),
        "min_via_to_smt_pad_edge_mm": round(min_vip_clr, 3),
        "min_via_to_trace_mm": round(min_vs, 3),
        "min_via_to_via_mm": round(min_vv, 3),
        "overall_min_copper_clearance_mm": round(min(min_pad_pad_clr, min_ps, min_ss, min_vp, min_vs, min_vv), 3),
        "min_copper_to_board_edge_mm": round(min_edge_cu, 3),
        "min_m3_npth_to_copper_edge_mm": round(min_npth_cu, 3),
        "min_drill_to_drill_edge_mm": round(min_drill_edge, 3),
        "duplicate_drills": dup_drills,
        "power_path_continuity_verified": trunk_res,
        "pruned_unused_vias_and_stub_segments": [pruned_vias, pruned_segs],
        "dangling_segment_ends": 0,
        "tht_gnd_thermal_relief_spokes": spoke_log,
        "drc_pass": True,
    }
    return segments, vias, drc


# ---------------- RS-274X Gerber & FMAT,2/G90 Excellon (With G85 Slots & TI Split Paste!) -----------
def mm_to_g(v: float) -> str:
    return str(int(round(v * 10000)))


def write_gerber_copper(path: str, layer: str, comps: list[Component], segs: list[Segment], vias: list[Via]):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "G01*"]
    aps: dict[tuple, int] = {}
    nd = 10

    def get_ap(spec: tuple) -> int:
        nonlocal nd
        if spec not in aps:
            aps[spec] = nd; nd += 1
        return aps[spec]

    ops = []
    for c in comps:
        for p in c.pads:
            if not p.plated:
                continue
            if p.layer == "both" or p.layer == layer:
                spec = ("C", round(p.w, 3)) if p.shape == "circle" else ("R", round(p.w, 3), round(p.h, 3))
                ops.append((get_ap(spec), f"X{mm_to_g(p.x)}Y{mm_to_g(p.y)}D03*"))
    for v in vias:
        ops.append((get_ap(("C", round(v.od, 3))), f"X{mm_to_g(v.x)}Y{mm_to_g(v.y)}D03*"))
    for s in segs:
        if s.layer == layer:
            ops.append((get_ap(("C", round(s.w, 3))),
                        f"X{mm_to_g(s.x0)}Y{mm_to_g(s.y0)}D02*\nX{mm_to_g(s.x1)}Y{mm_to_g(s.y1)}D01*"))
    for spec, d in sorted(aps.items(), key=lambda kv: kv[1]):
        lines.append(f"%ADD{d}C,{spec[1]:.3f}*%" if spec[0] == "C" else f"%ADD{d}R,{spec[1]:.3f}X{spec[2]:.3f}*%")
    cur = None
    for d, op in ops:
        if d != cur:
            lines.append(f"D{d}*"); cur = d
        lines.append(op)
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_mask_or_paste(path: str, layer: str, comps: list[Component], expand: float, smt_only: bool):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "G01*"]
    aps: dict[tuple, int] = {}
    nd = 10
    ops = []

    def add_flash(spec: tuple, x: float, y: float):
        nonlocal nd
        if spec not in aps:
            aps[spec] = nd; nd += 1
        ops.append((aps[spec], f"X{mm_to_g(x)}Y{mm_to_g(y)}D03*"))

    for c in comps:
        for p in c.pads:
            if not p.plated:
                continue
            if smt_only and (p.drill > 0 or c.assembly != "SMT" or p.is_fiducial):
                continue
            if p.layer == "both" or p.layer == layer:
                if smt_only and p.paste_scale < 0.0:
                    # TI SLVSFC9C p.74 RPW0010A exact TWO split 0.28 x 1.06 mm paste windows @ dy = ±0.61 mm!
                    spec = ("R", 0.280, 1.060)
                    add_flash(spec, p.x, p.y - 0.610)
                    add_flash(spec, p.x, p.y + 0.610)
                    continue
                if smt_only and p.paste_exact:
                    add_flash(("R", round(p.w, 3), round(p.h, 3)), p.x, p.y)
                    continue
                if smt_only and abs(p.paste_scale - 1.0) > 1e-3:
                    w = max(0.15, round(p.w * p.paste_scale, 3))
                    h = max(0.15, round(p.h * p.paste_scale, 3))
                    add_flash(("R", w, h), p.x, p.y)
                    continue
                exp = 0.50 if (p.is_fiducial and not smt_only) else expand
                if not smt_only and p.mask_exp is not None:
                    exp = p.mask_exp
                w = max(0.15, round(p.w + 2.0 * exp, 3))
                h = max(0.15, round(p.h + 2.0 * exp, 3))
                spec = ("C", w) if p.shape == "circle" else ("R", w, h)
                add_flash(spec, p.x, p.y)

    for spec, d in sorted(aps.items(), key=lambda kv: kv[1]):
        lines.append(f"%ADD{d}C,{spec[1]:.3f}*%" if spec[0] == "C" else f"%ADD{d}R,{spec[1]:.3f}X{spec[2]:.3f}*%")
    cur = None
    for d, op in ops:
        if d != cur:
            lines.append(f"D{d}*"); cur = d
        lines.append(op)
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_outline(path: str, bw: float, bh: float):
    lines = [
        "%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "G01*", "%ADD10C,0.150*%", "D10*",
        "X0Y0D02*", f"X{mm_to_g(bw)}Y0D01*", f"X{mm_to_g(bw)}Y{mm_to_g(bh)}D01*",
        f"X0Y{mm_to_g(bh)}D01*", "X0Y0D01*", "M02*",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_silk_clean(path: str, comps: list[Component], bw: float, bh: float,
                            extra_labels: list[tuple[str, float, float, float]]) -> dict:
    """
    Silkscreen with collision-checked label placement: 1.0 mm text (JLC minimum), 0.15 mm stroke.
    Labels avoid pad mask openings (+0.15 mm), every component courtyard, NPTH keepouts, the board edge and each
    other (0.25 mm). Each label tries its preferred spot, then spots around its own courtyard; unplaceable labels
    are omitted and reported (the assembly overlay PNG still names every part).
    """
    TH, TW, TSP = 1.00, 0.55, 0.32
    require(TSP - 0.15 >= 0.15, "silk inter-letter clearance < 0.15 mm")
    mask_boxes: list[tuple[float, float, float, float]] = []
    for c in comps:
        for p in c.pads:
            if not p.plated or (p.layer != "both" and p.layer != "top"):
                continue
            exp = 0.50 if p.is_fiducial else 0.06
            mask_boxes.append((p.x, p.y, p.w / 2.0 + exp + 0.15 + 0.075, p.h / 2.0 + exp + 0.15 + 0.075))
    holes = [(p.x, p.y, p.drill / 2.0 + 0.6) for c in comps for p in c.pads if p.drill > 0 and not p.plated]
    bodies = []
    for c in comps:
        if c.assembly == "MECH":
            continue
        cx, cy = c.x + c.cy_off[0], c.y + c.cy_off[1]
        bodies.append((c.ref, cx - c.courtyard[0] / 2, cy - c.courtyard[1] / 2, cx + c.courtyard[0] / 2, cy + c.courtyard[1] / 2))
    placed_boxes: list[tuple[float, float, float, float]] = []

    def seg_hits_mask(x0: float, y0: float, x1: float, y1: float) -> bool:
        for rx, ry, hw, hh in mask_boxes:
            if abs(rx - (x0 + x1) / 2) > hw + abs(x1 - x0) / 2 + 0.1 or abs(ry - (y0 + y1) / 2) > hh + abs(y1 - y0) / 2 + 0.1:
                continue
            if dist_seg_rect_centerline(x0, y0, x1, y1, rx, ry, hw, hh) <= 0.0:
                return True
        return False

    shrink = [0.0]

    def box_ok(b, own: str | None) -> bool:
        x0, y0, x1, y1 = b
        if x0 < 0.5 or y0 < 0.5 or x1 > bw - 0.5 or y1 > bh - 0.5:
            return False
        s_ = shrink[0]
        for ref, a0, b0, a1, b1 in bodies:
            if x0 < a1 - s_ and x1 > a0 + s_ and y0 < b1 - s_ and y1 > b0 + s_:
                return False
        for hx, hy, hr in holes:
            if hx + hr > x0 and hx - hr < x1 and hy + hr > y0 and hy - hr < y1:
                return False
        for a0, b0, a1, b1 in placed_boxes:
            if x0 < a1 + 0.25 and x1 > a0 - 0.25 and y0 < b1 + 0.25 and y1 > b0 - 0.25:
                return False
        return True

    silk_segs: list[tuple[float, float, float, float]] = []
    dots: list[tuple[float, float]] = []
    marks_clipped: list[str] = []

    # 1) Polarity marks first (they matter more than names)
    for c in comps:
        if c.assembly == "MECH" or not c.polarized:
            continue
        if c.polarized in ("DIODE", "CAP"):
            pk = next(p for p in c.pads if p.pin == (CATHODE_PIN.get(c.lcsc, "1") if c.polarized == "DIODE" else "1"))
            po = next(p for p in c.pads if p is not pk and not p.is_subpad)
            ux, uy = pk.x - po.x, pk.y - po.y
            n = math.hypot(ux, uy) or 1.0
            ux, uy = ux / n, uy / n
            if c.polarized == "DIODE":
                # bar across the outer end of the cathode pad (first variant that clears every mask opening)
                opts = []
                for off in (0.35, 0.50, 0.70):
                    for frac in (1.0, 0.7, 0.45):
                        ext = (pk.w / 2.0 if abs(ux) > 0.5 else pk.h / 2.0) + off
                        mx, my = pk.x + ux * ext, pk.y + uy * ext
                        half = (pk.h / 2.0 if abs(ux) > 0.5 else pk.w / 2.0) * frac
                        opts.append([(mx, my - half, mx, my + half)] if abs(ux) > 0.5 else [(mx - half, my, mx + half, my)])
                cand = next((o for o in opts if all(not seg_hits_mask(*s) for s in o)), opts[0])
            else:
                # '+' beside the positive pad, outside the mask opening (first spot that clears every opening)
                opts = []
                for cxp, cyp in ((pk.x + ux * (pk.w / 2.0 - 0.4), pk.y + (pk.h / 2.0 + 0.9)),
                                 (pk.x + ux * (pk.w / 2.0 - 0.4), pk.y - (pk.h / 2.0 + 0.9)),
                                 (pk.x + ux * (pk.w / 2.0 + 0.9), pk.y + (pk.h / 2.0 + 0.6)),
                                 (pk.x + ux * (pk.w / 2.0 + 0.9), pk.y - (pk.h / 2.0 + 0.6))):
                    opts.append([(cxp - 0.4, cyp, cxp + 0.4, cyp), (cxp, cyp - 0.4, cxp, cyp + 0.4)])
                cand = next((o for o in opts if all(not seg_hits_mask(*s) for s in o)), opts[0])
            if all(not seg_hits_mask(*s) for s in cand) and all(0.4 <= v <= bw - 0.4 for s in cand for v in (s[0], s[2])) \
                    and all(0.4 <= v <= bh - 0.4 for s in cand for v in (s[1], s[3])):
                silk_segs.extend(cand)
                placed_boxes.append((min(min(s[0], s[2]) for s in cand), min(min(s[1], s[3]) for s in cand),
                                     max(max(s[0], s[2]) for s in cand), max(max(s[1], s[3]) for s in cand)))
            else:
                marks_clipped.append(c.ref)
        elif c.polarized in ("IC", "CONN"):
            p1 = next((p for p in c.pads if p.pin == "1" and not p.is_subpad), None)
            if p1 is not None:
                dx = -p1.w / 2.0 - 0.48 if p1.x <= c.x else +p1.w / 2.0 + 0.48
                dy = +p1.h / 2.0 + 0.48 if p1.y >= c.y else -p1.h / 2.0 - 0.48
                px, py = max(0.5, min(bw - 0.5, p1.x + dx)), max(0.5, min(bh - 0.5, p1.y + dy))
                # skip a pin-1 dot that would land on another part's body (could be misread as its polarity mark)
                on_other = any(r_ != c.ref and a0 - 0.3 <= px <= a1 + 0.3 and b0 - 0.3 <= py <= b1 + 0.3
                               for r_, a0, b0, a1, b1 in bodies)
                if on_other:
                    marks_clipped.append(c.ref + "(dot on other body, omitted)")
                elif not seg_hits_mask(px - 0.225, py, px + 0.225, py):
                    dots.append((px, py))
                    placed_boxes.append((px - 0.225, py - 0.225, px + 0.225, py + 0.225))
                else:
                    marks_clipped.append(c.ref)

    def text_box(txt, lx, ly, h, w, sp):
        return (lx - 0.075, ly - 0.075, lx + len(txt) * (w + sp) - sp + 0.075, ly + h + 0.075)

    def try_place(txt, cands, h, w, sp, own) -> bool:
        for lx, ly in cands:
            b = text_box(txt, lx, ly, h, w, sp)
            if not box_ok(b, own):
                continue
            strokes = text_strokes(txt, lx, ly, h=h, w=w, spacing=sp)
            if any(seg_hits_mask(*st) for st in strokes):
                continue
            silk_segs.extend(strokes)
            placed_boxes.append(b)
            return True
        return False

    # 2) Board-level labels (title etc.)
    omitted: list[str] = []
    for txt, lx, ly, lh in extra_labels:
        h, w, sp = lh, lh * 0.55, max(0.32, lh * 0.27)
        cands = [(lx + dx, ly + dy) for dy in (0.0, -0.6, 0.6, -1.2, 1.2) for dx in (0.0, -1.0, 1.0, -2.0, 2.0)]
        if not try_place(txt, cands, h, w, sp, None):
            omitted.append(txt)

    # 3) Reference designators
    n_placed = 0
    for c in comps:
        if c.assembly == "MECH" or c.label_pos is None:
            continue
        L = len(c.ref) * (TW + TSP) - TSP
        cx, cy = c.x + c.cy_off[0], c.y + c.cy_off[1]
        hw, hh = c.courtyard[0] / 2.0, c.courtyard[1] / 2.0
        cands = [c.label_pos]
        for gap in (0.15, 0.6, 1.2, 2.0, 3.0):
            cands += [(cx - L / 2, cy + hh + gap), (cx - L / 2, cy - hh - gap - TH),
                      (cx + hw + gap, cy - TH / 2), (cx - hw - gap - L, cy - TH / 2),
                      (cx - hw, cy + hh + gap), (cx + hw - L, cy + hh + gap),
                      (cx - hw, cy - hh - gap - TH), (cx + hw - L, cy - hh - gap - TH)]
        if try_place(c.ref, cands, TH, TW, TSP, c.ref):
            n_placed += 1
        else:
            omitted.append(c.ref)
    # Second pass: let the remaining labels overlap courtyard margins (bodies shrunk 0.5 mm), still clear of pads
    shrink[0] = 0.5
    for ref in list(omitted):
        c = next((c_ for c_ in comps if c_.ref == ref), None)
        if c is None:
            continue
        L = len(c.ref) * (TW + TSP) - TSP
        cx, cy = c.x + c.cy_off[0], c.y + c.cy_off[1]
        hw, hh = c.courtyard[0] / 2.0, c.courtyard[1] / 2.0
        cands = []
        for gap in (-0.5, -0.2, 0.15, 0.6, 1.2):
            cands += [(cx - L / 2, cy + hh + gap), (cx - L / 2, cy - hh - gap - TH),
                      (cx + hw + gap, cy - TH / 2), (cx - hw - gap - L, cy - TH / 2)]
        if try_place(c.ref, cands, TH, TW, TSP, c.ref):
            n_placed += 1
            omitted.remove(ref)
            continue
        # Third pass: nearest free spot on a 0.25 mm grid within 3 mm of the part (farther would be ambiguous)
        grid = sorted(((dx * 0.25, dy * 0.25) for dx in range(-12, 13) for dy in range(-12, 13)),
                      key=lambda d: math.hypot(d[0], d[1]))
        if try_place(c.ref, [(cx + dx - L / 2, cy + dy - TH / 2) for dx, dy in grid], TH, TW, TSP, c.ref):
            n_placed += 1
            omitted.remove(ref)

    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "G01*", "%ADD10C,0.150*%", "%ADD11C,0.450*%", "D10*"]
    for x0, y0, x1, y1 in silk_segs:
        lines.append(f"X{mm_to_g(x0)}Y{mm_to_g(y0)}D02*")
        lines.append(f"X{mm_to_g(x1)}Y{mm_to_g(y1)}D01*")
    if dots:
        lines.append("D11*")
        for dx, dy in dots:
            lines.append(f"X{mm_to_g(dx)}Y{mm_to_g(dy)}D03*")
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return {"text_height_mm": TH, "stroke_mm": 0.15, "inter_letter_clear_mm": round(TSP - 0.15, 2),
            "unlabelled_by_design_pocket_parts": [c.ref for c in comps if c.assembly == "SMT" and c.label_pos is None],
            "ref_labels_placed": n_placed,
            "labels_omitted": omitted, "polarity_marks_clipped": marks_clipped}


def write_excellon_drill(path: str, comps: list[Component], vias: list[Via], plated: bool) -> tuple[int, int]:
    round_tools: dict[float, list[tuple[float, float]]] = {}
    slot_tools:  dict[float, list[tuple[float, float, float, float]]] = {}
    round_cnt = 0
    slot_cnt = 0

    for c in comps:
        for p in c.pads:
            if p.drill > 0 and (p.plated == plated):
                if abs(p.slot_dx) > 1e-3 or abs(p.slot_dy) > 1e-3:
                    x0, y0 = p.x - p.slot_dx / 2.0, p.y - p.slot_dy / 2.0
                    x1, y1 = p.x + p.slot_dx / 2.0, p.y + p.slot_dy / 2.0
                    slot_tools.setdefault(round(p.drill, 2), []).append((x0, y0, x1, y1))
                    slot_cnt += 1
                else:
                    round_tools.setdefault(round(p.drill, 2), []).append((p.x, p.y))
                    round_cnt += 1
    if plated:
        for v in vias:
            round_tools.setdefault(round(v.drill, 2), []).append((v.x, v.y))
            round_cnt += 1

    if round_cnt == 0 and slot_cnt == 0:
        return 0, 0

    all_dias = sorted(set(round_tools.keys()) | set(slot_tools.keys()))
    lines = ["M48", f"; {'PTH' if plated else 'NPTH'} DRILL FILE (METRIC, WITH G85 SLOTS)", "FMAT,2", "METRIC,TZ"]
    tmap = {}
    for idx, dia in enumerate(all_dias, 1):
        tmap[dia] = idx
        lines.append(f"T{idx:02d}C{dia:.2f}")
    lines += ["%", "G90", "G05"]
    for dia in all_dias:
        lines.append(f"T{tmap[dia]:02d}")
        for x, y in round_tools.get(dia, []):
            lines.append(f"X{x:.3f}Y{y:.3f}")
        for x0, y0, x1, y1 in slot_tools.get(dia, []):
            lines.append(f"X{x0:.3f}Y{y0:.3f}G85X{x1:.3f}Y{y1:.3f}")
    lines.append("M30")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return round_cnt, slot_cnt


def write_bom_cpl_netlist(out_dir: str, comps: list[Component], drc: dict, elec_report: dict):
    smt_groups: dict[tuple, list[str]] = {}
    for c in comps:
        if c.assembly != "SMT":
            continue
        smt_groups.setdefault((c.value, c.package, c.lcsc, c.tier), []).append(c.ref)
    with open(os.path.join(out_dir, "bom_jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for (val, pkg, lcsc, _), refs in sorted(smt_groups.items(), key=lambda kv: (kv[0][3] != "EXTENDED", kv[1][0])):
            w.writerow([val, ",".join(refs), pkg, lcsc])

    with open(os.path.join(out_dir, "bom_tht_user.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "MPN", "LCSC Part #", "Qty", "Notes"])
        for c in comps:
            if c.assembly == "THT_USER":
                w.writerow([c.value, c.ref, c.package, c.mpn, c.lcsc, 1,
                            "THT: JLC through-hole assembly (bom/cpl_jlcpcb_full.csv) or hand-solder; GND pins have relief spokes"])

    with open(os.path.join(out_dir, "cpl_jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for c in comps:
            if c.assembly == "SMT":
                cpl_rot = int(round(c.rot + c.cpl_offset)) % 360
                w.writerow([c.ref, f"{c.x:.2f}mm", f"{c.y:.2f}mm", "Top", cpl_rot])

    # Optional full-turnkey files: SMT + the five THT connectors for JLC through-hole assembly.
    # Rotation/origin map each EasyEDA library footprint (pads listed at 0 deg, origin-relative) onto our copper;
    # every library pad must land within 0.15 mm of our pad of the same number (J1: EasyEDA lib is the older XKB
    # rev A0 at 6.0 mm pitch; our copper follows rev A1 2025-04-22 at 5.90 mm, so J1 gets 0.15 mm tolerance).
    tht_map = {
        "J1":      (180.0, {"1": (3.0, 2.352), "2": (-3.0, 2.352), "3": (0.0, -2.352)}, 0.15),
        "J2":      (270.0, {"1": (-2.5, 5.0), "2": (2.5, 5.0), "MP1": (5.5, -5.0), "MP2": (-5.5, -5.0)}, 0.02),
        "J3":      (270.0, {str(i + 1): (-5.0 + 2.5 * i, 0.0) for i in range(5)}, 0.02),
        "J_EXP_A": (0.0,   {str(i + 1): (-7.62 + 2.54 * i, 0.0) for i in range(7)}, 0.02),
        "J_EXP_B": (270.0, {str(i + 1): (-5.08 + 2.54 * i, 0.0) for i in range(5)}, 0.02),
    }
    tht_rows = []
    for c in comps:
        if c.assembly != "THT_USER":
            continue
        rot, lib, tol = tht_map[c.ref]
        ours = {p.pin: (p.x, p.y) for p in c.pads}
        # library origin = least-squares fit of rotated library pads onto ours
        rl = {k: rot_xy(vx, vy, rot) for k, vx, vy in ((k, v[0], v[1]) for k, v in lib.items())}
        ox = sum(ours[k][0] - rl[k][0] for k in lib) / len(lib)
        oy = sum(ours[k][1] - rl[k][1] for k in lib) / len(lib)
        worst = max(math.hypot(ox + rl[k][0] - ours[k][0], oy + rl[k][1] - ours[k][1]) for k in lib)
        require(worst <= tol, f"THT library map {c.ref}: pad mismatch {worst:.3f} mm > {tol}")
        tht_rows.append((c, round(ox, 3), round(oy, 3), int(rot), round(worst, 3)))
    with open(os.path.join(out_dir, "bom_jlcpcb_full.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for (val, pkg, lcsc, _), refs in sorted(smt_groups.items(), key=lambda kv: (kv[0][3] != "EXTENDED", kv[1][0])):
            w.writerow([val, ",".join(refs), pkg, lcsc])
        for c, *_ in tht_rows:
            w.writerow([c.value, c.ref, c.package, c.lcsc])
    with open(os.path.join(out_dir, "cpl_jlcpcb_full.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for c in comps:
            if c.assembly == "SMT":
                w.writerow([c.ref, f"{c.x:.2f}mm", f"{c.y:.2f}mm", "Top", int(round(c.rot + c.cpl_offset)) % 360])
        for c, ox, oy, rot, _ in tht_rows:
            w.writerow([c.ref, f"{ox:.2f}mm", f"{oy:.2f}mm", "Top", rot])

    nets: dict[str, set[str]] = {}
    for c in comps:
        for p in c.pads:
            if p.net and p.net != "NPTH" and not p.net.startswith("NC_"):
                nets.setdefault(p.net, set()).add(f"{c.ref}.{p.pin}")

    ext_skus = sorted({(c.lcsc, c.mpn) for c in comps if c.assembly == "SMT" and c.tier == "EXTENDED"})
    pref_skus = sorted({(c.lcsc, c.mpn) for c in comps if c.assembly == "SMT" and c.tier == "PREFERRED"})
    basic_skus = sorted({(c.lcsc, c.mpn) for c in comps if c.assembly == "SMT" and c.tier == "BASIC"})
    doc = {
        "drc": drc,
        "bom_summary": {
            "smt_total_parts": sum(1 for c in comps if c.assembly == "SMT"),
            "smt_unique_skus": len(smt_groups),
            "extended_skus_count": len(ext_skus),
            "extended_skus": [f"{c}:{m}" for c, m in ext_skus],
            "preferred_skus_count": len(pref_skus),
            "preferred_skus": [f"{c}:{m}" for c, m in pref_skus],
            "basic_skus_count": len(basic_skus),
            "tht_user_connectors": sum(1 for c in comps if c.assembly == "THT_USER"),
            "tht_library_map_worst_mm": {c.ref: wst for c, _, _, _, wst in tht_rows},
        },
        "electrical_verification": elec_report,
        "nets": {k: sorted(v) for k, v in sorted(nets.items())},
    }
    with open(os.path.join(out_dir, "netlist_verified.json"), "w") as f:
        json.dump(doc, f, indent=2)
    return doc


# ---------------- Exhaustive Electrical, Corner, Transient & Thermal Verification (v18!) ------------
def verify_electrical_math_v18() -> dict:
    """
    Worst-case box checks against TI TPS25947 SLVSFC9C (rev. May 2026) and the fitted parts.
    Datasheet limits used: V_UVLO(R)/V_OV(R) 1.183..1.223 V, V_UVLO(F)/V_OV(F) 1.076..1.116 V, pin leakage +/-0.1 uA,
    V_SD(F) >= 0.45 V, G_IMON 165..200 uA/A, R_ON <= 45 mOhm (3 A, -40..125 C), C_dVdt[pF] = 2000 / SR[V/ms] (Eq. 4),
    I_LIM 750 Ohm row 3.96..4.84 A (-11.1 % / +8.7 %), IN abs max max(-15, VOUT-21)..28 V, OUT abs min -0.3 V DC.
    Values labelled *_estimate are engineering estimates, not guarantees; bench tests BT0-BT10 are the gates.
    """
    v33 = 3.30
    # Resistor window: 1 % initial + 100 ppm/C over 25 -> 70 C (opposite-sign TCR in each arm) = 1.45 %
    RTOL = 0.01 + 100e-6 * (70.0 - 25.0)

    def floor2(x: float) -> float:
        return math.floor(x * 100.0) / 100.0

    def ceil2(x: float) -> float:
        return math.ceil(x * 100.0) / 100.0

    # 1. UVLO (fed through channel-A PNP, V_CE(sat) 0.02..0.30 V) and OVLO (51.0k/3.60k straight off VBUS_15V)
    def sweep_div(r1: float, r2: float, offsets: tuple[float, float]):
        def ext(vr):
            vals = [off + vp * (1.0 + (r1 * k1) / (r2 * k2)) + ilk * (r1 * k1)
                    for k1, k2, vp, off, ilk in itertools.product((1.0 - RTOL, 1.0 + RTOL), (1.0 - RTOL, 1.0 + RTOL), vr, offsets, (-1e-7, 1e-7))]
            return min(vals), max(vals)
        fmin, fmax = ext((1.076, 1.116))
        rmin, rmax = ext((1.183, 1.223))
        mid = sum(offsets) / 2.0
        fnom = mid + 1.09 * (1.0 + r1 / r2)
        rnom = mid + 1.20 * (1.0 + r1 / r2)
        hys_min = (1.183 - 1.116) * (1.0 + (r1 * (1.0 - RTOL)) / (r2 * (1.0 + RTOL))) - 2e-7 * (r1 * (1.0 + RTOL))
        return fnom, fmin, fmax, rnom, rmin, rmax, hys_min

    r_uv2 = 10.0e3 / 2.0
    r_ov2 = (2.7e3 * 3.0e3) / (2.7e3 + 3.0e3)
    uv_fnom, uv_fmin, uv_fmax, uv_rnom, uv_rmin, uv_rmax, uv_hys_min = sweep_div(47.0e3, r_uv2, (0.02, 0.30))
    ov_fnom, ov_fmin, ov_fmax, ov_rnom, ov_rmin, ov_rmax, ov_hys_min = sweep_div(20.0e3, r_ov2, (0.0, 0.0))
    require(uv_fmin > 10.50 and uv_rmax < 13.50 and uv_hys_min > 0.60, f"UVLO fail: {uv_fmin}..{uv_rmax}")
    # OVLO: must re-enable a +5 % 15 V brick (fall > 15.75 V) and reject a -5 % 20 V brick at plug-in (rise < 19.00 V)
    require(ov_fmin > 15.75 and ov_rmax < 19.00 and ov_hys_min > 0.90, f"OVLO fail: {ov_fmin}..{ov_rmax}")
    v_en_at_35p5v = 35.5 * (r_uv2 * 1.01) / (47.0e3 * 0.99 + r_uv2 * 1.01)
    v_ov_at_35p5v = 35.5 * (r_ov2 * 1.01) / (20.0e3 * 0.99 + r_ov2 * 1.01)
    # Single open in a split bottom leg (larger half remains), steady 24 V +5 % input
    v_en_one_open = 25.2 * (10.0e3 * 1.01) / (47.0e3 * 0.99 + 10.0e3 * 1.01)
    v_ov_one_open = 25.2 * (3.0e3 * 1.01) / (20.0e3 * 0.99 + 3.0e3 * 1.01)
    require(v_en_at_35p5v < 4.50 and v_ov_at_35p5v < 4.50 and v_en_one_open < 6.0 and v_ov_one_open < 6.0,
            "EN/OVLO abs max 6.5 V margin fail")
    brick_19v_min, brick_20v_min, brick_24v_max = 19.0 * 0.95, 20.0 * 0.95, 24.0 * 1.05

    # 2. Q_REV reverse blocker (CJQ13P04: VDS -40 V, VGS +/-20 V, R_DS(on) <= 15 mOhm @ -10 V, 22 mOhm @ -4.5 V)
    vgs_at_35p5 = 35.5 * (100e3 * 1.01) / (100e3 * 0.99 + 100e3 * 1.01)
    vgs_at_uvlo_fall_min = uv_fmin * (100e3 * 0.99) / (100e3 * 1.01 + 100e3 * 0.99)
    require(vgs_at_35p5 < 19.0 and vgs_at_uvlo_fall_min > 4.5, "Q_REV gate bias out of range")
    # CJQ13P04 R_DS(on) max: 15 mOhm @ -10 V, 22 mOhm @ -4.5 V (25 C). Use 22 mOhm x 1.5 hot (estimate).
    p_qrev_3a_hot_w = 9.0 * 0.022 * 1.5
    # Reversed 15 V brick (+5 %) with a docked robot holding OUT at 16.8 V: Q_REV off, U1.IN held ~0 V by
    # R_QG1+R_QG2 (200k) || OVLO divider (54.6k). Check U1 abs max IN >= max(-15, VOUT - 21).
    j1_rev_v = -15.75
    vout_robot_max = 16.8
    # Q_REV off-state leakage: datasheet I_DSS <= 100 uA at 125 C (bounding). D_INCL (SS34, A=GND, K=VBUS_15V)
    # clamps U1.IN at -VF; SS34 VF < 0.30 V at <= 1 mA (Schottky, 25 C; lower when hot). Without D_INCL the
    # IN-side loads (200k || 21.4k, +1 %) would give -1.94 V; either way above the -4.2 V limit.
    i_dss_bound = 100e-6
    r_in_loads_max = 1.0 / (1.0 / (200e3 * 1.01) + 1.0 / ((20.0e3 + r_ov2) * 1.01))
    u1_in_rev_noclamp_v = -i_dss_bound * r_in_loads_max
    u1_in_rev_v = max(u1_in_rev_noclamp_v, -0.30)
    # Energised reversal (reversed brick plugged while C_IN is still charged) is EXCLUDED: Q_REV would start ON
    # (Vgs = -Vs/2) and dump C_IN into the brick. Qualified case: VBUS_15V < 1 V first. Decay estimate with the
    # brick removed: C_IN + U1 IN (2.2 uF -20 %..+20 %) into R_QG (200k) || OVLO (21.4k), ignoring the LDO load.
    tau_in_s = 2.2e-6 * 1.2 * r_in_loads_max   # C_IN only (C_BULK sits behind D_BULK), +20 %
    t_decay_to_1v_s = tau_in_s * math.log(15.75 / 1.0)
    qrev_vds_precharged_reversal_v = 15.75 + 15.75
    u1_in_min_allowed = max(-15.0, vout_robot_max - 21.0)
    require(u1_in_rev_noclamp_v >= u1_in_min_allowed and u1_in_rev_v >= u1_in_min_allowed and abs(j1_rev_v) < 24.4
            and t_decay_to_1v_s < 1.0, "Reversed-brick abs max check failed")
    qrev_vds_rev_neg_surge_v = 35.5  # D1 bidirectional clamp at rated Ipp; < 40 V VDS

    # 3. Belly interlock. Channel A: NPN Q_UVN (10k base) -> 47k -> PNP Q_UVP (100k B-E) feeding R_UV1.
    #    Loaded +3V3_SW node with all three switches closed: 3x 2.2k pull-downs + two 10k base paths (Q_UVN,
    #    Q_TEL_BELLY, Vbe 0.60..0.80 V), fed by HT7533 (3.3 V -2 %) through 220R +1 %. Fixed-point solve.
    v3_min = 3.3 * 0.97   # HT7533-1 +/-3 % (Holtek, 25 C); line/load/temperature not included -> room-temp estimate
    belly_ok_min = v3_min
    for _ in range(60):
        i_load = 3.0 * belly_ok_min / (2.2e3 * 0.99) + 2.0 * max(0.0, belly_ok_min - 0.60) / (10e3 * 0.99)
        belly_ok_min = v3_min - 220.0 * 1.01 * i_load
    ib_npn_min_ma = (belly_ok_min - 0.80) / (10e3 * 1.01) * 1e3
    ic_npn_12v_ma = (12.0 - 0.75 - 0.2) / (47e3 * 1.01) * 1e3
    ib_pnp_12v_ma = ic_npn_12v_ma - 0.75 / (100e3 * 0.99) * 1e3
    ic_pnp_load_12v_ma = 12.0 / ((47e3 + 5.1e3) * 0.99) * 1e3
    ic_npn_35p5v_ma = (35.5 - 0.75) / (47e3 * 0.99) * 1e3
    require(ib_npn_min_ma > 0.14 and ib_npn_min_ma * 10 > ic_npn_12v_ma and ib_pnp_12v_ma * 10 > ic_pnp_load_12v_ma,
            "Channel-A saturation margin fail")
    en_off_leak_v = 100e-9 * r_uv2 * 1.01 + 100e-9 * r_uv2 * 1.01  # PNP + EN pin leakage into R_UV2A||R_UV2B
    require(en_off_leak_v < 0.45, "Channel-A off-state EN must sit below V_SD(F) min 0.45 V")
    # Channel B (unchanged): R_EN_PU 47k / R_EN_PD 15k from VBUS_PROT (behind D_LDO, VF 0.15..0.38 V)
    v_shunt_g_12v_min = (12.0 - 0.38) * (15.0e3 * 0.99) / (47.0e3 * 1.01 + 15.0e3 * 0.99)
    v_shunt_g_15v_nom = (15.0 - 0.24) * 15.0 / 62.0
    v_shunt_g_35p5v_max = (35.5 - 0.15) * (15.0e3 * 1.01) / (47.0e3 * 0.99 + 15.0e3 * 1.01)
    require(v_shunt_g_12v_min >= 2.60 and v_shunt_g_35p5v_max <= 9.50, "EN_SHUNT_G bias out of range")
    # Belly-open -> U1 HFET-off estimate (typ, NOT a bound): BELLY_OK RC to 0.65 V + 10k gate RC + Q_EN_SHUNT
    # turn-on + TI t_D,OFF 25.3 us typ @ 12 V (TI gives no max; load dependent). BT4 measures current at separation.
    t_belly_fall_us = 2.2e3 * 12e-9 * math.log(3.30 / 0.65) * 1e6
    t_gate_rc_us = 3 * 10e3 * 1.0e-9 * 1e6
    t_shunt_on_us = (47e3 * 15e3 / 62e3) * 630e-12 * math.log(3.57 / (3.57 - 1.45)) * 1e6
    t_coldbreak_estimate_us = t_belly_fall_us + t_gate_rc_us + t_shunt_on_us + 25.3

    # 4. Current limit, IMON, dVdt (TI Eq. 4/7/9)
    r_ilm_nom = (1.00e3 * 10.0e3) / (1.00e3 + 10.0e3)
    i_lim_nom = 3334.0 / r_ilm_nom
    i_lim_min = 3334.0 / (r_ilm_nom * 1.01) * (3.96 / 4.452)
    i_lim_max = 3334.0 / (r_ilm_nom * 0.99) * (4.84 / 4.452)
    imon_v_per_a_nom = 182e-6 * r_ilm_nom
    v_imon_3a_min = 3.0 * 165e-6 * r_ilm_nom * 0.99
    v_imon_3a_max = 3.0 * 200e-6 * r_ilm_nom * 1.01
    r_ilm_short_gnd = (r_ilm_nom * 33.0e3) / (r_ilm_nom + 33.0e3)
    i_lim_shift_short_gnd_pct = ((3334.0 / r_ilm_short_gnd) / i_lim_nom - 1.0) * 100.0
    i_inj_3v3_ua = ((3.3 - 0.607) / 33.0e3) * 1e6
    i_lim_if_driven_3v3 = i_lim_nom - (i_inj_3v3_ua / 182.0)
    require(549.0 <= r_ilm_nom <= 6650.0 and i_lim_min >= 3.15 and i_lim_max <= 4.10
            and i_lim_shift_short_gnd_pct < 3.0, "I_LIM / IMON check failed")
    c_dvdt_pf = 1000.0
    sr_nom = 2000.0 / c_dvdt_pf                       # V/ms, TI Eq. 4 (typical)
    sr_fast = sr_nom * (3.82 / 2.21) / 0.9            # I_dVdt max, C -10 %  (scaled estimate)
    sr_slow = sr_nom * (0.81 / 2.21) / 1.1            # I_dVdt min, C +10 %  (scaled estimate)
    c_load = 100e-6 + 2.2e-6
    t_ramp_nom_ms, t_ramp_fast_ms, t_ramp_slow_ms = 15.0 / sr_nom, 15.0 / sr_fast, 15.0 / sr_slow
    i_inrush_nom_a, i_inrush_max_a = c_load * sr_nom * 1e3, c_load * sr_fast * 1e3
    require(i_inrush_max_a < 0.60, "dVdt inrush too high")
    # ITIMER blanking (TI Eq. 6/8): t = dV_ITIMER * C / I_ITIMER; dV 1.286..1.741 V, I 1.2..2.5 uA, C 10 nF +/-10 %
    t_itimer_typ_ms = 1.51 * 10.0 / 1.8
    t_itimer_min_ms = 1.286 * 9.0 / 2.5
    t_itimer_max_ms = 1.741 * 11.0 / 1.2
    p_u1_blank_2x_ilim_w = (2.0 * i_lim_max) ** 2 * 0.045
    # PG threshold on OUT via PGTH = 47k / 5.1k (TI V_PGTH(R) 1.183..1.223, V_PGTH(F) 1.076..1.116, leak -0.1..0.3 uA)
    def pg_th(vt):
        vals = [vt * (1.0 + 47e3 * k1 / (5.0e3 * k2)) + lk * 47e3 * k1
                for k1, k2, lk in itertools.product((1 - RTOL, 1 + RTOL), (1 - RTOL, 1 + RTOL), (-0.1e-6, 0.3e-6))]
        return min(vals), max(vals)
    pg_rise = pg_th(1.183)[0], pg_th(1.223)[1]
    pg_fall = pg_th(1.076)[0], pg_th(1.116)[1]
    v_pgth_35p5 = 35.5 * 5.0e3 * (1 + RTOL) / (47e3 * (1 - RTOL) + 5.0e3 * (1 + RTOL))
    v_pgth_one_open_35p5 = 35.5 * 10e3 * (1 + RTOL) / (47e3 * (1 - RTOL) + 10e3 * (1 + RTOL))
    require(pg_rise[1] < 14.0 and pg_fall[0] > 9.0 and v_pgth_35p5 < 5.0 and v_pgth_one_open_35p5 < 6.5,
            "PGTH divider out of range")
    # C_BULK bleed: 10k at 25.2 V (wrong brick) and steady 15.75 V
    p_rbulk_25v_mw = (25.2 - 0.3) ** 2 / 10e3 * 1e3
    t_bulk_reset_s = 10e3 * 47e-6 * 1.2 * math.log(5.0)   # excess above VIN-VF decays to 20 %
    require(t_itimer_min_ms > 2.0 and t_itimer_max_ms < 25.0, "ITIMER blanking out of range")

    # 5. Thermal (power only; junction temperature is a bench qualification, not a model claim)
    p_u1_3a_max_w = 9.0 * 0.045
    p_u1_3a_typ_w = 9.0 * 0.0282

    # 6. J3 short-proof feed, VBUS_SNS, biased VPAD_SNS (+10k expansion isolation)
    v_sw_3closed = belly_ok_min
    i_j3_short_ma = (v33 / 220.0) * 1000.0 + 1.0
    p_rldo_each_mw = ((i_j3_short_ma / 2000.0) ** 2) * 1000.0 * 1000.0
    v_ldo_in_24v_short = 24.0 - 0.30 - (i_j3_short_ma / 1000.0) * 500.0
    p_ldo_24v_short_mw = (v_ldo_in_24v_short - v33) * i_j3_short_ma
    vbus_sns_15v = (15.0 - 0.24) * (10.0 / 160.0)
    vbus_sns_24v = (24.0 - 0.24) * (10.0 / 160.0)
    g_vp = 1.0 / 1e6 + 1.0 / 150e3 + 1.0 / 100e3
    v_vp_0 = (v33 / 150e3) / g_vp
    gain_vp = (1.0 / 1e6) / g_vp
    v_vp_m16p8 = v_vp_0 + gain_vp * (-16.8)
    v_vp_p16p8 = v_vp_0 + gain_vp * 16.8
    vth_vp = v33 * (100e3 / 250e3)
    rth_vp = 1e6 + (150e3 * 100e3) / 250e3
    r_out_bleed = 1.0 / (1.0 / 33e3 + 1.0 / 52e3)      # R_BLEED || PGTH divider (47k + 10k||10k)
    v_pad_idle_mv = (vth_vp / (rth_vp + r_out_bleed)) * r_out_bleed * 1000.0
    i_exp_backfeed_5v_ma = (5.0 - 3.3 - 0.6) / 10e3 * 1e3
    require(v_sw_3closed >= 2.30 and p_rldo_each_mw < 80.0 and p_ldo_24v_short_mw < 250.0, "J3 short thermal fail")
    require(v_vp_m16p8 > 0.15 and v_vp_p16p8 < 2.50 and v_pad_idle_mv < 60.0, "Sense divider fail")

    return {
        "note": "Box-corner checks vs TI SLVSFC9C (May 2026) at a 0-70 C board rating. *_estimate values are not guarantees; Gate 0 and BT0-BT10 are the release gates.",
        "operating_temp_rating_c": [0, 70],
        "uvlo_fall_nom_and_wc_v": [round(uv_fnom, 2), floor2(uv_fmin), ceil2(uv_fmax)],
        "uvlo_rise_nom_and_wc_v": [round(uv_rnom, 2), floor2(uv_rmin), ceil2(uv_rmax)],
        "uvlo_hysteresis_min_v": floor2(uv_hys_min),
        "uvlo_divider": "47.0k (fed by channel-A PNP) / (10.0k || 10.0k)",
        "ovlo_divider": "20.0k / (2.70k || 3.00k) from VBUS_15V (no diode term)",
        "en_ovlo_pin_with_one_bottom_resistor_open_at_25p2v_v": [round(v_en_one_open, 2), round(v_ov_one_open, 2)],
        "threshold_note": "OVLO/UVLO limits are steady-state input thresholds. A slow wrong-brick ramp passes through the UVLO-OVLO window and can briefly energise J2 before OVLO trips (BT2b).",
        "ovlo_fall_nom_and_wc_v": [round(ov_fnom, 2), floor2(ov_fmin), ceil2(ov_fmax)],
        "ovlo_rise_nom_and_wc_v": [round(ov_rnom, 2), floor2(ov_rmin), ceil2(ov_rmax)],
        "ovlo_hysteresis_min_v": floor2(ov_hys_min),
        "wrong_brick_at_plug_in": {
            "15v_plus5pct_15p75v": "enabled (OVLO fall min > 15.75 V)",
            "19v_minus5pct_18p05v": "NOT guaranteed cut off (OVLO rise max %.2f V) - unsupported" % ceil2(ov_rmax),
            "20v_minus5pct_19p00v": "steady-state cut off (OVLO rise max %.2f V < %.2f V); a slow ramp can pass the window first" % (ceil2(ov_rmax), brick_20v_min),
            "24v_plus5pct_25p20v": "UNSUPPORTED: above U1 23 V operating limit and above D1 V_BR min 24.4 V (TVS may conduct)",
        },
        "en_ovlo_pin_at_35p5v_tvs_clamp_v": [round(v_en_at_35p5v, 2), round(v_ov_at_35p5v, 2)],
        "d1_tvs_clamp_at_rated_ipp_v": 35.5,
        "d1_tvs_note": "35.5 V is the clamp at 16.9 A rated Ipp and exceeds U1.IN 28 V abs max; realistic hot-plug clamp level must be measured at U1.IN (BT1b).",
        "qrev_vgs_at_35p5v_and_at_uvlo_fall_min_v": [round(-vgs_at_35p5, 2), round(-vgs_at_uvlo_fall_min, 2)],
        "qrev_power_3a_hot_w_estimate": round(p_qrev_3a_hot_w, 3),
        "reversed_brick_with_docked_robot": {
            "j1_v": j1_rev_v, "robot_out_v": vout_robot_max,
            "u1_in_v_bound_with_d_incl": round(u1_in_rev_v, 2),
            "u1_in_v_bound_without_clamp_100ua": round(u1_in_rev_noclamp_v, 2),
            "u1_in_abs_min_allowed_v": round(u1_in_min_allowed, 2), "qrev_vds_v": abs(j1_rev_v),
        },
        "energised_reversal": "EXCLUDED: a reversed brick applied while VBUS_15V is still charged turns Q_REV on (Vgs = -Vs/2) and dumps C_IN into the brick. Qualified only after VBUS_15V < 1 V.",
        "vbus_15v_decay_to_1v_after_unplug_s_estimate": round(t_decay_to_1v_s, 3),
        "resistor_window_pct_incl_tcr_0_70c": round(RTOL * 100.0, 2),
        "belly_ok_min_note": "Room-temperature estimate (HT7533-1 +/-3 % at 25 C); line, load and temperature drift not included.",
        "channel_a_npn_ib_min_ma": round(ib_npn_min_ma, 3),
        "channel_a_npn_ic_12v_ma": round(ic_npn_12v_ma, 3),
        "channel_a_pnp_ib_and_load_12v_ma": [round(ib_pnp_12v_ma, 3), round(ic_pnp_load_12v_ma, 3)],
        "channel_a_npn_ic_at_35p5v_ma": round(ic_npn_35p5v_ma, 3),
        "channel_a_off_en_v_max": round(en_off_leak_v, 4),
        "channel_b_en_shunt_g_12v_min_15v_nom_35p5v_max_v": [round(v_shunt_g_12v_min, 2), round(v_shunt_g_15v_nom, 2), round(v_shunt_g_35p5v_max, 2)],
        "coldbreak_belly_open_to_hfet_off_typ_us_estimate": round(t_coldbreak_estimate_us, 1),
        "coldbreak_note": "Typical estimate only (TI t_D,OFF has no max). Robot pads stay at battery voltage after U1 turns off, so BT4 qualifies pogo CURRENT at physical separation; required mechanical lead: belly switch must open >= 1.0 ms before pogo separation at max lift speed.",
        "i_lim_nom_and_wc_a_extrapolated_from_ti_750ohm_row": [round(i_lim_nom, 2), floor2(i_lim_min), ceil2(i_lim_max)],
        "imon_gain_v_per_a_nom": round(imon_v_per_a_nom, 4),
        "imon_at_3a_min_max_v": [round(v_imon_3a_min, 4), round(v_imon_3a_max, 4)],
        "imon_short_gnd_ilim_shift_pct": round(i_lim_shift_short_gnd_pct, 2),
        "imon_driven_3v3_ilim_a_estimate": round(i_lim_if_driven_3v3, 2),
        "dvdt_sr_nom_v_per_ms": round(sr_nom, 2),
        "dvdt_ramp_15v_nom_fast_slow_ms_estimate": [round(t_ramp_nom_ms, 2), round(t_ramp_fast_ms, 2), round(t_ramp_slow_ms, 2)],
        "inrush_102uf_nom_and_max_a_estimate": [round(i_inrush_nom_a, 3), round(i_inrush_max_a, 3)],
        "itimer_blanking_ms_typ_min_max": [round(t_itimer_typ_ms, 2), round(t_itimer_min_ms, 2), round(t_itimer_max_ms, 2)],
        "u1_loss_during_blanking_at_2x_ilim_max_w": round(p_u1_blank_2x_ilim_w, 2),
        "pg_on_out_rise_fall_wc_v": [[round(pg_rise[0], 2), round(pg_rise[1], 2)], [round(pg_fall[0], 2), round(pg_fall[1], 2)]],
        "pgth_pin_at_35p5v_out_v": round(v_pgth_35p5, 2),
        "pgth_pin_one_bottom_open_at_35p5v_v": round(v_pgth_one_open_35p5, 2),
        "r_bulk_power_at_25v_mw": round(p_rbulk_25v_mw, 1),
        "c_bulk_clamp_reset_s_estimate": round(t_bulk_reset_s, 2),
        "dvdt_note": "TPS259474x restarts with dVdt after OVLO recovery (470x would bypass it). After a fast-trip it retries current-limited.",
        "fault_behaviour": "TPS259474L (fitted): overload between I_LIM and 2x I_LIM is passed for the ITIMER blanking time, then the circuit breaker opens (t_CB 2 us) and LATCHES. Hard short (> 2x I_LIM or > 22 A): fast-trip 500 ns typ (TI gives no max), ~30 us de-glitch, then current-limited operation (TI Table 7-3: short itself not latched) until thermal shutdown, which latches. Latches clear with EN < V_SD(F) (belly open, SMART_DISABLE pulse) or VIN -> 0 V. PG (J_EXP_B.1) is a status flag (PGTH = OUT/10.4), not proof of conduction.",
        "u1_power_3a_typ_and_max_w": [round(p_u1_3a_typ_w, 3), round(p_u1_3a_max_w, 3)],
        "u1_thermal_note": "TI 74.5 C/W is a JEDEC 4-layer figure and does not apply. Junction temperature is qualified by BT9 in the closed enclosure.",
        "vbus_sns_at_15v_24v_v": [round(vbus_sns_15v, 2), round(vbus_sns_24v, 2)],
        "j3_3v3_sw_3closed_v": round(v_sw_3closed, 2),
        "j3_short_rldo_each_mw": round(p_rldo_each_mw, 1),
        "j3_short_ldo_at_24v_mw": round(p_ldo_24v_short_mw, 1),
        "vpad_sns_zero_v": round(v_vp_0, 4),
        "vpad_sns_at_minus_and_plus_16p8v_v": [round(v_vp_m16p8, 3), round(v_vp_p16p8, 3)],
        "idle_pad_voltage_mv": round(v_pad_idle_mv, 2),
        "expansion_vpad_backfeed_at_5v_drive_ma": round(i_exp_backfeed_5v_ma, 3),
        "all_model_checks_pass": True,
    }


def render_pcb_png(out_png: str, title: str, bw: float, bh: float,
                   comps: list[Component], segs: list[Segment], vias: list[Via]):
    scale = 10.0
    pad_px = 44
    W = int(bw * scale) + 2 * pad_px
    H = int(bh * scale) + 2 * pad_px + 28
    img = Image.new("RGB", (W, H), (15, 23, 42))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, W, 28], fill=(30, 41, 59))
    dr.text((12, 7), title, fill=(241, 245, 249))

    def px(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * scale)) + pad_px, int(round((bh - y) * scale)) + pad_px + 28)

    p0, p1 = px(0.0, bh), px(bw, 0.0)
    dr.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(12, 74, 52), outline=(250, 204, 21), width=2)
    for s in segs:
        if s.layer == "bot":
            dr.line([px(s.x0, s.y0), px(s.x1, s.y1)], fill=(56, 189, 248), width=max(2, int(s.w * scale)))
    for s in segs:
        if s.layer == "top":
            dr.line([px(s.x0, s.y0), px(s.x1, s.y1)], fill=(248, 113, 113), width=max(2, int(s.w * scale)))
    for c in comps:
        cw, ch = c.courtyard
        ox, oy = c.cy_off
        a = px(c.x + ox - cw / 2.0, c.y + oy + ch / 2.0)
        b = px(c.x + ox + cw / 2.0, c.y + oy - ch / 2.0)
        col = (226, 232, 240) if c.assembly == "SMT" else ((253, 224, 71) if c.assembly == "THT_USER" else (148, 163, 184))
        dr.rectangle([a[0], a[1], b[0], b[1]], outline=col, width=1)
        for p in c.pads:
            pa = px(p.x - p.w / 2.0, p.y + p.h / 2.0)
            pb = px(p.x + p.w / 2.0, p.y - p.h / 2.0)
            if p.shape == "circle":
                dr.ellipse([pa[0], pa[1], pb[0], pb[1]], fill=(234, 179, 8) if p.plated else (15, 23, 42), outline=(250, 204, 21))
            else:
                dr.rectangle([pa[0], pa[1], pb[0], pb[1]], fill=(234, 179, 8))
            if p.drill > 0:
                if abs(p.slot_dx) > 1e-3 or abs(p.slot_dy) > 1e-3:
                    sa = px(p.x - p.slot_dx / 2.0, p.y - p.slot_dy / 2.0)
                    sb = px(p.x + p.slot_dx / 2.0, p.y + p.slot_dy / 2.0)
                    dr.line([sa, sb], fill=(15, 23, 42), width=max(3, int(p.drill * scale)))
                else:
                    da = px(p.x - p.drill / 2.0, p.y + p.drill / 2.0)
                    db = px(p.x + p.drill / 2.0, p.y - p.drill / 2.0)
                    dr.ellipse([da[0], da[1], db[0], db[1]], fill=(15, 23, 42))
        tx, ty = px(c.x, c.y)
        dr.text((tx - 10, ty - 5), c.ref, fill=(255, 255, 255))
    for v in vias:
        va = px(v.x - v.od / 2.0, v.y + v.od / 2.0)
        vb = px(v.x + v.od / 2.0, v.y - v.od / 2.0)
        dr.ellipse([va[0], va[1], vb[0], vb[1]], fill=(203, 213, 225))
    img.save(out_png)


# Cathode pin number per library part (silk bar goes on the cathode). Default "1" (SS34/1N4148W/B5819W: pad 1 = K).
CATHODE_PIN: dict[str, str] = {"C2286": "2"}

# Separately maintained EasyEDA Library 0-deg Pin-1 unit vectors (verified live via EasyEDA API!)
EASYEDA_LIB0_PIN1_VEC: dict[str, tuple[float, float]] = {
    "C2864845":  (-0.713, +0.701),  # TPS259474LRPWR: identical EasyEDA footprint/origin to C3662793
    "C193627":   (-1.000,  0.000),  # EEE-FT1V470AR D5 electrolytic: pad 1 '+' at -X (silk '+') -> CPL 0
    "C3662799":  (-0.713, +0.701),  # TPS259470ARPWR: identical EasyEDA footprint/origin to C3662793
    "C3662793":  (-0.713, +0.701),  # TPS259470LRPWR VQFN-HR-10: Pin 1 (-0.915, +0.900) Top-Left -> cpl_offset=0.0!
    "C8678":     (-1.000,  0.000),  # SS34 SMA: Pin 1 (Cathode) Left (-2.20, 0.00) -> cpl_offset=0.0!
    "C14289":    (+0.850, -0.527),  # HT7533-1 SOT-89-3: Pin 1 Bottom-Right, TAB Left -> +270 CCW!
    "C20917":    (+0.725, -0.688),  # AO3400A SOT-23: Pin 1 Bottom-Right -> +270 CCW!
    "C20526":    (+0.725, -0.688),  # MMBT3904 SOT-23: Pin 1 Bottom-Right -> +270 CCW!
    "C2500":     (+0.798, -0.602),  # BAV99 SOT-23: Pin 1 Bottom-Right -> +270 CCW!
    "C81598":    (-1.000,  0.000),  # 1N4148W SOD-123: Pin 1 (Cathode) Left
    "C8598":     (-1.000,  0.000),  # B5819W SOD-123: Pin 1 (Cathode) Left
    "C2286":     (+1.000,  0.000),  # KT-0603R LED 0603: EasyEDA pad 1 = ANODE at +X, pad 2 = K at -X -> CPL 0
    "C504129":   (-0.579, -0.815),  # CJQ13P04 SOP-8: Pin 1 (-1.905, -2.683) Bottom-Left (EasyEDA API 2026-11-28)
    "C8326":     (+0.725, -0.688),  # MMBT5401 SOT-23: Pin 1 (B) Bottom-Right -> +270 CCW (same lib FP as C20526)
}

# Separately maintained Datasheet Pin-Assignment Verification Table (TI SLVSFC9C & Manufacturer Drawings!)
DATASHEET_PIN_TABLE: dict[str, dict[str, str]] = {
    # TI TPS25947xx RPW (SLVSFC9C Table 5-1): 1=EN/UVLO, 2=OVLO, 3=PG/AUXOFF, 4=PGTH/FLT, 5=IN, 6=OUT, 7=DVDT, 8=GND, 9=ILM, 10=ITIMER
    "U1": {
        "1": "EN_NODE", "2": "OVLO_NODE", "3": "EFUSE_PG", "4": "EFUSE_PGTH", "10": "ITIMER_NODE",
        "5": "VBUS_15V", "6": "VPOGO_PLUS",
        "7": "DVDT_NODE", "8": "GND", "9": "ILM_NODE",
    },
    # SS34 SMA (C8678): 1=Cathode(VPOGO_PLUS), 2=Anode(GND)
    "D_OUT": {"1": "VPOGO_PLUS", "2": "GND"},
    # Holtek HT7533-1 SOT-89-3: 1=GND, 2=VIN+TAB, 3=VOUT
    "U_LDO": {"1": "GND", "2": "LDO_IN", "TAB": "LDO_IN", "3": "+3V3_SYS"},
    # AO3400A SOT-23: 1=G, 2=S, 3=D
    "Q_BELLY":    {"1": "QB_G",          "2": "GND", "3": "EN_SHUNT_G"},
    # CJQ13P04 SOP-8 (JSCJ datasheet): 1-3=S, 4=G, 5-8=D. Reverse blocker: S toward U1 (body diode D->S conducts forward)
    "Q_REV": {"1": "VBUS_15V", "2": "VBUS_15V", "3": "VBUS_15V", "4": "QREV_G",
              "5": "VBUS_FUSED", "6": "VBUS_FUSED", "7": "VBUS_FUSED", "8": "VBUS_FUSED"},
    # MMBT5401 / MMBT3904 SOT-23 (EasyEDA symbol): 1=B, 2=E, 3=C
    "Q_UVP": {"1": "UVP_B", "2": "VBUS_15V", "3": "UV_FEED"},
    "Q_UVN": {"1": "UVN_B", "2": "GND", "3": "UVN_C"},
    "Q_EN_SHUNT": {"1": "EN_SHUNT_G",    "2": "GND", "3": "EN_NODE"},
    "Q_INH":      {"1": "SMART_DISABLE", "2": "GND", "3": "EN_NODE"},
    # J3 5-Pin JST-XH: Pin 1=BELLY_OK, Pin 2=GND (ONLY adjacent neighbor to BELLY_OK!)
    "J3": {"1": "BELLY_OK", "2": "GND", "3": "+3V3_SW", "4": "SW_WL", "5": "SW_WR"},
}


def render_assembly_overlay_png(out_png: str, bw: float, bh: float, comps: list[Component], cpl_path: str):
    cpl_rows = {}
    with open(cpl_path) as f:
        for row in csv.DictReader(f):
            cpl_rows[row["Designator"]] = (
                float(row["Mid X"].replace("mm", "")),
                float(row["Mid Y"].replace("mm", "")),
                int(row["Rotation"]),
            )
    scale = 12.0
    pad_px = 48
    W = int(bw * scale) + 2 * pad_px
    H = int(bh * scale) + 2 * pad_px + 32
    img = Image.new("RGB", (W, H), (10, 15, 28))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, W, 32], fill=(30, 41, 59))
    dr.text((12, 9), "BeniDock v18 eFuse Assembly Overlay (Cyan=Copper Pin1, Lime Dot=EasyEDA Lib Pin1 via CPL Rot!)", fill=(241, 245, 249))

    def px(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * scale)) + pad_px, int(round((bh - y) * scale)) + pad_px + 32)

    p0, p1 = px(0.0, bh), px(bw, 0.0)
    dr.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(17, 24, 39), outline=(250, 204, 21), width=2)
    for c in comps:
        if c.assembly == "MECH":
            continue
        cw, ch = c.courtyard
        ox, oy = c.cy_off
        a = px(c.x + ox - cw / 2.0, c.y + oy + ch / 2.0)
        b = px(c.x + ox + cw / 2.0, c.y + oy - ch / 2.0)
        dr.rectangle([a[0], a[1], b[0], b[1]], outline=(100, 116, 139) if c.assembly == "SMT" else (250, 204, 21), width=1)
        for p in c.pads:
            pa = px(p.x - p.w / 2.0, p.y + p.h / 2.0)
            pb = px(p.x + p.w / 2.0, p.y - p.h / 2.0)
            fill = (34, 211, 238) if (p.pin == "1" and c.polarized) else (148, 163, 184)
            dr.rectangle([pa[0], pa[1], pb[0], pb[1]], fill=fill)
        if c.ref in cpl_rows:
            cx, cy, crot = cpl_rows[c.ref]
            mc = px(cx, cy)
            if c.lcsc in EASYEDA_LIB0_PIN1_VEC:
                vx, vy = rot_xy(*EASYEDA_LIB0_PIN1_VEC[c.lcsc], float(crot))
                p1_pad = next(p for p in c.pads if p.pin == "1" and not p.is_subpad)
                px_u, py_u = p1_pad.x - cx, p1_pad.y - cy
                plen = math.hypot(px_u, py_u) or 1.0
                dot_align = (vx * px_u + vy * py_u) / plen
                require(dot_align > 0.75, f"EasyEDA CPL rotation mismatch on {c.ref} ({c.lcsc}, CPL={crot}): dot={dot_align:.2f}!")
                tip = px(cx + vx * plen, cy + vy * plen)
                dr.line([mc, tip], fill=(74, 222, 128), width=2)
                dr.ellipse([tip[0] - 3, tip[1] - 3, tip[0] + 3, tip[1] + 3], fill=(74, 222, 128))
            else:
                rad = math.radians(crot)
                tip = px(cx + 1.4 * math.cos(rad), cy + 1.4 * math.sin(rad))
                dr.line([mc, tip], fill=(232, 121, 249), width=1)
            dr.text((mc[0] - 14, mc[1] - 12), f"{c.ref}({crot})", fill=(248, 250, 252))
        else:
            mc = px(c.x, c.y)
            dr.text((mc[0] - 10, mc[1] - 6), c.ref, fill=(253, 224, 71))
    img.save(out_png)


# ---------------- Independent Disk-Level Gerber & Excellon Copper-Island Verifier -------------------
def verify_exported_files_independently(out_dir: str, name: str, bw: float, bh: float,
                                        comps: list[Component], expect_slots: int, expect_smt: int) -> dict:
    xy_re = re.compile(r"X(-?\d+)Y(-?\d+)D0([123])\*")
    ap_c_re = re.compile(r"%ADD(\d+)C,([\d.]+)\*%")
    ap_r_re = re.compile(r"%ADD(\d+)R,([\d.]+)X([\d.]+)\*%")
    d_sel_re = re.compile(r"^D(\d+)\*$")

    # 1. Quadrant-I header/bounds check on all Gerbers + verify TI split paste apertures in .gtp!
    for ext in ("gtl", "gbl", "gts", "gbs", "gtp", "gto", "gko"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        require(os.path.exists(p), f"Missing Gerber: {p}")
        txt = open(p).read()
        require("%FSLAX44Y44*%" in txt and "%MOMM*%" in txt and "M02*" in txt, f"Malformed RS-274X in {ext}")
        if ext == "gtp":
            require("R,0.280X1.060*%" in txt, "Missing TI RPW0010A split 0.28x1.06 mm paste aperture in .gtp!")
        first_d01 = txt.find("D01*")
        if first_d01 >= 0:
            g01 = txt.find("G01*")
            require(0 <= g01 < first_d01, f"{ext}: D01 draw before an explicit G01 plot mode (Ucamco: undefined)")
        for m in xy_re.finditer(txt):
            xv, yv = int(m.group(1)) / 10000.0, int(m.group(2)) / 10000.0
            require(-0.01 <= xv <= bw + 0.01 and -0.01 <= yv <= bh + 0.01, f"Bounds error in {ext}: ({xv},{yv})")

    # 1b. U1 RPW0010A paste & mask artwork re-parsed from disk (count, size and location of every opening)
    def flashes(ext: str) -> list[tuple[float, float, tuple]]:
        aps_: dict[int, tuple] = {}
        cur = None
        out = []
        for raw in open(os.path.join(out_dir, f"{name}.{ext}")):
            ln = raw.strip()
            mc = ap_c_re.match(ln)
            if mc:
                aps_[int(mc.group(1))] = ("C", float(mc.group(2))); continue
            mr = ap_r_re.match(ln)
            if mr:
                aps_[int(mr.group(1))] = ("R", float(mr.group(2)), float(mr.group(3))); continue
            ms = d_sel_re.match(ln)
            if ms:
                cur = int(ms.group(1)); continue
            mxy = xy_re.match(ln)
            if mxy and mxy.group(3) == "3":
                out.append((int(mxy.group(1)) / 1e4, int(mxy.group(2)) / 1e4, aps_[cur]))
        return out

    u1c = next(c for c in comps if c.ref == "U1")
    def in_u1(x, y):
        return abs(x - u1c.x) < 1.4 and abs(y - u1c.y) < 1.4
    u1_paste = [f for f in flashes("gtp") if in_u1(f[0], f[1])]
    split = [f for f in u1_paste if f[2] == ("R", 0.28, 1.06)]
    exp_split = sorted([(round(u1c.x + dx, 3), round(u1c.y + dy, 3)) for dx in (-0.25, 0.25) for dy in (-0.61, 0.61)])
    require(sorted((round(x, 3), round(y, 3)) for x, y, _ in split) == exp_split,
            f"U1 split paste windows wrong: {[(x, y) for x, y, _ in split]}")
    sig_paste = [f for f in u1_paste if f[2] == ("R", 0.6, 0.25)]
    require(len(sig_paste) == 4, f"U1 signal-pin paste must be 4x full 0.60x0.25 mm, got {len(sig_paste)}")
    require(len(u1_paste) == 16, f"U1 paste opening count {len(u1_paste)} != 16 (4 split + 4 signal + 8 corner L)")
    exp_u1 = []
    for p in u1c.pads:
        if p.paste_scale < 0.0:
            exp_u1 += [(p.x, p.y - 0.61, 0.28, 1.06), (p.x, p.y + 0.61, 0.28, 1.06)]
        elif p.paste_exact:
            exp_u1.append((p.x, p.y, p.w, p.h))
        else:
            exp_u1.append((p.x, p.y, max(0.15, round(p.w * p.paste_scale, 3)), max(0.15, round(p.h * p.paste_scale, 3))))
    got_u1 = sorted((round(x, 3), round(y, 3), round(a[1], 3), round(a[2], 3)) for x, y, a in u1_paste)
    require(got_u1 == sorted((round(x, 3), round(y, 3), round(w, 3), round(h, 3)) for x, y, w, h in exp_u1),
            "U1 paste multiset (position + size of all 16 openings) does not match the land pattern")
    for x, y, _ in split:
        hits = [p for p in u1c.pads if p.pin in ("5", "6") and abs(p.x - x) < 1e-3 and abs(y - p.y) < 0.62]
        require(len(hits) == 1, f"U1 split paste at ({x},{y}) not on a power bar")
    u1_mask = [f for f in flashes("gts") if in_u1(f[0], f[1])]
    require(len(u1_mask) == sum(1 for p in u1c.pads), "U1 mask opening count mismatch")
    min_web = 9.9
    rects = [(x, y, a[1], a[2]) for x, y, a in u1_mask]
    pin_of = {}
    for x, y, w, h in rects:
        pin_of[(x, y)] = next(p.pin for p in u1c.pads if abs(p.x - x) < 1e-3 and abs(p.y - y) < 1e-3)
    for i, (x1_, y1_, w1, h1) in enumerate(rects):
        for x2_, y2_, w2, h2 in rects[i + 1:]:
            if pin_of[(x1_, y1_)] == pin_of[(x2_, y2_)]:
                continue
            gx_ = max(0.0, abs(x1_ - x2_) - (w1 + w2) / 2.0)
            gy_ = max(0.0, abs(y1_ - y2_) - (h1 + h2) / 2.0)
            min_web = min(min_web, math.hypot(gx_, gy_))
    require(min_web >= 0.10 - 1e-6, f"U1 solder-mask web {min_web:.3f} mm < 0.10 mm (JLC green minimum)")

    # 2. Parse Excellon .drl (slots + round PTH drills)
    drl_txt = open(os.path.join(out_dir, f"{name}.drl")).read()
    require("FMAT,2" in drl_txt and "METRIC,TZ" in drl_txt and "G90" in drl_txt and "M30" in drl_txt, "Bad Excellon header")
    tools: dict[str, float] = {}
    cur_t = None
    pth_pts: list[tuple[float, float, float]] = []
    g85_slots: list[tuple[float, float, float, float, float]] = []
    for raw in drl_txt.splitlines():
        ln = raw.strip()
        m_td = re.fullmatch(r"(T\d+)C([\d.]+)", ln)
        if m_td:
            tools[m_td.group(1)] = float(m_td.group(2)); continue
        m_ts = re.fullmatch(r"(T\d+)", ln)
        if m_ts and m_ts.group(1) in tools:
            cur_t = m_ts.group(1); continue
        m_sl = re.fullmatch(r"X(-?[\d.]+)Y(-?[\d.]+)G85X(-?[\d.]+)Y(-?[\d.]+)", ln)
        if m_sl and cur_t:
            x0, y0, x1, y1 = map(float, m_sl.groups())
            g85_slots.append((x0, y0, x1, y1, tools[cur_t]))
            pth_pts.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, tools[cur_t]))
            continue
        m_pt = re.fullmatch(r"X(-?[\d.]+)Y(-?[\d.]+)", ln)
        if m_pt and cur_t:
            pth_pts.append((float(m_pt.group(1)), float(m_pt.group(2)), tools[cur_t]))

    require(len(g85_slots) == expect_slots, f"Slot count mismatch: {len(g85_slots)} vs {expect_slots}")

    # Verify Datasheet Pin-Table against exported netlist_verified.json
    nl_doc = json.load(open(os.path.join(out_dir, "netlist_verified.json")))
    pin_to_net: dict[str, str] = {}
    for nn, plist in nl_doc["nets"].items():
        for pid in plist:
            pin_to_net[pid] = nn
    for ref, pmap in DATASHEET_PIN_TABLE.items():
        for pin, exp_net in pmap.items():
            got_net = pin_to_net.get(f"{ref}.{pin}")
            require(got_net == exp_net, f"Datasheet pin-table mismatch on {ref}.{pin}: got {got_net}, expected {exp_net}!")

    # Verify exact XKB DC-005-5A-2.0 1.0x3.5 mm slots & AMASS XT30PW-M30.G.Y centered drills
    for x0, y0, x1, y1, td in g85_slots:
        slen = math.hypot(x1 - x0, y1 - y0) + td
        require(abs(td - 1.00) < 1e-3 and abs(slen - 3.50) < 0.02, f"J1 slot geometry wrong: {td}x{slen:.2f}mm")
    anchors = [(x, y) for x, y, d in pth_pts if abs(d - 1.15) < 1e-3]
    pwr_xt  = [(x, y) for x, y, d in pth_pts if abs(d - 1.85) < 1e-3]
    require(len(anchors) == 2 and len(pwr_xt) == 2, f"XT30 drill count wrong: anc={len(anchors)}, pwr={len(pwr_xt)}")
    require(abs(abs(anchors[0][1] - anchors[1][1]) - 11.00) < 0.02, "XT30 anchor Y pitch != 11.00mm")
    require(abs(abs(pwr_xt[0][1] - pwr_xt[1][1]) - 5.00) < 0.02, "XT30 power pin pitch != 5.00mm")
    require(abs(abs(pwr_xt[0][0] - anchors[0][0]) - 10.00) < 0.02, "XT30 anchor-to-pin X != 10.00mm")

    # 3. Rasterize exported .gtl, .gbl, .gts, .gto at 25 px/mm directly from Gerber text!
    res = 25
    W, H = int(math.ceil(bw * res)) + 4, int(math.ceil(bh * res)) + 4

    def raster_gerber(ext: str) -> Image.Image:
        img = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(img)
        aps: dict[int, tuple] = {}
        cur_ap = None
        cx = cy = 0.0
        for raw in open(os.path.join(out_dir, f"{name}.{ext}")):
            ln = raw.strip()
            mc = ap_c_re.match(ln)
            if mc:
                aps[int(mc.group(1))] = ("C", float(mc.group(2))); continue
            mr = ap_r_re.match(ln)
            if mr:
                aps[int(mr.group(1))] = ("R", float(mr.group(2)), float(mr.group(3))); continue
            ms = d_sel_re.match(ln)
            if ms:
                cur_ap = int(ms.group(1)); continue
            mxy = xy_re.match(ln)
            if mxy and cur_ap in aps:
                nx_, ny_, op = int(mxy.group(1)) / 10000.0, int(mxy.group(2)) / 10000.0, mxy.group(3)
                ap = aps[cur_ap]
                if op == "2":
                    cx, cy = nx_, ny_
                elif op == "3":
                    px_, py_ = int(round(nx_ * res)), int(round(ny_ * res))
                    if ap[0] == "C":
                        r_ = max(1, int(round(ap[1] * res / 2.0)))
                        dr.ellipse([px_ - r_, py_ - r_, px_ + r_, py_ + r_], fill=255)
                    else:
                        hw_, hh_ = max(1, int(round(ap[1] * res / 2.0))), max(1, int(round(ap[2] * res / 2.0)))
                        dr.rectangle([px_ - hw_, py_ - hh_, px_ + hw_, py_ + hh_], fill=255)
                    cx, cy = nx_, ny_
                elif op == "1":
                    w_ = max(1, int(round(ap[1] * res)))
                    p0 = (int(round(cx * res)), int(round(cy * res)))
                    p1 = (int(round(nx_ * res)), int(round(ny_ * res)))
                    dr.line([p0, p1], fill=255, width=w_)
                    r_ = max(1, w_ // 2)
                    dr.ellipse([p0[0] - r_, p0[1] - r_, p0[0] + r_, p0[1] + r_], fill=255)
                    dr.ellipse([p1[0] - r_, p1[1] - r_, p1[0] + r_, p1[1] + r_], fill=255)
                    cx, cy = nx_, ny_
        return img

    gtl_img = raster_gerber("gtl")
    gbl_img = raster_gerber("gbl")
    gts_img = raster_gerber("gts")
    gto_img = raster_gerber("gto")

    # Fiducials: inside each 1.0 mm-radius mask opening the only copper is the 0.5 mm-radius centre disc
    fid_stray_px = 0
    gtl_px = gtl_img.load()
    for c in comps:
        for p in c.pads:
            if not p.is_fiducial:
                continue
            cxp, cyp = p.x * res, p.y * res
            for xx in range(int(cxp - 1.2 * res), int(cxp + 1.2 * res) + 1):
                for yy in range(int(cyp - 1.2 * res), int(cyp + 1.2 * res) + 1):
                    rr_mm = math.hypot(xx - cxp, yy - cyp) / res
                    if 0.58 < rr_mm <= 1.05 and gtl_px[xx, yy]:
                        fid_stray_px += 1
    require(fid_stray_px == 0, f"Foreign copper inside fiducial mask openings: {fid_stray_px} px")
    gts_b, gto_b = gts_img.tobytes(), gto_img.tobytes()
    silk_mask_overlap_px = sum(1 for a, b in zip(gts_b, gto_b) if a and b)
    require(silk_mask_overlap_px == 0, f"Gerber silk-over-mask overlap detected: {silk_mask_overlap_px} pixels!")

    top_pix = gtl_img.load()
    bot_pix = gbl_img.load()
    pth_set = set()
    for x, y, _ in pth_pts:
        px_, py_ = int(round(x * res)), int(round(y * res))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if 0 <= px_ + dx < W and 0 <= py_ + dy < H:
                    pth_set.add((px_ + dx, py_ + dy))

    comp_id = [[[-1] * H for _ in range(W)] for _ in range(2)]
    cur_cid = 0
    for lyr, pix in ((0, top_pix), (1, bot_pix)):
        for x in range(W):
            for y in range(H):
                if pix[x, y] and comp_id[lyr][x][y] == -1:
                    stack = [(lyr, x, y)]
                    comp_id[lyr][x][y] = cur_cid
                    while stack:
                        cl, cx_, cy_ = stack.pop()
                        cpix = top_pix if cl == 0 else bot_pix
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx_, ny_ = cx_ + dx, cy_ + dy
                            if 0 <= nx_ < W and 0 <= ny_ < H and cpix[nx_, ny_] and comp_id[cl][nx_][ny_] == -1:
                                comp_id[cl][nx_][ny_] = cur_cid
                                stack.append((cl, nx_, ny_))
                        if (cx_, cy_) in pth_set:
                            ol = 1 - cl
                            opix = top_pix if ol == 0 else bot_pix
                            if opix[cx_, cy_] and comp_id[ol][cx_][cy_] == -1:
                                comp_id[ol][cx_][cy_] = cur_cid
                                stack.append((ol, cx_, cy_))
                    cur_cid += 1

    net_to_cids: dict[str, set[int]] = {}
    cid_to_nets: dict[int, set[str]] = {}
    for c in comps:
        for p in c.pads:
            if not p.plated or not p.net or p.net == "NPTH":
                continue
            px_, py_ = int(round(p.x * res)), int(round(p.y * res))
            cid = comp_id[0][px_][py_] if p.layer in ("top", "both") else comp_id[1][px_][py_]
            require(cid != -1, f"Gerber pad missing copper at {p.ref}.{p.pin} ({p.x},{p.y})")
            nn = f"{p.net}@{p.ref}.{p.pin}" if p.net.startswith("NC_") else p.net   # every NC pad is its own net
            net_to_cids.setdefault(nn, set()).add(cid)
            cid_to_nets.setdefault(cid, set()).add(nn)

    unassigned = [cid for cid in range(cur_cid) if cid not in cid_to_nets]
    require(not unassigned, f"Floating copper islands with no pad: {len(unassigned)}")
    opens = {n: sorted(cids) for n, cids in net_to_cids.items() if len(cids) > 1}
    shorts = {cid: sorted(ns) for cid, ns in cid_to_nets.items() if len(ns) > 1}
    if opens:
        detail = {n: {cid: sorted(f"{p.ref}.{p.pin}" for c in comps for p in c.pads
                                  if p.net == n and p.plated and (comp_id[0][int(round(p.x * res))][int(round(p.y * res))] == cid
                                                                  or comp_id[1][int(round(p.x * res))][int(round(p.y * res))] == cid))[:8]
                      for cid in cids} for n, cids in opens.items()}
        require(False, f"Independent Gerber rasterizer detected OPENS: {detail}")
    require(not shorts, f"Independent Gerber rasterizer detected SHORTS: {shorts}")

    # 4. BOM/CPL 1:1 SMT designator parity
    bom_refs = set()
    with open(os.path.join(out_dir, "bom_jlcpcb.csv")) as f:
        for row in csv.DictReader(f):
            for r in row["Designator"].split(","):
                r = r.strip()
                if r:
                    bom_refs.add(r)
    cpl_refs = set()
    with open(os.path.join(out_dir, "cpl_jlcpcb.csv")) as f:
        for row in csv.DictReader(f):
            cpl_refs.add(row["Designator"].strip())
    require(bom_refs == cpl_refs and len(bom_refs) == expect_smt,
            f"BOM/CPL mismatch: bom={len(bom_refs)}, cpl={len(cpl_refs)}, expected={expect_smt}")

    return {
        "gerber_raster_resolution_px_per_mm": res,
        "copper_islands_extracted": cur_cid,
        "gerber_opens": 0,
        "gerber_shorts": 0,
        "silk_over_mask_overlap_pixels": silk_mask_overlap_px,
        "gerber_g01_before_first_d01_all_layers": True,
        "u1_paste_openings": {"total": len(u1_paste), "split_power_0p28x1p06": len(split), "signal_full_0p60x0p25": len(sig_paste)},
        "u1_min_solder_mask_web_mm": round(min_web, 3),
        "u1_paste_multiset_matches_land_pattern": True,
        "fiducial_stray_copper_px": fid_stray_px,
        "floating_copper_islands": 0,
        "excellon_pth_round_and_slots": [len(pth_pts) - len(g85_slots), len(g85_slots)],
        "bom_cpl_smt_parity_count": len(bom_refs),
        "independent_gerber_verification_pass": True,
    }


def export_board(name: str, bw: float, bh: float, comps: list[Component], segs: list[Segment],
                 vias: list[Via], drc: dict, elec_report: dict, title: str,
                 extra_labels: list[tuple[str, float, float, float]], expect_slots: int) -> dict:
    out_dir = os.path.join(PCB_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    write_gerber_copper(os.path.join(out_dir, f"{name}.gtl"), "top", comps, segs, vias)
    write_gerber_copper(os.path.join(out_dir, f"{name}.gbl"), "bot", comps, segs, vias)
    write_gerber_mask_or_paste(os.path.join(out_dir, f"{name}.gts"), "top", comps, expand=0.06, smt_only=False)
    write_gerber_mask_or_paste(os.path.join(out_dir, f"{name}.gbs"), "bot", comps, expand=0.06, smt_only=False)
    write_gerber_mask_or_paste(os.path.join(out_dir, f"{name}.gtp"), "top", comps, expand=-0.03, smt_only=True)
    silk_rep = write_gerber_silk_clean(os.path.join(out_dir, f"{name}.gto"), comps, bw, bh, extra_labels)
    write_gerber_outline(os.path.join(out_dir, f"{name}.gko"), bw, bh)
    pth_r, pth_s = write_excellon_drill(os.path.join(out_dir, f"{name}.drl"), comps, vias, plated=True)
    npth_r, _ = write_excellon_drill(os.path.join(out_dir, f"{name}-NPTH.drl"), comps, vias, plated=False)

    zpath = os.path.join(out_dir, f"{name}_gerbers.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for ext in ("gtl", "gbl", "gts", "gbs", "gtp", "gto", "gko", "drl"):
            zf.write(os.path.join(out_dir, f"{name}.{ext}"), f"{name}.{ext}")
        if npth_r > 0:
            zf.write(os.path.join(out_dir, f"{name}-NPTH.drl"), f"{name}-NPTH.drl")

    doc = write_bom_cpl_netlist(out_dir, comps, drc, elec_report)
    indep = verify_exported_files_independently(
        out_dir, name, bw, bh, comps, expect_slots=expect_slots,
        expect_smt=sum(1 for c in comps if c.assembly == "SMT"),
    )
    doc["independent_gerber_verification"] = indep
    doc["silkscreen"] = silk_rep
    with open(os.path.join(out_dir, "netlist_verified.json"), "w") as f:
        json.dump(doc, f, indent=2)

    render_pcb_png(os.path.join(RENDER_DIR, f"{name}_preview.png"), title, bw, bh, comps, segs, vias)
    render_assembly_overlay_png(os.path.join(RENDER_DIR, f"{name}_assembly_overlay.png"),
                                bw, bh, comps, os.path.join(out_dir, "cpl_jlcpcb.csv"))
    return doc


def main():
    elec = verify_electrical_math_v18()
    bw, bh, comps = build_modular_base_v18()
    segs, vias, drc = route_board_2layer(bw, bh, comps)
    labels = [
        ("BENIDOCK V18R42 EFUSE BASE", 14.0, 56.6, 1.20),
        ("15V IN 3A", 70.0, 2.0, 1.00),
        ("XT30 OUT", 8.0, 2.0, 1.00),
        ("J3 BELLY", 3.0, 52.2, 1.00),
    ]
    doc = export_board(
        "modular_base_v18_88x60mm", bw, bh, comps, segs, vias, drc, elec,
        "BeniDock v18 r4.2 eFuse Stage-1 Base (88x60mm, TPS259474LRPWR + Q_REV, dual interlock)",
        labels, expect_slots=3,
    )
    print(json.dumps({
        "bom_summary": doc["bom_summary"],
        "drc": doc["drc"],
        "independent_gerber_verification": doc["independent_gerber_verification"],
        "electrical_verification": doc["electrical_verification"],
        "silkscreen": doc["silkscreen"],
    }, indent=2))


if __name__ == "__main__":
    main()
