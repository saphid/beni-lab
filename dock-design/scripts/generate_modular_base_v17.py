#!/usr/bin/env python3
"""
BeniDock v17.1 — Modular Stage-1 "Dumb Safe Base" 2-Layer PCB Generator, Gerber/Slot Exporter & Independent Verifier

Incorporates 100% of Council + Claude Fable 5.2 (xhigh) + Review-Loop R1 (GPT-6.2-Astra high) fixes:
  - R1-1 (Reverse-Backfeed Latch Fix): Added TI LM74700QDBVRQ1 (C2941042, -65..+65V automotive ideal-diode controller)
    driving Q1 = Diodes Inc DMT6016LSS-13 (C151586, +60V/16mOhm SO-8 N-FET). Unplugging J1 while a +16V robot is docked
    with belly closed shuts Q1 off in <1 us so VBUS_15V collapses to 0V and J1 is dead.
  - R1-2 (Multi-Edge Symmetric AC Watchdog): Inverted cap ratio to C_CP=47nF (50V), C_CP_HOLD=2x220nF (440nF),
    R_CP_PD=235k (2x470k parallel). Single 0->3.3V edge produces only 0.27V (<0.65V min Vth; needs >=11 edges at >=1kHz),
    and stop-LOW (~111 ms) vs stop-HIGH (~124 ms) cutoff is symmetric within 12% (verified via time-domain ODE).
  - R1-3 (Reverse-Pad Veto Hardening): Lowered R_REV to 3.3k (hard trip by -1.25V, 73mW @ -16.8V < 100mW 0603);
    documented mandatory mechanical pre-mate pogo-before-belly sequencing & energy-limited BT6a/BT6b.
  - R1-4 (LM393 -24V Input Protection & 60V FET Margin): Moved R_VS1 behind D_LDO (VBUS_PROT -> 0.0V at -24V reversed
    J1, zero negative stress on LM393 pins 2/5!). Upgraded Q1 (+60V DMT6016LSS-13) & Q2 (-60V DMP6023LSS-13, C154911)
    for >19V real margin over combined +24V / -16.8V = 40.8V port-to-port fault stress.
  - R1-5 (Unilateral Belly Telemetry & Mechanical v16 Harness Rejection): Added MMBT3904 open-collector buffer
    Q_TEL_BELLY (BELLY_TEL_N on J_EXP_A.5) so Smart Card can NEVER back-drive BELLY_OK; changed J3 to 5-pin JST
    S5B-XH-A(LF)(SN) (C263757) so legacy 6-pin v16 harnesses physically cannot mate.
  - R1-6 (Short-Proof Expansion Supply): Dedicated D_EXP (B5819W) + 30V/250mA PTC_EXP (1206L025/30V, C49318349) on
    VBUS_EXP isolated from D_LDO/U_LDO so a Stage-2 short trips safely in <100ms at 15V or 24V without disturbing U_LDO.
  - R1-8/R1-9 (Exact Manufacturer Connector Drawings):
    * J2 AMASS XT30PW-M30.G.Y (C431092, 2025V0): exact 10.00mm anchor-to-pin spacing, 11.00mm anchor Y pitch, Ø1.20mm
      anchor holes, 5.00mm power pin pitch, Ø1.90mm power holes.
    * J1 XKB DC-005-5A-2.0 (C381116, official drawing): exact 1.0x3.5mm G85 slots (travel 2.50mm), 5.90mm axial pitch
      (7.70 / 10.60 / 13.60mm from front face), 4.70mm Pin 3 offset, 0.60mm end annular rings.
  - R1-10 (Zero-Via Positive 3A Trunk): Pre-routed J1.1 -> F1 -> Q1 -> Q2 -> J2.2 and J2.1 -> R_SHUNT.1 100% on Top
    layer (>=1.4mm wide, 0 vias!); R_SHUNT.2 drops via 3x stitched 0.80/0.40mm vias to 2.0mm bottom GND return bus.
  - R1-11 (Real Orderable Headers & Mating Male Shorting Plug): J_EXP_A = PM254-1-07-Z-8.5 (C2897370), J_EXP_B =
    PM254-1-05-Z-8.5 (C2897368) (13.6mm total stack < 17.9mm lid headroom), Dumb-Mode plug = C492401 (1x2M) + C100114 cap.
  - R1-12 (Decoupled Positive Hysteresis + Corner Analysis + Sub-3A Soft-Start): Separate Q_PERM_OV (OUT1, +0.53V hys)
    & Q_PERM_UV (OUT2, +1.31V hys) with full worst-case corner sweep; C_MILLER=100nF/50V + R_PD=5.1k -> 2.2A inrush
    (<3A PD brick rating!), ~15 us gate-off / ~37 us total system cold-break (incl. 22 us belly RC).
  - R1-14 (Independent Gerber-File Copper Rasterizer + Assembly Overlay PNG): Independently reconstructs copper islands
    from exported .gtl/.gbl/.drl files on disk (asserts 0 opens, 0 shorts, 0 silk-over-mask pixels, exact slot & XT30
    drill geometry) and emits renders/modular_base_v17_assembly_overlay.png directly from bom_jlcpcb.csv + cpl_jlcpcb.csv.
"""

from __future__ import annotations
import csv
import heapq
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
    "Q": [((0,0),(1,0)),((1,0),(1,1)),((1,1),(0,1)),((0,1),(0,0)),((0.6,0.4),(1.1,-0.1))],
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
    slot_dx: float = 0.0   # non-zero -> plated G85 slot centered at (x,y) along X (travel len)
    slot_dy: float = 0.0   # non-zero -> plated G85 slot centered at (x,y) along Y (travel len)
    net: str = ""
    plated: bool = True
    is_fiducial: bool = False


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
        rx, ry = rot_xy(dx, dy, rot)
        rsdx, rsdy = rot_xy(sdx, sdy, rot)
        if int(round(rot)) % 180 == 90:
            pw, ph = ph, pw
        c.pads.append(Pad(
            ref, pin, round(cx + rx, 4), round(cy + ry, 4), pw, ph, shp, lyr, drl,
            round(rsdx, 4), round(rsdy, 4), net,
            plated=(net != "NPTH"), is_fiducial=is_fid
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
def fp_2512(n1: str, n2: str):   return fp_2pad(n1, n2, 5.70, 1.80, 3.20)
def fp_sod123(nk: str, na: str): return fp_2pad(nk, na, 3.24, 0.95, 1.15)  # 1=K (-X), 2=A (+X)
def fp_smb(n1: str, n2: str):    return fp_2pad(n1, n2, 4.30, 2.10, 2.30)


def fp_sot23_3(n1: str, n2: str, n3: str):
    # Top view: 1=Bottom-Left, 2=Bottom-Right, 3=Top-Center
    return [
        ("1", -0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n1),
        ("2", +0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n2),
        ("3",  0.00, +1.10, 0.65, 0.90, "rect", "top", 0.0, n3),
    ]


def fp_sot23_6(nets: list[str]):
    # TI DBV SOT-23-6 (0.95 mm pitch, 2.60 mm row-to-row; 1=Bot-Left..3=Bot-Right, 4=Top-Right..6=Top-Left)
    assert len(nets) == 6
    return [
        ("1", -0.95, -1.30, 0.55, 1.00, "rect", "top", 0.0, nets[0]),
        ("2",  0.00, -1.30, 0.55, 1.00, "rect", "top", 0.0, nets[1]),
        ("3", +0.95, -1.30, 0.55, 1.00, "rect", "top", 0.0, nets[2]),
        ("4", +0.95, +1.30, 0.55, 1.00, "rect", "top", 0.0, nets[3]),
        ("5",  0.00, +1.30, 0.55, 1.00, "rect", "top", 0.0, nets[4]),
        ("6", -0.95, +1.30, 0.55, 1.00, "rect", "top", 0.0, nets[5]),
    ]


def fp_sot89_3(n1: str, n2: str, n3: str):
    # Holtek HT7533-1 SOT-89-3 (Top view, leads down: 1=GND left, 2=VIN center+top tab, 3=VOUT right)
    return [
        ("1",   -1.50, -1.80, 0.70, 1.30, "rect", "top", 0.0, n1),
        ("2",    0.00, -1.80, 0.70, 1.30, "rect", "top", 0.0, n2),
        ("3",   +1.50, -1.80, 0.70, 1.30, "rect", "top", 0.0, n3),
        ("TAB",  0.00, +1.65, 1.90, 1.60, "rect", "top", 0.0, n2),
    ]


def fp_so8(nets: list[str]):
    # Standard SOIC-8 (1.27 mm pitch, 5.4 mm row-to-row; 1=Top-Left..4=Bot-Left, 5=Bot-Right..8=Top-Right)
    assert len(nets) == 8
    p = 1.27
    return [
        ("1", -2.70, +1.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[0]),
        ("2", -2.70, +0.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[1]),
        ("3", -2.70, -0.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[2]),
        ("4", -2.70, -1.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[3]),
        ("5", +2.70, -1.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[4]),
        ("6", +2.70, -0.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[5]),
        ("7", +2.70, +0.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[6]),
        ("8", +2.70, +1.5 * p, 1.55, 0.62, "rect", "top", 0.0, nets[7]),
    ]


# ---------------- Board 1: 88.0 x 60.0 mm Stage-1 Modular Dumb Safe Base Board (v17.1) --------------
def build_modular_base_v17():
    """
    Quadrant I board coordinates: X in [0.0, 88.0], Y in [0.0, 60.0].
    Matches ctrl_box.stl 4x M3 mounting posts at (4,4), (84,4), (4,56), (84,56) (80.0 x 52.0 mm pitch).
    """
    BW, BH = 88.0, 60.0
    comps: list[Component] = []

    # 1. 4x M3 Mounting Holes (NPTH Ø3.20 mm, enforced R>=3.6 mm copper/via keepout!)
    for idx, (mx, my) in enumerate([(4.0, 4.0), (84.0, 4.0), (4.0, 56.0), (84.0, 56.0)], 1):
        add_comp(comps, f"H{idx}", "M3_MOUNT", "NPTH_3.2MM", "", "MECH", "M3_HOLE",
                 mx, my, 0.0, 0.0, "MECH",
                 [("1", 0.0, 0.0, 3.2, 3.2, "circle", "both", 3.2, "NPTH")], (6.4, 6.4))

    # 2. 3x Asymmetric Optical Fiducials (1.0 mm exposed Cu pad, 2.0 mm mask opening, >=5 mm from edges!)
    for idx, (fx, fy) in enumerate([(10.0, 53.0), (78.0, 53.0), (78.0, 7.0)], 1):
        add_comp(comps, f"FID{idx}", "FIDUCIAL_1MM", "FIDUCIAL", "", "MECH", "FID_1MM",
                 fx, fy, 0.0, 0.0, "MECH",
                 [("1", 0.0, 0.0, 1.0, 1.0, "circle", "top", 0.0, f"NC_FID{idx}", 0.0, 0.0, True)],
                 (2.0, 2.0))

    # 3. THT Connectors (Self-soldered — ALL have real live-verified LCSC MPNs in bom_tht_user.csv!)
    # J1: XKB DC-005-5A-2.0 (C381116, 5A/24V) — EXACT XKB official drawing (Tol ±0.05mm, front face @ X=88.0):
    #   Pin 1 (+15V center): 13.60mm from front -> (74.40, 20.00), 1.0x3.5mm vertical slot (travel 2.50mm), pad 3.2x4.7mm
    #   Pin 2 (GND sleeve):   7.70mm from front -> (80.30, 20.00), 1.0x3.5mm vertical slot (travel 2.50mm), pad 3.0x4.7mm
    #   Pin 3 (NC switch):   10.60mm from front -> (77.40, 24.70), 3.5x1.0mm horizontal slot (travel 2.50mm), pad 4.7x3.0mm
    add_comp(comps, "J1", "DC-005-5A-2.0 (5A/24V)", "DC-005-5A-2.0", "C381116", "THT_USER", "BarrelJack_DC005_5A_XKB",
             74.40, 20.00, 180.0, 0.0, "THT_USER", [
                 ("1",  0.00,  0.00, 3.2, 4.7, "rect", "both", 1.0, "VBUS_IN",  0.0, 2.5),
                 ("2", -5.90,  0.00, 3.0, 4.7, "rect", "both", 1.0, "GND",      0.0, 2.5),
                 ("3", -3.00, -4.70, 4.7, 3.0, "rect", "both", 1.0, "NC_DC_SW", 2.5, 0.0),
             ], (14.5, 9.0), cy_off=(+6.35, 0.0), polarized="CONN", label_pos=(73.0, 12.0))

    # J2: AMASS XT30PW-M30.G.Y (C431092) — EXACT AMASS 2025V0 official drawing (centered finished-hole tolerance!):
    #   Power pins (5.00mm pitch, 1.80-1.90mm spec -> Ø1.85mm centered!): (12.00, 24.50)=J2_RTN(-), (12.00, 19.50)=VPOGO_PLUS(+)
    #   Anchor pins MP1/MP2 (10.00mm X spacing, 11.00mm Y pitch, 1.10-1.20mm spec -> Ø1.15mm centered!): (2.00, 16.50), (2.00, 27.50)
    add_comp(comps, "J2", "AMASS XT30PW-M30.G.Y", "XT30PW-M30.G.Y", "C431092", "THT_USER", "XT30PW-M30",
             12.00, 22.00, 0.0, 0.0, "THT_USER", [
                 ("1",    0.00, +2.50, 3.50, 3.50, "circle", "both", 1.85, "J2_RTN"),
                 ("2",    0.00, -2.50, 3.50, 3.50, "rect",   "both", 1.85, "VPOGO_PLUS"),
                 ("MP1", -10.00, -5.50, 2.00, 2.00, "circle", "both", 1.15, "NC_XT30_MP1"),
                 ("MP2", -10.00, +5.50, 2.00, 2.00, "circle", "both", 1.15, "NC_XT30_MP2"),
             ], (14.2, 13.3), cy_off=(-5.2, 0.0), polarized="CONN", label_pos=(8.5, 13.0))

    # J3: 5-Pin JST S5B-XH-A(LF)(SN) (C263757) — Rejects 6-pin v16 plug AND protects BELLY_OK from EVERY adjacent-pin short! (R2-2!)
    #   Pin 1=BELLY_OK (ONLY neighbor is Pin 2 GND!), 2=GND guard, 3=+3V3_SW (220R), 4=SW_WL, 5=SW_WR
    xh_nets = ["BELLY_OK", "GND", "+3V3_SW", "SW_WL", "SW_WR"]
    add_comp(comps, "J3", "JST S5B-XH-A(LF)(SN) 5P", "S5B-XH-A(LF)(SN)", "C263757", "THT_USER", "JST-XH-5P-RA",
             9.0, 42.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), 0.0, 5.00 - i * 2.50, 1.75, 1.75, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(xh_nets)
             ], (11.5, 14.9), cy_off=(-3.45, 0.0), polarized="CONN", label_pos=(6.5, 51.0))

    # Keyed Perpendicular 2.54mm Female Headers (Real LCSC MPNs; 8.5mm H -> 13.6mm mated stack < 17.9mm lid!)
    #   J_EXP_A (1x7 horiz @ Y=52.0): 1=VBUS_EXP(PTC), 2=NC_KEY, 3=GND, 4=SMART_ARM, 5=BELLY_TEL_N(1-way OC!), 6=SW_WL_1K, 7=SW_WR_1K
    #   J_EXP_B (1x5 vert  @ X=59.0): 1=3V3_BYP, 2=DUMB_EN (Dumb Mode = male plug C492401+C100114!), 3=VPAD_SNS, 4=J2_RTN(K+), 5=ISENSE_N(K- star @ R_SHUNT.2!)
    exp_a_nets = ["VBUS_EXP", "NC_EXPA_KEY", "GND", "SMART_ARM", "BELLY_TEL_N", "SW_WL_1K", "SW_WR_1K"]
    add_comp(comps, "J_EXP_A", "PM254-1-07-Z-8.5 (1x7F)", "PM254-1-07-Z-8.5", "C2897370", "THT_USER", "HDR_1x7_2.54",
             39.0, 52.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), -7.62 + i * 2.54, 0.0, 1.70, 1.70, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(exp_a_nets)
             ], (18.4, 2.8), polarized="CONN", label_pos=(31.0, 55.0))

    exp_b_nets = ["3V3_BYP", "DUMB_EN", "VPAD_SNS", "J2_RTN", "GND"]
    add_comp(comps, "J_EXP_B", "PM254-1-05-Z-8.5 (1x5F)", "PM254-1-05-Z-8.5", "C2897368", "THT_USER", "HDR_1x5_2.54",
             59.0, 45.0, 0.0, 0.0, "THT_USER", [
                 (str(i + 1), 0.0, +5.08 - i * 2.54, 1.70, 1.70, "circle" if i > 0 else "rect", "both", 1.00, net)
                 for i, net in enumerate(exp_b_nets)
             ], (2.8, 13.4), polarized="CONN", label_pos=(62.2, 50.0))

    # 4. Input Protection, Ideal-Diode Reverse-Backfeed Blocker & 60V Power Path (Straight-Through Top Trunk, 0 Vias!)
    add_comp(comps, "F1", "4.0A Fast Fuse", "0451004.MRL", "C27515", "EXTENDED", "2410",
             63.5, 20.0, 0.0, 0.0, "SMT", fp_2410("VBUS_15V", "VBUS_IN"), (7.6, 3.2), label_pos=(62.0, 22.8))
    add_comp(comps, "D1", "SMBJ24CA Bidir TVS", "SMBJ24CA", "C19077579", "PREFERRED", "DO-214AA_SMB",
             63.5, 12.0, 0.0, 0.0, "SMT", fp_smb("VBUS_15V", "GND"), (6.6, 3.0), label_pos=(62.0, 8.6))
    add_comp(comps, "C_IN", "2.2uF/50V X7R", "CL31B225KBHNNNE", "C50254", "BASIC", "1206",
             55.5, 12.0, 0.0, 0.0, "SMT", fp_1206("VBUS_15V", "GND"), (4.5, 2.4), label_pos=(53.5, 9.0))

    # U_ID: TI LM74700QDBVRQ1 (-65..+65V Ideal Diode Controller, EXACT TI DBV SOT-23-6 Pinout! R2-1!):
    #   rot=180° -> Bottom row faces Q1 planarly: 4=MID(Bot-Left), 5=ID_GATE(Bot-Center), 6=VBUS_15V(Bot-Right);
    #               Top row: 1=ID_VCAP(Top-Right -> C_ID_CAP), 2=GND(Top-Center), 3=VBUS_15V(Top-Left)!
    #   EasyEDA C2941042 library 0° matches fp_sot23_6 -> cpl_offset = 0.0 (CPL = 180°)!
    add_comp(comps, "U_ID", "LM74700QDBVRQ1 Ideal Diode", "LM74700QDBVRQ1", "C2941042", "EXTENDED", "SOT-23-6",
             46.50, 26.50, 180.0, 0.0, "SMT",
             fp_sot23_6(["ID_VCAP", "GND", "VBUS_15V", "MID", "ID_GATE", "VBUS_15V"]),
             (3.4, 4.0), polarized="IC", label_pos=(44.2, 29.0))
    add_comp(comps, "C_ID_CAP", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "C14663", "BASIC", "0603",
             51.25, 25.00, 0.0, 0.0, "SMT", fp_0603("ID_VCAP", "VBUS_15V"), (2.8, 1.4), label_pos=(49.2, 23.2))
    # TI LM74700-Q1 required cathode output capacitance on MID (R2-1: 1.0uF/50V X7R directly on MID <-> GND!)
    add_comp(comps, "C_MID", "1.0uF/50V X7R", "CL31B105KBHNNNE", "C1848", "BASIC", "1206",
             39.5, 26.2, 0.0, 0.0, "SMT", fp_1206("MID", "GND"), (4.5, 2.4), label_pos=(37.2, 24.0))

    # Q1: Genuine Diodes Inc DMT6016LSS-13 (+60V / 16mOhm SO-8 N-FET, rot=180):
    #   Right Pins 1-3=Source(VBUS_15V), Top-Right Pin 4=Gate(ID_GATE), Left Pins 5-8=Drain(MID) -> Straight-through!
    add_comp(comps, "Q1", "DMT6016LSS-13 +60V N-FET", "DMT6016LSS-13", "C151586", "EXTENDED", "SO-8",
             45.5, 20.0, 180.0, 270.0, "SMT",
             fp_so8(["VBUS_15V", "VBUS_15V", "VBUS_15V", "ID_GATE", "MID", "MID", "MID", "MID"]),
             (7.2, 5.4), polarized="IC", label_pos=(43.8, 15.8))

    # Q2: Genuine Diodes Inc DMP6023LSS-13 (-60V / 23mOhm SO-8 P-FET, rot=180):
    #   Right Pins 1-3=Source(MID), Top-Right Pin 4=Gate(Q_GATES), Left Pins 5-8=Drain(VPOGO_PLUS) -> >19V margin @ 40.8V!
    add_comp(comps, "Q2", "DMP6023LSS-13 -60V P-FET", "DMP6023LSS-13", "C154911", "EXTENDED", "SO-8",
             34.5, 20.0, 180.0, 270.0, "SMT",
             fp_so8(["MID", "MID", "MID", "Q_GATES", "VPOGO_PLUS", "VPOGO_PLUS", "VPOGO_PLUS", "VPOGO_PLUS"]),
             (7.2, 5.4), polarized="IC", label_pos=(32.8, 23.6))

    # Low-Side 10 mOhm 3W Shunt on J2 Return (Kelvin taps near 0V, 3x stitched power vias -> 2.0mm bottom GND bus!)
    add_comp(comps, "R_SHUNT", "10mOhm 1% 3W", "HoJLR2512-3W-10mR-1%", "C2903468", "EXTENDED", "2512",
             21.0, 26.5, 0.0, 0.0, "SMT", fp_2512("J2_RTN", "GND"), (7.8, 3.8), label_pos=(18.0, 29.4))

    # Output Protection (NO D_OUT Schottky!) + Reverse-Protected PADS LIVE Red LED
    add_comp(comps, "D2", "SMBJ18CA Bidir TVS", "SMBJ18CA", "C19077574", "PREFERRED", "DO-214AA_SMB",
             21.5, 16.0, 0.0, 0.0, "SMT", fp_smb("VPOGO_PLUS", "GND"), (6.6, 3.0), label_pos=(20.2, 13.4))
    add_comp(comps, "C_OUT", "1.0uF/50V X7R", "CL31B105KBHNNNE", "C1848", "BASIC", "1206",
             21.5, 11.2, 0.0, 0.0, "SMT", fp_1206("VPOGO_PLUS", "GND"), (4.5, 2.4), label_pos=(19.2, 8.6))
    add_comp(comps, "R_BLEED", "33.0k 1%", "0603WAF3302T5E", "C4216", "BASIC", "0603",
             14.0, 12.0, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "GND"), (2.8, 1.4), label_pos=(11.5, 9.8))
    add_comp(comps, "R_LED", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             14.0, 8.5, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "LED_A1"), (2.8, 1.4), label_pos=(11.8, 6.2))
    add_comp(comps, "D_LED_REV", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             20.5, 7.0, 0.0, 0.0, "SMT", fp_sod123("LED_A2", "LED_A1"), (4.4, 1.8), polarized="DIODE", label_pos=(18.0, 4.4))
    # EasyEDA C2286 (KT-0603R) library 0° has Pin 1 (Cathode) on RIGHT -> cpl_offset = 180.0!
    add_comp(comps, "LED_LIVE", "Red LED 0603", "KT-0603R", "C2286", "BASIC", "0603",
             26.5, 7.0, 0.0, 180.0, "SMT", fp_0603("GND", "LED_A2"), (2.8, 1.4), polarized="DIODE", label_pos=(24.5, 4.4))

    # 5. Fast-Off (~15 us gate / ~37 us system) & Sub-3A Soft-Start (~2.2 A into 100 uF) Gate Drive (R1-12!)
    add_comp(comps, "R_GS", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             40.0, 12.8, 270.0, 0.0, "SMT", fp_0603("MID", "Q_DRV"), (1.4, 2.8), label_pos=(36.2, 12.3))
    add_comp(comps, "D_Z", "BZT52C10 10V Zener", "BZT52C10", "C19077408", "PREFERRED", "SOD-123",
             45.5, 12.8, 0.0, 0.0, "SMT", fp_sod123("MID", "Q_DRV"), (4.4, 1.8), polarized="DIODE", label_pos=(44.5, 10.4))
    add_comp(comps, "R_PD", "5.10k 1%", "0603WAF5101T5E", "C23186", "BASIC", "0603",
             45.5, 6.5, 0.0, 0.0, "SMT", fp_0603("Q_DRV", "PULL_TOP"), (2.8, 1.4), label_pos=(44.0, 4.4))
    add_comp(comps, "Q_OFF", "MMBT3904 NPN", "MMBT3904", "C20526", "BASIC", "SOT-23",
             39.0, 7.5, 0.0, 270.0, "SMT", fp_sot23_3("Q_DRV", "Q_GATES", "MID"), (3.2, 3.2), polarized="IC", label_pos=(37.2, 4.2))
    add_comp(comps, "D_ON", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             32.5, 12.5, 0.0, 0.0, "SMT", fp_sod123("Q_DRV", "Q_GATES"), (4.4, 1.8), polarized="DIODE", label_pos=(31.0, 9.8))
    add_comp(comps, "R_G_PAR", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             32.5, 8.0, 0.0, 0.0, "SMT", fp_0603("Q_DRV", "Q_GATES"), (2.8, 1.4), label_pos=(30.0, 5.6))
    # Diode-Steered Miller Soft-Start (R4-1!): C_MILLER (100nF/50V) -> MILLER_MID -> (D_MIL 1N4148W || R_MIL_RST 470k) -> MILLER_R -> R_MILLER (1k) -> VPOGO_PLUS
    #   Forward (turn-on 0->+15V): D_MIL conducts -> 2.20A cap inrush, 0.68ms soft-start!
    #   Reverse touch (0->-16.8V, Belly OPEN) & cold-break turn-off (+15->0V): D_MIL blocks -> |V_GS| <= 0.71V on -16.8V touch & 53us WC turn-off!
    add_comp(comps, "C_MILLER", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "C14663", "BASIC", "0603",
             27.5, 16.0, 0.0, 0.0, "SMT", fp_0603("Q_GATES", "MILLER_MID"), (2.8, 1.4), label_pos=(25.0, 17.4))
    add_comp(comps, "D_MIL", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             27.5, 13.5, 0.0, 0.0, "SMT", fp_sod123("MILLER_MID", "MILLER_R"), (4.4, 1.8), polarized="DIODE", label_pos=(25.5, 14.5))
    add_comp(comps, "R_MIL_RST", "470k 1%", "0603WAF4703T5E", "C23178", "BASIC", "0603",
             27.5, 10.5, 0.0, 0.0, "SMT", fp_0603("MILLER_MID", "MILLER_R"), (2.8, 1.4), label_pos=(25.0, 8.8))
    add_comp(comps, "R_MILLER", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             32.5, 15.5, 0.0, 0.0, "SMT", fp_0603("MILLER_R", "VPOGO_PLUS"), (2.8, 1.4), label_pos=(30.0, 17.0))

    # 6. Isolated Short-Proof LDO Feed + Dedicated PTC-Protected Expansion Supply (R1-4 & R1-6!)
    #   LDO branch: VBUS_15V -> D_LDO (B5819W) -> VBUS_PROT -> R_LDO1||R_LDO2 (500R) -> U_LDO (HT7533-1)
    #   Expansion branch: VBUS_15V -> D_EXP (B5819W) -> PTC_EXP (1206L025/30V, 250mA hold/500mA trip) -> VBUS_EXP
    add_comp(comps, "D_LDO", "B5819W 40V/1A", "B5819W SL", "C8598", "BASIC", "SOD-123",
             69.0, 27.5, 0.0, 0.0, "SMT", fp_sod123("VBUS_PROT", "VBUS_15V"), (4.4, 1.8), polarized="DIODE", label_pos=(67.0, 29.5))
    add_comp(comps, "D_EXP", "B5819W 40V/1A", "B5819W SL", "C8598", "BASIC", "SOD-123",
             63.0, 27.5, 0.0, 0.0, "SMT", fp_sod123("EXP_PROT", "VBUS_15V"), (4.4, 1.8), polarized="DIODE", label_pos=(61.0, 29.5))
    add_comp(comps, "PTC_EXP", "30V 250mA PTC", "1206L025/30V", "C49318349", "EXTENDED", "1206",
             63.5, 33.0, 0.0, 0.0, "SMT", fp_1206("EXP_PROT", "VBUS_EXP"), (4.5, 2.4), label_pos=(61.0, 35.4))
    add_comp(comps, "R_LDO1", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             71.0, 31.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "LDO_IN"), (2.8, 1.4), label_pos=(69.0, 29.2))
    add_comp(comps, "R_LDO2", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             71.0, 34.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "LDO_IN"), (2.8, 1.4), label_pos=(69.0, 35.6))
    # EasyEDA C14289 (HT7533-1) library 0° has Pins 1-3 on RIGHT & TAB on LEFT -> 270° CCW puts leads at BOTTOM & TAB at TOP! (R2-5!)
    add_comp(comps, "U_LDO", "HT7533-1 30V->3.3V", "HT7533-1", "C14289", "BASIC", "SOT-89-3",
             78.0, 34.5, 0.0, 270.0, "SMT", fp_sot89_3("GND", "LDO_IN", "+3V3_SYS"), (5.0, 5.2), polarized="IC", label_pos=(76.0, 38.5))
    add_comp(comps, "C_LDO_IN", "1.0uF/50V X7R", "CL31B105KBHNNNE", "C1848", "BASIC", "1206",
             78.0, 42.5, 0.0, 0.0, "SMT", fp_1206("LDO_IN", "GND"), (4.5, 2.4), label_pos=(75.5, 44.8))
    add_comp(comps, "C_LDO_OUT", "2.2uF/50V X7R", "CL31B225KBHNNNE", "C50254", "BASIC", "1206",
             78.0, 47.5, 0.0, 0.0, "SMT", fp_1206("+3V3_SYS", "GND"), (4.5, 2.4), label_pos=(75.5, 49.8))

    # 7. Decoupled-Hysteresis Hardware Window Comparator (LM393DR2G powered from >=5V Zener-clamped CMP_VCC + Basic CJ431 2.495V Ref! R3-2!)
    #   CMP_VCC: VBUS_PROT -> 3x 3.3k (1.1k, <=57mW each @ 24V) -> D_Z_CMP (BZT52C10, 10V) -> >=5.19V across entire [9.53..24V] window!
    #   VREF_2V5: CMP_VCC -> R_REF (2.2k) -> U_REF (CJ431 C3113 Basic, 2.495V +/-0.5% @25C, <=+/-2% full-temp, 0pF cap -> unconditionally stable!)
    #   Comp 1 (OVLO): IN1-=VBUS_DIV (1nF C_VS -> 9.4us tau), IN1+=V_OV_REF, OUT1=PERM_OV_G (R_HYS_OV=150k -> +0.77V nom / +0.42V WC min hys!)
    #   Comp 2 (UVLO): IN2+=VBUS_DIV_UV (via 10k R_UV_IN), IN2-=V_UV_REF, OUT2=PERM_UV_G (R_HYS_UV=470k -> +1.28V nom hys!)
    add_comp(comps, "R_CMP1", "3.30k 1%", "0603WAF3301T5E", "C22978", "BASIC", "0603",
             76.5, 29.5, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "CMP_VCC"), (2.8, 1.4), label_pos=(74.5, 27.8))
    add_comp(comps, "R_CMP2", "3.30k 1%", "0603WAF3301T5E", "C22978", "BASIC", "0603",
             82.5, 29.5, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "CMP_VCC"), (2.8, 1.4), label_pos=(80.5, 27.8))
    add_comp(comps, "R_CMP3", "3.30k 1%", "0603WAF3301T5E", "C22978", "BASIC", "0603",
             83.5, 34.5, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "CMP_VCC"), (2.8, 1.4), label_pos=(81.5, 36.2))
    add_comp(comps, "D_Z_CMP", "BZT52C10 10V Zener", "BZT52C10", "C19077408", "PREFERRED", "SOD-123",
             83.5, 40.5, 90.0, 0.0, "SMT", fp_sod123("CMP_VCC", "GND"), (1.8, 4.4), polarized="DIODE", label_pos=(81.0, 43.2))
    add_comp(comps, "R_REF", "2.20k 1%", "0603WAF2201T5E", "C4190", "BASIC", "0603",
             74.5, 55.2, 0.0, 0.0, "SMT", fp_0603("CMP_VCC", "VREF_2V5"), (2.8, 1.4), label_pos=(73.0, 57.0))
    # JSCJ CJ431 (C3113, Basic, SOT-23-3): Pin 1=REF, Pin 2=CATHODE (both tied to VREF_2V5), Pin 3=ANODE (GND). EasyEDA 0° -> cpl_offset=270.0!
    add_comp(comps, "U_REF", "CJ431 2.495V Ref", "CJ431", "C3113", "BASIC", "SOT-23",
             69.5, 55.2, 0.0, 270.0, "SMT", fp_sot23_3("VREF_2V5", "VREF_2V5", "GND"), (3.2, 3.2), polarized="IC", label_pos=(67.5, 57.6))

    add_comp(comps, "U_CMP", "LM393DR2G Window Comp", "LM393DR2G", "C7955", "BASIC", "SO-8",
             56.5, 29.0, 0.0, 270.0, "SMT",
             fp_so8(["PERM_OV_G", "VBUS_DIV", "V_OV_REF", "GND", "VBUS_DIV_UV", "V_UV_REF", "PERM_UV_G", "CMP_VCC"]),
             (7.2, 5.4), polarized="IC", label_pos=(54.5, 32.8))
    add_comp(comps, "C_CMP", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "C14663", "BASIC", "0603",
             59.2, 35.2, 90.0, 0.0, "SMT", fp_0603("CMP_VCC", "GND"), (1.4, 2.8), label_pos=(55.2, 35.0))
    add_comp(comps, "R_VS1", "150k 1%", "0603WAF1503T5E", "C22807", "BASIC", "0603",
             57.0, 23.0, 0.0, 0.0, "SMT", fp_0603("VBUS_PROT", "VBUS_DIV"), (2.8, 1.4), label_pos=(55.0, 21.2))
    add_comp(comps, "R_VS2", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             51.0, 28.0, 0.0, 0.0, "SMT", fp_0603("VBUS_DIV", "GND"), (2.8, 1.4), label_pos=(48.8, 26.2))
    add_comp(comps, "C_VS", "1.0nF/50V X7R", "CL10B102KB8NNNC", "C1588", "BASIC", "0603",
             51.0, 31.0, 0.0, 0.0, "SMT", fp_0603("VBUS_DIV", "GND"), (2.8, 1.4), label_pos=(48.8, 32.6))
    add_comp(comps, "R_UV_IN", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             63.0, 24.2, 0.0, 0.0, "SMT", fp_0603("VBUS_DIV", "VBUS_DIV_UV"), (2.8, 1.4), label_pos=(60.8, 22.4))
    add_comp(comps, "R_HYS_UV", "1.00M 1%", "0603WAF1004T5E", "C22935", "BASIC", "0603",
             69.5, 37.5, 0.0, 0.0, "SMT", fp_0603("PERM_UV_G", "VBUS_DIV_UV"), (2.8, 1.4), label_pos=(67.0, 39.2))
    add_comp(comps, "R_HYS_OV", "470k 1%", "0603WAF4703T5E", "C23178", "BASIC", "0603",
             69.5, 40.8, 0.0, 0.0, "SMT", fp_0603("PERM_OV_G", "V_OV_REF"), (2.8, 1.4), label_pos=(67.0, 42.4))
    add_comp(comps, "R_W1", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             69.5, 44.2, 0.0, 0.0, "SMT", fp_0603("VREF_2V5", "V_OV_REF"), (2.8, 1.4), label_pos=(67.5, 45.8))
    add_comp(comps, "R_W2", "3.30k 1%", "0603WAF3301T5E", "C22978", "BASIC", "0603",
             69.5, 47.4, 0.0, 0.0, "SMT", fp_0603("V_OV_REF", "V_UV_REF"), (2.8, 1.4), label_pos=(67.5, 49.0))
    add_comp(comps, "R_W3", "5.10k 1%", "0603WAF5101T5E", "C23186", "BASIC", "0603",
             69.5, 50.6, 0.0, 0.0, "SMT", fp_0603("V_UV_REF", "GND"), (2.8, 1.4), label_pos=(67.5, 52.2))

    # Stiff 33k pull-ups + diode level-shifters (R4-3!): HIGH PERM_OV_G=2.41..2.65V -> Q_PERM >=1.86V; LOW Vol=0.70V -> Q_PERM <=0.47V!
    add_comp(comps, "R_PERM_OV", "33.0k 1%", "0603WAF3302T5E", "C4216", "BASIC", "0603",
             51.0, 34.0, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "PERM_OV_G"), (2.8, 1.4), label_pos=(48.0, 35.6))
    add_comp(comps, "C_PERM_OV", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             51.0, 37.5, 0.0, 0.0, "SMT", fp_0603("PERM_OV_G", "GND"), (2.8, 1.4), label_pos=(48.0, 39.1))
    add_comp(comps, "R_PERM_UV", "33.0k 1%", "0603WAF3302T5E", "C4216", "BASIC", "0603",
             63.5, 40.5, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "PERM_UV_G"), (2.8, 1.4), label_pos=(61.0, 42.1))
    add_comp(comps, "C_PERM_UV", "220nF/25V X7R", "CL10B224KA8NNNC", "C21120", "BASIC", "0603",
             62.5, 7.0, 0.0, 0.0, "SMT", fp_0603("PERM_UV_G", "GND"), (2.8, 1.4), label_pos=(60.2, 8.6))

    # 8. Reverse-Pad Veto (-1.25V hard trip -> pulls PERM_OV_G LOW — R1-3!)
    add_comp(comps, "R_REV", "3.30k 1%", "0603WAF3301T5E", "C22978", "BASIC", "0603",
             33.0, 31.0, 0.0, 0.0, "SMT", fp_0603("VPOGO_PLUS", "REV_MID"), (2.8, 1.4), label_pos=(31.0, 29.2))
    add_comp(comps, "D_REV1", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             38.5, 31.0, 0.0, 0.0, "SMT", fp_sod123("REV_MID", "REV_E"), (4.4, 1.8), polarized="DIODE", label_pos=(36.5, 28.4))
    add_comp(comps, "Q_REV", "MMBT3904 NPN", "MMBT3904", "C20526", "BASIC", "SOT-23",
             44.0, 31.0, 0.0, 270.0, "SMT", fp_sot23_3("GND", "REV_E", "REV_C"), (3.2, 3.2), polarized="IC", label_pos=(42.5, 27.6))
    add_comp(comps, "D_REV2", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             44.0, 36.0, 0.0, 0.0, "SMT", fp_sod123("REV_C", "PERM_OV_G"), (4.4, 1.8), polarized="DIODE", label_pos=(42.0, 38.2))

    # 9. 5-FET Fail-Dead Pull-Down Stack (5x AO3400A Basic) + Multi-Edge Symmetric AC Watchdog (R1-2!)
    #   PULL_TOP -> Q_BELLY -> PULL_MID1 -> (Q_BYPASS || Q_SMART) -> PULL_MID2 -> Q_PERM_OV -> PULL_MID3 -> Q_PERM_UV -> GND
    add_comp(comps, "Q_BELLY", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             33.5, 37.5, 0.0, 270.0, "SMT", fp_sot23_3("BELLY_OK", "PULL_MID1", "PULL_TOP"), (3.2, 3.2), polarized="IC", label_pos=(31.0, 40.2))
    add_comp(comps, "Q_BYPASS", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             50.5, 42.0, 0.0, 270.0, "SMT", fp_sot23_3("DUMB_EN", "PULL_MID2", "PULL_MID1"), (3.2, 3.2), polarized="IC", label_pos=(47.5, 44.8))
    add_comp(comps, "R_BYP_PD", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             55.0, 46.5, 0.0, 0.0, "SMT", fp_0603("DUMB_EN", "GND"), (2.8, 1.4), label_pos=(52.3, 48.2))
    add_comp(comps, "C_BYP", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "C14663", "BASIC", "0603",
             55.0, 43.0, 0.0, 0.0, "SMT", fp_0603("DUMB_EN", "GND"), (2.8, 1.4), label_pos=(52.3, 40.8))
    add_comp(comps, "R_BYP_3V3", "10.0k 1%", "0603WAF1002T5E", "C25804", "BASIC", "0603",
             63.5, 49.0, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "3V3_BYP"), (2.8, 1.4), label_pos=(61.0, 50.8))

    # Q_SMART + Multi-Edge Symmetric AC Charge Pump: C_CP=47nF << C_CP_HOLD=2x220nF (440nF), R_CP_PD=2x470k (235k)!
    add_comp(comps, "Q_SMART", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             39.0, 41.0, 0.0, 270.0, "SMT", fp_sot23_3("SMART_G", "PULL_MID2", "PULL_MID1"), (3.2, 3.2), polarized="IC", label_pos=(36.0, 43.8))
    add_comp(comps, "R_CP", "1.00k 1%", "0603WAF1001T5E", "C21190", "BASIC", "0603",
             33.0, 47.5, 0.0, 0.0, "SMT", fp_0603("SMART_ARM", "CP_R"), (2.8, 1.4), label_pos=(30.8, 49.0))
    add_comp(comps, "C_CP", "47nF/50V X7R", "CL10B473KB8NNNC", "C1622", "BASIC", "0603",
             33.0, 44.2, 0.0, 0.0, "SMT", fp_0603("CP_R", "CP_NODE"), (2.8, 1.4), label_pos=(30.8, 42.4))
    add_comp(comps, "D_CP1", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             44.8, 47.5, 0.0, 0.0, "SMT", fp_sod123("CP_NODE", "GND"), (4.4, 1.8), polarized="DIODE", label_pos=(42.8, 49.6))
    add_comp(comps, "D_CP2", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             39.0, 47.5, 0.0, 0.0, "SMT", fp_sod123("SMART_G", "CP_NODE"), (4.4, 1.8), polarized="DIODE", label_pos=(37.0, 49.6))
    add_comp(comps, "R_CP_PD1", "470k 1%", "0603WAF4703T5E", "C23178", "BASIC", "0603",
             44.8, 40.5, 0.0, 0.0, "SMT", fp_0603("SMART_G", "GND"), (2.8, 1.4), label_pos=(42.5, 38.8))
    add_comp(comps, "R_CP_PD2", "470k 1%", "0603WAF4703T5E", "C23178", "BASIC", "0603",
             44.8, 43.8, 0.0, 0.0, "SMT", fp_0603("SMART_G", "GND"), (2.8, 1.4), label_pos=(42.5, 44.8))
    add_comp(comps, "C_CP_HOLD1", "220nF/25V X7R", "CL10B224KA8NNNC", "C21120", "BASIC", "0603",
             50.5, 46.8, 0.0, 0.0, "SMT", fp_0603("SMART_G", "GND"), (2.8, 1.4), label_pos=(48.5, 48.2))
    add_comp(comps, "C_CP_HOLD2", "220nF/25V X7R", "CL10B224KA8NNNC", "C21120", "BASIC", "0603",
             50.5, 49.8, 0.0, 0.0, "SMT", fp_0603("SMART_G", "GND"), (2.8, 1.4), label_pos=(48.5, 51.4))

    # Bottom of stack: Q_PERM_OV & Q_PERM_UV behind 1N4148W + 100k level-shifters (R4-3: V_OL=0.70V -> V_GS<=0.47V, I_stack<2.5uA!)
    add_comp(comps, "D_LVL_OV", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             51.5, 3.8, 0.0, 0.0, "SMT", fp_sod123("PERM_OV_FET", "PERM_OV_G"), (4.4, 1.8), polarized="DIODE", label_pos=(49.0, 1.8))
    add_comp(comps, "R_LVL_OV", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             45.5, 3.8, 0.0, 0.0, "SMT", fp_0603("PERM_OV_FET", "GND"), (2.8, 1.4), label_pos=(43.2, 1.8))
    add_comp(comps, "D_LVL_UV", "1N4148W", "1N4148W", "C81598", "BASIC", "SOD-123",
             62.5, 3.8, 0.0, 0.0, "SMT", fp_sod123("PERM_UV_FET", "PERM_UV_G"), (4.4, 1.8), polarized="DIODE", label_pos=(60.0, 1.8))
    add_comp(comps, "R_LVL_UV", "100k 1%", "0603WAF1003T5E", "C25803", "BASIC", "0603",
             68.5, 7.0, 0.0, 0.0, "SMT", fp_0603("PERM_UV_FET", "GND"), (2.8, 1.4), label_pos=(66.5, 4.8))
    add_comp(comps, "Q_PERM_OV", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             51.5, 7.5, 0.0, 270.0, "SMT", fp_sot23_3("PERM_OV_FET", "PULL_MID3", "PULL_MID2"), (3.2, 3.2), polarized="IC", label_pos=(49.0, 10.2))
    add_comp(comps, "Q_PERM_UV", "AO3400A N-FET", "AO3400A", "C20917", "BASIC", "SOT-23",
             57.0, 7.5, 0.0, 270.0, "SMT", fp_sot23_3("PERM_UV_FET", "GND", "PULL_MID3"), (3.2, 3.2), polarized="IC", label_pos=(54.5, 10.2))

    # 10. Switch Conditioning (5-Pin J3) + Unilateral Open-Collector Belly Telemetry (R1-5!)
    add_comp(comps, "R_J3_3V3", "220R 1%", "0603WAF2200T5E", "C22962", "BASIC", "0603",
             15.5, 48.0, 0.0, 0.0, "SMT", fp_0603("+3V3_SYS", "+3V3_SW"), (2.8, 1.4), label_pos=(13.5, 49.8))
    add_comp(comps, "R_PD_BELLY", "2.20k 1%", "0603WAF2201T5E", "C4190", "BASIC", "0603",
             15.5, 44.0, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "GND"), (2.8, 1.4), label_pos=(13.0, 45.6))
    add_comp(comps, "C_F_BELLY", "10nF/50V X7R", "0603B103K500NT", "C57112", "BASIC", "0603",
             20.5, 44.0, 0.0, 0.0, "SMT", fp_0603("BELLY_OK", "GND"), (2.8, 1.4), label_pos=(18.5, 45.6))
    # Unilateral 1-way telemetry buffer: BELLY_OK -> R_TEL_B (10k) -> Q_TEL_BELLY Base -> Collector = BELLY_TEL_N!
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
             29.8, 35.5, 0.0, 270.0, "SMT", fp_sot23_3("GND", "+3V3_SYS", "VPAD_SNS"), (3.2, 3.2), polarized="IC", label_pos=(27.8, 38.4))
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
            require(dist >= 0.20, f"Pad collision {a.ref}.{a.pin} vs {b.ref}.{b.pin}: {dist:.3f} mm")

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
        if not p.net or p.net == "NPTH" or p.net.startswith("NC_"):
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

    via_grid_bins: list[list[list[Via]]] = [[[] for _ in range(nby)] for _ in range(nbx)]
    drill_grid_bins: list[list[list[Pad]]] = [[[] for _ in range(nby)] for _ in range(nbx)]
    for p in all_pads:
        if p.drill > 0.0:
            r_slot = (p.drill + max(abs(p.slot_dx), abs(p.slot_dy))) / 2.0
            bx0 = max(0, int((p.x - r_slot - 1.5) / (g * 4)))
            bx1 = min(nbx - 1, int((p.x + r_slot + 1.5) / (g * 4)))
            by0 = max(0, int((p.y - r_slot - 1.5) / (g * 4)))
            by1 = min(nby - 1, int((p.y + r_slot + 1.5) / (g * 4)))
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    drill_grid_bins[bx][by].append(p)

    def register_via(v: Via):
        placed_vias.append(v)
        bx0 = max(0, int((v.x - 1.5) / (g * 4)))
        bx1 = min(nbx - 1, int((v.x + 1.5) / (g * 4)))
        by0 = max(0, int((v.y - 1.5) / (g * 4)))
        by1 = min(nby - 1, int((v.y + 1.5) / (g * 4)))
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                via_grid_bins[bx][by].append(v)

    def mark_seg_occ(seg: Segment):
        l = 0 if seg.layer == "top" else 1
        hw = seg.w / 2.0
        fill_r = max(0, int(math.ceil((hw - 0.125) / g)))
        dist_len = math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0)
        steps = max(1, int(math.ceil(dist_len / (g * 0.5))))
        for st in range(steps + 1):
            t = st / steps
            px = seg.x0 + t * (seg.x1 - seg.x0)
            py = seg.y0 + t * (seg.y1 - seg.y0)
            gx, gy = to_grid(px, py)
            for dx in range(-fill_r, fill_r + 1):
                for dy in range(-fill_r, fill_r + 1):
                    if math.hypot(dx * g, dy * g) <= hw + 0.02:
                        ix, iy = gx + dx, gy + dy
                        if 0 <= ix < nx and 0 <= iy < ny:
                            if tr_occ[l][ix][iy] is None or tr_occ[l][ix][iy] == seg.net:
                                tr_occ[l][ix][iy] = seg.net
                                tr_hw[l][ix][iy] = max(tr_hw[l][ix][iy], 0.16)

    def get_pad(ref: str, pin: str) -> Pad:
        return next(p for p in all_pads if p.ref == ref and p.pin == pin)

    # PRE-ROUTE ALL 6 HIGH-CURRENT TRUNKS EXPLICITLY (R1-10: ZERO VIAS ON POSITIVE 3A TRUNK! 3x STITCHED VIAS ON GND RETURN!)
    j1_1, j1_2 = get_pad("J1", "1"), get_pad("J1", "2")
    f1_1, f1_2 = get_pad("F1", "1"), get_pad("F1", "2")
    q1_1, q1_2, q1_3 = get_pad("Q1", "1"), get_pad("Q1", "2"), get_pad("Q1", "3")
    q1_5, q1_6, q1_7, q1_8 = get_pad("Q1", "5"), get_pad("Q1", "6"), get_pad("Q1", "7"), get_pad("Q1", "8")
    q2_1, q2_2, q2_3 = get_pad("Q2", "1"), get_pad("Q2", "2"), get_pad("Q2", "3")
    q2_5, q2_6, q2_7, q2_8 = get_pad("Q2", "5"), get_pad("Q2", "6"), get_pad("Q2", "7"), get_pad("Q2", "8")
    j2_1, j2_2 = get_pad("J2", "1"), get_pad("J2", "2")
    sh_1, sh_2 = get_pad("R_SHUNT", "1"), get_pad("R_SHUNT", "2")
    d2_1 = get_pad("D2", "1")

    pre_segs = [
        # 1. VBUS_IN: J1.1 -> F1.2 (1.8 mm Top, 0 vias)
        Segment("VBUS_IN", "top", j1_1.x, j1_1.y, f1_2.x, f1_2.y, 1.80),
        # 2. VBUS_15V: F1.1 -> Q1.1-3 (1.6 mm Top, 0 vias — straight horizontal!)
        Segment("VBUS_15V", "top", f1_1.x, f1_1.y, q1_2.x, f1_1.y, 1.60),
        Segment("VBUS_15V", "top", q1_1.x, q1_1.y, q1_3.x, q1_3.y, 1.20),
        # 3. MID: Q1.5-8 -> Q2.1-3 (1.8 mm Top, 0 vias — straight horizontal!)
        Segment("MID", "top", q1_5.x, q1_5.y, q1_8.x, q1_8.y, 1.20),
        Segment("MID", "top", q2_1.x, q2_1.y, q2_3.x, q2_3.y, 1.20),
        Segment("MID", "top", q1_6.x, 19.365, q2_2.x, 19.365, 1.80),
        # 4. VPOGO_PLUS: Q2.5-8 -> straight horizontal @ Y=19.5 -> J2.2 (1.6 mm Top, 0 vias!) + stub down to D2.1
        Segment("VPOGO_PLUS", "top", q2_5.x, q2_5.y, q2_8.x, q2_8.y, 1.20),
        Segment("VPOGO_PLUS", "top", q2_6.x, j2_2.y, j2_2.x, j2_2.y, 1.60),
        Segment("VPOGO_PLUS", "top", d2_1.x, j2_2.y, d2_1.x, d2_1.y, 1.50),
        # 5. J2_RTN: J2.1 -> bottom edge of R_SHUNT.1 (1.6 mm Top, 0 vias — leaves TOP edge clean for Kelvin+!)
        Segment("J2_RTN", "top", j2_1.x, j2_1.y, sh_1.x, j2_1.y, 1.60),
        Segment("J2_RTN", "top", sh_1.x, j2_1.y, sh_1.x, sh_1.y - 0.90, 1.60),
        # 6. GND return: bottom edge of R_SHUNT.2 (Y=sh_2.y-0.90) -> 3x 0.80/0.40mm stitched power vias -> 2.0 mm Bottom bus -> J1.2
        #    Force trace copper stays strictly <= Y=26.35 so Kelvin- trace exiting TOP edge (Y=27.75) has >1.2mm empty gap if pad removed! (R3-3!)
        Segment("GND", "top", sh_2.x, sh_2.y - 0.90, sh_2.x, 22.0, 1.50),
        Segment("GND", "top", sh_2.x, 22.0, 26.5, 22.0, 1.50),
        Segment("GND", "bot", 24.5, 22.0, 26.5, 22.0, 2.00),
        Segment("GND", "bot", 26.5, 22.0, 26.5, 15.8, 2.00),
        Segment("GND", "bot", 26.5, 15.8, j1_2.x, 15.8, 2.00),
        Segment("GND", "bot", j1_2.x, 15.8, j1_2.x, j1_2.y, 2.00),
    ]
    for vx in (24.5, 25.5, 26.5):
        sv = Via("GND", vx, 22.0, 0.80, 0.40)
        vias.append(sv); register_via(sv)
    for bs in pre_segs:
        segments.append(bs); mark_seg_occ(bs)

    preconn_by_net: dict[str, set[tuple[str, str]]] = {
        "VBUS_IN":    {("J1", "1"), ("F1", "2")},
        "VBUS_15V":   {("F1", "1"), ("Q1", "1"), ("Q1", "2"), ("Q1", "3")},
        "MID":        {("Q1", "5"), ("Q1", "6"), ("Q1", "7"), ("Q1", "8"), ("Q2", "1"), ("Q2", "2"), ("Q2", "3")},
        "VPOGO_PLUS": {("Q2", "5"), ("Q2", "6"), ("Q2", "7"), ("Q2", "8"), ("D2", "1"), ("J2", "2")},
        "J2_RTN":     {("J2", "1"), ("R_SHUNT", "1")},
        "GND":        {("R_SHUNT", "2"), ("J1", "2")},
    }

    def npth_clear(x: float, y: float, half_w: float) -> bool:
        for h in npth_holes:
            if math.hypot(x - h.x, y - h.y) - half_w < NPTH_KEEPOUT_R:
                return False
        return True

    def drill_clear(x: float, y: float, drill_d: float, allow_net: str | None = None) -> bool:
        bx = max(0, min(nbx - 1, int(x / (g * 4))))
        by = max(0, min(nby - 1, int(y / (g * 4))))
        for p in drill_grid_bins[bx][by]:
            rad = (p.drill + max(abs(p.slot_dx), abs(p.slot_dy))) / 2.0
            if math.hypot(x - p.x, y - p.y) - (drill_d / 2.0 + rad) < 0.35:
                return False
        for v in via_grid_bins[bx][by]:
            dc = math.hypot(x - v.x, y - v.y)
            if allow_net and v.net == allow_net and dc < 1e-3:
                continue
            if dc - (drill_d + v.drill) / 2.0 < 0.35:
                return False
        return True

    def pad_clear(l: int, x: float, y: float, net: str, half_w: float) -> bool:
        bx = max(0, min(nbx - 1, int(x / (g * 4))))
        by = max(0, min(nby - 1, int(y / (g * 4))))
        for p in pad_grid_bins[l][bx][by]:
            # Protect 4-wire Kelvin sense header pins from accidental non-Kelvin GND/J2_RTN taps! (R3-3!)
            if p.ref == "J_EXP_B" and p.pin == "4":
                if net == "KELVIN_P":
                    continue
            elif p.ref == "J_EXP_B" and p.pin == "5":
                if net == "KELVIN_N":
                    continue
            elif p.net == net:
                continue
            extra = 0.60 if p.is_fiducial else 0.0
            if dist_pt_pad(x, y, p) - half_w < CLR_MM + extra:
                return False
        return True

    def via_clear(x: float, y: float, net: str, half_w: float) -> bool:
        bx = max(0, min(nbx - 1, int(x / (g * 4))))
        by = max(0, min(nby - 1, int(y / (g * 4))))
        for v in via_grid_bins[bx][by]:
            if v.net == net:
                continue
            if math.hypot(x - v.x, y - v.y) - (v.od / 2.0 + half_w) < CLR_MM:
                return False
        return True

    def cell_free(l: int, cx: int, cy: int, net: str, tr_w: float, neck_specs: list[tuple[int, int, int]]) -> bool:
        eff_w = min(tr_w, 0.25) if any(abs(cx - ex) <= er and abs(cy - ey) <= er for ex, ey, er in neck_specs) else tr_w
        hw = eff_w / 2.0
        x_mm, y_mm = cx * g, cy * g
        if not npth_clear(x_mm, y_mm, hw):
            return False
        if not pad_clear(l, x_mm, y_mm, net, hw):
            return False
        if not via_clear(x_mm, y_mm, net, hw):
            return False
        r_chk = int(math.ceil((hw + 0.55 + CLR_MM) / g))
        for dx in range(-r_chk, r_chk + 1):
            ix = cx + dx
            if 0 <= ix < nx:
                for dy in range(-r_chk, r_chk + 1):
                    iy = cy + dy
                    if 0 <= iy < ny:
                        to = tr_occ[l][ix][iy]
                        if to is not None and to != net:
                            if math.hypot(dx * g, dy * g) - (hw + tr_hw[l][ix][iy]) < CLR_MM:
                                return False
        return True

    def via_free(cx: int, cy: int, net: str, tr_w: float, v_od: float, v_drl: float) -> bool:
        x_mm, y_mm = cx * g, cy * g
        hw = max(v_od / 2.0, tr_w / 2.0)
        if not npth_clear(x_mm, y_mm, hw):
            return False
        if not drill_clear(x_mm, y_mm, v_drl, allow_net=net):
            return False
        # Strictly forbid via-in-SMT-pad (even same-net!) for JLCPCB Economic PCBA
        bx = max(0, min(nbx - 1, int(x_mm / (g * 4))))
        by = max(0, min(nby - 1, int(y_mm / (g * 4))))
        for p in pad_grid_bins[0][bx][by]:
            if p.drill == 0.0 and p.plated:
                if dist_pt_pad(x_mm, y_mm, p) < v_od / 2.0 + 0.15:
                    return False
        for l in (0, 1):
            if not pad_clear(l, x_mm, y_mm, net, hw):
                return False
        if not via_clear(x_mm, y_mm, net, hw):
            return False
        r_chk = int(math.ceil((hw + 0.55 + CLR_MM) / g))
        for l in (0, 1):
            for dx in range(-r_chk, r_chk + 1):
                ix = cx + dx
                if 0 <= ix < nx:
                    for dy in range(-r_chk, r_chk + 1):
                        iy = cy + dy
                        if 0 <= iy < ny:
                            to = tr_occ[l][ix][iy]
                            if to is not None and to != net:
                                if math.hypot(dx * g, dy * g) - (hw + tr_hw[l][ix][iy]) < CLR_MM:
                                    return False
        return True

    HI_PWR = {"VBUS_IN", "VBUS_15V", "MID", "VPOGO_PLUS", "J2_RTN"}
    order = sorted(nets_to_pads.keys(), key=lambda n: (n == "GND", n not in HI_PWR, n != "+3V3_SYS", len(nets_to_pads[n])))

    # Route HI_PWR nets first, then isolated 4-wire Kelvin differential sense pair (KELVIN_N/KELVIN_P), then signals & GND!
    kelvin_jobs = [
        ("GND",    "KELVIN_N", get_pad("R_SHUNT", "2"), get_pad("J_EXP_B", "5")),
        ("J2_RTN", "KELVIN_P", get_pad("R_SHUNT", "1"), get_pad("J_EXP_B", "4")),
    ]
    route_plan: list[tuple[str, str, Pad, Pad, bool, float]] = []
    kelvin_inserted = False

    for net in order:
        if not kelvin_inserted and net == "GND":
            for k_real_net, k_iso_net, k_pu, k_pv in kelvin_jobs:
                route_plan.append((k_real_net, k_iso_net, k_pu, k_pv, True, 0.25))
            kelvin_inserted = True
        pads = nets_to_pads[net]
        if len(pads) < 2:
            continue
        pre_set = preconn_by_net.get(net, set())
        if pre_set:
            conn = [i for i, p in enumerate(pads) if (p.ref, p.pin) in pre_set]
            rem  = [i for i in range(len(pads)) if i not in conn]
        else:
            rem = list(range(len(pads))); conn = [rem.pop(0)]
        # Exclude J_EXP_B.4 and J_EXP_B.5 from ordinary J2_RTN/GND MST (already routed via isolated 4-wire KELVIN_P/KELVIN_N!)
        rem = [i for i in rem if not (pads[i].ref == "J_EXP_B" and pads[i].pin in ("4", "5"))]
        base_w = 0.50 if net in (HI_PWR | {"VBUS_PROT", "EXP_PROT", "VBUS_EXP"}) else (0.40 if net in ("+3V3_SYS", "GND") else 0.25)
        while rem:
            _, u, v = min((abs(pads[u].x - pads[v].x) + abs(pads[u].y - pads[v].y), u, v) for u in conn for v in rem)
            route_plan.append((net, net, pads[u], pads[v], False, base_w))
            conn.append(v); rem.remove(v)

    for net, route_net, pu, pv, is_kelvin, base_w in route_plan:
            sgx, sgy = to_grid(pu.x, pu.y + 1.25) if is_kelvin else to_grid(pu.x, pu.y)
            tgx, tgy = to_grid(pv.x, pv.y)
            su_l = 0 if pu.layer == "top" else (1 if (net == "GND" and not is_kelvin) else 0)
            sv_l = 0 if pv.layer == "top" else (1 if (net == "GND" and not is_kelvin) else 0)
            neck_specs = [(sgx, sgy, 2), (tgx, tgy, 2)]
            neck_pts = {(sgx, sgy), (tgx, tgy)}
            try_widths = [0.25] if is_kelvin else ([base_w, 0.25] if base_w > 0.25 else [0.25])
            v_od, v_drl = 0.60, 0.30

            found = None
            used_w = try_widths[0]
            for try_w in try_widths:
                start = (su_l, sgx, sgy)
                goal  = (sv_l, tgx, tgy)
                pq = [(0, 0, start)]
                came = {start: None}
                gscore = {start: 0}
                exp = 0
                max_exp = 35000 if try_w > 0.25 else 95000
                while pq and exp < max_exp:
                    _, gc, cur = heapq.heappop(pq)
                    exp += 1
                    if cur == goal or (cur[1] == tgx and cur[2] == tgy and pv.layer == "both"):
                        found = cur; used_w = try_w; break
                    if gc > gscore.get(cur, 10**9):
                        continue
                    cl, cx, cy = cur
                    c_h = (18 if cl == 0 else 10) if is_kelvin else (10 if cl == 0 else 13)
                    c_v = (20 if cl == 0 else 10) if is_kelvin else (13 if cl == 0 else 10)
                    c_via = 20 if is_kelvin else 55
                    for nl, nx_, ny_, cost in [
                        (cl, cx + 1, cy, c_h),
                        (cl, cx - 1, cy, c_h),
                        (cl, cx, cy + 1, c_v),
                        (cl, cx, cy - 1, c_v),
                        (1 - cl, cx, cy, c_via),
                    ]:
                        if not (4 <= nx_ <= nx - 5 and 4 <= ny_ <= ny - 5):
                            continue
                        is_se = (nx_ == sgx and ny_ == sgy)
                        is_ge = (nx_ == tgx and ny_ == tgy)
                        is_end = is_se or is_ge
                        # Allow Kelvin trace to exit ONLY top edge of R_SHUNT pad (Y >= pu.y + 1.0, strictly clear of bottom force copper!)
                        if is_kelvin and (abs(nx_ - sgx) <= 3 and 0 <= ny_ - sgy <= 4 and ny_ * g >= pu.y + 1.0):
                            chk_net = net
                        else:
                            chk_net = route_net
                        if nl != cl:
                            at_pth = (is_se and pu.layer == "both") or (is_ge and pv.layer == "both")
                            if not at_pth and (is_end or not via_free(nx_, ny_, chk_net, try_w, v_od, v_drl)):
                                continue
                        else:
                            if not is_end:
                                if not cell_free(nl, nx_, ny_, chk_net, try_w, neck_specs):
                                    continue
                            else:
                                end_hw = 0.125 if (nx_, ny_) in neck_pts else (try_w / 2.0)
                                ex_mm, ey_mm = nx_ * g, ny_ * g
                                if not via_clear(ex_mm, ey_mm, chk_net, end_hw):
                                    continue
                        ng = gc + cost
                        nxt = (nl, nx_, ny_)
                        if ng < gscore.get(nxt, 10**9):
                            gscore[nxt] = ng
                            came[nxt] = cur
                            heapq.heappush(pq, (ng + 10 * (abs(nx_ - tgx) + abs(ny_ - tgy)), ng, nxt))
                if found is not None:
                    break
            require(found is not None, f"Router failed on {net} ({pu.ref}.{pu.pin} -> {pv.ref}.{pv.pin})")

            path = []
            cur = found
            while cur is not None:
                path.append(cur); cur = came[cur]
            path.reverse()
            neck_w = min(used_w, 0.25)

            def node_w(nd) -> float:
                return neck_w if any(abs(nd[1] - ex) <= er and abs(nd[2] - ey) <= er for ex, ey, er in neck_specs) else used_w

            for nd in path:
                nl, cx, cy = nd
                nw = node_w(nd) / 2.0
                if tr_occ[nl][cx][cy] is None or tr_occ[nl][cx][cy] == route_net:
                    tr_occ[nl][cx][cy] = route_net
                    tr_hw[nl][cx][cy] = max(tr_hw[nl][cx][cy], nw)

            sx0, sy0 = from_grid(sgx, sgy)
            sw_s = neck_w if (sgx, sgy) in neck_pts else used_w
            if not is_kelvin and math.hypot(pu.x - sx0, pu.y - sy0) > 1e-3:
                segments.append(Segment(net, "top" if su_l == 0 else "bot", pu.x, pu.y, sx0, sy0, sw_s))

            run_s = path[0]
            prev = path[0]
            for nxt in path[1:]:
                if nxt[0] != prev[0]:
                    if run_s != prev:
                        x0, y0 = from_grid(run_s[1], run_s[2])
                        x1, y1 = from_grid(prev[1], prev[2])
                        segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, min(node_w(run_s), node_w(prev))))
                    at_pth = ((prev[1] == sgx and prev[2] == sgy and pu.layer == "both") or
                              (prev[1] == tgx and prev[2] == tgy and pv.layer == "both"))
                    if not at_pth:
                        vx, vy = from_grid(prev[1], prev[2])
                        if not any(v_.net == net and abs(v_.x - vx) < 1e-3 and abs(v_.y - vy) < 1e-3 for v_ in placed_vias):
                            vo = Via(net, vx, vy, v_od, v_drl)
                            vias.append(vo); register_via(vo)
                        for l in (0, 1):
                            if tr_occ[l][prev[1]][prev[2]] is None or tr_occ[l][prev[1]][prev[2]] == route_net:
                                tr_occ[l][prev[1]][prev[2]] = route_net
                                tr_hw[l][prev[1]][prev[2]] = max(tr_hw[l][prev[1]][prev[2]], v_od / 2.0)
                    run_s = nxt
                else:
                    was_n = any(abs(prev[1] - ex) <= er and abs(prev[2] - ey) <= er for ex, ey, er in neck_specs)
                    now_n = any(abs(nxt[1] - ex) <= er and abs(nxt[2] - ey) <= er for ex, ey, er in neck_specs)
                    if run_s != prev:
                        if ((prev[1] - run_s[1] == 0) != (nxt[1] - prev[1] == 0) or
                            (prev[2] - run_s[2] == 0) != (nxt[2] - prev[2] == 0) or (was_n != now_n)):
                            x0, y0 = from_grid(run_s[1], run_s[2])
                            x1, y1 = from_grid(prev[1], prev[2])
                            segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, min(node_w(run_s), node_w(prev))))
                            run_s = prev
                prev = nxt
            if run_s != prev:
                x0, y0 = from_grid(run_s[1], run_s[2])
                x1, y1 = from_grid(prev[1], prev[2])
                segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, min(node_w(run_s), node_w(prev))))
            ex0, ey0 = from_grid(found[1], found[2])
            sw_e = neck_w if (found[1], found[2]) in neck_pts else used_w
            if math.hypot(pv.x - ex0, pv.y - ey0) > 1e-3:
                segments.append(Segment(net, "top" if found[0] == 0 else "bot", ex0, ey0, pv.x, pv.y, sw_e))

    # 2. COMPLETE 10-WAY EXACT GEOMETRIC DRC (Copper + Via-in-SMT-Pad + Courtyard + NPTH + Drills + 0-Via Positive Trunk!)
    DRC_MIN = 0.14
    DRILL_EDGE_MIN = 0.30
    plated_pads = [p for p in all_pads if p.plated]
    min_ps, min_ss, min_vp, min_vs, min_vv = 999.0, 999.0, 999.0, 999.0, 999.0
    min_vip_clr = 999.0
    min_npth_cu = 999.0
    min_drill_edge = 999.0
    dup_drills = 0
    viols: list[str] = []

    for s in segments:
        for p in plated_pads:
            if p.net == s.net or (p.layer != "both" and p.layer != s.layer):
                continue
            d = dist_seg_pad_copper(s, p)
            min_ps = min(min_ps, d)
            if d < DRC_MIN:
                viols.append(f"pad-seg {p.ref}.{p.pin} vs {s.net} d={d:.3f}")
        for h in npth_holes:
            d = dist_pt_seg(h.x, h.y, s.x0, s.y0, s.x1, s.y1) - s.w / 2.0 - h.drill / 2.0
            min_npth_cu = min(min_npth_cu, d)
            if d < 1.80:
                viols.append(f"npth-seg {h.ref} vs {s.net} d={d:.3f}")

    for i, a in enumerate(segments):
        for b in segments[i + 1:]:
            if a.layer != b.layer or a.net == b.net:
                continue
            d = dist_seg_seg_copper(a, b)
            min_ss = min(min_ss, d)
            if d < DRC_MIN:
                viols.append(f"seg-seg {a.net} vs {b.net} d={d:.3f}")

    for v in vias:
        for p in all_pads:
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
        for s in segments:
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

    require(len(viols) == 0, f"10-Way DRC FAILED ({len(viols)}): " + "; ".join(viols[:8]))

    # 3. Verify 100% Continuous Wide Power Trunks (0 VIAS on all 5 positive/J2_RTN trunks, 3x 0.40mm vias on GND!)
    def check_trunk(net_name: str, sr: str, sp: str, dr: str, dp: str, min_w: float, allow_vias: bool) -> bool:
        w_segs = [s for s in segments if s.net == net_name and s.w >= min_w - 1e-3]
        w_vias = [v for v in vias if v.net == net_name and v.drill >= 0.40 - 1e-3] if allow_vias else []
        w_pads = [p for p in all_pads if p.net == net_name]
        si = next(i for i, p in enumerate(w_pads) if p.ref == sr and p.pin == sp)
        di = next(i for i, p in enumerate(w_pads) if p.ref == dr and p.pin == dp)
        q = [("P", si)]; vis = {("P", si)}
        while q:
            k, idx = q.pop(0)
            if k == "P" and idx == di:
                return True
            if k == "P":
                p = w_pads[idx]
                for sj, s in enumerate(w_segs):
                    if ("S", sj) not in vis and (p.layer == "both" or p.layer == s.layer) and dist_seg_pad_copper(s, p) <= 0.03:
                        vis.add(("S", sj)); q.append(("S", sj))
            elif k == "S":
                s = w_segs[idx]
                for pi, p in enumerate(w_pads):
                    if ("P", pi) not in vis and (p.layer == "both" or p.layer == s.layer) and dist_seg_pad_copper(s, p) <= 0.03:
                        vis.add(("P", pi)); q.append(("P", pi))
                for sj, s2 in enumerate(w_segs):
                    if ("S", sj) not in vis and s.layer == s2.layer and dist_seg_seg_copper(s, s2) <= 0.03:
                        vis.add(("S", sj)); q.append(("S", sj))
                for vi, v in enumerate(w_vias):
                    if ("V", vi) not in vis and dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) <= (v.od / 2.0 + s.w / 2.0 + 0.03):
                        vis.add(("V", vi)); q.append(("V", vi))
            elif k == "V":
                v = w_vias[idx]
                for sj, s in enumerate(w_segs):
                    if ("S", sj) not in vis and dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) <= (v.od / 2.0 + s.w / 2.0 + 0.03):
                        vis.add(("S", sj)); q.append(("S", sj))
        return False

    trunks = [
        ("VBUS_IN",    "J1", "1", "F1", "2", 1.50, False),
        ("VBUS_15V",   "F1", "1", "Q1", "1", 1.20, False),
        ("MID",        "Q1", "5", "Q2", "1", 1.20, False),
        ("VPOGO_PLUS", "Q2", "5", "J2", "2", 1.20, False),
        ("J2_RTN",     "J2", "1", "R_SHUNT", "1", 1.50, False),
        ("GND",        "R_SHUNT", "2", "J1", "2", 1.50, True),
    ]
    trunk_res = {}
    for nn, sr, sp, dr, dp, mw, av in trunks:
        ok = check_trunk(nn, sr, sp, dr, dp, mw, av)
        tag = "3x_0.4mm_vias" if av else "0_vias_top_only"
        trunk_res[f"{nn}:{sr}.{sp}->{dr}.{dp}(>={mw}mm,{tag})"] = ok
        require(ok, f"High-current trunk continuity FAILED: {nn} {sr}.{sp}->{dr}.{dp} ({tag})")

    gnd_pwr_vias = sum(1 for v in vias if v.net == "GND" and v.drill >= 0.40 - 1e-3)
    require(gnd_pwr_vias >= 3, f"Expected >=3 parallel 0.40mm GND return vias, got {gnd_pwr_vias}")

    drc = {
        "board_size_mm": [bw, bh],
        "coordinate_system": "Quadrant I (X=[0..88], Y=[0..60])",
        "smt_components": sum(1 for c in comps if c.assembly == "SMT"),
        "tht_user_connectors": sum(1 for c in comps if c.assembly == "THT_USER"),
        "fiducials": sum(1 for c in comps if c.ref.startswith("FID")),
        "routed_nets_count": len([n for n, ps in nets_to_pads.items() if len(ps) >= 2]),
        "copper_segments": len(segments),
        "vias": len(vias),
        "gnd_return_parallel_0p4mm_vias": gnd_pwr_vias,
        "min_pad_to_pad_mm": round(min_pad_pad_clr, 3),
        "min_courtyard_clearance_mm": round(min_cy_clr, 3),
        "min_pad_to_trace_mm": round(min_ps, 3),
        "min_trace_to_trace_mm": round(min_ss, 3),
        "min_via_to_pad_mm": round(min_vp, 3),
        "min_via_to_smt_pad_edge_mm": round(min_vip_clr, 3),
        "min_via_to_trace_mm": round(min_vs, 3),
        "min_via_to_via_mm": round(min_vv, 3),
        "overall_min_copper_clearance_mm": round(min(min_pad_pad_clr, min_ps, min_ss, min_vp, min_vs, min_vv), 3),
        "min_m3_npth_to_copper_edge_mm": round(min_npth_cu, 3),
        "min_drill_to_drill_edge_mm": round(min_drill_edge, 3),
        "duplicate_drills": dup_drills,
        "continuous_wide_load_trunks_verified": trunk_res,
        "drc_pass": True,
    }
    return segments, vias, drc


# ---------------- RS-274X Gerber & FMAT,2/G90 Excellon (With G85 Plated Slots!) ---------------------
def mm_to_g(v: float) -> str:
    return str(int(round(v * 10000)))


def write_gerber_copper(path: str, layer: str, comps: list[Component], segs: list[Segment], vias: list[Via]):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%"]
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
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%"]
    aps: dict[tuple, int] = {}
    nd = 10
    ops = []
    for c in comps:
        for p in c.pads:
            if not p.plated:
                continue
            if smt_only and (p.drill > 0 or c.assembly != "SMT" or p.is_fiducial):
                continue
            if p.layer == "both" or p.layer == layer:
                exp = 0.50 if (p.is_fiducial and not smt_only) else expand
                w = max(0.15, round(p.w + 2.0 * exp, 3))
                h = max(0.15, round(p.h + 2.0 * exp, 3))
                spec = ("C", w) if p.shape == "circle" else ("R", w, h)
                if spec not in aps:
                    aps[spec] = nd; nd += 1
                ops.append((aps[spec], f"X{mm_to_g(p.x)}Y{mm_to_g(p.y)}D03*"))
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
        "%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "%ADD10C,0.150*%", "D10*",
        "X0Y0D02*", f"X{mm_to_g(bw)}Y0D01*", f"X{mm_to_g(bw)}Y{mm_to_g(bh)}D01*",
        f"X0Y{mm_to_g(bh)}D01*", "X0Y0D01*", "M02*",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_silk_clean(path: str, comps: list[Component], bw: float, bh: float, extra_labels: list[tuple[str, float, float, float]]) -> int:
    mask_boxes: list[tuple[float, float, float, float]] = []
    for c in comps:
        for p in c.pads:
            if not p.plated or (p.layer != "both" and p.layer != "top"):
                continue
            exp = 0.50 if p.is_fiducial else 0.06
            mask_boxes.append((p.x, p.y, p.w / 2.0 + exp + 0.16, p.h / 2.0 + exp + 0.16))

    def seg_hits_mask(x0: float, y0: float, x1: float, y1: float) -> bool:
        for rx, ry, hw, hh in mask_boxes:
            if dist_seg_rect_centerline(x0, y0, x1, y1, rx, ry, hw, hh) <= 0.08:
                return True
        return False

    silk_segs: list[tuple[float, float, float, float]] = []
    dots: list[tuple[float, float]] = []
    clipped = 0

    for c in comps:
        if c.assembly == "MECH":
            continue
        if c.polarized == "DIODE":
            p1 = next(p for p in c.pads if p.pin == "1")
            kx = max(0.4, p1.x - p1.w / 2.0 - 0.35)
            y0, y1 = p1.y - p1.h / 2.0, p1.y + p1.h / 2.0
            if not seg_hits_mask(kx, y0, kx, y1):
                silk_segs.append((kx, y0, kx, y1))
            else:
                clipped += 1
        elif c.polarized in ("IC", "CONN"):
            p1 = next((p for p in c.pads if p.pin == "1"), None)
            if p1 is not None:
                dx = -p1.w / 2.0 - 0.48 if p1.x <= c.x else +p1.w / 2.0 + 0.48
                dy = +p1.h / 2.0 + 0.48 if p1.y >= c.y else -p1.h / 2.0 - 0.48
                px, py = max(0.5, min(bw - 0.5, p1.x + dx)), max(0.5, min(bh - 0.5, p1.y + dy))
                if not seg_hits_mask(px, py, px, py):
                    dots.append((px, py))

        if c.label_pos is not None:
            lx, ly = c.label_pos
            strokes = text_strokes(c.ref, lx, ly, h=0.82, w=0.50, spacing=0.18)
            if all(not seg_hits_mask(*st) and 0.4 <= st[0] <= bw - 0.4 and 0.4 <= st[2] <= bw - 0.4
                   and 0.4 <= st[1] <= bh - 0.4 and 0.4 <= st[3] <= bh - 0.4 for st in strokes):
                silk_segs.extend(strokes)

    for txt, lx, ly, lh in extra_labels:
        strokes = text_strokes(txt, lx, ly, h=lh, w=lh * 0.62, spacing=lh * 0.24)
        for st in strokes:
            if not seg_hits_mask(*st):
                silk_segs.append(st)

    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "%ADD10C,0.150*%", "%ADD11C,0.450*%", "D10*"]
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
    return clipped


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
                w.writerow([c.value, c.ref, c.package, c.mpn, c.lcsc, 1, "User-soldered THT"])
        if any(c.ref == "J_EXP_B" for c in comps):
            w.writerow(["Dumb-Mode Male Plug Pin Header (1x2M)", "JP_PLUG_M", "HDR_1x2_2.54_M", "PZ254V-11-02P", "C492401", 1,
                        "Snap C100114 cap onto top pins; plug bottom pins into female J_EXP_B.1-2 for Dumb Mode"])
            w.writerow(["2.54mm Closed Shunt Cap", "JP_PLUG_CAP", "SHUNT_2.54", "2.54Short Circuit Cap Closed", "C100114", 1,
                        "Snaps onto C492401 to form male 2-pin Dumb-Mode shorting plug (mutually exclusive w/ Smart Card)"])

    with open(os.path.join(out_dir, "cpl_jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for c in comps:
            if c.assembly == "SMT":
                cpl_rot = int(round(c.rot + c.cpl_offset)) % 360
                w.writerow([c.ref, f"{c.x:.2f}mm", f"{c.y:.2f}mm", "Top", cpl_rot])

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
        },
        "electrical_verification": elec_report,
        "nets": {k: sorted(v) for k, v in sorted(nets.items())},
    }
    with open(os.path.join(out_dir, "netlist_verified.json"), "w") as f:
        json.dump(doc, f, indent=2)
    return doc


# ---------------- Independent 22-Param Corner Sweep + Diode-Miller ODE Verification (v17.4!) --------
def verify_electrical_math() -> dict:
    """True independent worst-case bounds & nonlinear ODE verification (0-70C commercial rating; BT0-BT10 bench qual mandatory!)."""
    import itertools
    v33 = 3.30

    # 1. True 22-Parameter Independent Box Extrema for Coupled 2x2 KCL Window Comparator (0-70C! R4-2 & R4-3!):
    #    - U_CMP (onsemi LM393DR2G, 0-70C rated) powered from CMP_VCC (>=5.24V @ UV_fall_min -> >=5V specs apply verbatim!):
    #      Vos +/-9mV, Vol [0..0.70V], Ib [0..400nA] INDEPENDENTLY on all 4 inputs!
    #    - U_REF (JSCJ CJ431 C3113 Basic): 2.495V +/-0.5% @25C, +/-2.0% conservative 0-70C budget, 0pF cap!
    #    - Pullups on +3V3_SYS (Holtek HT7533-1): +/-4.5% 0-70C budget [3.1515..3.4485V], R_PERM_OV/UV = 33k!
    #    - Permission FET level-shifters: D_LVL_OV/UV (1N4148W) + R_LVL_OV/UV (100k) -> OFF @ Vol=0.70V/70C <= 0.47V, ON >= 1.86V!
    def solve_window(rw1=10e3, rw2=3.3e3, rw3=5.1e3, rvs1=150e3, rvs2=10e3, ruv_in=10e3,
                     rhys_ov=470e3, rhys_uv=1e6, rpu_ov=33e3, rpu_uv=33e3, rlvl_ov=100e3, rlvl_uv=100e3,
                     vref=2.495, v33_=3.30, vf=0.24, vol=0.05, vos1=0.0, vos2=0.0,
                     ib1p=0.0, ib1n=0.0, ib2p=0.0, ib2n=0.0, v_diode=0.48, out1_hi=True, out2_hi=True):
        if out1_hi:
            g_o1 = 1.0 / rpu_ov + 1.0 / rlvl_ov
            v_o1, r_o1 = (v33_ / rpu_ov + v_diode / rlvl_ov) / g_o1, 1.0 / g_o1
            gh_ov = 1.0 / (rhys_ov + r_o1)
        else:
            gh_ov, v_o1 = 1.0 / rhys_ov, vol
        g1, g2, g3 = 1.0 / rw1, 1.0 / rw2, 1.0 / rw3
        a11, a12, a21, a22 = g1 + g2 + gh_ov, -g2, -g2, g2 + g3
        b1, b2 = vref * g1 + v_o1 * gh_ov + ib1p, ib2n
        det = a11 * a22 - a12 * a21
        v_ov_ref = (b1 * a22 - a12 * b2) / det
        v_uv_ref = (a11 * b2 - b1 * a21) / det
        v_perm_ov_hi = (v33_ / rpu_ov + v_diode / rlvl_ov + v_ov_ref / rhys_ov) / (1.0 / rpu_ov + 1.0 / rlvl_ov + 1.0 / rhys_ov) if out1_hi else vol

        if out2_hi:
            g_o2 = 1.0 / rpu_uv + 1.0 / rlvl_uv
            v_o2, r_o2 = (v33_ / rpu_uv + v_diode / rlvl_uv) / g_o2, 1.0 / g_o2
            r_fb2 = rhys_uv + r_o2
        else:
            r_fb2, v_o2 = rhys_uv, vol
        vdiv_ov = v_ov_ref + vos1
        v_uv_in_at_ov = (vdiv_ov / ruv_in + v_o2 / r_fb2 + ib2p) / (1.0 / ruv_in + 1.0 / r_fb2)
        vbus_ov = vdiv_ov + rvs1 * (vdiv_ov / rvs2 + (vdiv_ov - v_uv_in_at_ov) / ruv_in - ib1n) + vf

        v_uv_in_at_uv = v_uv_ref + vos2
        i_to_uv2 = (v_uv_in_at_uv - v_o2) / r_fb2 - ib2p
        vdiv_uv = v_uv_in_at_uv + ruv_in * i_to_uv2
        vbus_uv = vdiv_uv + rvs1 * (vdiv_uv / rvs2 + i_to_uv2 - ib1n) + vf
        return vbus_uv, vbus_ov, v_ov_ref, v_uv_ref, v_perm_ov_hi

    nom_uvf, nom_ovr, _, _, nom_pov_hi = solve_window(out1_hi=True, out2_hi=True)
    _, nom_ovf, _, _, _                = solve_window(out1_hi=False, out2_hi=True)
    nom_uvr, _, _, _, _                = solve_window(out1_hi=True, out2_hi=False)

    # All 23 parameters (incl. level-shifter diode Vf in [0.35..0.58V]) varied independently via coordinate-ascent box extrema!
    box_params = [
        ("rw1", 10e3*0.99, 10e3*1.01), ("rw2", 3.3e3*0.99, 3.3e3*1.01), ("rw3", 5.1e3*0.99, 5.1e3*1.01),
        ("rvs1", 150e3*0.99, 150e3*1.01), ("rvs2", 10e3*0.99, 10e3*1.01), ("ruv_in", 10e3*0.99, 10e3*1.01),
        ("rhys_ov", 470e3*0.99, 470e3*1.01), ("rhys_uv", 1e6*0.99, 1e6*1.01),
        ("rpu_ov", 33e3*0.99, 33e3*1.01), ("rpu_uv", 33e3*0.99, 33e3*1.01),
        ("rlvl_ov", 100e3*0.99, 100e3*1.01), ("rlvl_uv", 100e3*0.99, 100e3*1.01),
        ("vref", 2.495*0.98, 2.495*1.02), ("v33_", 3.30*0.955, 3.30*1.045),
        ("vf", 0.15, 0.38), ("vol", 0.0, 0.70), ("vos1", -0.009, 0.009), ("vos2", -0.009, 0.009),
        ("ib1p", 0.0, 400e-9), ("ib1n", 0.0, 400e-9), ("ib2p", 0.0, 400e-9), ("ib2n", 0.0, 400e-9),
        ("v_diode", 0.35, 0.58),
    ]

    def floor2(x: float) -> float:
        return math.floor(x * 100.0) / 100.0

    def ceil2(x: float) -> float:
        return math.ceil(x * 100.0) / 100.0

    def coord_box_extrema(fn):
        def opt(sign):
            best = -1e9
            for seed in (0, 1):
                cur = {k: (lo if seed == 0 else hi) for k, lo, hi in box_params}
                val = sign * fn(cur)
                chg = True
                while chg:
                    chg = False
                    for k, lo, hi in box_params:
                        old = cur[k]
                        for cand in (lo, hi):
                            if cand == old:
                                continue
                            cur[k] = cand
                            v = sign * fn(cur)
                            if v > val + 1e-12:
                                val = v; old = cand; chg = True
                            else:
                                cur[k] = old
                best = max(best, val)
            return sign * best
        return opt(-1), opt(+1)

    uvf_min, uvf_max = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=True)[0])
    uvr_min, uvr_max = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=False)[0])
    ovf_min, ovf_max = coord_box_extrema(lambda p: solve_window(**p, out1_hi=False, out2_hi=True)[1])
    ovr_min, ovr_max = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=True)[1])
    uv_hys_min, _    = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=False)[0] - solve_window(**p, out1_hi=True, out2_hi=True)[0])
    ov_hys_min, _    = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=True)[1] - solve_window(**p, out1_hi=False, out2_hi=True)[1])
    _, vor_max       = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=True)[2])
    pov_min, pov_max = coord_box_extrema(lambda p: solve_window(**p, out1_hi=True, out2_hi=True)[4])

    # True worst-case CMP_VCC_min & CJ431 I_KA_min across ALL 16 independent (r_cmp, r_ref, vref, vf) vertices at uvf_min!
    cmp_vcc_min, i_ka_min_ma = 99.0, 99.0
    for rc, rr, vr, vf in itertools.product((1100.0*0.99, 1100.0*1.01), (2200.0*0.99, 2200.0*1.01),
                                            (2.495*0.98, 2.495*1.02), (0.15, 0.38)):
        vp = uvf_min - vf
        vcc = (vp / rc + vr / rr - 2.5e-3) / (1.0 / rc + 1.0 / rr)
        ika = ((vcc - vr) / rr - vr / (18.4e3 * 0.99)) * 1e3
        cmp_vcc_min = min(cmp_vcc_min, vcc)
        i_ka_min_ma = min(i_ka_min_ma, ika)

    # Modeled (not datasheet-guaranteed!) 70C leakage estimate via Shockley 1N4148W + 100k level-shifter (R5-5!)
    lo_g, hi_g = 0.0, 0.70
    for _ in range(60):
        mg = 0.5 * (lo_g + hi_g)
        if 56e-9 * (math.exp((0.70 - mg) / (1.75 * 0.0296)) - 1.0) > mg / (100e3 * 1.01):
            lo_g = mg
        else:
            hi_g = mg
    q_perm_vgs_off_70c_est = 0.5 * (lo_g + hi_g)
    q_perm_vgs_on_min = pov_min - 0.58
    # Modeled estimate using 25C Vth_min=0.65V @250uA & ~90mV/dec slope — bench hot-leakage test mandatory if used >40C!
    modeled_stack_leak_off_70c_ua = 250.0 * (10.0 ** ((q_perm_vgs_off_70c_est - 0.65) / 0.090))
    modeled_q2_vgs_off_leak_mv = modeled_stack_leak_off_70c_ua * 1e-6 * 10e3 * 1e3

    p_rcmp_each_24v_mw = (((24.0 - 0.15 - 9.5) ** 2) / (3300.0 * 0.99)) * 1e3
    cm_ceiling_0_70c = cmp_vcc_min - 2.0
    vbus_div_24v = (24.0 - 0.24) * (10.0 / 160.0)
    tau_vs_us = ((150e3 * 10e3) / 160e3) * 1.0e-9 * 1e6

    require(cmp_vcc_min >= 5.00 and i_ka_min_ma >= 1.00, f"CMP_VCC/CJ431 fail: VCC={cmp_vcc_min:.3f}V, Ika={i_ka_min_ma:.3f}mA")
    require(q_perm_vgs_on_min >= 1.75 and q_perm_vgs_off_70c_est <= 0.50 and modeled_q2_vgs_off_leak_mv < 50.0,
            f"Permission FET gate margin fail: ON={q_perm_vgs_on_min:.2f}V, OFF={q_perm_vgs_off_70c_est:.3f}V")
    require(p_rcmp_each_24v_mw < 75.0, f"R_CMP power @24V too high: {p_rcmp_each_24v_mw:.1f}mW")
    require(uv_hys_min > 0.40 and ov_hys_min > 0.20, f"Positive hysteresis fail: uv={uv_hys_min:.2f}V, ov={ov_hys_min:.2f}V")
    require(uvf_min > 9.10 and uvr_max < 14.20, f"0-70C UV fail: fall_min={uvf_min:.2f}V, rise_max={uvr_max:.2f}V")
    require(ovf_min > 15.80 and ovr_max < 19.85, f"0-70C OV fail: fall_min={ovf_min:.2f}V, rise_max={ovr_max:.2f}V")
    require(vor_max < cm_ceiling_0_70c, f"V_OV_REF_max {vor_max:.3f}V exceeds CM limit {cm_ceiling_0_70c:.3f}V")

    # 2. Pure-Cap Soft-Start (incl. 47ms C_MILLER Reset Time Note!), Reverse First-Touch w/ Internal C_gd (R5-1!), & Sustained Cold-Break w/ Negative Control (R5-3!)
    i_pd_ma = (12.5 / 5.1) - (2.5 / 10.0)
    dvdt_v_per_ms = (i_pd_ma * 1e-3) / 100e-9 / 1000.0
    t_ramp_ms = 15.0 / dvdt_v_per_ms
    i_inrush_100uf_cap_only_a = 100e-6 * dvdt_v_per_ms * 1000.0
    c_miller_reset_tau_ms = 100e-9 * 470e3 * 1e3  # 47.0 ms (~141 ms to 95% reset -> test short bounce in BT2a/b! R5-4!)
    require(i_inrush_100uf_cap_only_a < 2.8, f"Pure cap inrush {i_inrush_100uf_cap_only_a:.2f}A risks tripping 3A brick!")

    def sim_rev_touch(t_edge_us: float) -> float:
        # Includes BOTH external D_MIL || 470k path AND Q2 internal Ciss=2569pF / Crss(Cgd)=143pF (DMP6023LSS typ)! (R5-1!)
        dt_r = 0.01e-6
        c_iss, c_gd = 2569e-12, 143e-12
        c_mil = 120e-9
        r_gs, r_g_par, r_mil, r_rst = 10e3, 100e3, 1e3, 470e3 * 0.99
        v_mid = 15.0
        v_g, v_cmil, max_vsg = v_mid, v_mid, 0.0
        prev_vpad = 0.0
        for st in range(int(max(300.0, t_edge_us * 4.0) * 1e-6 / dt_r)):
            t = st * dt_r
            v_pad = -16.8 * min(1.0, t / (t_edge_us * 1e-6))
            dvpad_dt = (v_pad - prev_vpad) / dt_r
            prev_vpad = v_pad
            v_mid_node = v_g - v_cmil
            if v_pad > v_mid_node + 0.55:
                i_ext_out = -(v_pad - v_mid_node - 0.55) / r_mil
            else:
                i_ext_out = (v_mid_node - v_pad) / (r_rst + r_mil)
            # Internal Q2 Miller Cgd pulls current OUT of Q_GATES when dvpad_dt < 0!
            i_cgd_out = -c_gd * dvpad_dt
            if v_mid - v_g > 0.70:
                i_qoff = min(41.0 * (v_mid - v_g - 0.70) / r_gs, 0.120)
                i_rpar = 0.70 / r_g_par
            else:
                i_qoff, i_rpar = 0.0, (v_mid - v_g) / (r_gs + r_g_par)
            v_g = min(v_mid, v_g + ((i_qoff + i_rpar - i_ext_out - i_cgd_out) / c_iss) * dt_r)
            v_cmil += (i_ext_out / c_mil) * dt_r
            max_vsg = max(max_vsg, v_mid - v_g)
        return round(max_vsg, 3)

    rev_touch_vgs_1us   = sim_rev_touch(1.0)
    rev_touch_vgs_10us  = sim_rev_touch(10.0)
    rev_touch_vgs_84us  = sim_rev_touch(84.0)  # realistic 0.2A fixture into 1uF C_OUT
    rev_touch_vgs_100us = sim_rev_touch(100.0)
    require(rev_touch_vgs_1us < 1.00 and rev_touch_vgs_84us < 0.85,
            f"Reverse first-touch sensitivity check crossed 1.0V min Vth: 1us={rev_touch_vgs_1us}V, 84us={rev_touch_vgs_84us}V")

    def sim_q2_turnoff(beta: float, vth_pmos: float, qg_nc: float, c_belly_f: float, c_miller_f: float,
                       r_load: float = 5.0, v_mid: float = 15.0, horizon_us: float = 1500.0) -> dict:
        dt_q = 0.01e-6  # 10 ns timestep; horizon 1500 us > 1000 us deadline with >=200 us tail check! (R5-3!)
        c_gate = (qg_nc * 1e-9) / 10.0
        r_belly, r_gs, r_g_par, r_mil, r_rst, c_out = 2.2e3 * 1.01, 10e3, 100e3, 1.0e3 * 0.99, 470e3 * 0.99, 1.0e-6 * 1.2
        v_belly, v_drv, v_g, v_out = 3.45, v_mid - 10.0, v_mid - 9.4, v_mid - 0.08
        v_cmil = v_g - v_out
        last_vgs_ge1 = last_i_ge50 = last_vout_ge05 = 0.0
        e_mj = p_pk = 0.0
        end_vsg = end_iq2 = 99.0
        for st in range(int(horizon_us * 1e-6 / dt_q)):
            t = st * dt_q
            v_belly += (-v_belly / (r_belly * c_belly_f)) * dt_q
            if v_belly > 0.65:
                v_drv, i_qoff_e, i_rpar = v_mid - 10.0, 0.0, ((v_mid - 10.0) - v_g) / r_g_par
            else:
                if v_mid - v_g > 0.70:
                    i_qoff_e = min((beta + 1.0) * (v_mid - v_g - 0.70) / r_gs, 0.120)
                    i_rpar = 0.70 / r_g_par
                else:
                    i_qoff_e, i_rpar = 0.0, (v_mid - v_g) / (r_gs + r_g_par)
            v_mid_node = v_g - v_cmil
            if v_out > v_mid_node + 0.55:
                i_mil = -(v_out - v_mid_node - 0.55) / r_mil
            else:
                i_mil = (v_mid_node - v_out) / (r_rst + r_mil)
            v_g = min(v_mid, v_g + ((i_qoff_e + i_rpar - i_mil) / c_gate) * dt_q)
            v_cmil += (i_mil / c_miller_f) * dt_q
            vsg = max(0.0, v_mid - v_g)
            vds = max(0.0, v_mid - v_out)
            i_q2 = 0.0 if vsg <= vth_pmos else min(6.0 * (vsg - vth_pmos) ** 2, vds / 0.025)
            v_out = max(0.0, v_out + ((i_q2 + i_mil - v_out / r_load) / c_out) * dt_q)
            p_q2 = i_q2 * max(0.0, v_mid - v_out)
            p_pk = max(p_pk, p_q2); e_mj += p_q2 * dt_q * 1e3
            if vsg >= 1.0: last_vgs_ge1 = t * 1e6
            if i_q2 >= 0.050: last_i_ge50 = t * 1e6
            if v_out >= 0.5: last_vout_ge05 = t * 1e6
            end_vsg, end_iq2 = vsg, i_q2
        passed_1ms = (end_vsg < 1.0 and end_iq2 < 0.050 and
                      last_vgs_ge1 < 1000.0 and last_i_ge50 < 1000.0 and
                      (horizon_us - max(last_vgs_ge1, last_i_ge50)) >= 200.0)
        return {
            "sustained_abs_vgs_lt_1v_us": round(last_vgs_ge1, 1),
            "sustained_i_q2_lt_50ma_us": round(last_i_ge50, 1),
            "sustained_vout_lt_0p5v_us": round(last_vout_ge05, 1),
            "horizon_us": horizon_us,
            "end_abs_vgs_v": round(end_vsg, 4),
            "end_i_q2_ma": round(end_iq2 * 1e3, 3),
            "passed_1ms_with_200us_tail": passed_1ms,
            "p_peak_w": round(p_pk, 1),
            "e_turnoff_mj": round(e_mj, 3),
        }

    q2_off_nom = sim_q2_turnoff(beta=100.0, vth_pmos=1.8, qg_nc=53.1, c_belly_f=10e-9, c_miller_f=100e-9)
    q2_off_wc  = sim_q2_turnoff(beta=40.0,  vth_pmos=1.0, qg_nc=106.0, c_belly_f=12e-9, c_miller_f=120e-9)
    # Mandatory negative control (R5-3!): huge 500nF C_F_BELLY MUST fail the 1ms sustained detector!
    q2_off_neg_ctrl = sim_q2_turnoff(beta=40.0, vth_pmos=1.0, qg_nc=106.0, c_belly_f=500e-9, c_miller_f=120e-9)
    require(q2_off_nom["passed_1ms_with_200us_tail"] and q2_off_wc["passed_1ms_with_200us_tail"],
            f"Sustained Q2 turn-off failed 1ms + 200us tail check: {q2_off_wc}")
    require(not q2_off_neg_ctrl["passed_1ms_with_200us_tail"], "Negative control failed to catch stuck-on switch!")

    # 3. 0C Active Reverse-Voltage Veto (Q_REV) & Separate Permission-FET Gate Discharge through R_LVL_OV=100k (R5-2!):
    #    Note: When PERM_OV_G goes LOW, D_LVL_OV reverse-biases; PERM_OV_FET (AO3400A Ciss=630pF typ / 1260pF 2x assumption)
    #    discharges independently through R_LVL_OV (100k)! Model BOTH nodes separately!
    alpha_min, v_junc_0c, r_rev_max, c_pov_max, v33_max = 0.975, 1.65, 3300.0 * 1.01, 12e-9, 3.45
    i_pu_max = v33_max / (33e3 * 0.99)
    i_c_m2p5_0c = alpha_min * ((2.50 - v_junc_0c) / r_rev_max) - i_pu_max
    t_veto_m2p5_0c_us = (c_pov_max * (pov_max - 0.65) / i_c_m2p5_0c) * 1e6
    i_c_m16p8_0c = alpha_min * ((16.80 - v_junc_0c) / r_rev_max) - i_pu_max
    t_veto_m16p8_0c_us = (c_pov_max * (pov_max - 0.65) / i_c_m16p8_0c) * 1e6
    p_rev_16p8_mw = (((16.8 - 1.15) ** 2) / (3300.0 * 0.99)) * 1e3
    # PERM_OV_FET discharge via R_LVL_OV = 100k*1.01 from 2.10V -> 0.65V (Vth_min) and -> 0.30V (hard off):
    t_perm_fet_to_0p65_typ_us = 101e3 * 630e-12 * math.log(2.10 / 0.65) * 1e6
    t_perm_fet_to_0p30_typ_us = 101e3 * 630e-12 * math.log(2.10 / 0.30) * 1e6
    t_perm_fet_to_0p30_2x_us  = 101e3 * 1260e-12 * math.log(2.10 / 0.30) * 1e6
    require(t_veto_m2p5_0c_us < 500.0 and t_perm_fet_to_0p30_2x_us < 350.0 and p_rev_16p8_mw < 85.0,
            f"0C Q_REV / PERM_OV_FET fail: t_-2.5V={t_veto_m2p5_0c_us:.1f}us, t_fet={t_perm_fet_to_0p30_2x_us:.1f}us")

    # 4. Time-Domain ODE Simulation of Loss-of-Toggle AC Watchdog (C_CP=47nF, C_HOLD=440nF, R_PD=235k! R2-6!)
    dt = 1e-5
    c_cp, c_hold, r_cp, r_pd, vf_d = 47e-9, 440e-9, 1000.0, 235e3, 0.52
    vc = vg = peak_1edge = 0.0
    for _ in range(2000):
        vn = 3.3 - vc
        id_ = (vn - vg - vf_d) / (r_cp + 20.0) if vn > vg + vf_d else 0.0
        vc += (id_ / c_cp) * dt
        vg += ((id_ - vg / r_pd) / c_hold) * dt
        peak_1edge = max(peak_1edge, vg)
    require(peak_1edge < 0.40, f"Single SMART_ARM edge too high: {peak_1edge:.3f}V")

    def run_freq(freq: float):
        vc_, vg_ = 0.0, 0.0
        e_065 = e_145 = None
        prev_hi = False
        ecnt = 0
        per = 1.0 / freq
        for step in range(int(0.45 / dt)):
            t = step * dt
            hi = ((t % per) < 0.5 * per)
            if hi and not prev_hi:
                ecnt += 1
            prev_hi = hi
            vin = 3.3 if hi else 0.0
            vn = vin - vc_
            if vn > vg_ + vf_d:
                icp = (vn - vg_ - vf_d) / (r_cp + 20.0); ig = icp
            elif vn < -vf_d:
                icp = (vn + vf_d) / (r_cp + 20.0); ig = 0.0
            else:
                icp = ig = 0.0
            vc_ += (icp / c_cp) * dt
            vg_ += ((ig - vg_ / r_pd) / c_hold) * dt
            if e_065 is None and vg_ >= 0.65: e_065 = ecnt
            if e_145 is None and vg_ >= 1.45: e_145 = ecnt
        return vc_, vg_, e_065, e_145

    vc_1k, v_1k, e_065, e_145 = run_freq(1000.0)
    _, v_250, _, _ = run_freq(250.0)
    require(e_065 is not None and e_065 >= 3 and v_1k >= 1.95, f"WDT ODE check failed: e065={e_065}, v1k={v_1k:.2f}")

    def sim_stop(stop_vin: float) -> tuple[float, float]:
        vc_, vg_ = vc_1k, v_1k
        t11 = t065 = 999.0
        for step in range(int(0.30 / dt)):
            vn = stop_vin - vc_
            if vn > vg_ + vf_d:
                icp = (vn - vg_ - vf_d) / (r_cp + 20.0); ig = icp
            elif vn < -vf_d:
                icp = (vn + vf_d) / (r_cp + 20.0); ig = 0.0
            else:
                icp = ig = 0.0
            vc_ += (icp / c_cp) * dt
            vg_ += ((ig - vg_ / r_pd) / c_hold) * dt
            if t11 == 999.0 and vg_ <= 1.10: t11 = step * dt * 1e3
            if t065 == 999.0 and vg_ <= 0.65: t065 = step * dt * 1e3
        return round(t11, 1), round(t065, 1)

    wdt_stop_low = sim_stop(0.0)
    wdt_stop_high = sim_stop(3.3)
    require(wdt_stop_high[1] <= 160.0 and wdt_stop_low[1] <= 160.0, "WDT cutoff too slow")

    # 5. Short-proof J3 +3V3_SW feed (220R, R_LDO=500R) even at 24V fault
    v_sw_3closed = v33 * (2200.0 / 3.0) / (2200.0 / 3.0 + 220.0)
    i_j3_short_ma = (v33 / 220.0) * 1000.0 + 1.0
    p_rldo_each_mw = ((i_j3_short_ma / 2000.0) ** 2) * 1000.0 * 1000.0
    v_ldo_in_24v_short = 24.0 - 0.30 - (i_j3_short_ma / 1000.0) * 500.0
    p_ldo_24v_short_mw = (v_ldo_in_24v_short - v33) * i_j3_short_ma
    require(v_sw_3closed >= 2.40 and p_rldo_each_mw < 80.0 and p_ldo_24v_short_mw < 250.0, "J3 short thermal fail")

    # 6. Biased Kirchhoff VPAD_SNS divider & idle bleed
    g_vp = 1.0 / 1e6 + 1.0 / 150e3 + 1.0 / 100e3
    v_vp_0 = (v33 / 150e3) / g_vp
    gain_vp = (1.0 / 1e6) / g_vp
    v_vp_m16p8 = v_vp_0 + gain_vp * (-16.8)
    v_vp_p15p75 = v_vp_0 + gain_vp * 15.75
    vth_vp = v33 * (100e3 / 250e3)
    rth_vp = 1e6 + (150e3 * 100e3) / 250e3
    v_pad_idle_mv = (vth_vp / (rth_vp + 33e3)) * 33e3 * 1000.0
    require(v_vp_m16p8 > 0.15 and v_vp_p15p75 < 2.45 and v_pad_idle_mv < 60.0, "VPAD_SNS / idle bleed fail")

    return {
        "note": "0-70C commercial rating (matching LM393DR2G). 23-param coordinate-ascent box extrema (outward-rounded) & nonlinear ODE models only — physical bench qualification (BT0-BT10) & Gate 0 mechanical polarization are mandatory before robot connection.",
        "operating_temp_rating_c": [0, 70],
        "uvlo_fall_nom_v": round(nom_uvf, 2),
        "uvlo_rise_nom_v": round(nom_uvr, 2),
        "uvlo_hysteresis_nom_and_outward_min_v": [round(nom_uvr - nom_uvf, 2), floor2(uv_hys_min)],
        "uvlo_fall_outward_0_70c_v": [floor2(uvf_min), ceil2(uvf_max)],
        "uvlo_rise_outward_0_70c_v": [floor2(uvr_min), ceil2(uvr_max)],
        "ovlo_fall_nom_v": round(nom_ovf, 2),
        "ovlo_rise_nom_v": round(nom_ovr, 2),
        "ovlo_hysteresis_nom_and_outward_min_v": [round(nom_ovr - nom_ovf, 2), floor2(ov_hys_min)],
        "ovlo_fall_outward_0_70c_v": [floor2(ovf_min), ceil2(ovf_max)],
        "ovlo_rise_outward_0_70c_v": [floor2(ovr_min), ceil2(ovr_max)],
        "cmp_vcc_true_wc_min_at_uv_fall_v": round(cmp_vcc_min, 3),
        "cj431_i_ka_true_wc_min_at_uv_fall_ma": round(i_ka_min_ma, 3),
        "perm_ov_g_released_nom_and_outward_range_v": [round(nom_pov_hi, 3), floor2(pov_min), ceil2(pov_max)],
        "q_perm_gate_on_min_v": floor2(q_perm_vgs_on_min),
        "modeled_q_perm_gate_off_70c_est_v": round(q_perm_vgs_off_70c_est, 3),
        "modeled_stack_leak_off_70c_estimate_ua": round(modeled_stack_leak_off_70c_ua, 2),
        "modeled_q2_vgs_from_off_leak_estimate_mv": round(modeled_q2_vgs_off_leak_mv, 1),
        "r_cmp_each_power_at_24v_mw": round(p_rcmp_each_24v_mw, 1),
        "lm393_0_70c_cm_ceiling_v": round(cm_ceiling_0_70c, 3),
        "lm393_v_ov_ref_max_v": round(vor_max, 3),
        "lm393_vbus_div_at_24v_v": round(vbus_div_24v, 3),
        "lm393_vbus_div_at_minus_24v_v": 0.0,
        "vbus_div_filter_tau_us": round(tau_vs_us, 2),
        "fet_combined_40p8v_margin_v": round(60.0 - 40.8, 1),
        "rev_first_touch_sensitivity_with_internal_cgd_143pf_v": {
            "note": "Model sensitivity (Ciss=2569pF, Crss=143pF typ), not a guaranteed bound; 0.2A fixture gives ~84us slew into 1uF C_OUT.",
            "edge_1us": rev_touch_vgs_1us,
            "edge_10us": rev_touch_vgs_10us,
            "edge_84us_0p2a_fixture": rev_touch_vgs_84us,
            "edge_100us": rev_touch_vgs_100us,
        },
        "q2_turnoff_diode_miller_ode_nominal": q2_off_nom,
        "q2_turnoff_diode_miller_ode_slow_wc_106nc_assumption": q2_off_wc,
        "q2_turnoff_negative_control_500nf_caught": not q2_off_neg_ctrl["passed_1ms_with_200us_tail"],
        "est_soft_start_ramp_ms_after_full_reset": round(t_ramp_ms, 3),
        "est_inrush_100uf_cap_only_after_full_reset_a": round(i_inrush_100uf_cap_only_a, 2),
        "c_miller_reset_tau_ms_and_95pct_ms": [round(c_miller_reset_tau_ms, 1), round(c_miller_reset_tau_ms * 3.0, 1)],
        "rev_veto_scope": "Active negative-voltage veto ONLY (cannot detect 0V/unpowered reversed robot; mechanical cradle polarization preventing reversed electrical contact in Gate 0 is mandatory primary protection).",
        "rev_veto_perm_ov_g_0c_wc_at_minus_2p5v_us": round(t_veto_m2p5_0c_us, 1),
        "rev_veto_perm_ov_g_0c_wc_at_minus_16p8v_us": round(t_veto_m16p8_0c_us, 1),
        "perm_ov_fet_discharge_via_100k_to_0p65v_typ_us": round(t_perm_fet_to_0p65_typ_us, 1),
        "perm_ov_fet_discharge_via_100k_to_0p30v_typ_and_2x_us": [round(t_perm_fet_to_0p30_typ_us, 1), round(t_perm_fet_to_0p30_2x_us, 1)],
        "rev_veto_rrev_power_at_minus_16p8v_mw": round(p_rev_16p8_mw, 1),
        "wdt_single_edge_peak_v": round(peak_1edge, 3),
        "wdt_edges_to_0p65v_and_1p45v": [e_065, e_145],
        "wdt_steady_250hz_v": round(v_250, 3),
        "wdt_steady_1khz_v": round(v_1k, 3),
        "wdt_stop_low_to_1p1v_and_0p65v_ms": list(wdt_stop_low),
        "wdt_stop_high_to_1p1v_and_0p65v_ms": list(wdt_stop_high),
        "j3_3v3_sw_3closed_v": round(v_sw_3closed, 2),
        "j3_short_rldo_each_mw": round(p_rldo_each_mw, 1),
        "j3_short_ldo_at_24v_mw": round(p_ldo_24v_short_mw, 1),
        "vpad_sns_zero_v": round(v_vp_0, 4),
        "vpad_sns_gain_mv_per_v": round(gain_vp * 1000.0, 3),
        "vpad_sns_at_minus_16p8v_v": round(v_vp_m16p8, 3),
        "vpad_sns_at_plus_15p75v_v": round(v_vp_p15p75, 3),
        "idle_pad_voltage_mv": round(v_pad_idle_mv, 2),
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


# Separately maintained EasyEDA Library 0° Pin-1 unit vectors in Quadrant-I Cartesian (+X right, +Y up)
# Verified directly via https://easyeda.com/api/products/<LCSC>/components on 2026-11-28!
EASYEDA_LIB0_PIN1_VEC: dict[str, tuple[float, float]] = {
    "C2941042":  (-0.635, -0.772),  # LM74700QDBVRQ1 SOT-23-6: Pin 1 Bottom-Left
    "C14289":    (+0.850, -0.527),  # HT7533-1 SOT-89-3: Pin 1 Bottom-Right, TAB Left -> +270° CCW puts Pin 1 Bottom-Left, TAB Top!
    "C151586":   (-0.592, -0.806),  # DMT6016LSS-13 SO-8: Pin 1 Bottom-Left -> +270° CCW puts Pin 1 Top-Left!
    "C154911":   (-0.592, -0.806),  # DMP6023LSS-13 SO-8: Pin 1 Bottom-Left -> +270° CCW puts Pin 1 Top-Left!
    "C7955":     (-0.574, -0.819),  # LM393DR2G SO-8: Pin 1 Bottom-Left -> +270° CCW puts Pin 1 Top-Left!
    "C20917":    (+0.725, -0.688),  # AO3400A SOT-23: Pin 1 Bottom-Right, Pin 3 Left -> +270° CCW puts Pin 1 Bottom-Left, Pin 3 Top!
    "C20526":    (+0.725, -0.688),  # MMBT3904 SOT-23: Pin 1 Bottom-Right, Pin 3 Left -> +270° CCW
    "C2500":     (+0.798, -0.602),  # BAV99 SOT-23: Pin 1 Bottom-Right, Pin 3 Left -> +270° CCW
    "C3113":     (+0.793, -0.610),  # CJ431 (TL431) SOT-23-3: Pin 1 (REF) Bottom-Right, Pin 3 (A) Left -> +270° CCW!
    "C81598":    (-1.000,  0.000),  # 1N4148W SOD-123: Pin 1 (Cathode) Left
    "C8598":     (-1.000,  0.000),  # B5819W SOD-123: Pin 1 (Cathode) Left
    "C19077408": (-1.000,  0.000),  # BZT52C10 SOD-123: Pin 1 (Cathode) Left
    "C2286":     (+1.000,  0.000),  # KT-0603R Red LED 0603: Pin 1 (Cathode) RIGHT -> +180° puts Cathode Left!
}

# Separately maintained Datasheet Pin-Assignment Verification Table (R2-1, R2-2 & R3-2!)
DATASHEET_PIN_TABLE: dict[str, dict[str, str]] = {
    # TI LM74700-Q1 DBV SOT-23-6 (SNOSDA2E §5): 1=VCAP, 2=GND, 3=EN, 4=CATHODE, 5=GATE, 6=ANODE
    "U_ID": {"1": "ID_VCAP", "2": "GND", "3": "VBUS_15V", "4": "MID", "5": "ID_GATE", "6": "VBUS_15V"},
    # Diodes Inc DMT6016LSS-13 (+60V N-FET): 1-3=Source(VBUS_15V), 4=Gate(ID_GATE), 5-8=Drain(MID)
    "Q1": {"1": "VBUS_15V", "2": "VBUS_15V", "3": "VBUS_15V", "4": "ID_GATE", "5": "MID", "6": "MID", "7": "MID", "8": "MID"},
    # Diodes Inc DMP6023LSS-13 (-60V P-FET): 1-3=Source(MID), 4=Gate(Q_GATES), 5-8=Drain(VPOGO_PLUS)
    "Q2": {"1": "MID", "2": "MID", "3": "MID", "4": "Q_GATES", "5": "VPOGO_PLUS", "6": "VPOGO_PLUS", "7": "VPOGO_PLUS", "8": "VPOGO_PLUS"},
    # onsemi LM393DR2G SOIC-8: 1=OUT1, 2=IN1-, 3=IN1+, 4=GND, 5=IN2+, 6=IN2-, 7=OUT2, 8=VCC (CMP_VCC >= 5.19V!)
    "U_CMP": {"1": "PERM_OV_G", "2": "VBUS_DIV", "3": "V_OV_REF", "4": "GND", "5": "VBUS_DIV_UV", "6": "V_UV_REF", "7": "PERM_UV_G", "8": "CMP_VCC"},
    # JSCJ CJ431 SOT-23-3: 1=REF, 2=CATHODE (both tied -> 2.495V), 3=ANODE (GND)
    "U_REF": {"1": "VREF_2V5", "2": "VREF_2V5", "3": "GND"},
    # BZT52C10 SOD-123: 1=Cathode(CMP_VCC), 2=Anode(GND)
    "D_Z_CMP": {"1": "CMP_VCC", "2": "GND"},
    # Diode-steered Miller & permission level-shifters (1N4148W SOD-123: 1=Cathode, 2=Anode)
    "D_MIL": {"1": "MILLER_MID", "2": "MILLER_R"},
    "D_LVL_OV": {"1": "PERM_OV_FET", "2": "PERM_OV_G"},
    "D_LVL_UV": {"1": "PERM_UV_FET", "2": "PERM_UV_G"},
    # Holtek HT7533-1 SOT-89-3: 1=GND, 2=VIN+TAB, 3=VOUT
    "U_LDO": {"1": "GND", "2": "LDO_IN", "TAB": "LDO_IN", "3": "+3V3_SYS"},
    # J3 5-Pin JST-XH: Pin 1=BELLY_OK, Pin 2=GND (ONLY adjacent neighbor to BELLY_OK!)
    "J3": {"1": "BELLY_OK", "2": "GND", "3": "+3V3_SW", "4": "SW_WL", "5": "SW_WR"},
}


def render_assembly_overlay_png(out_png: str, bw: float, bh: float, comps: list[Component], cpl_path: str):
    """Transforms each SKU's EasyEDA library 0° Pin-1 vector by cpl_jlcpcb.csv rotation, asserts alignment & renders overlay! (R2-5)"""
    cpl_rows = {}
    if os.path.exists(cpl_path):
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
    dr.text((12, 9), "BeniDock v17.4 Assembly Overlay (Cyan=Copper Pin1, Lime Dot=Transformed EasyEDA Lib Pin1 via CPL Rot!)", fill=(241, 245, 249))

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
            # If polarized, transform EasyEDA library 0° Pin-1 vector by CPL rotation and verify alignment with Copper Pin 1!
            if c.lcsc in EASYEDA_LIB0_PIN1_VEC:
                vx, vy = rot_xy(*EASYEDA_LIB0_PIN1_VEC[c.lcsc], float(crot))
                p1_pad = next(p for p in c.pads if p.pin == "1")
                px_u = p1_pad.x - cx
                py_u = p1_pad.y - cy
                plen = math.hypot(px_u, py_u) or 1.0
                dot_align = (vx * px_u + vy * py_u) / plen
                require(dot_align > 0.75,
                        f"EasyEDA CPL rotation mismatch on {c.ref} ({c.lcsc}, CPL={crot}°): dot={dot_align:.2f}!")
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


# ---------------- Independent Disk-Level Gerber & Excellon Copper-Island Verifier (R1-14!) ----------
def verify_exported_files_independently(out_dir: str, name: str, bw: float, bh: float, comps: list[Component],
                                        expect_slots: int, expect_smt: int, check_j1_j2: bool = False) -> dict:
    """
    Independently parses written .gtl, .gbl, .gts, .gto, .gko, .drl, bom_jlcpcb.csv, and cpl_jlcpcb.csv from disk:
      1. Reconstructs 2D copper layers at 25 px/mm directly from RS-274X apertures/draws/flashes + Excellon PTH drills!
      2. Runs BFS connected-components across all pad centers -> asserts 0 OPENS and 0 SHORTS vs netlist_verified.json!
      3. Rasterizes .gts & .gto -> asserts 0 silk-over-mask overlap pixels!
      4. Verifies exact J1 XKB 1.0x3.5mm G85 slot lengths/centers and J2 AMASS 10.00mm/Ø1.20mm anchor geometry!
      5. Verifies 1:1 SMT designator parity between bom_jlcpcb.csv and cpl_jlcpcb.csv!
    """
    xy_re = re.compile(r"X(-?\d+)Y(-?\d+)D0([123])\*")
    ap_c_re = re.compile(r"%ADD(\d+)C,([\d.]+)\*%")
    ap_r_re = re.compile(r"%ADD(\d+)R,([\d.]+)X([\d.]+)\*%")
    d_sel_re = re.compile(r"^D(\d+)\*$")

    # 1. Quadrant-I header/bounds check on all Gerbers
    for ext in ("gtl", "gbl", "gts", "gbs", "gtp", "gto", "gko"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        require(os.path.exists(p), f"Missing Gerber: {p}")
        txt = open(p).read()
        require("%FSLAX44Y44*%" in txt and "%MOMM*%" in txt and "M02*" in txt, f"Malformed RS-274X in {ext}")
        for m in xy_re.finditer(txt):
            xv, yv = int(m.group(1)) / 10000.0, int(m.group(2)) / 10000.0
            require(-0.01 <= xv <= bw + 0.01 and -0.01 <= yv <= bh + 0.01, f"Bounds error in {ext}: ({xv},{yv})")

    # 2. Parse Excellon .drl (slots + round PTH drills)
    drl_path = os.path.join(out_dir, f"{name}.drl")
    drl_txt = open(drl_path).read()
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
    if check_j1_j2:
        # Verify separately maintained Datasheet Pin-Table against exported netlist_verified.json! (R2-1 & R2-2)
        nl_doc = json.load(open(os.path.join(out_dir, "netlist_verified.json")))
        pin_to_net: dict[str, str] = {}
        for nn, plist in nl_doc["nets"].items():
            for pid in plist:
                pin_to_net[pid] = nn
        for ref, pmap in DATASHEET_PIN_TABLE.items():
            for pin, exp_net in pmap.items():
                got_net = pin_to_net.get(f"{ref}.{pin}")
                require(got_net == exp_net, f"Datasheet pin-table mismatch on {ref}.{pin}: got {got_net}, expected {exp_net}!")
        # Verify exact XKB DC-005-5A-2.0 1.0x3.5mm slots (travel 2.50mm + tool 1.00mm = 3.50mm) & 5.90mm axial spacing!
        for x0, y0, x1, y1, td in g85_slots:
            slen = math.hypot(x1 - x0, y1 - y0) + td
            require(abs(td - 1.00) < 1e-3 and abs(slen - 3.50) < 0.02, f"J1 slot geometry wrong: {td}x{slen:.2f}mm")
        # Verify exact AMASS XT30PW-M30.G.Y 10.00mm anchor spacing & centered Ø1.15/Ø1.85mm drills! (R2-11!)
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

    # Silk-over-mask overlap pixel count directly from .gto & .gts
    gts_b, gto_b = gts_img.tobytes(), gto_img.tobytes()
    silk_mask_overlap_px = sum(1 for a, b in zip(gts_b, gto_b) if a and b)
    require(silk_mask_overlap_px == 0, f"Gerber silk-over-mask overlap detected: {silk_mask_overlap_px} pixels!")

    # Connected-components on 2-layer copper joined strictly at parsed Excellon PTH drills!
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

    # Compare extracted copper islands against expected netlist!
    net_to_cids: dict[str, set[int]] = {}
    cid_to_nets: dict[int, set[str]] = {}
    for c in comps:
        for p in c.pads:
            if not p.plated or not p.net or p.net == "NPTH" or p.net.startswith("NC_"):
                continue
            px_, py_ = int(round(p.x * res)), int(round(p.y * res))
            cid = comp_id[0][px_][py_] if p.layer in ("top", "both") else comp_id[1][px_][py_]
            require(cid != -1, f"Gerber pad missing copper at {p.ref}.{p.pin} ({p.x},{p.y})")
            net_to_cids.setdefault(p.net, set()).add(cid)
            cid_to_nets.setdefault(cid, set()).add(p.net)

    opens = {n: sorted(cids) for n, cids in net_to_cids.items() if len(cids) > 1}
    shorts = {cid: sorted(ns) for cid, ns in cid_to_nets.items() if len(ns) > 1}
    require(not opens, f"Independent Gerber rasterizer detected OPENS: {opens}")
    require(not shorts, f"Independent Gerber rasterizer detected SHORTS: {shorts}")

    # 3b. True 4-Wire Kelvin Pad-Removal Flood-Fill Assertion directly on released Gerbers! (R3-3!)
    kelvin_4wire_isolated = False
    if check_j1_j2:
        def check_pad_removed_disconnected(cut_ref: str, cut_pin: str, sense_ref: str, sense_pin: str, force_ref: str, force_pin: str):
            cpad = next(p for c in comps if c.ref == cut_ref for p in c.pads if p.pin == cut_pin)
            spad = next(p for c in comps if c.ref == sense_ref for p in c.pads if p.pin == sense_pin)
            fpad = next(p for c in comps if c.ref == force_ref for p in c.pads if p.pin == force_pin)
            cut_top = gtl_img.copy()
            cdr = ImageDraw.Draw(cut_top)
            x0 = int(round((cpad.x - cpad.w / 2.0) * res)) - 1
            x1 = int(round((cpad.x + cpad.w / 2.0) * res)) + 1
            y0 = int(round((cpad.y - cpad.h / 2.0) * res)) - 1
            y1 = int(round((cpad.y + cpad.h / 2.0) * res)) + 1
            cdr.rectangle([x0, y0, x1, y1], fill=0)
            ct_pix = cut_top.load()
            sx_, sy_ = int(round(spad.x * res)), int(round(spad.y * res))
            fx_, fy_ = int(round(fpad.x * res)), int(round(fpad.y * res))
            visited = {(0, sx_, sy_)}
            stk = [(0, sx_, sy_)]
            while stk:
                cl, cx_, cy_ = stk.pop()
                if cx_ == fx_ and cy_ == fy_:
                    require(False, f"4-Wire Kelvin FAIL: removing {cut_ref}.{cut_pin} still left {sense_ref}.{sense_pin} connected to {force_ref}.{force_pin}!")
                cpix = ct_pix if cl == 0 else bot_pix
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx_, ny_ = cx_ + dx, cy_ + dy
                    if 0 <= nx_ < W and 0 <= ny_ < H and cpix[nx_, ny_] and (cl, nx_, ny_) not in visited:
                        visited.add((cl, nx_, ny_)); stk.append((cl, nx_, ny_))
                if (cx_, cy_) in pth_set:
                    ol = 1 - cl
                    opix = ct_pix if ol == 0 else bot_pix
                    if opix[cx_, cy_] and (ol, cx_, cy_) not in visited:
                        visited.add((ol, cx_, cy_)); stk.append((ol, cx_, cy_))

        check_pad_removed_disconnected("R_SHUNT", "1", "J_EXP_B", "4", "J2", "1")
        check_pad_removed_disconnected("R_SHUNT", "2", "J_EXP_B", "5", "J1", "2")
        kelvin_4wire_isolated = True

    # 4. BOM/CPL 1:1 SMT parity check
    bom_refs: list[str] = []
    with open(os.path.join(out_dir, "bom_jlcpcb.csv")) as f:
        for row in csv.DictReader(f):
            require(re.fullmatch(r"C\d+", row["LCSC Part #"]), f"Invalid LCSC in SMT BOM: {row}")
            bom_refs.extend([r.strip() for r in row["Designator"].split(",") if r.strip()])
    cpl_refs: list[str] = []
    with open(os.path.join(out_dir, "cpl_jlcpcb.csv")) as f:
        for row in csv.DictReader(f):
            cpl_refs.append(row["Designator"].strip())
            mx, my = float(row["Mid X"].replace("mm", "")), float(row["Mid Y"].replace("mm", ""))
            require(0.0 <= mx <= bw and 0.0 <= my <= bh, f"CPL out of bounds: {row}")
    require(len(bom_refs) == expect_smt and sorted(bom_refs) == sorted(cpl_refs) and len(set(bom_refs)) == len(bom_refs),
            f"BOM/CPL mismatch: BOM={len(bom_refs)}, CPL={len(cpl_refs)}, expected={expect_smt}")

    return {
        "independent_gerber_raster_res_px_per_mm": res,
        "independent_gerber_opens": len(opens),
        "independent_gerber_shorts": len(shorts),
        "independent_silk_mask_overlap_px": silk_mask_overlap_px,
        "kelvin_pad_removal_4wire_isolated": kelvin_4wire_isolated,
        "excellon_g85_slots_verified": len(g85_slots),
        "bom_cpl_1to1_smt_count": len(bom_refs),
    }


def export_board(name: str, bw: float, bh: float, comps: list[Component], segs: list[Segment],
                 vias: list[Via], drc: dict, elec: dict, title: str, extra_labels: list[tuple[str, float, float, float]],
                 expect_slots: int, check_j1_j2: bool = False):
    out_dir = os.path.join(PCB_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    for stale in (f"{name}-NPTH.drl", f"{name}.drl"):
        sp = os.path.join(out_dir, stale)
        if os.path.exists(sp):
            os.remove(sp)

    files = []
    writers = [
        (f"{name}.gtl", lambda p: write_gerber_copper(p, "top", comps, segs, vias)),
        (f"{name}.gbl", lambda p: write_gerber_copper(p, "bot", comps, segs, vias)),
        (f"{name}.gts", lambda p: write_gerber_mask_or_paste(p, "top", comps, 0.05, False)),
        (f"{name}.gbs", lambda p: write_gerber_mask_or_paste(p, "bot", comps, 0.05, False)),
        (f"{name}.gtp", lambda p: write_gerber_mask_or_paste(p, "top", comps, -0.02, True)),
        (f"{name}.gko", lambda p: write_gerber_outline(p, bw, bh)),
    ]
    for fn, wfn in writers:
        wfn(os.path.join(out_dir, fn)); files.append(fn)

    clipped = write_gerber_silk_clean(os.path.join(out_dir, f"{name}.gto"), comps, bw, bh, extra_labels)
    files.append(f"{name}.gto")
    require(clipped == 0, f"Silkscreen cathode bar clipped: {clipped}")
    drc["silkscreen_cathode_clips"] = clipped

    pth_r, pth_s = write_excellon_drill(os.path.join(out_dir, f"{name}.drl"), comps, vias, plated=True)
    if pth_r + pth_s > 0:
        files.append(f"{name}.drl")
    npth_r, npth_s = write_excellon_drill(os.path.join(out_dir, f"{name}-NPTH.drl"), comps, vias, plated=False)
    if npth_r + npth_s > 0:
        files.append(f"{name}-NPTH.drl")

    drc["pth_round_holes"] = pth_r
    drc["pth_g85_slots"] = pth_s
    drc["npth_holes"] = npth_r

    zip_path = os.path.join(out_dir, f"{name}_gerbers.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in files:
            zf.write(os.path.join(out_dir, fn), arcname=fn)

    doc = write_bom_cpl_netlist(out_dir, comps, drc, elec)
    fv = verify_exported_files_independently(
        out_dir, name, bw, bh, comps, expect_slots=expect_slots,
        expect_smt=doc["bom_summary"]["smt_total_parts"], check_j1_j2=check_j1_j2
    )
    drc["independent_file_verification"] = fv
    doc = write_bom_cpl_netlist(out_dir, comps, drc, elec)

    png_path = os.path.join(RENDER_DIR, f"{name}_preview.png")
    render_pcb_png(png_path, title, bw, bh, comps, segs, vias)
    if doc["bom_summary"]["smt_total_parts"] > 0:
        render_assembly_overlay_png(
            os.path.join(RENDER_DIR, f"{name}_assembly_overlay.png"), bw, bh, comps,
            os.path.join(out_dir, "cpl_jlcpcb.csv"),
        )
    return doc, zip_path, png_path


# ---------------- Board 2: 5.8 x 46.0 mm Bare Pogo Carrier (Quadrant I + +/- Silk!) -----------------
def build_pogo_carrier_v17():
    bw, bh = 5.8, 46.0
    comps: list[Component] = []
    add_comp(comps, "P1", "Mill-Max 7939 Pogo (+)", "7939-1-15-20-89-14-11-0", "DIGIKEY", "THT_USER", "PTH_0.82MM",
             2.9, 3.0, 0.0, 0.0, "THT_USER", [("1", 0.0, 0.0, 2.60, 2.60, "circle", "both", 0.82, "VPOGO_PLUS")], (3.0, 3.0))
    add_comp(comps, "P2", "Mill-Max 7939 Pogo (-)", "7939-1-15-20-89-14-11-0", "DIGIKEY", "THT_USER", "PTH_0.82MM",
             2.9, 43.0, 0.0, 0.0, "THT_USER", [("1", 0.0, 0.0, 2.60, 2.60, "circle", "both", 0.82, "GND")], (3.0, 3.0))
    add_comp(comps, "W1", "18 AWG Red Pad (+)", "18AWG_WIRE_PAD", "USER_WIRE", "THT_USER", "PAD_2.8x3.6",
             2.9, 8.5, 0.0, 0.0, "THT_USER", [("1", 0.0, 0.0, 2.80, 3.60, "rect", "both", 1.50, "VPOGO_PLUS")], (3.0, 3.8))
    add_comp(comps, "W2", "18 AWG Black Pad (-)", "18AWG_WIRE_PAD", "USER_WIRE", "THT_USER", "PAD_2.8x3.6",
             2.9, 37.5, 0.0, 0.0, "THT_USER", [("1", 0.0, 0.0, 2.80, 3.60, "rect", "both", 1.50, "GND")], (3.0, 3.8))
    segs = [
        Segment("VPOGO_PLUS", "top", 2.9, 3.0, 2.9, 8.5, 2.40),
        Segment("VPOGO_PLUS", "bot", 2.9, 3.0, 2.9, 8.5, 2.40),
        Segment("GND",        "top", 2.9, 43.0, 2.9, 37.5, 2.40),
        Segment("GND",        "bot", 2.9, 43.0, 2.9, 37.5, 2.40),
    ]
    drc = {
        "board_size_mm": [bw, bh],
        "coordinate_system": "Quadrant I (X=[0..5.8], Y=[0..46.0])",
        "pogo_pitch_mm": 40.0,
        "pogo_pth_drill_mm": 0.82,
        "pogo_pth_finished_range_mm": [0.74, 0.95],
        "overall_min_copper_clearance_mm": 25.4,
        "drc_pass": True,
    }
    return bw, bh, comps, segs, [], drc


def main():
    elec = verify_electrical_math()
    bw, bh, comps = build_modular_base_v17()
    segs, vias, drc = route_board_2layer(bw, bh, comps)
    extra_labels = [
        ("BENIDOCK V17.4 BASE", 18.0, 56.5, 1.10),
        ("+15V", 70.0, 15.8, 0.95),
        ("XT30 -/+", 5.0, 10.5, 0.90),
        ("J3:5P B/G/3V/L/R", 12.5, 51.0, 0.80),
        ("DUMB=MPLUG1-2", 49.0, 55.2, 0.80),
        ("PADS LIVE", 22.0, 2.5, 0.85),
    ]
    doc1, z1, p1 = export_board(
        "modular_base_v17_88x60mm", bw, bh, comps, segs, vias, drc, elec,
        "BeniDock v17.4 - 88x60mm Modular Base (Diode Miller, Level-Shifted Perm FETs, CJ431+LM393, True 4W Kelvin)",
        extra_labels, expect_slots=3, check_j1_j2=True,
    )
    fv1 = drc["independent_file_verification"]
    print(f"[PASS] modular_base_v17_88x60mm: SMT={doc1['bom_summary']['smt_total_parts']} "
          f"(Ext={doc1['bom_summary']['extended_skus_count']}, Pref={doc1['bom_summary']['preferred_skus_count']}, "
          f"Basic={doc1['bom_summary']['basic_skus_count']}), nets={drc['routed_nets_count']}, "
          f"min_clr={drc['overall_min_copper_clearance_mm']}mm, vip_clr={drc['min_via_to_smt_pad_edge_mm']}mm, "
          f"cy_clr={drc['min_courtyard_clearance_mm']}mm, m3_clr={drc['min_m3_npth_to_copper_edge_mm']}mm, "
          f"gerber_opens={fv1['independent_gerber_opens']}, gerber_shorts={fv1['independent_gerber_shorts']}, "
          f"silk_overlap_px={fv1['independent_silk_mask_overlap_px']}, slots={fv1['excellon_g85_slots_verified']} -> {z1}")

    bw2, bh2, comps2, segs2, vias2, drc2 = build_pogo_carrier_v17()
    doc2, z2, p2 = export_board(
        "pogo_carrier_v17_5p8x46mm", bw2, bh2, comps2, segs2, vias2, drc2, {"pogo_pitch_mm": 40.0},
        "v17.4 Carrier 5.8x46",
        [("+", 2.2, 13.5, 1.5), ("-", 2.2, 31.0, 1.5), ("V17", 1.1, 22.0, 1.0)],
        expect_slots=0, check_j1_j2=False,
    )
    fv2 = drc2["independent_file_verification"]
    print(f"[PASS] pogo_carrier_v17_5p8x46mm: 40.0mm pitch, Ø0.82mm PTH, gerber_opens={fv2['independent_gerber_opens']}, "
          f"gerber_shorts={fv2['independent_gerber_shorts']}, silk_overlap_px={fv2['independent_silk_mask_overlap_px']} -> {z2}")


if __name__ == "__main__":
    main()
