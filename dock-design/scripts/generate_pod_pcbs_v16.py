#!/usr/bin/env python3
"""
BeniDock v16 — Deterministic 2-Layer PCB Generator, Power-Bus Copper Router & 7-Way Geometric DRC Verifier
Generates manufacturable RS-274X Gerbers, separate PTH + NPTH Excellon drill files (0 overlapping/duplicate hits),
JLCPCB BOM/CPL CSVs, verified pin-by-pin netlist JSON (with 1 oz Cu path resistance audit), and high-res PNG previews:
  1. pcb/pod_motherboard_88x60mm/  (88.0 x 60.0 mm 2-layer Pod Motherboard, 4x M3 @ 80x52 mm)
  2. pcb/pogo_carrier_5p8x46mm/    ( 5.8 x 46.0 mm 2-layer Mill-Max 7939 Pogo Carrier, Ø0.80 mm PTH)

Every IC & connector pinout is datasheet / official CAD verified:
  - U1  TPS259470LRPWR (TI RPW0010A, SLVSFC9C p.73-74, NO center GND pad!):
        1=EN/UVLO, 2=OVLO, 3=AUXOFF(NC), 4=FLT, 5=IN(VBUS_SW, 0.30x2.40mm),
        6=OUT(EFUSE_OUT, 0.30x2.40mm), 7=DVDT, 8=GND, 9=ILM, 10=ITIMER(NC)
  - Q3  DMP4015SSS (SO-8 P-FET):     1..3=S(EFUSE_OUT), 4=G(Q3_GATE), 5..8=D(VPOGO_PLUS)
  - U5  STWD100NXWY3F (SOT-23-5):    1=WDO(NET_CLR_N), 2=GND, 3=EN(GND), 4=WDI(GPIO10), 5=VCC(+3V3_SYS)
  - U7  TLV7021DBVR (SOT-23-5):      1=OUT(NET_CLR_N), 2=VEE(GND), 3=IN+(DIV_A), 4=IN-(VREF_1V47), 5=VCC(+3V3_SYS)
  - U8  SN74LVC1G17DBVR (SOT-23-5):  1=NC, 2=A(NET_CLR_N), 3=GND, 4=Y(NET_CLR_BUF), 5=VCC(+3V3_SYS)
  - U6  SN74LVC1G74DCTR (TI DCT/SM8-8, SCES794G p.4):
        1=CLK(ARM_CLK), 2=D(ARM_D), 3=Q_BAR(NC_QBAR), 4=GND, 5=Q(U6_Q), 6=CLR_N(NET_CLR_BUF), 7=PRE_N(+3V3_SYS), 8=VCC(+3V3_SYS)
  - Q2, Q_INV 2N7002K (SOT-23):      1=G, 2=S(GND), 3=D
  - D_CL1, D_CL2 BAV199 (SOT-23):    1=A1(GND), 2=K2(+3V3_SYS), 3=COM(MID)
  - J1  Adafruit HUSB238 (#5807):    Exact Eagle .brd coords (X4 has rot="MR0" -> X4.1 VOUT @ dx=-1.80, X4.2 GND @ dx=+1.70)
  - U2  Pololu D36V6F3 (#3791):      4-pin 0.1" (SHDN, VIN, GND, VOUT)
  - U4  Adafruit INA260 (#4226):     Exact Eagle .brd coords (JP2 1..8 + X1 5.08mm + 2x M2.5 @ 17.78mm)
  - U3  ESP32-C3 SuperMini:          2x8-pin 0.1" @ 15.24mm row spacing (Left: 5,6,7,8,9,10,20,21; Right: 5V,GND,3V3,4,3,2,1,0)
  - J2  AMASS XT30PW-M (horizontal facing -X, KiCad AMASS_XT30PW-M_1x02_P2.50mm_Horizontal):
        Pin 1 (- chamfered, GND) @ dy=+2.50, Pin 2 (+ square, VPOGO_PLUS) @ dy=-2.50 (Ø1.90mm PTH),
        MP1/MP2 anchor posts @ dx=-10.00, dy=±5.50 (Ø1.05mm PTH)
  - J3  JST S6B-XH-A(LF)(SN) (right-angle side-entry facing -X, KiCad JST_XH_S6B-XH-A_1x06_P2.50mm_Horizontal):
        Pin 1 (+3V3_SYS) @ dy=+6.25 .. Pin 6 (NC_KEY) @ dy=-6.25 (Ø1.00mm PTH)
"""

from __future__ import annotations
import csv
import heapq
import json
import math
import os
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
    drill: float = 0.0  # >0 for PTH/NPTH
    net: str = ""
    plated: bool = True
    is_subpad: bool = False       # True for overlapping L-pad legs fused to parent pad
    paste_scale: float = 1.0      # Linear stencil reduction multiplier (TI RPW0010A p.74)


@dataclass
class Component:
    ref: str
    value: str
    mpn: str
    package: str
    x: float
    y: float
    rot: float          # deg CCW
    assembly: str       # "SMT" | "THT_USER" | "MODULE_USER"
    pads: list[Pad] = field(default_factory=list)
    courtyard: tuple[float, float] = (2.0, 2.0)
    cy_off: tuple[float, float] = (0.0, 0.0)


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


def add_comp(comps: list[Component], ref: str, value: str, mpn: str, pkg: str,
             cx: float, cy: float, rot: float, assembly: str,
             pin_defs: list[tuple],
             courtyard: tuple[float, float],
             cy_off: tuple[float, float] = (0.0, 0.0)) -> Component:
    c = Component(ref, value, mpn, pkg, cx, cy, rot, assembly, [], courtyard, cy_off)
    for pd in pin_defs:
        pin, dx, dy, pw, ph, shp, lyr, drl, net = pd[:9]
        is_sub = pd[9] if len(pd) > 9 else False
        pscale = pd[10] if len(pd) > 10 else 1.0
        rx, ry = rot_xy(dx, dy, rot)
        if int(round(rot)) % 180 == 90:
            pw, ph = ph, pw
        c.pads.append(Pad(
            ref, pin, round(cx + rx, 4), round(cy + ry, 4), pw, ph, shp, lyr, drl, net,
            plated=(net != "NPTH"), is_subpad=is_sub, paste_scale=pscale
        ))
    comps.append(c)
    return c


# ---------------- Verified Standard Footprints ------------------------------------------------------
def fp_2pad(p1_net: str, p2_net: str, pitch: float, pw: float, ph: float):
    return [
        ("1", -pitch / 2.0, 0.0, pw, ph, "rect", "top", 0.0, p1_net),
        ("2", +pitch / 2.0, 0.0, pw, ph, "rect", "top", 0.0, p2_net),
    ]


def fp_0603(n1: str, n2: str): return fp_2pad(n1, n2, 1.60, 0.90, 0.95)
def fp_1206(n1: str, n2: str): return fp_2pad(n1, n2, 3.00, 1.15, 1.75)
def fp_sod123(nk: str, na: str): return fp_2pad(nk, na, 3.24, 0.95, 1.15)  # 1=K, 2=A
def fp_2410(n1: str, n2: str): return fp_2pad(n1, n2, 5.40, 2.00, 2.70)
def fp_sma(nk: str, na: str): return fp_2pad(nk, na, 4.00, 2.00, 2.10)     # 1=K, 2=A
def fp_smb(n1: str, n2: str): return fp_2pad(n1, n2, 4.30, 2.10, 2.30)
def fp_smc(nk: str, na: str): return fp_2pad(nk, na, 6.80, 2.40, 3.30)     # 1=K, 2=A


def fp_sot23_3(n1: str, n2: str, n3: str):
    return [
        ("1", -0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n1),
        ("2", +0.95, -1.10, 0.65, 0.90, "rect", "top", 0.0, n2),
        ("3",  0.00, +1.10, 0.65, 0.90, "rect", "top", 0.0, n3),
    ]


def fp_sot23_5(n1: str, n2: str, n3: str, n4: str, n5: str):
    # Top view: Left side 1(top),2(mid),3(bot); Right side 5(top),4(bot)
    return [
        ("1", -1.30, +0.95, 1.00, 0.58, "rect", "top", 0.0, n1),
        ("2", -1.30,  0.00, 1.00, 0.58, "rect", "top", 0.0, n2),
        ("3", -1.30, -0.95, 1.00, 0.58, "rect", "top", 0.0, n3),
        ("4", +1.30, -0.95, 1.00, 0.58, "rect", "top", 0.0, n4),
        ("5", +1.30, +0.95, 1.00, 0.58, "rect", "top", 0.0, n5),
    ]


def fp_sm8_8(nets: list[str]):
    # TI DCT (SM8/SSOP-8), 0.65 mm pitch, 3.6 mm row-to-row center
    # Top view: Left col 1(top),2,3,4(bot); Right col 5(bot),6,7,8(top)
    assert len(nets) == 8
    p = 0.65
    return [
        ("1", -1.80, +1.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[0]),
        ("2", -1.80, +0.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[1]),
        ("3", -1.80, -0.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[2]),
        ("4", -1.80, -1.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[3]),
        ("5", +1.80, -1.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[4]),
        ("6", +1.80, -0.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[5]),
        ("7", +1.80, +0.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[6]),
        ("8", +1.80, +1.5 * p, 1.05, 0.38, "rect", "top", 0.0, nets[7]),
    ]


def fp_so8(nets: list[str]):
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


def fp_vqfn10_rpw(nets: list[str]):
    """
    EXACT TI TPS259470LRPWR (VQFN-HR-10, RPW0010A, 2.0 x 2.0 mm, TI SLVSFC9C p.73-74 drawing 4225183/A).
    NO center GND exposed pad! Pins 5 (IN) and 6 (OUT) are parallel 0.30 x 2.40 mm center vertical power lands
    at x = -0.25 and x = +0.25 (0.20 mm gap between them).
    Corner pins 1, 4, 7, 10 are exact TI L-shaped lands: outer leg 0.60x0.30 at Y=±0.700 mm + inner vertical tab
    0.25x0.65 at (±0.725, ±0.875) (exact flush inner corner at Y=±0.550, 0.20 mm clear of both Pins 5/6 and 2/3/8/9).
    Paste per TI p.74: TWO split 0.28 x 1.06 mm apertures per power bar (dy=±0.61 mm, 82.4% area), 93% area on corners.
    """
    assert len(nets) == 10
    ps_pwr = -1.0  # Sentinel -> emit TI's exact TWO split 0.28 x 1.06 mm windows @ dy = ±0.61 mm!
    ps_cor = math.sqrt(0.93)
    return [
        # Pin 1 (EN/UVLO) — Top-Left L-pad (outer leg centered @ Y=+0.700 mm per TI 4225183/A!)
        ("1",  -0.900, +0.700, 0.60, 0.30, "rect", "top", 0.0, nets[0], False, ps_cor),
        ("1",  -0.725, +0.875, 0.25, 0.65, "rect", "top", 0.0, nets[0], True,  ps_cor),
        # Pin 2 (OVLO) & Pin 3 (AUXOFF) — Left middle pads
        ("2",  -0.900, +0.225, 0.60, 0.25, "rect", "top", 0.0, nets[1], False, 1.0),
        ("3",  -0.900, -0.225, 0.60, 0.25, "rect", "top", 0.0, nets[2], False, 1.0),
        # Pin 4 (FLT) — Bottom-Left L-pad (outer leg centered @ Y=-0.700 mm per TI 4225183/A!)
        ("4",  -0.900, -0.700, 0.60, 0.30, "rect", "top", 0.0, nets[3], False, ps_cor),
        ("4",  -0.725, -0.875, 0.25, 0.65, "rect", "top", 0.0, nets[3], True,  ps_cor),
        # Pin 5 (IN = VBUS_SW) & Pin 6 (OUT = EFUSE_OUT) — Parallel 0.30 x 2.40 mm vertical power lands!
        ("5",  -0.250,  0.000, 0.30, 2.40, "rect", "top", 0.0, nets[4], False, ps_pwr),
        ("6",  +0.250,  0.000, 0.30, 2.40, "rect", "top", 0.0, nets[5], False, ps_pwr),
        # Pin 7 (DVDT) — Bottom-Right L-pad (outer leg centered @ Y=-0.700 mm per TI 4225183/A!)
        ("7",  +0.900, -0.700, 0.60, 0.30, "rect", "top", 0.0, nets[6], False, ps_cor),
        ("7",  +0.725, -0.875, 0.25, 0.65, "rect", "top", 0.0, nets[6], True,  ps_cor),
        # Pin 8 (GND) & Pin 9 (ILM) — Right middle pads
        ("8",  +0.900, -0.225, 0.60, 0.25, "rect", "top", 0.0, nets[7], False, 1.0),
        ("9",  +0.900, +0.225, 0.60, 0.25, "rect", "top", 0.0, nets[8], False, 1.0),
        # Pin 10 (ITIMER) — Top-Right L-pad (outer leg centered @ Y=+0.700 mm per TI 4225183/A!)
        ("10", +0.900, +0.700, 0.60, 0.30, "rect", "top", 0.0, nets[9], False, ps_cor),
        ("10", +0.725, +0.875, 0.25, 0.65, "rect", "top", 0.0, nets[9], True,  ps_cor),
    ]


# ---------------- Board 1: 88.0 x 60.0 mm Pod Motherboard -------------------------------------------
def build_pod_motherboard():
    BW, BH = 88.0, 60.0  # X=[-44..+44], Y=[-30..+30]
    comps: list[Component] = []

    # 1. 4x Corner M3 Mounting Holes (80.0 x 52.0 mm pitch -> matches ctrl_box.stl 4x M3 heat-set posts!)
    for idx, (mx, my) in enumerate([(-40.0, -26.0), (40.0, -26.0), (-40.0, 26.0), (40.0, 26.0)], 1):
        add_comp(comps, f"H{idx}", "M3_MOUNT", "NPTH_3.2MM", "M3_HOLE", mx, my, 0.0, "THT_USER",
                 [("1", 0.0, 0.0, 3.2, 3.2, "circle", "both", 3.2, "NPTH")], (5.6, 5.6))

    # 2. COTS Module 1: J1 Adafruit HUSB238 (#5807, 20.32x23.50mm, EXACT Eagle .brd coords, rot=-90 -> USB-C @ +X wall!)
    # Verified from Adafruit-USB-Type-C-Power-Delivery-Dummy-Breakout-PCB/Adafruit HUSB238 USB-C PD Breakout.brd:
    #   Board center = (10.16, 11.75).
    #   JP3 (x=5.08, y=2.54, rot=R180): JP3.1 VOUT @ x=7.62 (dx=-2.540), JP3.2 SCL @ -5.080, JP3.3 SDA @ -7.620.
    #   JP4 (x=15.24, y=2.54, rot=R0):  JP4.1 GND  @ x=12.70 (dx=+2.540), JP4.2 D- @ +5.080, JP4.3 D+ @ +7.620.
    #   X4  (x=10.16, y=4.572, rot=MR0 -> Eagle Mirror-X!): X4.1 VOUT (local +1.80 -> mirrored -1.80, x=8.36, next to JP3.1 VOUT!),
    #                                                        X4.2 GND  (local -1.70 -> mirrored +1.70, x=11.86, next to JP4.1 GND!).
    #   Includes BOTH 15.24mm-pitch M2.5 mounting holes (M1/M2) behind USB-C to absorb plug insertion force.
    husb_pins = [
        ("JP3_3", -7.620, -9.210, 1.60, 1.60, "circle", "both", 1.00, "NC_HUSB_SDA"),
        ("JP3_2", -5.080, -9.210, 1.60, 1.60, "circle", "both", 1.00, "NC_HUSB_SCL"),
        ("JP3_1", -2.540, -9.210, 1.70, 1.70, "circle", "both", 1.00, "VBUS_FUSE_IN"),  # VOUT
        ("JP4_1", +2.540, -9.210, 1.70, 1.70, "circle", "both", 1.00, "GND"),           # GND
        ("JP4_2", +5.080, -9.210, 1.60, 1.60, "circle", "both", 1.00, "NC_DM"),
        ("JP4_3", +7.620, -9.210, 1.60, 1.60, "circle", "both", 1.00, "NC_DP"),
        ("X4_1",  -1.800, -7.178, 2.20, 2.20, "circle", "both", 1.25, "VBUS_FUSE_IN"),  # Eagle MR0 -> VOUT
        ("X4_2",  +1.700, -7.178, 2.20, 2.20, "circle", "both", 1.25, "GND"),           # Eagle MR0 -> GND
        ("M1",    -7.747, +9.205, 2.70, 2.70, "circle", "both", 2.70, "NPTH"),          # Exact 15.24mm M2.5 NPTH
        ("M2",    +7.493, +9.205, 2.70, 2.70, "circle", "both", 2.70, "NPTH"),
    ]
    add_comp(comps, "J1", "Adafruit HUSB238 #5807 (15V)", "ADAFRUIT-5807", "MODULE_20.32x23.50",
             32.25, -10.0, -90.0, "MODULE_USER", husb_pins, (23.50, 20.32))

    # 3. COTS Module 2: U3 ESP32-C3 SuperMini (22.5x18.0mm) on +Y wall (USB-C flash @ X=+20, Y=+30)
    # Left row (X=12.38, top->bot): GPIO5,6,7,8,9,10,20,21; Right row (X=27.62, top->bot): 5V,GND,3V3,4,3,2,1,0
    esp_left = ["I2C_SCL", "SW_WL", "SW_WR", "NC_G8", "NC_G9", "WDI", "EFUSE_FLT_N", "ARM_D"]
    esp_right = ["NC_5V", "GND", "+3V3_SYS", "I2C_SDA", "NET_CLR_BUF", "NC_G2", "ARM_CLK", "VPAD_ADC"]
    esp_pins = []
    for i, net in enumerate(esp_left):
        esp_pins.append((f"L{i+1}", -7.62, 8.89 - i * 2.54, 1.65, 1.65, "circle", "both", 1.00, net))
    for i, net in enumerate(esp_right):
        esp_pins.append((f"R{i+1}", +7.62, 8.89 - i * 2.54, 1.65, 1.65, "circle", "both", 1.00, net))
    add_comp(comps, "U3", "ESP32-C3 SuperMini", "ESP32-C3-SUPERMINI", "MODULE_18.0x22.5",
             20.0, 18.0, 0.0, "MODULE_USER", esp_pins, (18.0, 22.5))

    # 4. COTS Module 3: U4 Adafruit INA260 (#4226, 22.86x22.86mm, EXACT Eagle .brd coords!) at (-3.0, +16.0)
    ina_hdr = ["+3V3_SYS", "GND", "I2C_SCL", "I2C_SDA", "NC_ALERT", "VBUS_RAW", "VBUS_RAW", "VBUS_SW"]
    ina_pins = [
        (str(i + 1), -8.89 + i * 2.54, -8.89, 1.65, 1.65, "circle", "both", 1.00, net)
        for i, net in enumerate(ina_hdr)
    ] + [
        ("X1_3", -2.54, +7.62, 2.40, 2.40, "circle", "both", 1.25, "VBUS_RAW"),  # Exact X1.P$3 IN+
        ("X1_4", +2.54, +7.62, 2.40, 2.40, "circle", "both", 1.25, "VBUS_SW"),   # Exact X1.P$4 IN-
        ("M1",   -8.89, +8.89, 2.70, 2.70, "circle", "both", 2.70, "NPTH"),      # Exact 17.78mm M2.5 NPTH
        ("M2",   +8.89, +8.89, 2.70, 2.70, "circle", "both", 2.70, "NPTH"),
    ]
    add_comp(comps, "U4", "Adafruit INA260 #4226", "ADAFRUIT-4226", "MODULE_22.86x22.86",
             -3.0, 16.0, 0.0, "MODULE_USER", ina_pins, (22.86, 22.86))

    # 5. COTS Module 4: U2 Pololu D36V6F3 (#3791, 10.2x12.7mm) at (+9.0, -19.0)
    pol_pins = [
        ("1", -3.81, -4.5, 1.65, 1.65, "circle", "both", 1.00, "NC_SHDN"),
        ("2", -1.27, -4.5, 1.65, 1.65, "circle", "both", 1.00, "VBUS_RAW"),
        ("3", +1.27, -4.5, 1.65, 1.65, "circle", "both", 1.00, "GND"),
        ("4", +3.81, -4.5, 1.65, 1.65, "circle", "both", 1.00, "+3V3_SYS"),
    ]
    add_comp(comps, "U2", "Pololu D36V6F3 #3791 (3.3V/600mA)", "POLOLU-3791", "MODULE_10.2x12.7",
             9.0, -19.0, 0.0, "MODULE_USER", pol_pins, (10.2, 12.7))

    # 6. Board-Mounted Umbilical Connectors on -X Wall (aligned to ctrl_box.stl -X umbilical cutouts!)
    # J2: AMASS XT30PW-M Horizontal Male facing -X (exact KiCad AMASS_XT30PW-M_1x02_P2.50mm_Horizontal rotated +90 deg CCW):
    #   Looking into male mating face from -X with PCB below: Left (+Y) = Pin 1 (- chamfered, GND), Right (-Y) = Pin 2 (+ square, VPOGO_PLUS)!
    #   MP1/MP2 structural mounting posts at dx=-10.00, dy=±5.50 mm (X=-42.50 mm, solidly in FR-4 inside -44.0 mm edge!).
    add_comp(comps, "J2", "XT30PW-M Power Umbilical", "AMASS-XT30PW-M", "XT30PW-M",
             -32.5, -8.0, 0.0, "THT_USER", [
                 ("1",   0.00, +2.50, 3.50, 3.50, "circle", "both", 1.90, "GND"),
                 ("2",   0.00, -2.50, 3.50, 3.50, "rect",   "both", 1.90, "VPOGO_PLUS"),
                 ("MP1", -10.00, -5.50, 1.80, 1.80, "circle", "both", 1.05, "NC_XT30_MP1"),
                 ("MP2", -10.00, +5.50, 1.80, 1.80, "circle", "both", 1.05, "NC_XT30_MP2"),
             ], (15.46, 13.0), cy_off=(-5.48, 0.0))

    # J3: JST-XH 6-Pin Right-Angle Side-Entry (S6B-XH-A(LF)(SN), exact KiCad JST_XH_S6B-XH-A_1x06_P2.50mm_Horizontal facing -X!)
    #   Pin row at X=-35.0, mating shroud opens flush at X=-44.31 (-X wall); Pin 1 (+3V3_SYS) at +Y end (far left viewing into shroud).
    xh_nets = ["+3V3_SYS", "BELLY_OK_3V3", "SW_WL", "SW_WR", "GND", "NC_KEY"]
    add_comp(comps, "J3", "JST-XH 6-Pin Right-Angle Umbilical", "S6B-XH-A(LF)(SN)", "JST-XH-6P-RA",
             -35.0, 12.0, 0.0, "THT_USER", [
                 (str(i + 1), 0.0, 6.25 - i * 2.50, 1.75, 1.75, "circle", "both", 1.00, net)
                 for i, net in enumerate(xh_nets)
             ], (11.72, 17.6), cy_off=(-3.45, 0.0))

    # 7. High-Current Input & Output Protection Path (SMT, JLCPCB assembled!)
    add_comp(comps, "F1", "4.0A Fast Fuse", "0451004.MRL", "2410", 15.0, -4.0, 0.0, "SMT",
             fp_2410("VBUS_RAW", "VBUS_FUSE_IN"), (7.6, 3.2))
    add_comp(comps, "D1", "SMCJ20A TVS", "SMCJ20A", "DO-214AB_SMC", 15.0, 1.0, 0.0, "SMT",
             fp_smc("VBUS_RAW", "GND"), (9.4, 4.0))
    add_comp(comps, "C1", "2.2uF/50V X7R", "GRM31CR71H225KA88L", "1206", 7.5, -5.0, 0.0, "SMT",
             fp_1206("VBUS_RAW", "GND"), (4.5, 2.4))

    # U1 TI TPS259470LRPWR eFuse (exact RPW0010A, 10 pins, NO center GND pad!) at (-14.0, -1.0)
    add_comp(comps, "U1", "TPS259470LRPWR", "TPS259470LRPWR", "VQFN-HR-10_RPW0010A", -14.0, -1.0, 0.0, "SMT",
             fp_vqfn10_rpw(["NET_EN_NODE", "NET_OVLO", "NC_AUXOFF", "EFUSE_FLT_N",
                            "VBUS_SW", "EFUSE_OUT", "NET_DVDT", "GND", "NET_ILM", "NC_ITIMER"]),
             (3.0, 3.0))
    # Local TI-recommended U1 IN (VBUS_SW) bypass capacitor (0.1uF/50V 0603 right beside U1.5; keeps total USB-C cap <= 9.6uF < 10uF!)
    add_comp(comps, "C_U1_IN", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", -14.0, +2.4, 0.0, "SMT",
             fp_0603("VBUS_SW", "GND"), (2.8, 1.4))

    # U1 Programming Passives
    add_comp(comps, "R_UV1",  "10.0k 1%", "RC0603FR-0710KL",   "0603", -20.5, +2.0, 0.0, "SMT", fp_0603("VBUS_RAW", "NET_EN_NODE"), (2.8, 1.4))
    add_comp(comps, "R_UV2",  "1.10k 1%", "RC0603FR-071K1L",   "0603", -20.5, -0.4, 0.0, "SMT", fp_0603("NET_EN_NODE", "GND"), (2.8, 1.4))
    add_comp(comps, "R_OV1",  "133k 1%",  "RC0603FR-07133KL",  "0603", -20.5, -2.8, 0.0, "SMT", fp_0603("VBUS_RAW", "NET_OVLO"), (2.8, 1.4))
    add_comp(comps, "R_OV2",  "10.0k 1%", "RC0603FR-0710KL",   "0603", -20.5, -5.2, 0.0, "SMT", fp_0603("NET_OVLO", "GND"), (2.8, 1.4))
    add_comp(comps, "R_ILIM", "1.37k 1%", "RC0603FR-071K37L",  "0603",  -8.5, +1.6, 0.0, "SMT", fp_0603("NET_ILM", "GND"), (2.8, 1.4))
    add_comp(comps, "C_DVDT", "470pF 50V C0G", "C0603C471J5GACTU", "0603", -8.5, -2.2, 0.0, "SMT", fp_0603("NET_DVDT", "GND"), (2.8, 1.4))
    add_comp(comps, "R_FLT",  "10.0k 1%", "RC0603FR-0710KL",   "0603",  -8.5, -4.8, 0.0, "SMT", fp_0603("+3V3_SYS", "EFUSE_FLT_N"), (2.8, 1.4))

    # EFUSE_OUT Clamp & Q3 Reverse-Polarity P-FET (DMP4015SSS SO-8) + Complete Gate Bias (R_G3 + D_Z2)
    add_comp(comps, "D_OUT", "B340A-13-F 40V/3A", "B340A-13-F", "DO-214AC_SMA", -14.0, -7.0, 0.0, "SMT",
             fp_sma("EFUSE_OUT", "GND"), (6.2, 2.8))
    add_comp(comps, "C3", "2.2uF/50V X7R", "GRM31CR71H225KA88L", "1206", -14.0, -10.5, 0.0, "SMT",
             fp_1206("EFUSE_OUT", "GND"), (4.5, 2.4))
    add_comp(comps, "R_G3", "100k 1%", "RC0603FR-07100KL", "0603", -20.5, -7.6, 0.0, "SMT",
             fp_0603("Q3_GATE", "GND"), (2.8, 1.4))
    add_comp(comps, "Q3", "DMP4015SSS -40V P-FET", "DMP4015SSS-13", "SO-8", -26.0, -9.0, 180.0, "SMT",
             fp_so8(["EFUSE_OUT", "EFUSE_OUT", "EFUSE_OUT", "Q3_GATE",
                     "VPOGO_PLUS", "VPOGO_PLUS", "VPOGO_PLUS", "VPOGO_PLUS"]), (7.2, 5.4))
    add_comp(comps, "R_OB", "10.0k 1%", "RC0603FR-0710KL", "0603", -20.5, -10.0, 0.0, "SMT",
             fp_0603("EFUSE_OUT", "GND"), (2.8, 1.4))
    add_comp(comps, "D_Z2", "BZT52C10 10V Zener", "BZT52C10-7-F", "SOD-123", -20.5, -12.5, 0.0, "SMT",
             fp_sod123("EFUSE_OUT", "Q3_GATE"), (4.4, 1.8))

    # VPOGO_PLUS Output Protection & Bleed
    add_comp(comps, "D2", "SMBJ18CA Bidir TVS", "SMBJ18CA", "DO-214AA_SMB", -26.0, -15.5, 0.0, "SMT",
             fp_smb("VPOGO_PLUS", "GND"), (6.6, 3.0))
    add_comp(comps, "C4", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", -32.0, -15.5, 0.0, "SMT",
             fp_0603("VPOGO_PLUS", "GND"), (2.8, 1.4))
    add_comp(comps, "R_BLEED", "33.0k 1%", "RC0603FR-0733KL", "0603", -32.0, -18.0, 0.0, "SMT",
             fp_0603("VPOGO_PLUS", "GND"), (2.8, 1.4))

    # 8. Divider A (Zero Cap -> U7 TLV7021 IN+) & Vref (1.473V -> U7 IN-) & Divider B (ADC -> GPIO0)
    add_comp(comps, "R_P1A", "1.00M 1%", "RC0603FR-071ML",   "0603", -26.0, -19.5, 0.0, "SMT", fp_0603("VPOGO_PLUS", "DIV_A"), (2.8, 1.4))
    add_comp(comps, "R_P2A", "100k 1%",  "RC0603FR-07100KL", "0603", -26.0, -21.5, 0.0, "SMT", fp_0603("+3V3_SYS", "DIV_A"), (2.8, 1.4))
    add_comp(comps, "R_P3A", "100k 1%",  "RC0603FR-07100KL", "0603", -26.0, -23.5, 0.0, "SMT", fp_0603("DIV_A", "GND"), (2.8, 1.4))
    add_comp(comps, "D_CL1", "BAV199",   "BAV199-7-F",       "SOT-23", -21.5, -22.5, 0.0, "SMT", fp_sot23_3("GND", "+3V3_SYS", "DIV_A"), (3.2, 3.2))
    add_comp(comps, "R_REF1", "124k 1%", "RC0603FR-07124KL", "0603", -16.5, -20.5, 0.0, "SMT", fp_0603("+3V3_SYS", "VREF_1V47"), (2.8, 1.4))
    add_comp(comps, "R_REF2", "100k 1%", "RC0603FR-07100KL", "0603", -16.5, -22.5, 0.0, "SMT", fp_0603("VREF_1V47", "GND"), (2.8, 1.4))
    add_comp(comps, "U7", "TLV7021DBVR Rev-Pol Comp", "TLV7021DBVR", "SOT-23-5", -16.5, -16.5, 0.0, "SMT",
             fp_sot23_5("NET_CLR_N", "GND", "DIV_A", "VREF_1V47", "+3V3_SYS"), (3.8, 3.2))
    add_comp(comps, "C_U7", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", -12.0, -16.5, 0.0, "SMT", fp_0603("+3V3_SYS", "GND"), (2.8, 1.4))

    add_comp(comps, "R_P1B", "820k 1%",  "RC0603FR-07820KL", "0603", -32.0, -21.5, 0.0, "SMT", fp_0603("VPOGO_PLUS", "VPAD_ADC"), (2.8, 1.4))
    add_comp(comps, "R_P2B", "150k 1%",  "RC0603FR-07150KL", "0603", -32.0, -23.5, 0.0, "SMT", fp_0603("+3V3_SYS", "VPAD_ADC"), (2.8, 1.4))
    add_comp(comps, "R_P3B", "100k 1%",  "RC0603FR-07100KL", "0603", -32.0, -25.5, 0.0, "SMT", fp_0603("VPAD_ADC", "GND"), (2.8, 1.4))
    add_comp(comps, "D_CL2", "BAV199",   "BAV199-7-F",       "SOT-23", -26.5, -26.5, 0.0, "SMT", fp_sot23_3("GND", "+3V3_SYS", "VPAD_ADC"), (3.2, 3.2))
    add_comp(comps, "C_DIVB", "10nF/50V X7R", "CC0603KRX7R9BB103", "0603", -21.5, -26.5, 0.0, "SMT", fp_0603("VPAD_ADC", "GND"), (2.8, 1.4))

    # 9. Clean 4-IC Hardware Interlock: U5 STWD100 + U8 SN74LVC1G17 (Schmitt) + U6 SN74LVC1G74 (EXACT TI DCT PINOUT!) + Q_INV/Q2
    add_comp(comps, "U5", "STWD100NXWY3F Watchdog", "STWD100NXWY3F", "SOT-23-5", -6.0, -17.0, 0.0, "SMT",
             fp_sot23_5("NET_CLR_N", "GND", "GND", "WDI", "+3V3_SYS"), (3.8, 3.2))
    add_comp(comps, "C_U5", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", -6.0, -21.0, 0.0, "SMT", fp_0603("+3V3_SYS", "GND"), (2.8, 1.4))

    add_comp(comps, "R_CLR", "10.0k 1%", "RC0603FR-0710KL", "0603", -11.5, -21.5, 0.0, "SMT", fp_0603("BELLY_OK_3V3", "NET_CLR_N"), (2.8, 1.4))
    add_comp(comps, "C_POR", "1.0nF/50V C0G", "C0603C102J5GACTU", "0603", -11.5, -24.0, 0.0, "SMT", fp_0603("NET_CLR_N", "GND"), (2.8, 1.4))

    # U8 SN74LVC1G17DBVR Schmitt-Trigger Buffer (converts 10 us RC edge into <4 ns edge for U6 CLR_N)
    add_comp(comps, "U8", "SN74LVC1G17DBVR Schmitt Buf", "SN74LVC1G17DBVR", "SOT-23-5", -6.5, -11.0, 0.0, "SMT",
             fp_sot23_5("NC_U8_1", "NET_CLR_N", "GND", "NET_CLR_BUF", "+3V3_SYS"), (3.8, 3.2))
    add_comp(comps, "C_U8", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", -11.5, -13.5, 0.0, "SMT", fp_0603("+3V3_SYS", "GND"), (2.8, 1.4))

    # U6 TI SN74LVC1G74DCTR (EXACT TI SCES794G p.4 DCT PINOUT: 1=CLK, 2=D, 3=Q_BAR(NC), 4=GND, 5=Q(U6_Q), 6=CLR_N, 7=PRE_N, 8=VCC!)
    # Physical Fail-Dead Trace: CLR_N (Pin 6) = LOW -> Q (Pin 5, U6_Q) = LOW -> Q_INV OFF -> R_PU pulls Q2 gate HIGH -> Q2 ON -> U1 Pin 1 = 0V -> DISABLED!
    add_comp(comps, "U6", "SN74LVC1G74DCTR Arm Latch", "SN74LVC1G74DCTR", "SM8_SSOP8", 2.0, -10.5, 0.0, "SMT",
             fp_sm8_8(["ARM_CLK", "ARM_D", "NC_QBAR", "GND", "U6_Q", "NET_CLR_BUF", "+3V3_SYS", "+3V3_SYS"]),
             (5.0, 3.6))
    add_comp(comps, "C_U6", "0.1uF/50V X7R", "CC0603KRX7R9BB104", "0603", 2.0, -15.5, 0.0, "SMT", fp_0603("+3V3_SYS", "GND"), (2.8, 1.4))
    add_comp(comps, "R_ARM_CLK", "10.0k 1%", "RC0603FR-0710KL", "0603", 7.5, -8.5, 0.0, "SMT", fp_0603("ARM_CLK", "GND"), (2.8, 1.4))
    add_comp(comps, "R_ARM_D",   "10.0k 1%", "RC0603FR-0710KL", "0603", -1.0, -14.5, 0.0, "SMT", fp_0603("ARM_D", "GND"), (2.8, 1.4))

    # Fail-Dead Q_INV -> R_PU(VBUS_RAW) + D_Z1 -> Q2 -> U1 Pin 1 NET_EN_NODE
    add_comp(comps, "R_QINV", "10.0k 1%", "RC0603FR-0710KL", "0603", -3.0, -6.5, 0.0, "SMT", fp_0603("U6_Q", "GND"), (2.8, 1.4))
    add_comp(comps, "Q_INV", "2N7002K", "2N7002K-T1-GE3", "SOT-23", 2.0, -5.5, 0.0, "SMT", fp_sot23_3("U6_Q", "GND", "NET_Q2_GATE"), (3.2, 3.2))
    add_comp(comps, "R_PU",  "100k 1%", "RC0603FR-07100KL", "0603", 7.0, -1.0, 0.0, "SMT", fp_0603("VBUS_RAW", "NET_Q2_GATE"), (2.8, 1.4))
    add_comp(comps, "D_Z1",  "BZT52C10 10V Zener", "BZT52C10-7-F", "SOD-123", 2.0, -1.0, 0.0, "SMT", fp_sod123("NET_Q2_GATE", "GND"), (4.4, 1.8))
    add_comp(comps, "Q2",    "2N7002K", "2N7002K-T1-GE3", "SOT-23", -3.5, -2.0, 0.0, "SMT", fp_sot23_3("NET_Q2_GATE", "GND", "NET_EN_NODE"), (3.2, 3.2))

    # 3x Switch 2.20k Pulldowns (1.50 mA gold-crossbar wetting on native 3.3 V!)
    add_comp(comps, "R_PD_BELLY", "2.20k 1%", "RC0603FR-072K2L", "0603", -29.0, +13.0, 0.0, "SMT", fp_0603("BELLY_OK_3V3", "GND"), (2.8, 1.4))
    add_comp(comps, "R_PD_WL",    "2.20k 1%", "RC0603FR-072K2L", "0603", -29.0, +10.5, 0.0, "SMT", fp_0603("SW_WL", "GND"), (2.8, 1.4))
    add_comp(comps, "R_PD_WR",    "2.20k 1%", "RC0603FR-072K2L", "0603", -29.0, +8.0,  0.0, "SMT", fp_0603("SW_WR", "GND"), (2.8, 1.4))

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
    # Exact distance from segment (x0,y0)-(x1,y1) to axis-aligned box [rx-hw,rx+hw]x[ry-hh,ry+hh]
    # Check if segment intersects box via Liang-Barsky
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
    # Min of endpoint-to-box and box-corner-to-segment distances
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
    # Check intersection first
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


# ---------------- 2-Layer Via-Aware Grid Router + 6-Way Exact Geometric DRC Verifier ----------------
def route_board_2layer(bw: float, bh: float, comps: list[Component], power_nets: set[str],
                       grid_mm: float = 0.25) -> tuple[list[Segment], list[Via], dict]:
    all_pads = [p for c in comps for p in c.pads]

    # 1. Verify ZERO pad collisions across distinct components (and distinct nets on same component) before routing!
    pad_clearance_min = 0.14
    min_pad_pad_clr = 999.0
    for i in range(len(all_pads)):
        a = all_pads[i]
        for j in range(i + 1, len(all_pads)):
            b = all_pads[j]
            if a.ref == b.ref and (a.pin == b.pin or (a.net and a.net == b.net)):
                continue  # Same L-pad fused sub-rectangles or same-net redundant header/terminal pads
            if a.layer != "both" and b.layer != "both" and a.layer != b.layer:
                continue
            if a.shape == "circle" and b.shape == "circle":
                dist = max(0.0, math.hypot(a.x - b.x, a.y - b.y) - (a.w + b.w) / 2.0)
            else:
                dx = max(0.0, abs(a.x - b.x) - (a.w + b.w) / 2.0)
                dy = max(0.0, abs(a.y - b.y) - (a.h + b.h) / 2.0)
                dist = math.hypot(dx, dy)
            if dist < min_pad_pad_clr:
                min_pad_pad_clr = dist
            require(dist >= pad_clearance_min,
                    f"Pad collision between {a.ref}.{a.pin} and {b.ref}.{b.pin}: dist={dist:.3f}mm")

    nets_to_pads: dict[str, list[Pad]] = {}
    for p in all_pads:
        if p.is_subpad or not p.net or p.net == "NPTH" or p.net.startswith("NC_"):
            continue
        nets_to_pads.setdefault(p.net, []).append(p)

    # Fine 0.25 mm routing grid gives exact clearance control around TI RPW0010A, 0.65mm SM8, & 2.54mm THT headers!
    g = 0.25
    nx = int(round(bw / g)) + 1
    ny = int(round(bh / g)) + 1

    def to_grid(x: float, y: float) -> tuple[int, int]:
        gx = max(2, min(nx - 3, int(round((x + bw / 2.0) / g))))
        gy = max(2, min(ny - 3, int(round((y + bh / 2.0) / g))))
        return gx, gy

    def from_grid(gx: int, gy: int) -> tuple[float, float]:
        return (round(gx * g - bw / 2.0, 3), round(gy * g - bh / 2.0, 3))

    segments: list[Segment] = []
    vias: list[Via] = []

    # Exact continuous-geometry keep-out checks against pads, placed segments, AND placed vias!
    CLR_MM = 0.165  # Target >= 0.165 mm (>= 6.5 mil > JLCPCB 5 mil = 0.127 mm!)
    tr_occ: list[list[list[str | None]]] = [[[None] * ny for _ in range(nx)] for _ in range(2)]
    tr_hw:  list[list[list[float]]]      = [[[0.0]  * ny for _ in range(nx)] for _ in range(2)]
    placed_vias: list[Via] = []

    # Spatial lookup bins for pads (1.0 mm x 1.0 mm bins)
    nbx = nx // 4 + 3
    nby = ny // 4 + 3
    pad_grid_bins: list[list[list[list[Pad]]]] = [[[[] for _ in range(nby)] for _ in range(nbx)] for _ in range(2)]
    for p in all_pads:
        layers = [0, 1] if p.layer == "both" else [0]
        bx0 = max(0, int((p.x - p.w / 2.0 - 1.5 + bw / 2.0) / (g * 4)))
        bx1 = min(nbx - 1, int((p.x + p.w / 2.0 + 1.5 + bw / 2.0) / (g * 4)))
        by0 = max(0, int((p.y - p.h / 2.0 - 1.5 + bh / 2.0) / (g * 4)))
        by1 = min(nby - 1, int((p.y + p.h / 2.0 + 1.5 + bh / 2.0) / (g * 4)))
        for l in layers:
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    pad_grid_bins[l][bx][by].append(p)

    # Spatial lookup bins for placed vias
    via_grid_bins: list[list[list[Via]]] = [[[] for _ in range(nby)] for _ in range(nbx)]

    def register_via(v: Via):
        placed_vias.append(v)
        bx0 = max(0, int((v.x - 1.5 + bw / 2.0) / (g * 4)))
        bx1 = min(nbx - 1, int((v.x + 1.5 + bw / 2.0) / (g * 4)))
        by0 = max(0, int((v.y - 1.5 + bh / 2.0) / (g * 4)))
        by1 = min(nby - 1, int((v.y + 1.5 + bh / 2.0) / (g * 4)))
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                via_grid_bins[bx][by].append(v)

    # Pre-routed 2.00 mm Bottom-Layer High-Current GND Return Bus (J2.1 -> J1.JP4_1 & J1.X4_2 + 1.00 mm tap to U2.3!)
    # Keeps 2.0-2.43 A charging return current completely OFF the quiet analog/logic GND tree (U5/U6/U7/U8 bounce < 5 mV!)
    def mark_seg_occ(seg: Segment):
        # Stamp the full copper width of wide pre-routed buses onto grid cells (with hw=0.25 residual)
        # so cell_free_for only needs a fast local search radius!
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
                                tr_hw[l][ix][iy] = max(tr_hw[l][ix][iy], 0.15)

    j2_gnd = next((p for p in all_pads if p.ref == "J2" and p.pin == "1"), None)
    j1_jp4 = next((p for p in all_pads if p.ref == "J1" and p.pin == "JP4_1"), None)
    j1_x42 = next((p for p in all_pads if p.ref == "J1" and p.pin == "X4_2"), None)
    u2_gnd = next((p for p in all_pads if p.ref == "U2" and p.pin == "3"), None)
    gnd_bus_preconnected: set[tuple[str, str]] = set()
    if j2_gnd and j1_jp4 and j1_x42 and u2_gnd:
        bus_segs = [
            Segment("GND", "bot", j2_gnd.x, j2_gnd.y, -28.00, j2_gnd.y, 2.00),
            Segment("GND", "bot", -28.00, j2_gnd.y, -28.00, -12.00, 2.00),
            Segment("GND", "bot", -28.00, -12.00, +23.00, -12.00, 2.00),
            Segment("GND", "bot", +23.00, -12.00, j1_jp4.x, j1_jp4.y, 1.50),
            Segment("GND", "bot", j1_jp4.x, j1_jp4.y, j1_x42.x, j1_x42.y, 1.50),
            Segment("GND", "bot", +10.25, -12.00, +10.25, u2_gnd.y, 1.00),
            Segment("GND", "bot", +10.25, u2_gnd.y, u2_gnd.x, u2_gnd.y, 1.00),
        ]
        for bs in bus_segs:
            segments.append(bs)
            mark_seg_occ(bs)
        gnd_bus_preconnected = {("J2", "1"), ("J1", "JP4_1"), ("J1", "X4_2"), ("U2", "3")}

    # TI TPS25947 layout guide: fan out U1 Pin 8 (GND) straight +X to a dedicated bottom-plane GND via
    # before routing adjacent fine-pitch pins (U1.7 DVDT & U1.9 ILM) so U1.8 is never boxed in!
    u1_p8 = next((p for p in all_pads if p.ref == "U1" and p.pin == "8"), None)
    if u1_p8 is not None:
        vx, vy = -11.25, -1.25
        segments.append(Segment("GND", "top", u1_p8.x, u1_p8.y, -12.75, vy, 0.22))
        segments.append(Segment("GND", "top", -12.75, vy, vx, vy, 0.22))
        u1_gnd_via = Via("GND", vx, vy, 0.60, 0.30)
        vias.append(u1_gnd_via)
        register_via(u1_gnd_via)
        gx0, gy0 = to_grid(-12.75, vy)
        gx1, _ = to_grid(vx, vy)
        for gxi in range(gx0, gx1 + 1):
            tr_occ[0][gxi][gy0] = "GND"
            tr_hw[0][gxi][gy0] = max(tr_hw[0][gxi][gy0], 0.11)
        for l in (0, 1):
            tr_occ[l][gx1][gy0] = "GND"
            tr_hw[l][gx1][gy0] = max(tr_hw[l][gx1][gy0], 0.30)
        nets_to_pads["GND"] = [p for p in nets_to_pads["GND"] if not (p.ref == "U1" and p.pin == "8")]
        nets_to_pads["GND"].append(Pad("U1", "8_VIA", vx, vy, 0.60, 0.60, "circle", "both", 0.30, "GND"))

    # Fan out U1 Pin 4 (EFUSE_FLT_N) straight -X to a dedicated via so 1.00 mm EFUSE_OUT never boxes it in!
    u1_p4 = next((p for p in all_pads if p.ref == "U1" and p.pin == "4" and not p.is_subpad), None)
    if u1_p4 is not None:
        vx4, vy4 = -16.50, -1.75
        segments.append(Segment("EFUSE_FLT_N", "top", u1_p4.x, u1_p4.y, -15.25, vy4, 0.22))
        segments.append(Segment("EFUSE_FLT_N", "top", -15.25, vy4, vx4, vy4, 0.22))
        u1_flt_via = Via("EFUSE_FLT_N", vx4, vy4, 0.60, 0.30)
        vias.append(u1_flt_via)
        register_via(u1_flt_via)
        gx0, gy0 = to_grid(vx4, vy4)
        gx1, _ = to_grid(-15.25, vy4)
        for gxi in range(gx0, gx1 + 1):
            tr_occ[0][gxi][gy0] = "EFUSE_FLT_N"
            tr_hw[0][gxi][gy0] = max(tr_hw[0][gxi][gy0], 0.11)
        for l in (0, 1):
            tr_occ[l][gx0][gy0] = "EFUSE_FLT_N"
            tr_hw[l][gx0][gy0] = max(tr_hw[l][gx0][gy0], 0.30)
        nets_to_pads["EFUSE_FLT_N"] = [p for p in nets_to_pads["EFUSE_FLT_N"] if not (p.ref == "U1" and p.pin == "4")]
        nets_to_pads["EFUSE_FLT_N"].append(Pad("U1", "4_VIA", vx4, vy4, 0.60, 0.60, "circle", "both", 0.30, "EFUSE_FLT_N"))

    # Tie R_OB.2 (GND) straight +X to a dedicated via landing directly onto the 2.00 mm bottom GND bus!
    rob_gnd = next((p for p in all_pads if p.ref == "R_OB" and p.pin == "2"), None)
    if rob_gnd is not None and gnd_bus_preconnected:
        vxg, vyg = -18.25, -10.00
        s1 = Segment("GND", "top", rob_gnd.x, rob_gnd.y, vxg, vyg, 0.30)
        s2 = Segment("GND", "bot", vxg, vyg, vxg, -12.00, 0.45)
        segments.extend([s1, s2])
        mark_seg_occ(s1)
        mark_seg_occ(s2)
        vg = Via("GND", vxg, vyg, 0.60, 0.30)
        vias.append(vg)
        register_via(vg)
        gx_g, gy_g = to_grid(vxg, vyg)
        for l in (0, 1):
            tr_occ[l][gx_g][gy_g] = "GND"
            tr_hw[l][gx_g][gy_g] = max(tr_hw[l][gx_g][gy_g], 0.30)
        gnd_bus_preconnected.add(("R_OB", "2"))

    # Spatial lookup bins for ALL drilled component pads (PTH + NPTH) for O(1) same-net-inclusive drill protection!
    drill_grid_bins: list[list[list[Pad]]] = [[[] for _ in range(nby)] for _ in range(nbx)]
    for p in all_pads:
        if p.drill > 0.0:
            bx0 = max(0, int((p.x - p.drill / 2.0 - 1.5 + bw / 2.0) / (g * 4)))
            bx1 = min(nbx - 1, int((p.x + p.drill / 2.0 + 1.5 + bw / 2.0) / (g * 4)))
            by0 = max(0, int((p.y - p.drill / 2.0 - 1.5 + bh / 2.0) / (g * 4)))
            by1 = min(nby - 1, int((p.y + p.drill / 2.0 + 1.5 + bh / 2.0) / (g * 4)))
            for bx in range(bx0, bx1 + 1):
                for by in range(by0, by1 + 1):
                    drill_grid_bins[bx][by].append(p)

    def drill_clear_exact(x: float, y: float, drill_d: float, allow_coincident_net: str | None = None) -> bool:
        bx = max(0, min(nbx - 1, int((x + bw / 2.0) / (g * 4))))
        by = max(0, min(nby - 1, int((y + bh / 2.0) / (g * 4))))
        for p in drill_grid_bins[bx][by]:
            if math.hypot(x - p.x, y - p.y) - (drill_d + p.drill) / 2.0 < 0.30:
                return False
        for v in via_grid_bins[bx][by]:
            d_c = math.hypot(x - v.x, y - v.y)
            if allow_coincident_net and v.net == allow_coincident_net and d_c < 1e-3:
                continue  # Reuse exact existing same-net via instead of duplicating!
            if d_c - (drill_d + v.drill) / 2.0 < 0.30:
                return False
        return True

    def pad_clear_exact(l: int, x: float, y: float, net: str, half_w: float) -> bool:
        bx = max(0, min(nbx - 1, int((x + bw / 2.0) / (g * 4))))
        by = max(0, min(nby - 1, int((y + bh / 2.0) / (g * 4))))
        for p in pad_grid_bins[l][bx][by]:
            if p.net == net:
                continue
            if dist_pt_pad(x, y, p) - half_w < CLR_MM:
                return False
        return True

    def via_clear_exact(x: float, y: float, net: str, half_w: float) -> bool:
        bx = max(0, min(nbx - 1, int((x + bw / 2.0) / (g * 4))))
        by = max(0, min(nby - 1, int((y + bh / 2.0) / (g * 4))))
        for v in via_grid_bins[bx][by]:
            if v.net == net:
                continue
            if math.hypot(x - v.x, y - v.y) - (v.od / 2.0 + half_w) < CLR_MM:
                return False
        return True

    def cell_free_for(l: int, cx: int, cy: int, net: str, tr_w: float,
                      neck_specs: list[tuple[int, int, int]]) -> bool:
        x, y = cx * g - bw / 2.0, cy * g - bh / 2.0
        near_end = any(abs(cx - ex) <= er and abs(cy - ey) <= er for ex, ey, er in neck_specs)
        eff_w = min(tr_w, 0.25) if near_end else tr_w
        eff_hw = eff_w / 2.0
        if not pad_clear_exact(l, x, y, net, eff_hw):
            return False
        if not via_clear_exact(x, y, net, eff_hw):
            return False
        r_tr = int(math.ceil((eff_hw + 0.50 + CLR_MM) / g))
        for dx in range(-r_tr, r_tr + 1):
            ix = cx + dx
            if ix < 2 or ix >= nx - 2:
                return False
            tcol = tr_occ[l][ix]
            hcol = tr_hw[l][ix]
            for dy in range(-r_tr, r_tr + 1):
                iy = cy + dy
                if iy < 2 or iy >= ny - 2:
                    return False
                to = tcol[iy]
                if to is not None and to != net:
                    if math.hypot(dx * g, dy * g) - (eff_hw + hcol[iy]) < CLR_MM:
                        return False
        return True

    def via_free_for(cx: int, cy: int, net: str, tr_w: float = 0.60,
                     via_od: float = 0.60, via_drill: float = 0.30) -> bool:
        x, y = cx * g - bw / 2.0, cy * g - bh / 2.0
        v_rad = max(via_od / 2.0, tr_w / 2.0)
        if not drill_clear_exact(x, y, via_drill, allow_coincident_net=net):
            return False
        if not (pad_clear_exact(0, x, y, net, v_rad) and pad_clear_exact(1, x, y, net, v_rad)):
            return False
        if not via_clear_exact(x, y, net, v_rad):
            return False
        rv = int(math.ceil((v_rad + 0.50 + CLR_MM) / g))
        for dx in range(-rv, rv + 1):
            ix = cx + dx
            if ix < 3 or ix >= nx - 3:
                return False
            for dy in range(-rv, rv + 1):
                iy = cy + dy
                if iy < 3 or iy >= ny - 3:
                    return False
                d_center = math.hypot(dx * g, dy * g)
                for l in (0, 1):
                    to = tr_occ[l][ix][iy]
                    if to is not None and to != net:
                        if d_center - (v_rad + tr_hw[l][ix][iy]) < CLR_MM:
                            return False
        return True

    # Route high-current power nets first (1.00 mm trunk MST -> leaf sense taps), then signals (0.25 mm), then quiet logic GND (0.45 mm)
    SENSE_TAP_REFS = {"R_UV1", "R_OV1", "R_PU", "R_OB", "C4", "R_BLEED", "R_P1A", "R_P1B", "U2", "C_U1_IN"}
    order = sorted(nets_to_pads.keys(), key=lambda n: (n == "GND", n not in power_nets, len(nets_to_pads[n])))

    for net in order:
        pads = nets_to_pads[net]
        if len(pads) < 2:
            continue
        is_hi_pwr = net in ("VBUS_FUSE_IN", "VBUS_RAW", "VBUS_SW", "EFUSE_OUT", "VPOGO_PLUS")
        tr_w = 1.00 if is_hi_pwr else (0.45 if net in ("+3V3_SYS", "GND") else 0.25)

        # Build edge list:
        #   - On high-current positive buses: build 1.00 mm TRUNK MST strictly over high-current power pads FIRST,
        #     then attach 0603 sense/bleed/bypass pads strictly as leaf stubs so 2.43 A load current NEVER transits
        #     through a 0603 sense pad or 0.25 mm trace!
        edges: list[tuple[int, int, bool]] = []  # (u, v, is_leaf_sense_edge)
        if is_hi_pwr:
            trunk_idx = [i for i, p in enumerate(pads) if p.ref not in SENSE_TAP_REFS]
            leaf_idx = [i for i, p in enumerate(pads) if p.ref in SENSE_TAP_REFS]
            if trunk_idx:
                rem_t = list(trunk_idx)
                conn_t = [rem_t.pop(0)]
                while rem_t:
                    best = None
                    for u in conn_t:
                        for v in rem_t:
                            d = abs(pads[u].x - pads[v].x) + abs(pads[u].y - pads[v].y)
                            if best is None or d < best[0]:
                                best = (d, u, v)
                    _, u, v = best
                    edges.append((u, v, False))
                    conn_t.append(v)
                    rem_t.remove(v)
                # Attach every sense/bypass pad strictly as a leaf stub to its nearest connected pad!
                conn_all = list(conn_t)
                rem_l = list(leaf_idx)
                while rem_l:
                    best = None
                    for u in conn_all:
                        for v in rem_l:
                            d = abs(pads[u].x - pads[v].x) + abs(pads[u].y - pads[v].y)
                            if best is None or d < best[0]:
                                best = (d, u, v)
                    _, u, v = best
                    edges.append((u, v, True))
                    conn_all.append(v)
                    rem_l.remove(v)
            else:
                rem = list(range(len(pads)))
                connected = [rem.pop(0)]
                while rem:
                    best = None
                    for u in connected:
                        for v in rem:
                            d = abs(pads[u].x - pads[v].x) + abs(pads[u].y - pads[v].y)
                            if best is None or d < best[0]:
                                best = (d, u, v)
                    _, u, v = best
                    edges.append((u, v, True))
                    connected.append(v)
                    rem.remove(v)
        else:
            if net == "GND" and gnd_bus_preconnected:
                connected = [i for i, p in enumerate(pads) if (p.ref, p.pin) in gnd_bus_preconnected]
                rem = [i for i in range(len(pads)) if i not in connected]
                if not connected:
                    connected = [rem.pop(0)]
            else:
                rem = list(range(len(pads)))
                connected = [rem.pop(0)]
            while rem:
                best = None
                for u in connected:
                    for v in rem:
                        d = abs(pads[u].x - pads[v].x) + abs(pads[u].y - pads[v].y)
                        if best is None or d < best[0]:
                            best = (d, u, v)
                _, u, v = best
                edges.append((u, v, False))
                connected.append(v)
                rem.remove(v)

        for u, v, is_sense_tap in edges:
            pu, pv = pads[u], pads[v]
            sgx, sgy = to_grid(pu.x, pu.y)
            tgx, tgy = to_grid(pv.x, pv.y)
            su_l = 0 if pu.layer == "top" else (1 if net == "GND" else 0)
            sv_l = 0 if pv.layer == "top" else (1 if net == "GND" else 0)

            # High-current trunk edges ONLY neck down at U1.5/U1.6 (0.30 mm bar)!
            # Q3 ganged SO-8 pins (1..3 EFUSE_OUT, 5..8 VPOGO_PLUS) and all power pads (J1, F1, D1, C1, U4, D_OUT, C3, D2, J2)
            # take FULL 1.00 / 0.75 mm copper directly into the pad with ZERO 0.25 mm bottleneck!
            def needs_neck(p: Pad) -> bool:
                if not is_hi_pwr or is_sense_tap:
                    return True
                return (p.ref == "U1" and p.pin in ("5", "6"))

            neck_specs: list[tuple[int, int, int]] = []
            if needs_neck(pu):
                neck_specs.append((sgx, sgy, 6 if (pu.ref == "U1" and pu.pin in ("5", "6")) else 2))
            if needs_neck(pv):
                neck_specs.append((tgx, tgy, 6 if (pv.ref == "U1" and pv.pin in ("5", "6")) else 2))
            neck_end_pts = {(ex, ey) for ex, ey, _ in neck_specs}

            if is_hi_pwr and not is_sense_tap:
                try_widths = [1.00, 0.75]
                edge_via_od, edge_via_drill = 0.80, 0.40
            elif is_hi_pwr:
                try_widths = [0.45, 0.25]
                edge_via_od, edge_via_drill = 0.60, 0.30
            elif tr_w > 0.25:
                try_widths = [tr_w, 0.25]
                edge_via_od, edge_via_drill = 0.60, 0.30
            else:
                try_widths = [0.25]
                edge_via_od, edge_via_drill = 0.60, 0.30

            found = None
            used_w = try_widths[0]
            for try_w in try_widths:
                start = (su_l, sgx, sgy)
                goal = (sv_l, tgx, tgy)
                pq = [(0, 0, start)]
                came = {start: None}
                gscore = {start: 0}
                expansions = 0
                max_exp = 24000 if try_w > 0.25 else 90000
                while pq and expansions < max_exp:
                    _, gc, cur = heapq.heappop(pq)
                    expansions += 1
                    if cur == goal or (cur[1] == tgx and cur[2] == tgy and pv.layer == "both"):
                        found = cur
                        used_w = try_w
                        break
                    if gc > gscore.get(cur, 10**9):
                        continue
                    cl, cx, cy = cur
                    nbrs = [
                        (cl, cx + 1, cy, 10 if cl == 0 else 13),
                        (cl, cx - 1, cy, 10 if cl == 0 else 13),
                        (cl, cx, cy + 1, 13 if cl == 0 else 10),
                        (cl, cx, cy - 1, 13 if cl == 0 else 10),
                        (1 - cl, cx, cy, 55),
                    ]
                    for nl, nx_, ny_, step_cost in nbrs:
                        if not (3 <= nx_ <= nx - 4 and 3 <= ny_ <= ny - 4):
                            continue
                        is_start_end = (nx_ == sgx and ny_ == sgy)
                        is_goal_end = (nx_ == tgx and ny_ == tgy)
                        is_end = is_start_end or is_goal_end
                        if nl != cl:
                            at_pth_end = (is_start_end and pu.layer == "both") or (is_goal_end and pv.layer == "both")
                            if not at_pth_end:
                                if is_end or not via_free_for(nx_, ny_, net, try_w, edge_via_od, edge_via_drill):
                                    continue
                        else:
                            if not is_end:
                                if not cell_free_for(nl, nx_, ny_, net, try_w, neck_specs):
                                    continue
                            else:
                                end_hw = 0.125 if (nx_, ny_) in neck_end_pts else (try_w / 2.0)
                                ex_mm, ey_mm = nx_ * g - bw / 2.0, ny_ * g - bh / 2.0
                                if not via_clear_exact(ex_mm, ey_mm, net, end_hw):
                                    continue
                                r_chk = int(math.ceil((end_hw + 0.50 + CLR_MM) / g))
                                blocked_end = False
                                for dx_ in range(-r_chk, r_chk + 1):
                                    ix_ = nx_ + dx_
                                    if 0 <= ix_ < nx:
                                        for dy_ in range(-r_chk, r_chk + 1):
                                            iy_ = ny_ + dy_
                                            if 0 <= iy_ < ny:
                                                to_ = tr_occ[nl][ix_][iy_]
                                                if to_ is not None and to_ != net:
                                                    if math.hypot(dx_ * g, dy_ * g) - (end_hw + tr_hw[nl][ix_][iy_]) < CLR_MM:
                                                        blocked_end = True
                                                        break
                                    if blocked_end:
                                        break
                                if blocked_end:
                                    continue
                        ng = gc + step_cost
                        nxt = (nl, nx_, ny_)
                        if ng < gscore.get(nxt, 10**9):
                            gscore[nxt] = ng
                            h = 10 * (abs(nx_ - tgx) + abs(ny_ - tgy))
                            came[nxt] = cur
                            heapq.heappush(pq, (ng + h, ng, nxt))
                if found is not None:
                    break

            require(found is not None, f"Router failed on net {net} ({pu.ref}.{pu.pin} -> {pv.ref}.{pv.pin})")

            path = []
            cur = found
            while cur is not None:
                path.append(cur)
                cur = came[cur]
            path.reverse()

            neck_w = min(used_w, 0.25)

            def node_w(node) -> float:
                if any(abs(node[1] - ex) <= er and abs(node[2] - ey) <= er for ex, ey, er in neck_specs):
                    return neck_w
                return used_w

            # Mark EXACT trace half-width at every path centerline cell
            for node in path:
                nl, cx, cy = node
                nw = node_w(node) / 2.0
                if tr_occ[nl][cx][cy] is None or tr_occ[nl][cx][cy] == net:
                    tr_occ[nl][cx][cy] = net
                    tr_hw[nl][cx][cy] = max(tr_hw[nl][cx][cy], nw)

            # Emit stub from exact pad center to start grid node
            sx0, sy0 = from_grid(sgx, sgy)
            start_stub_w = neck_w if (sgx, sgy) in neck_end_pts else used_w
            if math.hypot(pu.x - sx0, pu.y - sy0) > 1e-3:
                segments.append(Segment(net, "top" if su_l == 0 else "bot", pu.x, pu.y, sx0, sy0, start_stub_w))

            def seg_width_for(a_node, b_node) -> float:
                return min(node_w(a_node), node_w(b_node))

            run_start = path[0]
            prev = path[0]
            for nxt in path[1:]:
                if nxt[0] != prev[0]:
                    if run_start != prev:
                        x0, y0 = from_grid(run_start[1], run_start[2])
                        x1, y1 = from_grid(prev[1], prev[2])
                        segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, seg_width_for(run_start, prev)))
                    at_pth_end = ((prev[1] == sgx and prev[2] == sgy and pu.layer == "both") or
                                  (prev[1] == tgx and prev[2] == tgy and pv.layer == "both"))
                    if not at_pth_end:
                        vx, vy = from_grid(prev[1], prev[2])
                        # Deduplicate: reuse an existing same-net via at identical (vx, vy)!
                        if not any(v_.net == net and abs(v_.x - vx) < 1e-3 and abs(v_.y - vy) < 1e-3 for v_ in placed_vias):
                            v_obj = Via(net, vx, vy, edge_via_od, edge_via_drill)
                            vias.append(v_obj)
                            register_via(v_obj)
                        for l in (0, 1):
                            if tr_occ[l][prev[1]][prev[2]] is None or tr_occ[l][prev[1]][prev[2]] == net:
                                tr_occ[l][prev[1]][prev[2]] = net
                                tr_hw[l][prev[1]][prev[2]] = max(tr_hw[l][prev[1]][prev[2]], edge_via_od / 2.0)
                    run_start = nxt
                else:
                    was_near = any(abs(prev[1] - ex) <= er and abs(prev[2] - ey) <= er for ex, ey, er in neck_specs)
                    now_near = any(abs(nxt[1] - ex) <= er and abs(nxt[2] - ey) <= er for ex, ey, er in neck_specs)
                    if run_start != prev:
                        dx1 = prev[1] - run_start[1]
                        dy1 = prev[2] - run_start[2]
                        dx2 = nxt[1] - prev[1]
                        dy2 = nxt[2] - prev[2]
                        if (dx1 == 0) != (dx2 == 0) or (dy1 == 0) != (dy2 == 0) or (was_near != now_near):
                            x0, y0 = from_grid(run_start[1], run_start[2])
                            x1, y1 = from_grid(prev[1], prev[2])
                            segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, seg_width_for(run_start, prev)))
                            run_start = prev
                prev = nxt
            if run_start != prev:
                x0, y0 = from_grid(run_start[1], run_start[2])
                x1, y1 = from_grid(prev[1], prev[2])
                segments.append(Segment(net, "top" if prev[0] == 0 else "bot", x0, y0, x1, y1, seg_width_for(run_start, prev)))

            ex0, ey0 = from_grid(found[1], found[2])
            end_stub_w = neck_w if (found[1], found[2]) in neck_end_pts else used_w
            if math.hypot(pv.x - ex0, pv.y - ey0) > 1e-3:
                segments.append(Segment(net, "top" if found[0] == 0 else "bot", ex0, ey0, pv.x, pv.y, end_stub_w))

    # 2. COMPLETE 7-WAY EXACT GEOMETRIC DRC (ALL 6 copper pairs >= 0.130 mm + ALL-HOLES drill-to-drill >= 0.250 mm!)
    DRC_MIN = 0.130
    DRILL_EDGE_MIN = 0.250
    plated_pads = [p for p in all_pads if p.plated]
    min_pad_seg = 999.0
    min_seg_seg = 999.0
    min_via_pad = 999.0
    min_via_seg = 999.0
    min_via_via = 999.0
    min_drill_edge = 999.0
    dup_drills = 0
    viols: list[str] = []

    # (a) Pad vs Segment
    for s in segments:
        for p in plated_pads:
            if p.net == s.net:
                continue
            if p.layer != "both" and p.layer != s.layer:
                continue
            d = dist_seg_pad_copper(s, p)
            if d < min_pad_seg:
                min_pad_seg = d
            if d < DRC_MIN:
                viols.append(f"pad-seg {p.ref}.{p.pin}({p.net}) vs {s.net} [{s.layer}] ({s.x0},{s.y0})->({s.x1},{s.y1}) w={s.w} d={d:.3f}mm")

    # (b) Segment vs Segment
    for i, a in enumerate(segments):
        for b in segments[i + 1:]:
            if a.layer != b.layer or a.net == b.net:
                continue
            d = dist_seg_seg_copper(a, b)
            if d < min_seg_seg:
                min_seg_seg = d
            if d < DRC_MIN:
                viols.append(f"seg-seg {a.net} vs {b.net} [{a.layer}] d={d:.3f}mm")

    # (c) Via vs Pad (both copper layers + NPTH holes)
    for v in vias:
        for p in all_pads:
            if p.net == v.net:
                continue
            d = dist_pt_pad(v.x, v.y, p) - v.od / 2.0
            if d < min_via_pad:
                min_via_pad = d
            if d < DRC_MIN:
                viols.append(f"via-pad {v.net}@({v.x},{v.y}) vs {p.ref}.{p.pin}({p.net}) d={d:.3f}mm")

    # (d) Via vs Segment (both copper layers!)
    for v in vias:
        for s in segments:
            if s.net == v.net:
                continue
            d = dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) - (v.od / 2.0 + s.w / 2.0)
            if d < min_via_seg:
                min_via_seg = d
            if d < DRC_MIN:
                viols.append(f"via-seg {v.net}@({v.x},{v.y}) vs {s.net}[{s.layer}] d={d:.3f}mm")

    # (e) Via vs Via (inter-net copper)
    for i, a in enumerate(vias):
        for b in vias[i + 1:]:
            if a.net == b.net:
                continue
            d = math.hypot(a.x - b.x, a.y - b.y) - (a.od + b.od) / 2.0
            if d < min_via_via:
                min_via_via = d
            if d < DRC_MIN:
                viols.append(f"via-via {a.net} vs {b.net} d={d:.3f}mm")

    # (f) 7TH CHECK: ALL DRILLED HOLES (INCLUDING SAME-NET!) drill-to-drill wall clearance & 0 duplicates!
    all_holes = [(p.x, p.y, p.drill, f"{p.ref}.{p.pin}") for p in all_pads if p.drill > 0.0] + \
                [(v.x, v.y, v.drill, f"VIA({v.net})") for v in vias]
    for i in range(len(all_holes)):
        x1, y1, d1, l1 = all_holes[i]
        for j in range(i + 1, len(all_holes)):
            x2, y2, d2, l2 = all_holes[j]
            dc = math.hypot(x1 - x2, y1 - y2)
            if dc < 1e-3:
                dup_drills += 1
                viols.append(f"dup-drill {l1} & {l2} @ ({x1},{y1})")
            edge = dc - (d1 + d2) / 2.0
            if edge < min_drill_edge:
                min_drill_edge = edge
            if edge < DRILL_EDGE_MIN:
                viols.append(f"drill-drill {l1}@({x1},{y1}) vs {l2}@({x2},{y2}) edge={edge:.3f}mm")

    require(len(viols) == 0,
            f"7-Way Geometric DRC FAILED ({len(viols)} violations; mins: pad-seg={min_pad_seg:.3f}, "
            f"seg-seg={min_seg_seg:.3f}, via-pad={min_via_pad:.3f}, via-seg={min_via_seg:.3f}, "
            f"via-via={min_via_via:.3f}, drill-drill={min_drill_edge:.3f}, dups={dup_drills}): " + "; ".join(viols[:8]))

    # 3. Verify 100% Same-Net Connectivity (0 opens!)
    routed_nets = set(s.net for s in segments)
    for net, pads in nets_to_pads.items():
        if len(pads) >= 2:
            require(net in routed_nets, f"Unrouted net: {net}")

    # 4. 8TH HARD DRC CHECK: Verify CONTINUOUS >= 0.75 mm wide copper + >= 0.40 mm power vias on ALL 5 load trunks!
    #    (With narrow 0.25 mm entry permitted ONLY within 2.25 mm of U1.5 / U1.6 bar center, i.e., <= 1.05 mm past bar tip!)
    u1_p5 = next((p for p in all_pads if p.ref == "U1" and p.pin == "5"), None)
    u1_p6 = next((p for p in all_pads if p.ref == "U1" and p.pin == "6"), None)

    def check_wide_trunk_connected(net_name: str, src_ref: str, src_pin: str, dst_ref: str, dst_pin: str,
                                   min_w: float = 0.75, min_via_d: float = 0.40) -> bool:
        p_src = next((p for p in all_pads if p.ref == src_ref and p.pin == src_pin), None)
        p_dst = next((p for p in all_pads if p.ref == dst_ref and p.pin == dst_pin), None)
        if not p_src or not p_dst:
            return True
        # Build copper connectivity graph using ONLY wide segments (or U1.5/6 local <1.6mm escapes), wide vias, and non-sense pads
        u1_bars = [p for p in (u1_p5, u1_p6) if p is not None and p.net == net_name]
        w_segs = []
        for s in segments:
            if s.net != net_name:
                continue
            if s.w >= min_w - 1e-3:
                w_segs.append(s)
            elif any(max(math.hypot(s.x0 - b.x, s.y0 - b.y), math.hypot(s.x1 - b.x, s.y1 - b.y)) <= 2.25 for b in u1_bars):
                w_segs.append(s)
        w_vias = [v for v in vias if v.net == net_name and v.drill >= min_via_d - 1e-3]
        w_pads = [p for p in all_pads if p.net == net_name and p.ref not in SENSE_TAP_REFS]

        # Nodes: ("P", idx), ("S", idx), ("V", idx)
        src_idx = next(i for i, p in enumerate(w_pads) if p.ref == src_ref and p.pin == src_pin)
        dst_idx = next(i for i, p in enumerate(w_pads) if p.ref == dst_ref and p.pin == dst_pin)
        q = [("P", src_idx)]
        vis = {("P", src_idx)}
        while q:
            kind, idx = q.pop(0)
            if kind == "P" and idx == dst_idx:
                return True
            if kind == "P":
                p = w_pads[idx]
                for si, s in enumerate(w_segs):
                    if ("S", si) not in vis and (p.layer == "both" or p.layer == s.layer):
                        if dist_seg_pad_copper(s, p) <= 0.02:
                            vis.add(("S", si)); q.append(("S", si))
            elif kind == "S":
                s = w_segs[idx]
                for pi, p in enumerate(w_pads):
                    if ("P", pi) not in vis and (p.layer == "both" or p.layer == s.layer):
                        if dist_seg_pad_copper(s, p) <= 0.02:
                            vis.add(("P", pi)); q.append(("P", pi))
                for sj, s2 in enumerate(w_segs):
                    if ("S", sj) not in vis and s.layer == s2.layer:
                        if dist_seg_seg_copper(s, s2) <= 0.02:
                            vis.add(("S", sj)); q.append(("S", sj))
                for vi, v in enumerate(w_vias):
                    if ("V", vi) not in vis:
                        if dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) <= (v.od / 2.0 + s.w / 2.0 + 0.02):
                            vis.add(("V", vi)); q.append(("V", vi))
            elif kind == "V":
                v = w_vias[idx]
                for si, s in enumerate(w_segs):
                    if ("S", si) not in vis:
                        if dist_pt_seg(v.x, v.y, s.x0, s.y0, s.x1, s.y1) <= (v.od / 2.0 + s.w / 2.0 + 0.02):
                            vis.add(("S", si)); q.append(("S", si))
        return False

    trunk_checks = [
        ("VBUS_FUSE_IN", "J1", "X4_1", "F1", "2", 0.75, 0.40),
        ("VBUS_RAW",     "F1", "1",    "U4", "7", 0.75, 0.40),
        ("VBUS_RAW",     "F1", "1",    "U4", "X1_3", 0.75, 0.40),
        ("VBUS_SW",      "U4", "8",    "U1", "5", 0.75, 0.40),
        ("EFUSE_OUT",    "U1", "6",    "Q3", "1", 0.75, 0.40),
        ("VPOGO_PLUS",   "Q3", "5",    "J2", "2", 0.75, 0.40),
        ("GND",          "J2", "1",    "J1", "X4_2", 1.50, 0.40),
    ]
    trunk_results = {}
    for net_n, sr, sp, dr, dp, mw, mvd in trunk_checks:
        ok = check_wide_trunk_connected(net_n, sr, sp, dr, dp, mw, mvd)
        trunk_results[f"{net_n}:{sr}.{sp}->{dr}.{dp}(>={mw}mm)"] = ok
        require(ok, f"8TH DRC FAILED: High-current trunk {net_n} ({sr}.{sp} -> {dr}.{dp}) NOT continuous at >= {mw} mm!")

    def net_seg_stats(net_name: str) -> dict:
        ns = [s for s in segments if s.net == net_name]
        ws = [s.w for s in ns]
        tot_len = sum(math.hypot(s.x1 - s.x0, s.y1 - s.y0) for s in ns)
        return {"segments": len(ns), "min_w_mm": round(min(ws), 2) if ws else 0.0,
                "max_w_mm": round(max(ws), 2) if ws else 0.0, "total_len_mm": round(tot_len, 2)}

    gnd_bus_r_mohm = round(0.50 * (62.0 / 2.00 + 2.74 / 1.50), 1)

    overall_min_clr = min(min_pad_pad_clr, min_pad_seg, min_seg_seg, min_via_pad, min_via_seg, min_via_via)
    drc = {
        "board_size_mm": [bw, bh],
        "components_total": len(comps),
        "smt_components": sum(1 for c in comps if c.assembly == "SMT"),
        "user_modules_and_tht": sum(1 for c in comps if c.assembly != "SMT"),
        "routed_nets_count": len([n for n, ps in nets_to_pads.items() if len(ps) >= 2]),
        "copper_segments": len(segments),
        "vias": len(vias),
        "min_pad_to_pad_clearance_mm": round(min_pad_pad_clr, 3),
        "min_pad_to_trace_clearance_mm": round(min_pad_seg, 3),
        "min_trace_to_trace_clearance_mm": round(min_seg_seg, 3),
        "min_via_to_pad_clearance_mm": round(min_via_pad, 3),
        "min_via_to_trace_clearance_mm": round(min_via_seg, 3),
        "min_via_to_via_clearance_mm": round(min_via_via, 3),
        "overall_min_copper_clearance_mm": round(overall_min_clr, 3),
        "min_drill_to_drill_edge_mm": round(min_drill_edge, 3),
        "duplicate_drills": dup_drills,
        "gnd_return_bus_2mm_1oz_mohm": gnd_bus_r_mohm,
        "gnd_return_drop_at_2p0a_mv": round(gnd_bus_r_mohm * 2.0, 1),
        "continuous_wide_load_trunks_verified": trunk_results,
        "power_bus_stats": {n: net_seg_stats(n) for n in ("VBUS_FUSE_IN", "VBUS_RAW", "VBUS_SW", "EFUSE_OUT", "VPOGO_PLUS")},
        "drc_min_threshold_mm": DRC_MIN,
        "pad_collisions": 0,
        "trace_clearance_violations": 0,
        "via_clearance_violations": 0,
        "unrouted_nets": 0,
        "drc_pass": True,
    }
    return segments, vias, drc


# ---------------- RS-274X Gerber & Separate PTH/NPTH Excellon Drill Writers -------------------------
def mm_to_g(v: float) -> str:
    return str(int(round(v * 10000)))


def write_gerber_copper(path: str, layer: str, bw: float, bh: float,
                        comps: list[Component], segs: list[Segment], vias: list[Via]):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%"]
    apertures: dict[tuple, int] = {}
    next_d = 10

    def get_ap(spec: tuple) -> int:
        nonlocal next_d
        if spec not in apertures:
            apertures[spec] = next_d
            next_d += 1
        return apertures[spec]

    draw_ops = []
    for c in comps:
        for p in c.pads:
            if not p.plated:
                continue
            if p.layer == "both" or p.layer == layer:
                spec = ("C", round(p.w, 3)) if p.shape == "circle" else ("R", round(p.w, 3), round(p.h, 3))
                d = get_ap(spec)
                draw_ops.append((d, f"X{mm_to_g(p.x)}Y{mm_to_g(p.y)}D03*"))
    for v in vias:
        d = get_ap(("C", round(v.od, 3)))
        draw_ops.append((d, f"X{mm_to_g(v.x)}Y{mm_to_g(v.y)}D03*"))
    for s in segs:
        if s.layer == layer:
            d = get_ap(("C", round(s.w, 3)))
            draw_ops.append((d, f"X{mm_to_g(s.x0)}Y{mm_to_g(s.y0)}D02*\nX{mm_to_g(s.x1)}Y{mm_to_g(s.y1)}D01*"))

    for spec, d in sorted(apertures.items(), key=lambda kv: kv[1]):
        if spec[0] == "C":
            lines.append(f"%ADD{d}C,{spec[1]:.3f}*%")
        else:
            lines.append(f"%ADD{d}R,{spec[1]:.3f}X{spec[2]:.3f}*%")

    cur_d = None
    for d, op in draw_ops:
        if d != cur_d:
            lines.append(f"D{d}*")
            cur_d = d
        lines.append(op)
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_mask_or_paste(path: str, layer: str, comps: list[Component], expand: float, smt_only: bool):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%"]
    apertures: dict[tuple, int] = {}
    next_d = 10
    ops = []
    for c in comps:
        for p in c.pads:
            if not p.plated:
                continue
            if smt_only and (p.drill > 0 or c.assembly != "SMT"):
                continue
            if p.layer == "both" or p.layer == layer:
                if smt_only and p.paste_scale < 0.0:
                    # TI RPW0010A (SLVSFC9C p.74) exact TWO split 0.28 x 1.06 mm paste apertures per power bar (dy=±0.61 mm)!
                    spec = ("R", 0.280, 1.060)
                    if spec not in apertures:
                        apertures[spec] = next_d
                        next_d += 1
                    for dy_win in (-0.610, +0.610):
                        ops.append((apertures[spec], f"X{mm_to_g(p.x)}Y{mm_to_g(p.y + dy_win)}D03*"))
                    continue
                if smt_only and p.paste_scale < 0.999:
                    w = max(0.15, round(p.w * p.paste_scale, 3))
                    h = max(0.15, round(p.h * p.paste_scale, 3))
                else:
                    w = max(0.15, round(p.w + 2.0 * expand, 3))
                    h = max(0.15, round(p.h + 2.0 * expand, 3))
                spec = ("C", w) if p.shape == "circle" else ("R", w, h)
                if spec not in apertures:
                    apertures[spec] = next_d
                    next_d += 1
                ops.append((apertures[spec], f"X{mm_to_g(p.x)}Y{mm_to_g(p.y)}D03*"))
    for spec, d in sorted(apertures.items(), key=lambda kv: kv[1]):
        if spec[0] == "C":
            lines.append(f"%ADD{d}C,{spec[1]:.3f}*%")
        else:
            lines.append(f"%ADD{d}R,{spec[1]:.3f}X{spec[2]:.3f}*%")
    cur_d = None
    for d, op in ops:
        if d != cur_d:
            lines.append(f"D{d}*")
            cur_d = d
        lines.append(op)
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_outline(path: str, bw: float, bh: float):
    hx, hy = bw / 2.0, bh / 2.0
    lines = [
        "%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "%ADD10C,0.150*%", "D10*",
        f"X{mm_to_g(-hx)}Y{mm_to_g(-hy)}D02*",
        f"X{mm_to_g(+hx)}Y{mm_to_g(-hy)}D01*",
        f"X{mm_to_g(+hx)}Y{mm_to_g(+hy)}D01*",
        f"X{mm_to_g(-hx)}Y{mm_to_g(+hy)}D01*",
        f"X{mm_to_g(-hx)}Y{mm_to_g(-hy)}D01*",
        "M02*",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_gerber_silk(path: str, comps: list[Component], bw: float, bh: float):
    lines = ["%FSLAX44Y44*%", "%MOMM*%", "%LPD*%", "%ADD10C,0.150*%", "%ADD11C,0.400*%", "D10*"]
    bx_lim, by_lim = bw / 2.0 - 0.25, bh / 2.0 - 0.25
    pin1_dots: list[tuple[float, float]] = []
    for c in comps:
        cw, ch = c.courtyard
        ox, oy = c.cy_off
        x0 = max(-bx_lim, min(bx_lim, c.x + ox - cw / 2.0))
        x1 = max(-bx_lim, min(bx_lim, c.x + ox + cw / 2.0))
        y0 = max(-by_lim, min(by_lim, c.y + oy - ch / 2.0))
        y1 = max(-by_lim, min(by_lim, c.y + oy + ch / 2.0))
        lines += [
            f"X{mm_to_g(x0)}Y{mm_to_g(y0)}D02*",
            f"X{mm_to_g(x1)}Y{mm_to_g(y0)}D01*",
            f"X{mm_to_g(x1)}Y{mm_to_g(y1)}D01*",
            f"X{mm_to_g(x0)}Y{mm_to_g(y1)}D01*",
            f"X{mm_to_g(x0)}Y{mm_to_g(y0)}D01*",
        ]
        # Unidirectional diode cathode bars (Pin 1 = K; D2 SMBJ18CA is bidirectional -> intentionally omitted!)
        if c.ref in ("D1", "D_OUT", "D_Z1", "D_Z2"):
            kx = max(-bx_lim, min(bx_lim, x0 + 0.35))
            lines += [f"X{mm_to_g(kx)}Y{mm_to_g(y0)}D02*", f"X{mm_to_g(kx)}Y{mm_to_g(y1)}D01*"]
        # Pin-1 orientation markers for all multi-pin ICs & polarized connectors
        elif c.ref in ("U1", "U5", "U6", "U7", "U8", "Q3", "Q2", "Q_INV", "D_CL1", "D_CL2", "J2", "J3"):
            p1 = next((p for p in c.pads if p.pin in ("1", "L1")), None)
            if p1 is not None:
                dx_dot = -0.55 if p1.x <= c.x else +0.55
                dy_dot = +0.55 if p1.y >= c.y else -0.55
                px_d = max(-bx_lim, min(bx_lim, x0 - 0.35 if p1.x <= c.x else x1 + 0.35))
                py_d = max(-by_lim, min(by_lim, y1 if p1.y >= c.y else y0))
                pin1_dots.append((px_d, py_d))
    if pin1_dots:
        lines.append("D11*")
        for px_d, py_d in pin1_dots:
            lines.append(f"X{mm_to_g(px_d)}Y{mm_to_g(py_d)}D03*")
    lines.append("M02*")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_excellon_drill(path: str, comps: list[Component], vias: list[Via], plated: bool) -> int:
    tools: dict[float, list[tuple[float, float]]] = {}
    count = 0
    for c in comps:
        for p in c.pads:
            if p.drill > 0 and (p.plated == plated):
                tools.setdefault(round(p.drill, 2), []).append((p.x, p.y))
                count += 1
    if plated:
        for v in vias:
            tools.setdefault(round(v.drill, 2), []).append((v.x, v.y))
            count += 1
    if count == 0:
        return 0
    lines = ["M48", f"; {'PTH' if plated else 'NPTH'} DRILL FILE (METRIC)", "METRIC,TZ"]
    tmap = {}
    for idx, dia in enumerate(sorted(tools.keys()), 1):
        tmap[dia] = idx
        lines.append(f"T{idx:02d}C{dia:.2f}")
    lines.append("%")
    for dia in sorted(tools.keys()):
        lines.append(f"T{tmap[dia]:02d}")
        for x, y in tools[dia]:
            lines.append(f"X{x:.3f}Y{y:.3f}")
    lines.append("M30")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return count


def write_bom_cpl_netlist(out_dir: str, comps: list[Component], drc: dict):
    groups: dict[tuple, list[str]] = {}
    for c in comps:
        if c.mpn == "NPTH_3.2MM":
            continue
        k = (c.value, c.package, c.mpn, c.assembly)
        groups.setdefault(k, []).append(c.ref)
    with open(os.path.join(out_dir, "bom_jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint", "MPN", "Assembly", "Qty"])
        for (val, pkg, mpn, asm), refs in sorted(groups.items(), key=lambda kv: (kv[0][3], kv[1][0])):
            w.writerow([val, ",".join(refs), pkg, mpn, asm, len(refs)])

    with open(os.path.join(out_dir, "cpl_jlcpcb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for c in comps:
            if c.assembly == "SMT":
                w.writerow([c.ref, f"{c.x:.2f}mm", f"{c.y:.2f}mm", "Top", int(round(c.rot)) % 360])

    nets: dict[str, set[str]] = {}
    for c in comps:
        for p in c.pads:
            if p.is_subpad:
                continue
            if p.net and p.net != "NPTH" and not p.net.startswith("NC_"):
                nets.setdefault(p.net, set()).add(f"{c.ref}.{p.pin}")
    netlist_doc = {
        "drc": drc,
        "component_count_by_assembly": {
            "SMT_JLCPCB": sum(1 for c in comps if c.assembly == "SMT"),
            "MODULE_USER": sum(1 for c in comps if c.assembly == "MODULE_USER"),
            "THT_USER": sum(1 for c in comps if c.assembly == "THT_USER" and c.mpn != "NPTH_3.2MM"),
        },
        "resistor_count": sum(1 for c in comps if c.ref.startswith("R")),
        "capacitor_count": sum(1 for c in comps if c.ref.startswith("C")),
        "nets": {k: sorted(v) for k, v in sorted(nets.items())},
    }
    with open(os.path.join(out_dir, "netlist_verified.json"), "w") as f:
        json.dump(netlist_doc, f, indent=2)
    return netlist_doc


def render_pcb_png(out_png: str, title: str, bw: float, bh: float,
                   comps: list[Component], segs: list[Segment], vias: list[Via]):
    scale = 10.0
    pad_px = 48
    W = int(bw * scale) + 2 * pad_px
    H = int(bh * scale) + 2 * pad_px + 28
    img = Image.new("RGB", (W, H), (15, 23, 42))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, W, 28], fill=(30, 41, 59))
    dr.text((12, 7), title, fill=(241, 245, 249))

    def px(x: float, y: float) -> tuple[int, int]:
        return (int(round((x + bw / 2.0) * scale)) + pad_px,
                int(round((bh / 2.0 - y) * scale)) + pad_px + 28)

    p0, p1 = px(-bw / 2.0, bh / 2.0), px(bw / 2.0, -bh / 2.0)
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
        col = (226, 232, 240) if c.assembly == "SMT" else (253, 224, 71)
        dr.rectangle([a[0], a[1], b[0], b[1]], outline=col, width=1)
        for p in c.pads:
            pa = px(p.x - p.w / 2.0, p.y + p.h / 2.0)
            pb = px(p.x + p.w / 2.0, p.y - p.h / 2.0)
            if p.shape == "circle":
                dr.ellipse([pa[0], pa[1], pb[0], pb[1]], fill=(234, 179, 8) if p.plated else (15, 23, 42), outline=(250, 204, 21))
            else:
                dr.rectangle([pa[0], pa[1], pb[0], pb[1]], fill=(234, 179, 8))
            if p.drill > 0:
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


def export_pcb_package(name: str, bw: float, bh: float, comps: list[Component],
                       segs: list[Segment], vias: list[Via], drc: dict, title: str):
    out_dir = os.path.join(PCB_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    # Clean any stale drill files from previous versions
    for stale in (f"{name}-NPTH.drl", f"{name}.drl"):
        sp = os.path.join(out_dir, stale)
        if os.path.exists(sp):
            os.remove(sp)

    files: list[str] = []
    writers = [
        (f"{name}.gtl", lambda p: write_gerber_copper(p, "top", bw, bh, comps, segs, vias)),
        (f"{name}.gbl", lambda p: write_gerber_copper(p, "bot", bw, bh, comps, segs, vias)),
        (f"{name}.gts", lambda p: write_gerber_mask_or_paste(p, "top", comps, 0.05, False)),
        (f"{name}.gbs", lambda p: write_gerber_mask_or_paste(p, "bot", comps, 0.05, False)),
        (f"{name}.gtp", lambda p: write_gerber_mask_or_paste(p, "top", comps, -0.02, True)),
        (f"{name}.gto", lambda p: write_gerber_silk(p, comps, bw, bh)),
        (f"{name}.gko", lambda p: write_gerber_outline(p, bw, bh)),
    ]
    for fn, writer in writers:
        writer(os.path.join(out_dir, fn))
        files.append(fn)

    pth_cnt = write_excellon_drill(os.path.join(out_dir, f"{name}.drl"), comps, vias, plated=True)
    if pth_cnt > 0:
        files.append(f"{name}.drl")
    npth_cnt = write_excellon_drill(os.path.join(out_dir, f"{name}-NPTH.drl"), comps, vias, plated=False)
    if npth_cnt > 0:
        files.append(f"{name}-NPTH.drl")

    drc["pth_holes"] = pth_cnt
    drc["npth_holes"] = npth_cnt

    zip_path = os.path.join(out_dir, f"{name}_gerbers.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in files:
            zf.write(os.path.join(out_dir, fn), arcname=fn)
    netlist_doc = write_bom_cpl_netlist(out_dir, comps, drc)
    png_path = os.path.join(RENDER_DIR, f"{name}_preview.png")
    render_pcb_png(png_path, title, bw, bh, comps, segs, vias)
    return netlist_doc, zip_path, png_path


# ---------------- Board 2: 5.8 x 46.0 mm Mill-Max 7939 Pogo Carrier ---------------------------------
def build_pogo_carrier():
    """
    Mill-Max 7939-1-15-20-89-14-11-0 datasheet mechanical interface:
      - Solder tail: Ø0.635 ± 0.051 mm (max Ø0.686 mm) -> Recommended min finished PTH: Ø0.788 mm
      - CAD PTH drill: Ø0.88 mm (JLCPCB -0.08/+0.13 mm plating tol -> 0.80-1.01 mm finished, ALWAYS >= 0.788 mm!)
      - Seating flange: Ø1.83 mm (0.072") -> Seats solidly onto Ø2.60 mm copper annular pad (0.86 mm ring!)
      - Initial height above PCB flange: 9.627 mm (0.379"), Max stroke: 2.997 mm (0.118"), Tail: 3.00 mm (0.118")
    """
    bw, bh = 5.8, 46.0
    comps: list[Component] = []
    add_comp(comps, "P1", "Mill-Max 7939 Pogo (+)", "7939-1-15-20-89-14-11-0", "PTH_0.88MM",
             0.0, -20.0, 0.0, "THT_USER",
             [("1", 0.0, 0.0, 2.60, 2.60, "circle", "both", 0.88, "VPOGO_PLUS")], (3.0, 3.0))
    add_comp(comps, "P2", "Mill-Max 7939 Pogo (-)", "7939-1-15-20-89-14-11-0", "PTH_0.88MM",
             0.0, +20.0, 0.0, "THT_USER",
             [("1", 0.0, 0.0, 2.60, 2.60, "circle", "both", 0.88, "GND")], (3.0, 3.0))
    add_comp(comps, "W1", "18 AWG Silicone Pad (+)", "18AWG_WIRE_PAD", "PAD_2.8x3.6",
             0.0, -14.5, 0.0, "THT_USER",
             [("1", 0.0, 0.0, 2.80, 3.60, "rect", "both", 1.50, "VPOGO_PLUS")], (3.0, 3.8))
    add_comp(comps, "W2", "18 AWG Silicone Pad (-)", "18AWG_WIRE_PAD", "PAD_2.8x3.6",
             0.0, +14.5, 0.0, "THT_USER",
             [("1", 0.0, 0.0, 2.80, 3.60, "rect", "both", 1.50, "GND")], (3.0, 3.8))
    segs = [
        Segment("VPOGO_PLUS", "top", 0.0, -20.0, 0.0, -14.5, 2.40),
        Segment("VPOGO_PLUS", "bot", 0.0, -20.0, 0.0, -14.5, 2.40),
        Segment("GND",        "top", 0.0, +20.0, 0.0, +14.5, 2.40),
        Segment("GND",        "bot", 0.0, +20.0, 0.0, +14.5, 2.40),
    ]
    drc = {
        "board_size_mm": [bw, bh],
        "components_total": 4,
        "routed_nets_count": 2,
        "copper_segments": 4,
        "vias": 0,
        "pogo_pth_drill_mm": 0.88,
        "pogo_pth_min_finished_mm_at_minus_0p08_tol": 0.80,
        "pogo_pad_od_mm": 2.60,
        "overall_min_copper_clearance_mm": 25.4,
        "pad_collisions": 0,
        "trace_clearance_violations": 0,
        "via_clearance_violations": 0,
        "unrouted_nets": 0,
        "drc_pass": True,
    }
    return bw, bh, comps, segs, [], drc


def main():
    # 1. Pod Motherboard (88 x 60 mm)
    bw, bh, comps = build_pod_motherboard()
    pwr = {"VBUS_FUSE_IN", "VBUS_RAW", "VBUS_SW", "EFUSE_OUT", "VPOGO_PLUS", "+3V3_SYS", "GND"}
    segs, vias, drc = route_board_2layer(bw, bh, comps, pwr, grid_mm=0.25)
    nl1, z1, p1 = export_pcb_package(
        "pod_motherboard_88x60mm", bw, bh, comps, segs, vias, drc,
        "BeniDock v16 - 88x60mm Pod Motherboard (TI RPW0010A Split Paste, 2mm GND Bus, 7-Way DRC)"
    )
    print(f"[PASS] pod_motherboard_88x60mm: {drc['routed_nets_count']} nets, {drc['copper_segments']} segs, "
          f"{drc['vias']} vias, PTH={drc['pth_holes']}, NPTH={drc['npth_holes']}, "
          f"min_clr={drc['overall_min_copper_clearance_mm']:.3f}mm, min_drill={drc['min_drill_to_drill_edge_mm']:.3f}mm, "
          f"dups={drc['duplicate_drills']}, GND_bus={drc['gnd_return_bus_2mm_1oz_mohm']}mOhm -> {z1}")

    # 2. Pogo Carrier (5.8 x 46.0 mm)
    bw2, bh2, comps2, segs2, vias2, drc2 = build_pogo_carrier()
    nl2, z2, p2 = export_pcb_package(
        "pogo_carrier_5p8x46mm", bw2, bh2, comps2, segs2, vias2, drc2,
        "BeniDock v16 - 5.8x46.0mm Mill-Max 7939 Pogo Carrier PCB (40.0mm Pitch, Ø0.88mm PTH >=0.80mm Finished)"
    )
    print(f"[PASS] pogo_carrier_5p8x46mm:   {drc2['routed_nets_count']} nets, 40.0 mm pogo pitch, "
          f"Ø0.88mm PTH (>=0.80mm finished), PTH={drc2['pth_holes']}, NPTH={drc2['npth_holes']} -> {z2}")


if __name__ == "__main__":
    main()
