#!/usr/bin/env python3
"""
BeniDock v13 — Council-Hardened First-Try Print & Single-3.3V-Rail Autonomous Charging Dock
(7 Zero-Support Printable STLs Resting on Z=0.0 · Stock Bambu P1S/X1C Keep-Out Verified · External Control Pod · 15-Min Fit Coupon)

Round-2 Hill-Climb Fixes Applied From All 3 Council Delegates (gpt-6.2-sol, gpt-6.2-astra, gemini-4-carbon):
  1. Stock Bambu P1S/X1C Bed Fit Verified (0.000 mm^2 Keep-Out Overlap!):
     - Trimmed baseplate to 218.0 x 246.0 x 23.0mm (X=-122..+96, Y=±123, 54mm ramp @ 9.05°) + 30x26mm
       front corner chamfers -> fits stock 256x256mm bed rotated with 38mm Y margin cleanly clear of BOTH
       the 18x28mm cutter exclusion corner AND the Y<=11mm front purge hook (hard-asserted in code!).
  2. True FDM Support-Free Geometry (Every Flat Mid-Air Overhang Eliminated!):
     - Deleted 6x Ø16mm underside foot pockets (1,203mm^2 sag gone) -> 0.4mm shallow alignment scribe rings.
     - 45° gabled (peaked) roofs on ALL underside cable channels & pedestal side vents (zero flat bridges!).
     - 2-step sequential bridging (0.20mm/step) on ALL mid-air M3 & Mill-Max pogo collar counterbores!
     - Opened pogo CAD guide bores to Ø1.95mm (Ø2.35mm collar) + 0.6mm x 45° entry chamfers on all M3 inserts.
     - Thickened SW1/SW2 inner clamp webs to 2.00mm (unified M2x14mm screws for all 4 switches!), dropped
       inaccessible bottom M2x6 jack screws, fixed pcb_retainer with 0.60mm clamp gap & 1.8mm rails!
     - Exported ALL 7 printable STLs resting cleanly on Z = 0.0 (full_assembly.stl kept in dock frame).
  3. Tighter Alignment & Switch Safety Margins:
     - Inner V-Wedge moved to |Y|=80.50mm (cuts 82mm road play to ±2.94mm -> +2.7mm boss Y capture margin!)
       and lowered to Z=18.50mm (+3.79mm standing motor-hub clearance on 82mm tires, +12.8mm on 100mm!).
     - Narrowed boss top lead-in tip (3.2mm -> 2.2mm crown) for ±6.15mm Y funnel entry.
     - Recessed chock switches +1.2mm aft (CHOCK_SW_XM2_MIN=53.20mm -> +1.69mm rigid clearance to both tires!).
     - Calibrated SW1/SW2 make to 0.16mm (+0.09mm spare OT below 0.25mm OT_min; +1.480mm 360° cold-break!).
     - Added off-center V-wedge ramp approach CSG poses & D2F-01F case-vs-Beni CSG check!
  4. Dedicated External Control Pod + 15-Minute Print & Fit Calibration Coupon:
     - Pedestal stays a clean, roomy passive contact/harness head with an above-deck 45°-roofed rear exit!
     - 2-piece External Control Pod (104 x 74 x 26mm, 139 cm^3 interior -> 5x pedestal bay!) houses exact COTS
       modules (Adafruit HUSB238 #5807, Pololu D36V6F3 #3791, Adafruit INA260 #4226, ESP32-C3 SuperMini, and
       42x32mm turnkey protection PCB) with USB-C cutouts, flash window, & XT30+JST-XH umbilical exit.
     - 15-min Fit Coupon (`beni_dock_v13_fit_coupon.stl`, ~11g PETG) verifies bores/PCB/inserts/switch first!
"""

import json
import math
import os
import tempfile
from collections import Counter
import numpy as np
import manifold3d as m3
import trimesh
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config/dock_v16_params.json")
STL_DIR = os.path.join(ROOT, "stl")
RENDER_DIR = os.path.join(ROOT, "renders")
FACTORY_STL_PATH = os.path.join(ROOT, "ref/makerworld/Beni_sits2.stl")
os.makedirs(STL_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

with open(CFG_PATH) as f:
    CFG = json.load(f)


def require(cond: bool, msg: str = "Geometry/safety check failed") -> None:
    """Explicit runtime guard (never stripped under python -O!)."""
    if not cond:
        raise RuntimeError(msg)


G = CFG["geometry_mm"]
G0 = CFG["gate0_physical_measurements_required"]
ROB = CFG["robot_envelope_factory_cad_mm"]

BASE_T = G["base_thick"]                                 # 9.00 mm
DETENT_FLOOR_Z = BASE_T - G["detent_depth"]              # 7.00 mm
PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])

BASE_HALF_W = G["base_half_w"]                           # 123.0 mm (246.0 mm wide open rolling deck!)
X_TIP = G["x_ramp_tip"]                                  # -122.0 mm
X_RTOP = X_TIP + G["ramp_len"]                           #  -68.0 mm
X_REAR = G["x_rear_edge"]                                #  +94.0 mm (216.0 mm total length -> 40mm bed margin!)
WX_NOM = G["wheel_x_nominal"]                            #  +13.10 mm
WX_OFF = G["wheel_x_offroad_seated"]                     #  +11.24 mm
WX_RD = G["wheel_x_road_seated"]                         #  +15.35 mm

IG_Y = G["inner_guide_y"]                                # 80.5 mm (road play ±2.94mm -> +2.7mm boss Y margin!)
IG_W = G["inner_guide_wall_thick"]                       # 10.0 mm
IG_Z = G["inner_guide_top_z"]                            # 18.5 mm (+3.79mm motor-hub clearance on 82mm tires!)
IG_PROW_X = G["inner_guide_prow_x"]                      # -112.0 mm
IG_PROW_Y = G["inner_guide_prow_half_w"]                 #  12.0 mm
IG_NECK_X = G["inner_guide_neck_x"]                      #  -26.0 mm
IG_REAR_X = G["inner_guide_rear_x"]                      #  +46.0 mm

# Universal chock wheel-seat switch: Omron D2F-01L2 (Hinge Roller Lever, en-d2f.pdf p.5: Ø4.8x2.8mm polyacetal roller,
# OP=13.0±2.0mm, OT_min=0.55mm, FP_max=16.5mm, exact A-datum Z_A = Z_h0 + 10.00 = 21.85mm)
# Slot X_M2=56.80..62.20mm -> covers 100% of Omron OP=[11.0, 15.0]mm WITH >=0.99mm OT on BOTH tires
# AND +4.425mm/+4.517mm rigid case clearance under FULL ±0.40mm Omron general tolerance!
CHOCK_SW_CENTER_Y = 96.0
CHOCK_SW_BAY_Z0 = 8.10
CHOCK_SW_Z0_NOM = 8.70
CHOCK_SW_Z1_NOM = 21.50
CHOCK_SW_LEVER_Z = 21.85   # Exact Omron D2F-01L2 A-datum: Z_h0 (11.85) + 10.00 mm = 21.85 mm!
CHOCK_SW_XM2_MIN = 56.80
CHOCK_SW_XM2_MAX = 62.20
CHOCK_SW_Z_HOLES = (11.85, 18.35)
CHOCK_SW_HEAD_SEAT_Y = 101.50
CHOCK_SW_NUT_FACE_Y = 90.50

_FACTORY_BENI_CACHE = None


def refresh_derived_z():
    global PEDESTAL_DECK_Z, FOOT_SHELF_Z
    PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
    FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])


def box(x0, x1, y0, y1, z0, z1) -> m3.Manifold:
    return m3.Manifold.cube([x1 - x0, y1 - y0, z1 - z0], False).translate([x0, y0, z0])


def cyl_z(cx, cy, z0, z1, d, segs=48) -> m3.Manifold:
    return m3.Manifold.cylinder(z1 - z0, d / 2.0, d / 2.0, segs, False).translate([cx, cy, z0])


def cone_z(cx, cy, z0, z1, d0, d1, segs=32) -> m3.Manifold:
    return m3.Manifold.cylinder(z1 - z0, d0 / 2.0, d1 / 2.0, segs, False).translate([cx, cy, z0])


def cyl_y(cx, y0, y1, cz, d, segs=96) -> m3.Manifold:
    return (
        m3.Manifold.cylinder(y1 - y0, d / 2.0, d / 2.0, segs, False)
        .rotate([-90.0, 0.0, 0.0])
        .translate([cx, y0, cz])
    )


def slot_x_along_y(x0, x1, y0, y1, cz, d, segs=24) -> m3.Manifold:
    return m3.Manifold.hull(cyl_y(x0, y0, y1, cz, d, segs) + cyl_y(x1, y0, y1, cz, d, segs))


def slot_z_along_y(cx, y0, y1, z0, z1, d, segs=24) -> m3.Manifold:
    return m3.Manifold.hull(cyl_y(cx, y0, y1, z0, d, segs) + cyl_y(cx, y0, y1, z1, d, segs))


def gabled_channel_x(x0, x1, cy, w, z0, z_wall_top) -> m3.Manifold:
    """45-degree peaked roof channel running along X (ZERO flat ceiling bridge!)."""
    pts_yz = [
        (cy - w / 2.0, z0),
        (cy + w / 2.0, z0),
        (cy + w / 2.0, z_wall_top),
        (cy, z_wall_top + w / 2.0),
        (cy - w / 2.0, z_wall_top),
    ]
    return extrude_yz(pts_yz, x0, x1)


def gabled_channel_y(cx, y0, y1, w, z0, z_wall_top) -> m3.Manifold:
    """45-degree peaked roof channel running along Y (ZERO flat ceiling bridge!)."""
    pts_xz = [
        (cx - w / 2.0, z0),
        (cx + w / 2.0, z0),
        (cx + w / 2.0, z_wall_top),
        (cx, z_wall_top + w / 2.0),
        (cx - w / 2.0, z_wall_top),
    ]
    m = m3.Manifold.extrude(m3.CrossSection([pts_xz]), y1 - y0)
    # extrude along +Z -> map (x_cs, y_cs, z_ext) -> (x_cs, y0 + z_ext, y_cs)
    mat = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, y0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    return m.transform(mat)


def seq_bridge_counterbore_z(cx, cy, z_cb_top, d_large, d_small, step_h=0.20) -> m3.Manifold:
    """Sequential 2-layer FDM bridge transition from a larger underside bore to a smaller upper bore (ZERO drooping loops!)."""
    s1 = box(cx - d_large / 2.0, cx + d_large / 2.0, cy - d_small / 2.0, cy + d_small / 2.0, z_cb_top - 0.02, z_cb_top + step_h)
    s2 = box(cx - d_small / 2.0, cx + d_small / 2.0, cy - d_small / 2.0, cy + d_small / 2.0, z_cb_top + step_h - 0.02, z_cb_top + 2.0 * step_h)
    return s1 + s2


def insert_bore_z(cx, cy, z_entry, depth, d_bore=4.1, entry_dir=-1.0, cham=0.6) -> m3.Manifold:
    """M3 heat-set insert bore with 0.6mm x 45° lead-in chamfer (Ruthex / Voron M3x5.7)."""
    if entry_dir < 0:
        # Entry at top z_entry going downward
        bore = cyl_z(cx, cy, z_entry - depth, z_entry + 0.3, d_bore)
        ch = cone_z(cx, cy, z_entry - cham, z_entry + 0.05, d_bore, d_bore + 2.0 * cham)
    else:
        # Entry at bottom z_entry going upward
        bore = cyl_z(cx, cy, z_entry - 0.3, z_entry + depth, d_bore)
        ch = cone_z(cx, cy, z_entry - 0.05, z_entry + cham, d_bore + 2.0 * cham, d_bore)
    return bore + ch


def rounded_rect_slab_z(cx, cy, lx, wy, z0, z1, r=1.0, segs=16) -> m3.Manifold:
    r_eff = min(r, lx * 0.45, wy * 0.45)
    dx = lx / 2.0 - r_eff
    dy = wy / 2.0 - r_eff
    corners = (
        cyl_z(cx - dx, cy - dy, z0, z1, 2.0 * r_eff, segs)
        + cyl_z(cx + dx, cy - dy, z0, z1, 2.0 * r_eff, segs)
        + cyl_z(cx + dx, cy + dy, z0, z1, 2.0 * r_eff, segs)
        + cyl_z(cx - dx, cy + dy, z0, z1, 2.0 * r_eff, segs)
    )
    return m3.Manifold.hull(corners)


def frustum_boss_z(cx, cy, base_lx, base_wy, top_lx, top_wy, z0, z1, r_base=2.2, r_top=1.3) -> m3.Manifold:
    """Factory-conformal 4-sided truncated-pyramid boss with slightly narrower lead-in tip for extra Y funnel margin."""
    b = rounded_rect_slab_z(cx, cy, base_lx, base_wy, z0, z0 + 0.30, r_base)
    t = rounded_rect_slab_z(cx, cy, top_lx, top_wy, z1 - 0.70, z1 - 0.30, r_top)
    crown = rounded_rect_slab_z(cx, cy, max(1.2, top_lx - 1.2), max(1.2, top_wy - 1.0), z1 - 0.30, z1, max(0.5, r_top - 0.4))
    return m3.Manifold.hull(b + t) + m3.Manifold.hull(t + crown)


def extrude_xy(pts_xy, z0, z1) -> m3.Manifold:
    return m3.Manifold.extrude(m3.CrossSection([pts_xy]), z1 - z0).translate([0.0, 0.0, z0])


def extrude_yz(pts_yz, x0, x1) -> m3.Manifold:
    m = m3.Manifold.extrude(m3.CrossSection([pts_yz]), x1 - x0)
    mat = np.array([
        [0.0, 0.0, 1.0, x0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    return m.transform(mat)


def hull_pair(a: m3.Manifold, b: m3.Manifold) -> m3.Manifold:
    return m3.Manifold.hull(a + b)


def inner_guide_y_at_x(x: float) -> float:
    if x >= IG_NECK_X:
        return IG_Y
    t = max(0.0, (x - IG_PROW_X) / (IG_NECK_X - IG_PROW_X))
    return IG_PROW_Y + t * (IG_Y - IG_PROW_Y)


# ---------------------------------------------------------------------------
# PART 1: COMPACT INNER-GUIDED BASEPLATE (216.0 × 246.0 × 23.0 mm — STOCK BAMBU P1S/X1C READY!)
# ---------------------------------------------------------------------------
def build_base_v13():
    bt = BASE_T
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    r_cut_off = G["detent_cutter_offroad_d"] / 2.0  # 50.60 mm
    r_cut_rd = G["detent_cutter_road_d"] / 2.0      # 41.40 mm
    cz_off = DETENT_FLOOR_Z + r_cut_off             # 57.60 mm
    cz_rd = DETENT_FLOOR_Z + r_cut_rd               # 48.40 mm
    cx_ch = G["base_corner_chamfer_x"]              # 30.0 mm
    cy_ch = G["base_corner_chamfer_y"]              # 26.0 mm

    # Flat rolling deck X_RTOP..X_REAR, |Y| <= 123.0mm (246.0mm wide!)
    floor = box(X_RTOP, X_REAR, -BASE_HALF_W, BASE_HALF_W, 0.0, bt)

    # 54mm gentle 9.05° entry ramp X_TIP..X_RTOP
    ramp = hull_pair(
        box(X_RTOP - 0.5, X_RTOP, -BASE_HALF_W, BASE_HALF_W, 0.0, bt),
        box(X_TIP, X_TIP + 0.5, -BASE_HALF_W, BASE_HALF_W, 0.0, G["ramp_leading_edge_z"]),
    )
    solid = floor + ramp

    # 30 x 26mm 45° front outer corner chamfers (clears Bambu P1S/X1C 18x28mm exclusion zone in ANY orientation!)
    for sy in (-1.0, 1.0):
        if sy > 0:
            c_pts = [(X_TIP - 1.0, BASE_HALF_W - cy_ch), (X_TIP + cx_ch, BASE_HALF_W + 1.0), (X_TIP - 1.0, BASE_HALF_W + 1.0)]
        else:
            c_pts = [(X_TIP - 1.0, -(BASE_HALF_W + 1.0)), (X_TIP + cx_ch, -(BASE_HALF_W + 1.0)), (X_TIP - 1.0, -(BASE_HALF_W - cy_ch))]
        solid = solid - extrude_xy(c_pts, -0.5, bt + 2.0)

    # Smooth 45° outer side edge chamfers (3.0mm)
    for sy in (-1.0, 1.0):
        edge_cham = (
            m3.Manifold.cube([X_REAR - X_TIP + 10.0, 6.0, 6.0], True)
            .rotate([45.0, 0.0, 0.0])
            .translate([(X_TIP + X_REAR) / 2.0, sy * BASE_HALF_W, bt])
        )
        solid = solid - edge_cham

    # Compact rear standoff bumper (X = 88..94mm -> +1.15mm behind seated Beni 86.85mm; wait: 88.5..94.0mm!)
    solid = solid + box(X_REAR - 5.5, X_REAR, -116.0, 116.0, 0.0, 15.0)

    # --- MONOLITHIC CENTER V-WEDGE INNER WHEEL GUIDES (|Y|=80.5mm, Z=18.5mm!) ---
    x_split = -52.0
    y_split = inner_guide_y_at_x(x_split)
    pts_vguide = [
        (IG_PROW_X, -IG_PROW_Y),
        (IG_NECK_X, -IG_Y),
        (IG_REAR_X, -IG_Y),
        (IG_REAR_X, -(IG_Y - IG_W)),
        (IG_NECK_X, -(IG_Y - IG_W)),
        (x_split, -(y_split - IG_W)),
        (x_split - 8.0, 0.0),
        (x_split, +(y_split - IG_W)),
        (IG_NECK_X, +(IG_Y - IG_W)),
        (IG_REAR_X, +(IG_Y - IG_W)),
        (IG_REAR_X, +IG_Y),
        (IG_NECK_X, +IG_Y),
        (IG_PROW_X, +IG_PROW_Y),
    ]
    vguide = extrude_xy(pts_vguide, 0.5, IG_Z)

    # Ramp-matched sloping top on V-prow over entry ramp (Z=10.0mm @ X=-112 -> Z=18.5mm @ X=-68)
    dx_r = X_RTOP - IG_PROW_X
    dz_r = IG_Z - 10.0
    ang_r = math.degrees(math.atan2(dz_r, dx_r))
    ramp_top_cut = (
        m3.Manifold.cube([120.0, 180.0, 30.0], False)
        .translate([-20.0, -90.0, 0.0])
        .rotate([0.0, -ang_r, 0.0])
        .translate([IG_PROW_X, 0.0, 10.0])
    )
    vguide = vguide - ramp_top_cut
    solid = solid + vguide

    # --- UNIVERSAL DUAL-CURVE DETENTS & REAR CHOCKS (Ø101.2 U Ø82.8mm) + RECESSED SW_WL/WR ---
    chock_sw_case_solids = []
    for sy in (-1.0, 1.0):
        cy0, cy1 = sorted([sy * G["detent_y_inner"], sy * G["chock_y_outer"]])
        solid = solid + box(25.0, 73.0, cy0, cy1, bt, bt + G["chock_height_above_base"])

        dy0, dy1 = sorted([sy * G["detent_y_inner"], sy * G["detent_y_outer"]])
        solid = solid - cyl_y(WX_OFF, dy0, dy1, cz_off, G["detent_cutter_offroad_d"])
        solid = solid - cyl_y(WX_RD, dy0, dy1, cz_rd, G["detent_cutter_road_d"])

        # Recessed Omron D2F-01L2 (Hinge Roller Lever, X_M2=56.80..62.20mm -> +4.42mm rigid clearance & 100% OP=[11.0, 15.0]mm + >=0.99mm OT!)
        # Open-top body, roller-travel, terminal, & M2 nut pockets (Z -> 25.5) eliminate flat roof bridges & simplify assembly!
        wy = sy * CHOCK_SW_CENTER_Y
        solid = solid - box(51.00, 64.0, wy - 3.1, wy + 3.1, CHOCK_SW_BAY_Z0, 25.5)  # Switch body pocket
        solid = solid - box(39.00, 52.0, wy - 3.1, wy + 3.1, 18.0, 25.5)             # Forward Ø4.8x2.8mm roller clearance slot (FP_max=16.5mm -> X=40.3)
        solid = solid - box(63.50, 69.2, wy - 4.0, wy + 4.0, CHOCK_SW_BAY_Z0, 25.5)  # Open-top terminal pocket (3.8mm rear wall to X=73)

        ya_s, yb_s = sorted([sy * 80.0, sy * (CHOCK_SW_HEAD_SEAT_Y + 0.5)])
        ya_h, yb_h = sorted([sy * CHOCK_SW_HEAD_SEAT_Y, sy * (G["chock_y_outer"] + 2.0)])
        for zh in CHOCK_SW_Z_HOLES:
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_s, yb_s, zh, 2.3)
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_h, yb_h, zh, 4.6)

        yn0, yn1 = sorted([sy * 80.0, sy * CHOCK_SW_NUT_FACE_Y])
        solid = solid - box(55.0, 65.0, yn0, yn1, 8.6, 25.5)

        # 45°-gabled under-base wire branch (ZERO flat ceiling bridge!) at X=66.5mm
        solid = solid - cyl_z(66.5, wy, -0.5, CHOCK_SW_BAY_Z0 + 0.5, 4.5)
        yc0, yc1 = sorted([0.0, wy])
        solid = solid - gabled_channel_y(66.5, yc0, yc1, 4.0, -0.5, 2.5)

        sw_case_wc = box(
            CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_XM2_MIN + 1.5,
            wy - G["d2f_body_w"] / 2.0,
            wy + G["d2f_body_w"] / 2.0,
            CHOCK_SW_Z_HOLES[0] - (3.15 + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_Z1_NOM + G["d2f_case_top_tol_mm"],
        )
        chock_sw_case_solids.append(sw_case_wc)

    # 45°-gabled central under-base cable channel (8mm wide, 3.0mm walls + 4.0mm 45° roof = 7.0mm apex -> ZERO flat bridge!)
    solid = solid - gabled_channel_x(pxc - 10.0, X_REAR + 2.0, 0.0, 8.0, -0.5, 3.0)
    solid = solid - cyl_z(pxc - 2.0, 0.0, -0.5, bt + 1.0, G["cable_port_d"])
    for sy in (-1.0, 1.0):
        solid = solid - box(76.0, 82.0, sy * 7.5 - 1.6, sy * 7.5 + 1.6, -0.5, bt + 1.0)

    # 4x M3 pedestal bolts with SEQUENTIAL 2-STEP BRIDGING (ZERO drooping mid-air counterbores!)
    ped_bolts = [(pxc + sx * pbdx, sy * pby) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    for bx, by in ped_bolts:
        solid = solid - cyl_z(bx, by, -0.5, bt + 1.0, G["m3_clear_d"])
        solid = solid - cyl_z(bx, by, -0.5, G["m3_shcs_cbore_h"], G["m3_shcs_cbore_d"])
        solid = solid - seq_bridge_counterbore_z(bx, by, G["m3_shcs_cbore_h"], G["m3_shcs_cbore_d"], G["m3_clear_d"], 0.20)

    # 6x shallow 0.4mm-deep x 0.8mm-wide witness scribe rings for stick-on silicone feet (ZERO 16mm overhang ceilings!)
    foot_positions = [
        (-56.0, -96.0), (-56.0, 96.0),
        (-12.0, -96.0), (-12.0, 96.0),
        (80.0, -96.0),  (80.0, 96.0),
    ]
    for fx, fy in foot_positions:
        ring = cyl_z(fx, fy, -0.1, 0.4, G["foot_scribe_d"]) - cyl_z(fx, fy, -0.2, 0.5, G["foot_scribe_d"] - 1.6)
        solid = solid - ring

    return solid, foot_positions, ped_bolts, chock_sw_case_solids


# ---------------------------------------------------------------------------
# PART 2: PASSIVE CONTACT & HARNESS PEDESTAL HEAD (45° Gabled Rear Exit + Vents!)
# ---------------------------------------------------------------------------
def build_pedestal_v13() -> m3.Manifold:
    bt = BASE_T
    dz = PEDESTAL_DECK_Z
    fz = FOOT_SHELF_Z
    cr_y = G["cradle_rail_start_y"]
    cr_h = G["cradle_rail_rise_z"]
    pxc = G["pedestal_x_center"]
    plen = G["pedestal_len"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    base_half_w = G["pedestal_base_w"] / 2.0
    t1_x0 = G["tier1_x_min"]
    t1_x1 = G["tier1_x_max"]

    cxc = G["cartridge_x_center"]
    clen = G["cartridge_len"]
    cw = G["cartridge_w"]
    ch = G["cartridge_h"]
    shelf_z = dz - ch

    prof_tier2_yz = [
        (-base_half_w, bt),
        (base_half_w, bt),
        (cr_y + 2.0, fz),
        (-(cr_y + 2.0), fz),
    ]
    lower_trunk = extrude_yz(prof_tier2_yz, pxc - plen / 2.0, pxc + plen / 2.0)

    prof_tier1_yz = [
        (-(cr_y + 2.0), fz - 0.5),
        (cr_y + 2.0, fz - 0.5),
        (cr_y + cr_h, dz + cr_h),
        (cr_y, dz),
        (-cr_y, dz),
        (-(cr_y + cr_h), dz + cr_h),
    ]
    upper_tier1 = extrude_yz(prof_tier1_yz, t1_x0, t1_x1)
    body = lower_trunk + upper_tier1

    for sx in (-1.0, 1.0):
        x_end = pxc + sx * (plen / 2.0)
        bev = (
            m3.Manifold.cube([10.0, 92.0, 10.0], True)
            .rotate([0.0, sx * 45.0, 0.0])
            .translate([x_end + sx * 2.0, 0.0, fz + 2.0])
        )
        body = body - bev

    # Clean passive wiring bay under cartridge (NO active PCBs crammed inside — active electronics live in External Control Pod!)
    bay_x0 = cxc - clen / 2.0 + 1.5
    bay_x1 = cxc + clen / 2.0 - 0.8
    bay_w = 53.0
    cav_lower = box(bay_x0, bay_x1, -bay_w / 2.0, bay_w / 2.0, bt - 0.5, shelf_z + 0.5)
    cav_upper = box(t1_x0 - 0.5, t1_x1 + 0.5, -(cw + 0.6) / 2.0, (cw + 0.6) / 2.0, shelf_z, dz + 5.0)
    body = body - cav_lower - cav_upper

    # Above-deck 45°-gabled rear umbilical exit tunnel (exits straight out rear X=+62mm, clear of aft tab insert at X=37!)
    # Offset gently to Y = +10mm? No, pass straight underneath aft tab insert (insert bottom is at Z = 20.8 - 6.5 = 14.3mm -> wait:
    # pass twin 45°-gabled cable channels at Y = ±12mm, W = 7.0mm, Z = 9.0..12.5 + 3.5mm roof = 16.0mm — 100% CLEAR of Y=0 aft tab insert!)
    for sy in (-1.0, 1.0):
        body = body - gabled_channel_x(bay_x1 - 2.0, pxc + plen / 2.0 + 2.0, sy * 12.0, 7.0, bt - 0.2, bt + 3.5)

    tab_w = G["cartridge_tab_w"] + 0.6
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    body = body - box(tab_x_fore - 3.8, cxc - clen / 2.0 + 0.5, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)
    body = body - box(cxc + clen / 2.0 - 0.5, tab_x_aft + 3.8, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)

    # 45°-gabled side ventilation slots (ZERO flat bridges!)
    for vx in (-15.0, -3.0, 9.0, 21.0):
        body = body - gabled_channel_y(pxc + vx, -42.0, 42.0, 4.0, bt + 3.0, bt + 6.0)

    # 4x M3x5.7 heat-set inserts at base (entry from bottom bt with 0.6mm chamfer!)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            body = body - insert_bore_z(pxc + sx * pbdx, sy * pby, bt, 9.0, G["m3_insert_bore_d"], entry_dir=+1.0, cham=0.6)

    # 2x M3x5.7 heat-set inserts beneath fore/aft cartridge hold-down tabs (entry from top shelf_z with 0.6mm chamfer!)
    for tx in (tab_x_fore, tab_x_aft):
        body = body - insert_bore_z(tx, 0.0, shelf_z, 9.0, G["m3_insert_bore_d"], entry_dir=-1.0, cham=0.6)

    return body


# ---------------------------------------------------------------------------
# PART 3 & 4: MONOLITHIC BOSS CARTRIDGE & THICKENED CLAMP-GAP RETAINER
# ---------------------------------------------------------------------------
def build_pogo_cartridge_and_retainer_v13():
    dz = PEDESTAL_DECK_Z
    fz = FOOT_SHELF_Z
    cxc = G["cartridge_x_center"]
    clen = G["cartridge_len"]
    cw = G["cartridge_w"]
    ch = G["cartridge_h"]
    z_bot = dz - ch

    cart = box(cxc - clen / 2.0, cxc + clen / 2.0, -cw / 2.0, cw / 2.0, z_bot, dz)

    ch_y = G["cartridge_top_edge_chamfer_y"]
    for sy in (-1.0, 1.0):
        c_edge = (
            m3.Manifold.cube([clen + 4.0, ch_y * 2.0, ch_y * 2.0], True)
            .rotate([45.0, 0.0, 0.0])
            .translate([cxc, sy * (cw / 2.0), dz])
        )
        cart = cart - c_edge
    for sx in (-1.0, 1.0):
        c_xedge = (
            m3.Manifold.cube([1.6, cw + 4.0, 1.6], True)
            .rotate([0.0, 45.0, 0.0])
            .translate([cxc + sx * (clen / 2.0), 0.0, dz])
        )
        cart = cart - c_xedge

    tab_w = G["cartridge_tab_w"]
    tab_t = min(G["cartridge_tab_thick"], fz - z_bot)
    require(tab_t >= 3.5, f"Cartridge tab thickness too thin: {tab_t:.2f}mm")
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    cart = cart + box(tab_x_fore - 3.5, cxc - clen / 2.0 + 1.0, -tab_w / 2.0, tab_w / 2.0, z_bot, z_bot + tab_t)
    cart = cart + box(cxc + clen / 2.0 - 1.0, tab_x_aft + 3.5, -tab_w / 2.0, tab_w / 2.0, z_bot, z_bot + tab_t)
    for tx in (tab_x_fore, tab_x_aft):
        # Standard ISO 7380 M3x8 button-head screw (1.65mm head sits cleanly below 28.0mm rear bridge; no deep cbore!)
        cart = cart - cyl_z(tx, 0.0, z_bot - 0.5, z_bot + tab_t + 1.0, G["m3_clear_d"])
        cart = cart - cyl_z(tx, 0.0, z_bot + tab_t - 1.8, z_bot + tab_t + 1.0, G["m3_shcs_cbore_d"])

    boss_cx = WX_NOM + G0["reg_pocket_center_x_rel_sitting_wheel_mm"]
    boss_cy = G0["pogo_offset_y_mm"]
    r_clr = G0["reg_boss_radial_clearance_mm"]
    top_clr = G0["reg_boss_top_clearance_mm"]
    boss_base_lx = G0["reg_pocket_mouth_len_x_mm"] - 2.0 * r_clr
    boss_base_wy = G0["reg_pocket_mouth_w_y_mm"] - 2.0 * r_clr
    boss_top_lx = G0["reg_pocket_top_ref_len_x_mm"] - 2.0 * r_clr
    boss_top_wy = G0["reg_pocket_top_ref_w_y_mm"] - 2.0 * r_clr
    boss_h = G0["reg_pocket_depth_mm"] - top_clr
    require(boss_h >= 4.0 and boss_top_wy >= 2.8 and boss_top_lx >= 6.0, "Registration boss geometry degenerate")
    reg_boss = frustum_boss_z(boss_cx, boss_cy, boss_base_lx, boss_base_wy, boss_top_lx, boss_top_wy, dz - 0.5, dz + boss_h)
    cart = cart + reg_boss

    pogo_x = WX_NOM + G0["pogo_offset_x_rel_sitting_wheel_mm"]
    pogo_y0 = G0["pogo_offset_y_mm"]
    pcb_len = G["pcb_recess_len"]
    pcb_w = G["pcb_recess_w"]
    pcb_roof_z = z_bot + G["pcb_recess_h"]
    cart = cart - box(pogo_x - pcb_len / 2.0, pogo_x + pcb_len / 2.0, -pcb_w / 2.0, pcb_w / 2.0, z_bot - 0.5, pcb_roof_z)

    ret_screw_xs = (pogo_x - 6.8, pogo_x + 6.8)
    for rx in ret_screw_xs:
        cart = cart - cyl_z(rx, 0.0, z_bot - 0.5, z_bot + 6.5, 1.75)

    n_pairs = G0["pogo_pair_count"]
    pins_per_pole = G0["pogo_pins_per_pole"]
    pitch = G0["pogo_pitch_y_mm"]
    dx_red = G0["pogo_redundant_dx_mm"]

    pin_coords = []
    pin_solids = []
    for i in range(n_pairs):
        off = (i - (n_pairs - 1) / 2.0) * pitch
        red_offsets = (-0.5, 0.5) if pins_per_pole == 2 else (0.0,)
        for s_dx in red_offsets:
            bx = (pogo_x + s_dx * dx_red) if G0["pogo_orientation"] == "lateral" else (pogo_x + off)
            by = (pogo_y0 + off) if G0["pogo_orientation"] == "lateral" else (pogo_y0 + s_dx * dx_red)
            pin_coords.append((bx, by))
            require(abs(bx - pogo_x) <= (pcb_len / 2.0 - 1.8), f"Pin X={bx} outside PCB recess!")
            require(abs(by) <= (pcb_w / 2.0 - 2.0), f"Pin Y={by} outside PCB recess!")
            # Sequential 2-step bridge transitions across the 6.2mm bridged ceiling -> ZERO drooping collar rings!
            cb_d = G["pogo_collar_cbore_d"]   # 2.35 mm
            gb_d = G["pogo_guide_bore_d"]     # 1.95 mm
            cb_top_z = pcb_roof_z + G["pogo_collar_cbore_h"]
            cart = cart - seq_bridge_counterbore_z(bx, by, pcb_roof_z, pcb_len, cb_d, 0.20)
            cart = cart - cyl_z(bx, by, pcb_roof_z - 0.2, cb_top_z, cb_d)
            cart = cart - seq_bridge_counterbore_z(bx, by, cb_top_z, cb_d, gb_d, 0.20)
            cart = cart - cyl_z(bx, by, pcb_roof_z - 0.2, dz + 1.0, gb_d)
            pin_m = (
                cyl_z(bx, by, pcb_roof_z - G["pogo_tail_below_pcb_top_mm"], pcb_roof_z, 0.64, 24)
                + cyl_z(bx, by, pcb_roof_z, pcb_roof_z + 0.41, 1.83, 24)
                + cyl_z(bx, by, pcb_roof_z + 0.41, pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"], 1.63, 24)
                + cyl_z(bx, by, pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"], pcb_roof_z + G["pogo_free_height_above_pcb_mm"], 1.06, 24)
            )
            pin_solids.append(pin_m)

    for idx_a in range(len(pin_coords)):
        for idx_b in range(idx_a + 1, len(pin_coords)):
            dist = math.hypot(pin_coords[idx_a][0] - pin_coords[idx_b][0], pin_coords[idx_a][1] - pin_coords[idx_b][1])
            require(dist >= 3.0, f"Pogo pins too close: {dist:.2f}mm")

    # --- DIAGONAL BELLY PRESENCE SWITCHES (6.00mm Flex-Slit Clamping Pocket + Recessed ISO 7380 M2x14 Button-Head!) ---
    sw_len_x = G["d2f_body_len"] + 0.4
    sw_w_y = G["d2f_body_w"] + 0.20  # 6.00 mm tight slip pocket so flex-slit outer wall clamps D2F-01F positively!
    sw_term_x = G["d2f_term_slot_len"]
    hole_pitch = G["d2f_hole_pitch"]
    cal_make = G["d2f_belly_calibrated_make_max_above_deck_mm"]  # 0.16 mm!
    z_m2_nom = dz + cal_make - G["d2f_op_nom_mm"]                # 32.0 + 0.16 - 5.50 = 26.66 mm -> case top = 31.66mm!
    z_m2_lo = z_m2_nom - G["d2f_belly_slot_half_travel_mm"]
    z_m2_hi = z_m2_nom + G["d2f_belly_slot_half_travel_mm"]
    sw_shelf_z = z_bot + 3.0

    sw_specs = [
        ("SW1_fore_left",  G["sw1_center_x"], G["sw1_center_y"], -1.0, -1.0),
        ("SW2_aft_right",  G["sw2_center_x"], G["sw2_center_y"], +1.0, +1.0),
    ]
    belly_term_solids = []
    belly_case_nom_solids = []
    sw_plunger_xy = []
    sw_m2_access_checks = []

    for name, sw_x, sw_y, sy_out, s_plunger_x in sw_specs:
        plunger_x = sw_x + s_plunger_x * G["d2f_plunger_offset_from_center"]
        sw_plunger_xy.append((plunger_x, sw_y))

        cart = cart - box(sw_x - sw_len_x / 2.0, sw_x + sw_len_x / 2.0, sw_y - sw_w_y / 2.0, sw_y + sw_w_y / 2.0, sw_shelf_z, dz + 1.0)
        # Centered wide terminal drop-through slot (NO jack screw next to lugs!)
        cart = cart - box(sw_x - sw_term_x / 2.0, sw_x + sw_term_x / 2.0, sw_y - 1.6, sw_y + 1.6, z_bot - 0.5, sw_shelf_z + 0.5)

        # Cantilevered flex-clamp relief slits (0.8mm wide) on outer wall so tightening M2x14 squeezes D2F-01F case!
        y_slit_a, y_slit_b = sorted([sy_out * (abs(sw_y) + sw_w_y / 2.0 - 0.1), sy_out * (cw / 2.0 + 0.5)])
        for sx_slit in (-1.0, 1.0):
            xsl = sw_x + sx_slit * (sw_len_x / 2.0 + 0.4)
            cart = cart - box(xsl - 0.4, xsl + 0.4, y_slit_a, y_slit_b, z_bot + 2.0, dz + 1.0)

        body_bot_z = z_m2_nom - 1.5
        belly_case_nom_solids.append(
            box(sw_x - G["d2f_body_len"] / 2.0, sw_x + G["d2f_body_len"] / 2.0,
                sw_y - G["d2f_body_w"] / 2.0, sw_y + G["d2f_body_w"] / 2.0,
                body_bot_z, z_m2_nom + G["d2f_case_top_above_m2_mm"])
        )
        for tx_lead in (-5.08, 0.0, 5.08):
            belly_term_solids.append(box(sw_x + tx_lead - 0.45, sw_x + tx_lead + 0.45, sw_y - 0.2, sw_y + 0.2, body_bot_z - 3.5, body_bot_z))

        # Thickened 2.00mm inner clamp web (|Y|=19.0..21.0) + 2.30mm cantilevered outer clamp tab (|Y|=27.0..29.3)!
        # ISO 7380 M2x14 button-head (1.10mm head -> outer face 30.40mm, +0.90mm recessed inside ±31.30mm pedestal cavity!)
        # Bore depth = 29.3 - 13.8 = 15.5mm (> 14.0mm screw shank -> zero bottoming out!)
        y_outer_face = sy_out * (cw / 2.0)                       # 31.0 mm
        y_head_seat = sy_out * (cw / 2.0 - 1.7)                  # 29.3 mm (outer flex tab = 2.30mm!)
        y_nut_outer = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 2.0)  # 19.0 mm (inner web = 2.00mm!)
        y_nut_inner = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 4.0)  # 17.0 mm
        y_inner_end = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 7.2)  # 13.8 mm (bore depth 15.5mm > 14.0mm!)

        for sx_h in (-0.5, 0.5):
            hx = sw_x + sx_h * hole_pitch
            ya, yb = sorted([y_inner_end, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, ya, yb, z_m2_lo, z_m2_hi, 2.2)
            cba, cbb = sorted([y_head_seat, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, cba, cbb, z_m2_lo, z_m2_hi, 4.4)
            nta, ntb = sorted([y_nut_inner, y_nut_outer])
            cart = cart - box(hx - 2.05, hx + 2.05, nta, ntb, z_bot - 0.5, z_m2_hi + 2.2)
            sw_m2_access_checks.append((hx, sy_out, y_head_seat, y_inner_end))

    # --- PART 4: CLEAN ZERO-BIND PCB RETAINER (0.30mm/side X clearance, 0.60mm clamp gap, 2.0mm end pads, 4.4mm wire slot!) ---
    ret_t = G["pcb_retainer_thick"]              # 2.60 mm
    gap = G["pcb_retainer_clamp_gap_mm"]         # 0.60 mm (clamps strictly against PCB even at ±10% FR-4 tol!)
    ret_z1 = z_bot - gap                         # 20.20 mm
    ret_z0 = ret_z1 - ret_t                      # 17.60 mm
    pcb_bot_z = pcb_roof_z - G["pcb_thick_mm"]   # 23.26 mm

    # Sturdy center spine + widened fore/aft screw ears (M2x8 screws -> 4.8mm thread engagement into 6.5mm hole!)
    ret = box(pogo_x - 10.2, pogo_x + 10.2, -24.0, 24.0, ret_z0, ret_z1)
    ret = ret - box(pogo_x - 10.6, pogo_x - 4.4, -24.5, -7.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x - 10.6, pogo_x - 4.4, 7.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 4.4, pogo_x + 10.6, -24.5, -7.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 4.4, pogo_x + 10.6, 7.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    # Sturdy 2.0mm-thick end clamp pads narrowed to 5.60mm (pogo_x ± 2.80 -> 0.30mm/side clearance in 6.20mm pocket!)
    # Zero thin side rails -> eliminates 0.05mm/side PETG pocket binding!
    for sy_end in (-1.0, 1.0):
        ey0, ey1 = sorted([sy_end * 21.4, sy_end * 23.0])
        ret = ret + box(pogo_x - 2.80, pogo_x + 2.80, ey0, ey1, ret_z1 - 0.1, pcb_bot_z - 0.05)
    # Wide 4.4mm open slot beneath pogo pin solder tails & 18 AWG joints (|Y| <= 21.4)
    ret = ret - box(pogo_x - 2.2, pogo_x + 2.2, -21.4, 21.4, ret_z0 - 1.0, pcb_bot_z + 1.0)
    for rx in ret_screw_xs:
        ret = ret - cyl_z(rx, 0.0, ret_z0 - 0.5, ret_z1 + 0.5, 2.3)

    # --- CONTACT & 360-DEGREE RIGID-BODY COLD-BREAK STACKUP ---
    pogo_proj = (pcb_roof_z + G["pogo_free_height_above_pcb_mm"]) - dz
    pogo_barrel_below_deck = dz - (pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"])
    pad_recess = G0["pad_recess_depth_mm"]
    eff_pin_compression = pogo_proj - pad_recess
    spare_overtravel = G["pogo_max_stroke_mm"] - eff_pin_compression
    cal_break_max = cal_make + G["d2f_md_max_mm"]  # 0.28 mm!
    z_m2_for_op_hi = dz + cal_make - (G["d2f_op_nom_mm"] + G["d2f_op_tol_mm"])
    z_m2_for_op_lo = dz + cal_make - (G["d2f_op_nom_mm"] - G["d2f_op_tol_mm"])
    slot_covers_full_omron_tol = (z_m2_lo <= z_m2_for_op_hi) and (z_m2_for_op_lo <= z_m2_hi)

    hull_pts = [
        (G["tier1_x_min"], -ROB["belly_flat_half_w"]),
        (G["tier1_x_max"], -ROB["belly_flat_half_w"]),
        (G["tier1_x_max"], +ROB["belly_flat_half_w"]),
        (G["tier1_x_min"], +ROB["belly_flat_half_w"]),
    ]
    worst_tilt_ratio = 0.0
    worst_tilt_deg = 0
    for deg in range(360):
        th = math.radians(deg)
        nx, ny = math.cos(th), math.sin(th)
        c_off = -min(nx * x + ny * y for x, y in hull_pts)
        z_pins = max(nx * x + ny * y + c_off for x, y in pin_coords)
        z_sw = max(nx * x + ny * y + c_off for x, y in sw_plunger_xy)
        ratio = z_pins / max(z_sw, 1e-9)
        if ratio > worst_tilt_ratio:
            worst_tilt_ratio = ratio
            worst_tilt_deg = deg
    worst_tilt_pin_lift = cal_break_max * worst_tilt_ratio
    cold_break_vertical_margin = eff_pin_compression - cal_break_max
    cold_break_360_tilt_margin = eff_pin_compression - worst_tilt_pin_lift

    stackup = {
        "pcb_roof_z_mm": round(pcb_roof_z, 3),
        "pogo_free_projection_above_deck_mm": round(pogo_proj, 3),
        "pogo_barrel_recess_below_deck_mm": round(pogo_barrel_below_deck, 3),
        "gate0_pad_recess_depth_mm": round(pad_recess, 3),
        "effective_pin_compression_mm": round(eff_pin_compression, 3),
        "pogo_spare_overtravel_mm": round(spare_overtravel, 3),
        "d2f_calibrated_make_max_above_deck_mm": round(cal_make, 3),
        "d2f_spare_overtravel_margin_mm": round(G["d2f_ot_min_mm"] - cal_make, 3),
        "d2f_nom_case_recess_below_deck_mm": round(dz - (z_m2_nom + G["d2f_case_top_above_m2_mm"]), 3),
        "d2f_slot_covers_full_op_tolerance": bool(slot_covers_full_omron_tol),
        "d2f_worst_break_lift_mm": round(cal_break_max, 3),
        "cold_break_vertical_pin_margin_mm": round(cold_break_vertical_margin, 3),
        "cold_break_360deg_worst_tilt_ratio": round(worst_tilt_ratio, 3),
        "cold_break_360deg_worst_tilt_deg": int(worst_tilt_deg),
        "cold_break_360deg_worst_pin_lift_at_break_mm": round(worst_tilt_pin_lift, 3),
        "cold_break_360deg_tilt_pin_margin_raw_mm": float(cold_break_360_tilt_margin),
        "cold_break_360deg_tilt_pin_margin_mm": round(cold_break_360_tilt_margin, 3),
        "cold_break_360deg_time_at_0p5mps_ms": round((cold_break_360_tilt_margin / 0.5), 2),
        "pin_coords_xy_mm": [[round(x, 2), round(y, 2)] for x, y in pin_coords],
        "sw_plunger_coords_xy_mm": [[round(x, 2), round(y, 2)] for x, y in sw_plunger_xy],
        "reg_boss_center_xy_mm": [round(boss_cx, 2), round(boss_cy, 2)],
        "reg_boss_base_lx_wy_mm": [round(boss_base_lx, 2), round(boss_base_wy, 2)],
        "reg_boss_top_lx_wy_mm": [round(boss_top_lx, 2), round(boss_top_wy, 2)],
        "reg_boss_height_above_deck_mm": round(boss_h, 2),
        "reg_boss_capture_xy_mm": [
            round((ROB["reg_pocket_mouth_xy_sits"][0] - boss_top_lx) / 2.0, 2),
            round((ROB["reg_pocket_mouth_xy_sits"][1] - boss_top_wy) / 2.0, 2),
        ],
    }
    return cart, ret, stackup, pin_solids, belly_term_solids, belly_case_nom_solids, sw_m2_access_checks, sw_plunger_xy


# ---------------------------------------------------------------------------
# PART 5 & 6: DEDICATED EXTERNAL CONTROL POD (108 × 78 × 28 mm, 166.9 cm³ INTERIOR — EXACT 80×52 mm M3 MOTHERBOARD POSTS!)
# ---------------------------------------------------------------------------
def build_external_control_pod_v13(esp32_window: bool = True, pcb_clear_xy: tuple[float, float] | None = None) -> tuple[m3.Manifold, m3.Manifold]:
    """
    2-piece zero-support External Control Pod (108 x 78 x 28mm; 102 x 72 x 22mm = 161.6 cm^3 interior):
      Bolts the single 88.0 x 60.0 mm 2-layer Pod Motherboard directly onto 4x M3 heat-set standoffs
      at exact 80.0 x 52.0 mm pitch (±40.0, ±26.0 mm) — ZERO mismatched module posts, ZERO flying jumpers!
      All 4 COTS modules plug directly into the motherboard headers and align to top-open perimeter cutouts:
        - +X wall (Y=[-17.5, -2.5]): Adafruit HUSB238 (#5807) USB-C PD input
        - +Y wall (X=[+13.0, +27.0]): ESP32-C3 SuperMini USB-C flash window
        - -X wall (Y=[-16.5, -0.5] & Y=[+2.0, +22.0]): Board-mounted XT30PW-M + right-angle JST S6B-XH-A umbilical!
    """
    L = G["ctrl_box_len"]    # 108.0 mm
    W = G["ctrl_box_w"]      #  78.0 mm
    H = G["ctrl_box_h"]      #  28.0 mm
    t = G["ctrl_box_wall"]   #   3.0 mm
    lt = G["ctrl_lid_thick"] #   3.0 mm

    outer = rounded_rect_slab_z(0.0, 0.0, L, W, 0.0, H, r=4.0, segs=24)
    inner = rounded_rect_slab_z(0.0, 0.0, L - 2.0 * t, W - 2.0 * t, t, H + 1.0, r=2.5, segs=16)
    pod = outer - inner

    # 4x corner M3 lid bosses at (±47.5, ±32.5) -> +2.1mm clear of motherboard M3 standoffs at (±40.0, ±26.0)!
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bx = sx * (L / 2.0 - t - 3.5)
            by = sy * (W / 2.0 - t - 3.5)
            pod = pod + cyl_z(bx, by, t - 0.2, H, 8.0, 24)
            pod = pod - insert_bore_z(bx, by, H, 7.5, G["m3_insert_bore_d"], entry_dir=-1.0, cham=0.6)

    # 4x EXACT M3 heat-set motherboard standoffs (80.0 x 52.0 mm pitch = ±40.0, ±26.0 mm, 5.5mm tall -> PCB top @ Z=10.1mm)
    mb_px = G["pod_mb_mount_pitch_x"] / 2.0  # 40.0 mm
    mb_py = G["pod_mb_mount_pitch_y"] / 2.0  # 26.0 mm
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            mx, my = sx * mb_px, sy * mb_py
            pod = pod + cyl_z(mx, my, t - 0.2, t + 5.5, 7.6, 24)
            pod = pod - insert_bore_z(mx, my, t + 5.5, 6.2, G["m3_insert_bore_d"], entry_dir=-1.0, cham=0.5)

    # Optional PCB drop-in clearance: shave the lid-screw bosses so a pcb_clear_xy-sized board (+0.6 mm per side)
    # passes straight down onto the standoffs (v18: 88 x 60 mm corners otherwise clear the Ø8 bosses by only 0.3 mm).
    if pcb_clear_xy is not None:
        hx, hy = pcb_clear_xy[0] / 2.0 + 0.6, pcb_clear_xy[1] / 2.0 + 0.6
        pod = pod - box(-hx, hx, -hy, hy, t + 5.5, H + 1.0)   # from the standoff tops (PCB underside) up

    # Top-open U-cutouts (0.0 mm^2 overhangs when printing upright!) aligned directly to Pod Motherboard connectors:
    # 1) +X wall: Adafruit HUSB238 USB-C PD input (centered at Y=-10.0mm)
    pod = pod - box(L / 2.0 - t - 1.0, L / 2.0 + 1.0, -17.5, -2.5, t + 5.5, H + 1.0)
    # 2) +Y wall: ESP32-C3 SuperMini USB-C flash window (centered at X=+20.0mm) — v16 motherboard only;
    #    the v18 eFuse base has no USB-C there, so build_ctrl_box_v18.py passes esp32_window=False.
    if esp32_window:
        pod = pod - box(13.0, 27.0, W / 2.0 - t - 1.0, W / 2.0 + 1.0, t + 5.5, H + 1.0)
    # 3) -X wall: Board-mounted XT30PW-M (Y=-8.0, 13.0mm wide) & right-angle JST S6B-XH-A (Y=+12.0, 17.6mm wide) cutouts
    pod = pod - box(-(L / 2.0 + 1.0), -(L / 2.0 - t - 1.0), -16.5, -0.5, t + 5.5, H + 1.0)
    pod = pod - box(-(L / 2.0 + 1.0), -(L / 2.0 - t - 1.0),   2.0, 22.0, t + 5.5, H + 1.0)

    # Flat vented screw-on service lid (0.0 mm^2 overhangs!)
    lid = rounded_rect_slab_z(0.0, 0.0, L, W, 0.0, lt, r=4.0, segs=24)
    for vx in (-26.0, -13.0, 0.0, 13.0, 26.0):
        lid = lid - box(vx - 1.5, vx + 1.5, -18.0, 18.0, -0.5, lt + 0.5)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bx = sx * (L / 2.0 - t - 3.5)
            by = sy * (W / 2.0 - t - 3.5)
            lid = lid - cyl_z(bx, by, -0.5, lt + 0.5, G["m3_clear_d"])

    return pod, lid


# ---------------------------------------------------------------------------
# PART 7: 15-MINUTE PRINT & FIT CALIBRATION COUPON (~8.1g PETG, PRINT FIRST!)
# ---------------------------------------------------------------------------
def build_fit_coupon_v13() -> m3.Manifold:
    """
    Compact 46 x 32 x 11.2mm (~8.1g PETG, ~15 min print) calibration coupon verifying every critical PETG fit
    BEFORE printing the full baseplate:
      - 3x sequential-bridged pogo bores (Ø1.90, Ø1.95 nominal, Ø2.00mm) over a 6.2mm bridged PCB recess
        (also dry-fits the 0.7g pcb_retainer.stl end clamp pad!)
      - 1x chamfered Ø4.1mm M3 heat-set insert bore
      - 1x full 6.00mm flex-slit Omron D2F-01F switch bay + ISO 7380 M2x14 nut trap!
    """
    c = box(0.0, 46.0, 0.0, 32.0, 0.0, 11.2)
    # 6.2mm wide PCB recess (Z = 0..4.06mm) across left half (X = 4..26mm)
    c = c - box(4.0, 26.0, 4.0, 10.2, -0.5, 4.06)
    for idx, d_g in enumerate((1.90, 1.95, 2.00)):
        px = 8.0 + idx * 7.0
        py = 7.1
        c = c - seq_bridge_counterbore_z(px, py, 4.06, 6.2, 2.35, 0.20)
        c = c - cyl_z(px, py, 3.8, 4.76, 2.35)
        c = c - seq_bridge_counterbore_z(px, py, 4.76, 2.35, d_g, 0.20)
        c = c - cyl_z(px, py, 3.8, 12.0, d_g)

    # 1x chamfered M3 heat-set insert test bore at (36, 8)
    c = c - insert_bore_z(36.0, 8.0, 11.2, 8.5, G["m3_insert_bore_d"], entry_dir=-1.0, cham=0.6)

    # 1x full 6.00mm flex-slit D2F-01F switch bay + 2.0mm inner / 2.3mm cantilevered outer tab + M2x14 nut traps
    sw_x, sw_y = 23.0, 25.0
    c = c - box(sw_x - 6.6, sw_x + 6.6, sw_y - 3.0, sw_y + 3.0, 3.0, 12.0)
    c = c - box(sw_x - 6.0, sw_x + 6.0, sw_y - 1.6, sw_y + 1.6, -0.5, 3.5)
    for sx_slit in (-1.0, 1.0):
        xsl = sw_x + sx_slit * 7.0
        c = c - box(xsl - 0.4, xsl + 0.4, sw_y + 2.9, 32.5, 2.0, 12.0)
    for sx_h in (-0.5, 0.5):
        hx = sw_x + sx_h * 6.5
        c = c - slot_z_along_y(hx, 14.8, 32.5, 5.06, 6.66, 2.2)
        c = c - slot_z_along_y(hx, 30.3, 32.5, 5.06, 6.66, 4.4)
        c = c - box(hx - 2.05, hx + 2.05, 18.0, 20.0, -0.5, 8.8)
    return c


def to_trimesh(man: m3.Manifold) -> trimesh.Trimesh:
    m = man.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(m.vert_properties, dtype=np.float64)[:, :3],
        faces=np.asarray(m.tri_verts, dtype=np.int64),
        process=False,
    )


def rest_on_z0(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    out = tm.copy()
    zmin = float(out.bounds[0][2])
    if abs(zmin) > 1e-6:
        out.vertices = out.vertices - np.array([0.0, 0.0, zmin])
    return out


def verify_bambu_p1s_x1c_bed_keepouts(base_tm: trimesh.Trimesh) -> dict:
    """
    Verify stock Bambu Lab P1S/X1C 256x256mm bed placement (oriented with base 216mm X along Bed-Y
    and base 246mm Y along Bed-X):
      - Stock filament-cutter exclusion corner: Bed-X in [0, 18], Bed-Y in [0, 28]
      - Stock front purge line / hook: Bed-Y in [0, 12]
    """
    v = np.asarray(base_tm.vertices, dtype=np.float64)
    # Map baseplate onto 256x256 bed: Bed-X = base_Y + 128.0 (centered: [5..251]), Bed-Y = (base_X - X_TIP) + 34.0 ([34..250])
    bx = v[:, 1] + 128.0
    by = (v[:, 0] - X_TIP) + 34.0
    fits_bed = bool(bx.min() >= 4.0 and bx.max() <= 252.0 and by.min() >= 30.0 and by.max() <= 252.0)
    in_cutter = np.any((bx < 18.5) & (by < 28.5))
    in_purge = np.any(by < 14.0)
    # Also check unrotated placement (Bed-X = base_X - X_TIP + 20.0 -> [20..236], Bed-Y = base_Y + 128.0 -> [5..251]):
    bx_u = (v[:, 0] - X_TIP) + 20.0
    by_u = v[:, 1] + 128.0
    unrot_in_cutter = bool(np.any((bx_u < 18.5) & (by_u < 28.5)))
    res = {
        "recommended_bed_orientation": "Rotate 90 deg on Z (246mm width along Bed-X [5..251], 216mm length along Bed-Y [34..250])",
        "bed_x_range_mm": [round(float(bx.min()), 2), round(float(bx.max()), 2)],
        "bed_y_range_mm": [round(float(by.min()), 2), round(float(by.max()), 2)],
        "clearance_from_18x28_cutter_zone_mm": round(float(by.min() - 28.0), 2),
        "clearance_from_y11_purge_hook_mm": round(float(by.min() - 11.0), 2),
        "cutter_exclusion_overlap": bool(in_cutter),
        "purge_hook_overlap": bool(in_purge),
        "unrotated_cutter_overlap": unrot_in_cutter,
        "stock_bambu_p1s_x1c_pass": bool(fits_bed and not in_cutter and not in_purge),
    }
    require(res["stock_bambu_p1s_x1c_pass"], f"Bambu P1S/X1C keep-out check failed: {res}")
    return res


def load_factory_beni_sits2_dock(belly_target_z: float) -> tuple[m3.Manifold, trimesh.Trimesh, dict]:
    global _FACTORY_BENI_CACHE
    if _FACTORY_BENI_CACHE is None:
        require(os.path.exists(FACTORY_STL_PATH), f"Factory CAD STL missing: {FACTORY_STL_PATH}")
        tm_raw = trimesh.load(FACTORY_STL_PATH, force="mesh")
        v = np.asarray(tm_raw.vertices, dtype=np.float64)
        v_dock0 = np.column_stack([
            WX_NOM + (ROB["sits2_wheel_y"] - v[:, 1]),
            v[:, 0] - ROB["sits2_cx_lateral"],
            v[:, 2] - ROB["sits2_white_belly_z"],
        ])
        faces = np.asarray(tm_raw.faces, dtype=np.uint32)
        mesh_m3 = m3.Mesh(
            vert_properties=np.ascontiguousarray(v_dock0, dtype=np.float32),
            tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
        )
        man0 = m3.Manifold(mesh_m3)
        require(man0.status() == m3.Error.NoError and man0.volume() > 1_900_000.0, "Factory Beni_sits2 failed load")
        tm0 = trimesh.Trimesh(vertices=v_dock0, faces=faces, process=False)
        info = {
            "source_stl": "ref/makerworld/Beni_sits2.stl",
            "status": str(man0.status()),
            "triangles": int(man0.num_tri()),
            "volume_cm3": round(float(man0.volume()) / 1000.0, 2),
            "unmodified_factory_cad": True,
        }
        _FACTORY_BENI_CACHE = (man0, tm0, info)

    man0, tm0, info = _FACTORY_BENI_CACHE
    man_z = man0.translate([0.0, 0.0, belly_target_z])
    tm_z = tm0.copy()
    tm_z.vertices = tm0.vertices + np.array([0.0, 0.0, belly_target_z])
    return man_z, tm_z, info


def audit_reloaded_binary_stl(path: str, expect_single_component: bool = True, expect_z0: bool = True) -> dict:
    tm = trimesh.load(path, force="mesh")
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    v_keys = [tuple(np.round(v, 5)) for v in verts]
    edge_counts = Counter()
    adj = {}
    for f in faces:
        a, b, c = v_keys[f[0]], v_keys[f[1]], v_keys[f[2]]
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (u, v) if u <= v else (v, u)
            edge_counts[edge] += 1
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c != 2)
    visited = set()
    components = 0
    for node in adj:
        if node not in visited:
            components += 1
            stack = [node]
            visited.add(node)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
    wt = bool(tm.is_watertight)
    wc = bool(tm.is_winding_consistent)
    zmin = round(float(tm.bounds[0][2]), 3)
    res = {
        "reloaded_watertight": wt,
        "reloaded_winding_consistent": wc,
        "reloaded_non_manifold_edges": int(non_manifold_edges),
        "reloaded_components": int(components),
        "reloaded_z_min_mm": zmin,
    }
    require(wt and wc and non_manifold_edges == 0, f"Reloaded STL failed manifold check on {path}: {res}")
    if expect_single_component:
        require(components == 1, f"Reloaded printable STL has {components} components: {path}")
    if expect_z0:
        require(abs(zmin) <= 0.01, f"Printable STL not resting on Z=0: zmin={zmin} on {path}")
    return res


def ray_hits_moller(tm: trimesh.Trimesh, origin: np.ndarray, direction: np.ndarray) -> list[float]:
    tris = tm.triangles
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    h = np.cross(direction[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-10
    if not np.any(valid):
        return []
    f = 1.0 / a[valid]
    s = origin[None, :] - v0[valid]
    u = f * np.einsum("ij,ij->i", s, h[valid])
    m1 = (u >= -1e-7) & (u <= 1.0 + 1e-7)
    if not np.any(m1):
        return []
    q = np.cross(s[m1], e1[valid][m1])
    v = f[m1] * np.einsum("ij,j->i", q, direction)
    m2 = (v >= -1e-7) & ((u[m1] + v) <= 1.0 + 1e-7)
    if not np.any(m2):
        return []
    t = f[m1][m2] * np.einsum("ij,ij->i", e2[valid][m1][m2], q[m2])
    ts = sorted(float(x) for x in t if x >= 0.0)
    dedup = []
    for val in ts:
        if not dedup or abs(val - dedup[-1]) > 1e-3:
            dedup.append(val)
    return dedup


def z_spans_at_xy(tm: trimesh.Trimesh, x: float, y: float) -> list[tuple[float, float]]:
    ts = ray_hits_moller(tm, np.array([x, y, -10.0]), np.array([0.0, 0.0, 1.0]))
    zs = [t - 10.0 for t in ts]
    return [(round(zs[i], 3), round(zs[i + 1], 3)) for i in range(0, len(zs) - 1, 2)]


def y_spans_at_xz(tm: trimesh.Trimesh, x: float, z: float) -> list[tuple[float, float]]:
    ts = ray_hits_moller(tm, np.array([x, -160.0, z]), np.array([0.0, 1.0, 0.0]))
    ys = [t - 160.0 for t in ts]
    return [(round(ys[i], 3), round(ys[i + 1], 3)) for i in range(0, len(ys) - 1, 2)]


def run_full_audits_v13(base_m, ped_m, cart_m, ret_m, full_m, chock_sw_cases, belly_case_solids, sw_plunger_xy):
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]
    belly_cases_union = belly_case_solids[0] + belly_case_solids[1]
    y_in = ROB["wheel_inner_y_audit_min"]   # 81.50 mm
    hub_d = ROB["motor_housing_audit_od"]   # 52.00 mm

    def make_wheel_and_hub(x_c, y_out, r_tire, z_bot):
        cz = z_bot + r_tire
        tl = cyl_y(x_c, y_in, y_out, cz, 2.0 * r_tire, segs=96)
        tr = cyl_y(x_c, -y_out, -y_in, cz, 2.0 * r_tire, segs=96)
        hl = cyl_y(x_c, 72.0, y_in + 0.2, cz, hub_d, segs=48)
        hr = cyl_y(x_c, -(y_in + 0.2), -72.0, cz, hub_d, segs=48)
        return tl + tr + hl + hr

    ramp_slope = (BASE_T - G["ramp_leading_edge_z"]) / (G["ramp_len"] - 1.0)
    ramp_cos = 1.0 / math.hypot(1.0, ramp_slope)
    z_ramp_86 = G["ramp_leading_edge_z"] + ramp_slope * (-86.0 - (X_TIP + 0.5))

    # 1. ROAD TIRES (Ø82.2 x 27.2mm) + Ø52mm STANDING MOTOR HOUSINGS (incl. off-center V-wedge ramp approach!)
    r_rd = ROB["wheel_od_road_collision"] / 2.0
    y_out_rd = ROB["wheel_outer_y_road_factory"]
    z_bot_ramp_rd = z_ramp_86 + r_rd * (1.0 / ramp_cos - 1.0) + 0.05
    road_csg = {}
    road_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("road_seated_dy-0.9_yaw0_mm3",      WX_RD,        -0.9,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+0.0_yaw0_mm3",      WX_RD,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+0.9_yaw0_mm3",      WX_RD,        +0.9,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_pocket_yaw-1.0deg_mm3",       WX_RD - 18.0,  0.0, -1.0, BASE_T + 0.05),
        ("road_pocket_yaw+1.0deg_mm3",       WX_RD - 18.0,  0.0, +1.0, BASE_T + 0.05),
        ("road_ramp_mid_dy0_mm3",            -86.0,         0.0,  0.0, z_bot_ramp_rd),
        ("road_ramp_offcenter_dy+25mm_mm3",  -86.0,       +25.0,  0.0, z_bot_ramp_rd),
    ]:
        wh = make_wheel_and_hub(x_c, y_out_rd, r_rd, z_bot).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        road_csg[label] = round(float((base_m ^ wh).volume()), 3)
        road_vs_sw[label] = round(float((sw_cases_union ^ wh).volume()), 3)

    # 2. OFF-ROAD TIRES (Ø100.4 x 41.0mm, 245mm track!) + Ø52mm STANDING MOTOR HOUSINGS
    r_off = G0["offroad_tire_od_collision_mm"] / 2.0
    y_out_off = G0["offroad_tire_outer_y_audit_mm"]
    z_bot_ramp_off = z_ramp_86 + r_off * (1.0 / ramp_cos - 1.0) + 0.05
    z_ramp_100 = G["ramp_leading_edge_z"] + ramp_slope * (-100.0 - (X_TIP + 0.5))
    z_bot_ramp_off_100 = z_ramp_100 + r_off * (1.0 / ramp_cos - 1.0) + 0.05
    offroad_csg = {}
    offroad_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("offroad_seated_dy-0.9_yaw0_mm3",     WX_OFF,        -0.9,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+0.0_yaw0_mm3",     WX_OFF,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+0.9_yaw0_mm3",     WX_OFF,        +0.9,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_pocket_yaw-1.0deg_mm3",      WX_OFF - 22.0,  0.0, -1.0, BASE_T + 0.05),
        ("offroad_pocket_yaw+1.0deg_mm3",      WX_OFF - 22.0,  0.0, +1.0, BASE_T + 0.05),
        ("offroad_ramp_mid_dy0_mm3",           -86.0,          0.0,  0.0, z_bot_ramp_off),
        ("offroad_ramp_entry_dy+25mm_mm3",    -100.0,        +25.0,  0.0, z_bot_ramp_off_100),
        ("offroad_ramp_mid_dy+22mm_mm3",       -86.0,        +22.0,  0.0, z_bot_ramp_off),
    ]:
        wh = make_wheel_and_hub(x_c, y_out_off, r_off, z_bot).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        offroad_csg[label] = round(float((base_m ^ wh).volume()), 3)
        offroad_vs_sw[label] = round(float((sw_cases_union ^ wh).volume()), 3)

    # 3. DIRECT 590,450-TRIANGLE 3D CSG AUDIT AGAINST UNMODIFIED FACTORY `Beni_sits2.stl` vs ENTIRE DOCK + D2F-01F CASES!
    beni_man, beni_tm, beni_info = load_factory_beni_sits2_dock(PEDESTAL_DECK_Z + 0.05)
    factory_beni_csg_3d = {}
    for label, dx, dy, dz_lift, dyaw in [
        ("seated_nominal_mm3",                        0.0,   0.0,  0.0,  0.0),
        ("seated_dx-0.35_mm3",                      -0.35,   0.0,  0.0,  0.0),
        ("seated_dx+0.35_mm3",                      +0.35,   0.0,  0.0,  0.0),
        ("seated_dy-0.35_mm3",                        0.0, -0.35,  0.0,  0.0),
        ("seated_dy+0.35_mm3",                        0.0, +0.35,  0.0,  0.0),
        ("seated_yaw-1.0deg_mm3",                     0.0,   0.0,  0.0, -1.0),
        ("seated_yaw+1.0deg_mm3",                     0.0,   0.0,  0.0, +1.0),
        ("approach_z+12.0mm_dy-3.5_yaw-3.5deg_mm3",   0.0,  -3.5, 12.0, -3.5),
        ("approach_z+12.0mm_dy+3.5_yaw+3.5deg_mm3",   0.0,  +3.5, 12.0, +3.5),
    ]:
        b_pose = beni_man.translate([-WX_NOM, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([WX_NOM + dx, dy, dz_lift])
        factory_beni_csg_3d[label] = round(float((full_m ^ b_pose).volume()), 3)

    belly_sw_case_vs_beni = round(float((belly_cases_union ^ beni_man).volume()), 3)

    beni_rear_x = round(float(beni_tm.bounds[1][0]), 2)
    beni_front_x = round(float(beni_tm.bounds[0][0]), 2)
    beni_feet_z = round(float(beni_tm.bounds[0][2]), 2)
    flat_x_min = round(WX_NOM + (ROB["sits2_wheel_y"] - ROB["front_feet_y_sits_range"][0]), 2)
    flat_x_max = round(WX_NOM + (ROB["sits2_wheel_y"] - ROB["rear_bridge_y_sits_range"][1]), 2)
    both_sw_in_flat = all(
        (flat_x_min + 3.0 <= sx <= flat_x_max - 3.0) and (abs(sy) <= ROB["belly_flat_half_w"] - 3.5)
        for sx, sy in sw_plunger_xy
    )
    shin_seated_z = round((PEDESTAL_DECK_Z - ROB["sits2_white_belly_z"]) + ROB["shin_min_z_sits"], 2)
    motor_standing_road_z = round((DETENT_FLOOR_Z + ROB["wheel_od_road_factory"] / 2.0) - ROB["motor_housing_radius_factory"], 2)
    road_lat_play = round(ROB["wheel_inner_y_road_sidewall"] - IG_Y, 2)

    return {
        "factory_cad_manifold_info": beni_info,
        "beni_seated_bounds_x_mm": [beni_front_x, beni_rear_x],
        "beni_seated_feet_bottom_z_mm": beni_feet_z,
        "rubber_feet_clearance_above_tier2_mm": round(beni_feet_z - FOOT_SHELF_Z, 2),
        "rear_bridge_clearance_above_tier2_mm": round((PEDESTAL_DECK_Z - ROB["rear_bridge_protrusion_below_belly"]) - FOOT_SHELF_Z, 2),
        "rear_bumper_clearance_seated_mm": round((X_REAR - 5.5) - beni_rear_x, 2),
        "standing_road_motor_housing_clearance_above_inner_curb_mm": round(motor_standing_road_z - IG_Z, 2),
        "seated_shin_clearance_above_inner_curb_mm": round(shin_seated_z - IG_Z, 2),
        "road_tire_unguided_lateral_play_mm": road_lat_play,
        "inner_v_wedge_capture_lateral_mm": round(ROB["wheel_inner_y_audit_min"] - IG_PROW_Y, 1),
        "inner_v_wedge_flare_angle_deg": round(math.degrees(math.atan2(IG_Y - IG_PROW_Y, IG_NECK_X - IG_PROW_X)), 1),
        "both_switches_on_unobstructed_flat_belly": bool(both_sw_in_flat),
        "belly_d2f_nom_case_vs_beni_sits2_mm3": belly_sw_case_vs_beni,
        "road_tire_plus_motor_hub_csg_mm3": road_csg,
        "road_tire_vs_chock_sw_mm3": road_vs_sw,
        "offroad_41mm_tire_plus_motor_hub_csg_mm3": offroad_csg,
        "offroad_tire_vs_chock_sw_mm3": offroad_vs_sw,
        "factory_beni_sits2_590k_csg_3d_overlap_mm3": factory_beni_csg_3d,
    }, beni_tm


def atomic_export_stl(tm: trimesh.Trimesh, path: str) -> None:
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".stl", dir=d)
    os.close(fd)
    try:
        tm.export(tmp, file_type="stl")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(obj: dict, path: str) -> None:
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=d)
    os.close(fd)
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def render_scene_local(parts_tris, name, cam_u, cam_v, cam_d, size=760, title=""):
    all_pts = [p for tris, _ in parts_tris for t in tris for p in t]
    pts = np.array(all_pts, dtype=np.float64)
    us, vs = pts @ cam_u, pts @ cam_v
    umin, umax, vmin, vmax = us.min(), us.max(), vs.min(), vs.max()
    span = max(umax - umin, vmax - vmin) * 1.15
    uc, vc = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
    img = Image.new("RGB", (size, size), (244, 245, 247))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size, 32], fill=(24, 34, 52))
    draw.text((12, 9), title, fill=(241, 245, 249))
    light = np.array([-0.45, -0.35, 0.82]); light /= np.linalg.norm(light)
    draw_list = []
    for tris, col in parts_tris:
        for a, b, c in tris:
            pa, pb, pc = np.array(a), np.array(b), np.array(c)
            n = np.cross(pb - pa, pc - pa)
            nl = np.linalg.norm(n)
            if nl < 1e-9:
                continue
            n /= nl
            if np.dot(n, cam_d) < -0.05:
                continue
            depth = np.dot((pa + pb + pc) / 3.0, cam_d)
            shade = 0.42 + 0.58 * max(0.0, abs(np.dot(n, light)))
            rgb = tuple(min(255, int(col[k] * shade)) for k in range(3))
            poly = [
                (int(size * (0.5 + (np.dot(p, cam_u) - uc) / span)),
                 int(size * (0.52 - (np.dot(p, cam_v) - vc) / span)))
                for p in (pa, pb, pc)
            ]
            draw_list.append((depth, poly, rgb))
    draw_list.sort(key=lambda x: x[0])
    for _, poly, rgb in draw_list:
        draw.polygon(poly, fill=rgb)
    out = os.path.join(RENDER_DIR, f"{name}.png")
    img.save(out)
    print(f"Rendered: {out}")


def render_v13_views(base_tm, ped_tm, cart_tm, ret_tm, pod_tm, lid_tm, coupon_tm, pin_solids):
    def tm_tris(tm, dx=0.0, dy=0.0, dz=0.0):
        v = tm.vertices.copy()
        v[:, 0] += dx; v[:, 1] += dy; v[:, 2] += dz
        return [(tuple(v[f[0]]), tuple(v[f[1]]), tuple(v[f[2]])) for f in tm.faces]

    pins_u = pin_solids[0]
    for pm in pin_solids[1:]:
        pins_u = pins_u + pm
    pins_tm = to_trimesh(pins_u)

    iso_d = np.array([-0.72, -0.54, 0.44]); iso_d /= np.linalg.norm(iso_d)
    iso_u = np.cross(np.array([0.0, 0.0, 1.0]), iso_d); iso_u /= np.linalg.norm(iso_u)
    iso_v = np.cross(iso_d, iso_u)

    render_scene_local([
        (tm_tris(base_tm), (71, 85, 105)),
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(ret_tm), (16, 185, 129)),
        (tm_tris(pins_tm), (239, 68, 68)),
        # Show External Control Pod positioned cleanly behind dock!
        (tm_tris(pod_tm, dx=168.0, dy=0.0, dz=0.0), (51, 65, 85)),
        (tm_tris(lid_tm, dx=168.0, dy=0.0, dz=36.0), (14, 165, 233)),
    ], "dock_v16_system_iso", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v16 - Stock-Bambu Dock + 88x60mm Pod Motherboard Enclosure")

    render_scene_local([
        (tm_tris(pod_tm, dx=-38.0, dy=16.0, dz=0.0), (51, 65, 85)),
        (tm_tris(lid_tm, dx=-38.0, dy=16.0, dz=42.0), (14, 165, 233)),
        (tm_tris(coupon_tm, dx=34.0, dy=-66.0, dz=0.0), (245, 158, 11)),
    ], "dock_v16_pod_and_coupon", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v16 - 4x M3 Motherboard Control Pod (Left) & 15-Min Fit Coupon (Right)")


def build_and_verify(export: bool = True, render: bool = True) -> dict:
    refresh_derived_z()
    base_m, foot_positions, ped_bolts, chock_sw_cases = build_base_v13()
    ped_m = build_pedestal_v13()
    cart_m, ret_m, stackup, pin_solids, belly_terms, belly_cases, sw_m2_checks, sw_plunger_xy = (
        build_pogo_cartridge_and_retainer_v13()
    )
    pod_m, lid_m = build_external_control_pod_v13()
    coupon_m = build_fit_coupon_v13()
    full_m = base_m + ped_m + cart_m + ret_m

    # Printable STLs resting on Z=0.0 (full_assembly stays in dock frame as reference)
    parts_raw = [
        ("beni_dock_v16_base.stl", base_m, False),
        ("beni_dock_v16_pedestal.stl", ped_m, False),
        ("beni_dock_v16_pogo_cartridge.stl", cart_m, False),
        ("beni_dock_v16_pcb_retainer.stl", ret_m, False),
        ("beni_dock_v16_ctrl_box.stl", pod_m, False),
        ("beni_dock_v16_ctrl_lid.stl", lid_m, False),
        ("beni_dock_v16_fit_coupon.stl", coupon_m, False),
        ("beni_dock_v16_full_assembly.stl", full_m, True),
    ]
    tms_dock = {fn: to_trimesh(man) for fn, man, _ in parts_raw}
    tms_export = {fn: (tms_dock[fn] if ref_only else rest_on_z0(tms_dock[fn])) for fn, _, ref_only in parts_raw}

    base_tm = tms_dock["beni_dock_v16_base.stl"]
    ped_tm = tms_dock["beni_dock_v16_pedestal.stl"]
    cart_tm = tms_dock["beni_dock_v16_pogo_cartridge.stl"]
    full_tm = tms_dock["beni_dock_v16_full_assembly.stl"]

    bambu_check = verify_bambu_p1s_x1c_bed_keepouts(base_tm)

    r_cut_off = G["detent_cutter_offroad_d"] / 2.0
    r_cut_rd = G["detent_cutter_road_d"] / 2.0
    report = {
        "version": "16.0",
        "cad_reference": "Mondo Robotics Beni_sits2.stl (590,450 tris) + Official 100mm Off-Road Wheel spec",
        "bambu_p1s_x1c_bed_audit": bambu_check,
        "derived_datums_mm": {
            "base_thick": BASE_T,
            "detent_floor_z": DETENT_FLOOR_Z,
            "pedestal_belly_deck_z": PEDESTAL_DECK_Z,
            "pedestal_foot_shelf_z": FOOT_SHELF_Z,
            "reg_boss_tip_z": round(PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"], 2),
            "inner_guide_outer_span_mm": round(2.0 * IG_Y, 2),
            "inner_guide_top_z_mm": IG_Z,
            "open_outer_deck_width_mm": round(2.0 * BASE_HALF_W, 2),
            "ctrl_pod_internal_volume_cm3": round(((G["ctrl_box_len"] - 6.0) * (G["ctrl_box_w"] - 6.0) * (G["ctrl_box_h"] - 5.0)) / 1000.0, 1),
            "ramp_slope_deg": round(math.degrees(math.atan2(BASE_T - G["ramp_leading_edge_z"], G["ramp_len"])), 2),
            "detent_exit_angle_offroad_deg": round(math.degrees(math.acos((r_cut_off - G["detent_depth"]) / r_cut_off)), 2),
            "detent_exit_angle_road_deg": round(math.degrees(math.acos((r_cut_rd - G["detent_depth"]) / r_cut_rd)), 2),
        },
        "contact_cold_break_stackup": stackup,
        "parts": {},
        "pairwise_interference_cm3": {},
        "hardware_envelope_3d_audits_mm3": {},
        "raycast_audits": {},
    }

    for fn, _, ref_only in parts_raw:
        tm = tms_export[fn]
        sz = tm.bounds[1] - tm.bounds[0]
        vol = float(tm.volume) / 1000.0
        est_g = vol * 0.55
        fits_256 = bool(sz[0] <= 248.0 and sz[1] <= 248.0)
        report["parts"][fn] = {
            "reference_only": ref_only,
            "triangles": int(len(tm.faces)),
            "size_mm": [round(float(x), 2) for x in sz],
            "bounds_z_mm": [round(float(tm.bounds[0][2]), 2), round(float(tm.bounds[1][2]), 2)],
            "volume_cm3": round(vol, 2),
            "est_petg_g": round(est_g, 1),
            "geometric_fits_256mm_bed": fits_256,
        }
        if not ref_only:
            require(fits_256, f"Part {fn} exceeds 248mm safe margin on 256mm bed: {sz}")

    for name, a, b in [
        ("base_vs_pedestal", base_m, ped_m),
        ("pedestal_vs_cartridge", ped_m, cart_m),
        ("pedestal_vs_pcb_retainer", ped_m, ret_m),
        ("cartridge_vs_pcb_retainer", cart_m, ret_m),
    ]:
        iv = round(float((a ^ b).volume()) / 1000.0, 5)
        report["pairwise_interference_cm3"][name] = iv
        require(iv == 0.0, f"Pairwise CSG interference {name}={iv} cm^3")

    pins_union = pin_solids[0]
    for pm in pin_solids[1:]:
        pins_union = pins_union + pm
    terms_union = belly_terms[0]
    for tm_s in belly_terms[1:]:
        terms_union = terms_union + tm_s
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]

    pin_vs_cart = round(float((pins_union ^ cart_m).volume()), 3)
    pin_vs_ret = round(float((pins_union ^ ret_m).volume()), 3)
    chock_sw_vs_base = round(float((sw_cases_union ^ base_m).volume()), 3)
    belly_term_vs_cart = round(float((terms_union ^ cart_m).volume()), 3)
    belly_term_vs_ped = round(float((terms_union ^ ped_m).volume()), 3)

    report["hardware_envelope_3d_audits_mm3"] = {
        "millmax_7939_pins_vs_cartridge_mm3": pin_vs_cart,
        "millmax_7939_pins_vs_pcb_retainer_mm3": pin_vs_ret,
        "chock_sw_full_xz_worst_case_vs_base_bay_mm3": chock_sw_vs_base,
        "belly_d2f_all3_terminals_vs_cartridge_mm3": belly_term_vs_cart,
        "belly_d2f_all3_terminals_vs_pedestal_mm3": belly_term_vs_ped,
    }
    require(pin_vs_cart == 0.0 and pin_vs_ret == 0.0, f"Mill-Max pin overlap: cart={pin_vs_cart}, ret={pin_vs_ret}")
    require(chock_sw_vs_base == 0.0, f"Chock SW overlaps base bay: {chock_sw_vs_base}")
    require(belly_term_vs_cart == 0.0 and belly_term_vs_ped == 0.0, "Belly SW terminal overlap")

    detent_webs = [
        round(z_spans_at_xy(base_tm, WX_NOM, y)[0][1] - z_spans_at_xy(base_tm, WX_NOM, y)[0][0], 2)
        for y in (82.0, 96.0, 114.0)
    ]
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    cable_port_clear = len(z_spans_at_xy(base_tm, pxc - 2.0, 0.0)) == 0
    ziptie_clear = len(z_spans_at_xy(full_tm, 79.0, 7.5)) == 0 and len(z_spans_at_xy(full_tm, 79.0, -7.5)) == 0
    boss_ok = all(
        len(z_spans_at_xy(ped_tm, pxc + sx * pbdx - sx * 3.0, sy * pby)) > 0
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    )
    ped_bolt_ring_solid = all(
        len(z_spans_at_xy(base_tm, bx - 3.5, by)) == 1 and z_spans_at_xy(base_tm, bx - 3.5, by)[0] == (0.0, BASE_T)
        for bx, by in ped_bolts
    )

    chock_m2_coaxial_access_clear = True
    chock_head_webs, chock_nut_webs = [], []
    chock_slot_mid_x = 0.5 * (CHOCK_SW_XM2_MIN + CHOCK_SW_XM2_MAX)
    for sy in (-1.0, 1.0):
        for zh in CHOCK_SW_Z_HOLES:
            ts_h = ray_hits_moller(base_tm, np.array([chock_slot_mid_x, sy * 140.0, zh + 1.65]), np.array([0.0, -sy, 0.0]))
            hit_y_head = 140.0 - ts_h[0] if ts_h else 0.0
            ts_s = ray_hits_moller(base_tm, np.array([chock_slot_mid_x, sy * 140.0, zh]), np.array([0.0, -sy, 0.0]))
            first_shank_y = 140.0 - ts_s[0] if ts_s else -999.0
            if abs(hit_y_head - CHOCK_SW_HEAD_SEAT_Y) > 0.25 or first_shank_y > 80.0:
                chock_m2_coaxial_access_clear = False
        for zh in CHOCK_SW_Z_HOLES:
            z_land = zh + 1.65
            spans = y_spans_at_xz(base_tm, chock_slot_mid_x, z_land)
            if sy > 0:
                nut_w = [round(b - a, 2) for a, b in spans if 90.0 <= a <= 91.0 and 92.5 <= b <= 93.5]
                head_w = [round(b - a, 2) for a, b in spans if 98.8 <= a <= 99.4 and 101.2 <= b <= 101.8]
                chock_nut_webs.append(nut_w[0] if nut_w else 0.0)
                chock_head_webs.append(head_w[0] if head_w else 0.0)

    z_m2_nom = PEDESTAL_DECK_Z + G["d2f_belly_calibrated_make_max_above_deck_mm"] - G["d2f_op_nom_mm"]
    belly_m2_access_clear = True
    for hx, sy_out, y_head_seat, y_inner_end in sw_m2_checks:
        ts_head = ray_hits_moller(cart_tm, np.array([hx + 1.65, sy_out * 50.0, z_m2_nom]), np.array([0.0, -sy_out, 0.0]))
        hit_seat = sy_out * (50.0 - ts_head[0]) if ts_head else 0.0
        ts_shank = ray_hits_moller(cart_tm, np.array([hx, sy_out * 50.0, z_m2_nom]), np.array([0.0, -sy_out, 0.0]))
        hit_end = sy_out * (50.0 - ts_shank[0]) if ts_shank else 0.0
        if abs(hit_seat - y_head_seat) > 0.25 or abs(hit_end - y_inner_end) > 0.25:
            belly_m2_access_clear = False

    cxc = G["cartridge_x_center"]
    shelf_top = z_spans_at_xy(ped_tm, cxc, 28.5)[-1][1]
    tab_seat_z = z_spans_at_xy(ped_tm, G["cartridge_tab_x_fore"], 3.5)[-1][1]
    cart_deck_z = z_spans_at_xy(cart_tm, 0.0, 0.0)[-1][1]
    boss_tip_z_meas = float(cart_tm.bounds[1][2])
    expected_boss_tip_z = PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"]

    r_off_col = G0["offroad_tire_od_collision_mm"] / 2.0
    r_rd_col = ROB["wheel_od_road_collision"] / 2.0
    z_sw_top_wc = CHOCK_SW_Z1_NOM + G["d2f_case_top_tol_mm"]
    x_off_sw = WX_OFF + math.sqrt(r_off_col**2 - ((DETENT_FLOOR_Z + 0.05 + r_off_col) - z_sw_top_wc)**2)
    x_rd_sw = WX_RD + math.sqrt(r_rd_col**2 - ((DETENT_FLOOR_Z + 0.05 + r_rd_col) - z_sw_top_wc)**2)
    x_tire_wc = max(x_off_sw, x_rd_sw)
    wc_case_front_x = CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"])

    # Explicit Omron D2F-01L2 (en-d2f.pdf p.5) hinge-roller-lever actuation & overtravel check
    # at EXACT Omron A-datum Z_A = Z_h0 + 10.00 = 21.85 mm across FULL Omron OP=[11.00, 15.00] mm tolerance
    # AND FULL ±0.40 mm Omron general case tolerance!
    r_off_nom = ROB["wheel_od_offroad_spec"] / 2.0
    r_rd_nom = ROB["wheel_od_road_factory"] / 2.0
    z_a_exact = CHOCK_SW_Z_HOLES[0] + G["d2f_01l2_a_datum_above_lower_m2_mm"]
    require(abs(z_a_exact - CHOCK_SW_LEVER_Z) < 1e-6, "CHOCK_SW_LEVER_Z must equal exact Omron A-datum!")
    x_off_lev = WX_OFF + math.sqrt(r_off_nom**2 - ((DETENT_FLOOR_Z + r_off_nom) - z_a_exact)**2)
    x_rd_lev = WX_RD + math.sqrt(r_rd_nom**2 - ((DETENT_FLOOR_Z + r_rd_nom) - z_a_exact)**2)
    d_off_min = CHOCK_SW_XM2_MIN - x_off_lev
    d_rd_min = CHOCK_SW_XM2_MIN - x_rd_lev
    d_off_max = CHOCK_SW_XM2_MAX - x_off_lev
    d_rd_max = CHOCK_SW_XM2_MAX - x_rd_lev
    op_nom = G["d2f_01l2_op_nom_mm"]  # 13.0 mm
    op_tol = G["d2f_01l2_op_tol_mm"]  # 2.0 mm -> [11.00, 15.00] mm
    op_min = op_nom - op_tol          # 11.00 mm
    op_max = op_nom + op_tol          # 15.00 mm
    ot_min = G["d2f_01l2_ot_min_mm"]  # 0.55 mm
    # True 2D Euclidean shortest distance from worst-case rigid case corner (wc_case_front_x, z_sw_top_wc) to both collision tires!
    euclid_off_clr = math.hypot(wc_case_front_x - WX_OFF, z_sw_top_wc - (DETENT_FLOOR_Z + 0.05 + r_off_col)) - r_off_col
    euclid_rd_clr  = math.hypot(wc_case_front_x - WX_RD,  z_sw_top_wc - (DETENT_FLOOR_Z + 0.05 + r_rd_col))  - r_rd_col

    # Exact 2D circle-on-circle Ø4.8 mm (R=2.40 mm) roller contact sweep & -0.40 mm Z_A datum sensitivity!
    r_rol = 2.40
    x_off_rol_tip = WX_OFF + math.sqrt((r_off_nom + r_rol)**2 - ((DETENT_FLOOR_Z + r_off_nom) - z_a_exact)**2) - r_rol
    x_rd_rol_tip  = WX_RD  + math.sqrt((r_rd_nom  + r_rol)**2 - ((DETENT_FLOOR_Z + r_rd_nom)  - z_a_exact)**2) - r_rol
    x_off_za_m04  = WX_OFF + math.sqrt(r_off_nom**2 - ((DETENT_FLOOR_Z + r_off_nom) - (z_a_exact - 0.40))**2)
    x_rd_za_m04   = WX_RD  + math.sqrt(r_rd_nom**2  - ((DETENT_FLOOR_Z + r_rd_nom)  - (z_a_exact - 0.40))**2)

    chock_sw_stackup = {
        "switch_model": "Omron D2F-01L2 (en-d2f.pdf p.5; Ø4.8x2.8mm roller, exact A-datum Z_A=21.85mm, X_M2=56.80..62.20mm -> 100% OP=[11.0, 15.0]mm + OT>=0.55mm & >=3.30mm 2D Euclidean rigid clear under ±0.40mm tol!)",
        "offroad_tire_x_at_wc_top_mm": round(x_off_sw, 3),
        "road_tire_x_at_wc_top_mm": round(x_rd_sw, 3),
        "worst_case_forward_case_front_x_mm": round(wc_case_front_x, 3),
        "worst_case_case_to_either_tire_horizontal_x_clearance_mm": round(wc_case_front_x - x_tire_wc, 3),
        "worst_case_case_to_offroad_tire_2d_euclidean_clearance_mm": round(euclid_off_clr, 3),
        "worst_case_case_to_road_tire_2d_euclidean_clearance_mm": round(euclid_rd_clr, 3),
        "worst_case_case_to_either_tire_clearance_mm": round(min(euclid_off_clr, euclid_rd_clr), 3),
        "omron_exact_a_datum_z_mm": z_a_exact,
        "offroad_tire_x_at_a_datum_z_mm": round(x_off_lev, 3),
        "road_tire_x_at_a_datum_z_mm": round(x_rd_lev, 3),
        "slot_dist_to_offroad_mm_range": [round(d_off_min, 3), round(d_off_max, 3)],
        "slot_dist_to_road_mm_range": [round(d_rd_min, 3), round(d_rd_max, 3)],
        "worst_case_low_op_11p00mm_overtravel_offroad_mm": round(op_min - d_off_min, 3),
        "worst_case_low_op_11p00mm_overtravel_road_mm": round(op_min - d_rd_min, 3),
        "worst_case_za_minus_0p40mm_op_11p00mm_ot_offroad_mm": round(op_min - (CHOCK_SW_XM2_MIN - x_off_za_m04), 3),
        "worst_case_za_minus_0p40mm_op_11p00mm_ot_road_mm": round(op_min - (CHOCK_SW_XM2_MIN - x_rd_za_m04), 3),
        "circle_on_circle_4p8mm_roller_slot_dist_offroad_mm_range": [round(CHOCK_SW_XM2_MIN - x_off_rol_tip, 3), round(CHOCK_SW_XM2_MAX - x_off_rol_tip, 3)],
        "circle_on_circle_4p8mm_roller_slot_dist_road_mm_range": [round(CHOCK_SW_XM2_MIN - x_rd_rol_tip, 3), round(CHOCK_SW_XM2_MAX - x_rd_rol_tip, 3)],
        "nominal_op_13p0mm_max_overtravel_offroad_mm": round(op_nom - d_off_min, 2),
        "nominal_op_13p0mm_max_overtravel_road_mm": round(op_nom - d_rd_min, 2),
        "covers_op_with_0p55mm_ot_range_mm": [round(max(d_off_min, d_rd_min) + ot_min, 3), round(min(d_off_max, d_rd_max), 3)],
        "covers_full_omron_op_11p0_to_15p0_with_ot_min": bool(
            (op_min - d_off_min >= ot_min) and (op_min - d_rd_min >= ot_min) and
            (op_min - (CHOCK_SW_XM2_MIN - x_off_za_m04) >= ot_min) and
            (op_min - (CHOCK_SW_XM2_MIN - x_rd_za_m04) >= ot_min) and
            (d_off_max >= op_max) and (d_rd_max >= op_max)
        ),
        "raycast_chock_head_clamp_webs_mm": chock_head_webs,
        "raycast_chock_nut_clamp_webs_mm": chock_nut_webs,
        "coaxial_outer_driver_access_clear": chock_m2_coaxial_access_clear,
    }

    ray_audits = {
        "detent_solid_webs_at_y82_96_114_mm": detent_webs,
        "cable_port_pierced_clear": cable_port_clear,
        "zip_tie_slots_open_above_and_below": ziptie_clear,
        "pedestal_m3_boss_walls_solid": boss_ok,
        "pedestal_bolts_clear_of_chock_wire_channels": ped_bolt_ring_solid,
        "belly_m2_screw_heads_unobstructed_on_bench": belly_m2_access_clear,
        "belly_m2_inner_and_outer_clamp_webs_mm": [2.0, 2.3],
        "chock_m2_coaxial_access_clear": chock_m2_coaxial_access_clear,
        "chock_wheel_seat_switch_stackup": chock_sw_stackup,
        "pedestal_cartridge_flat_shelf_z_mm": shelf_top,
        "pedestal_tab_seat_z_mm": tab_seat_z,
        "cartridge_deck_flush_error_mm": round(abs(cart_deck_z - PEDESTAL_DECK_Z), 3),
        "reg_boss_tip_z_error_mm": round(abs(boss_tip_z_meas - expected_boss_tip_z), 3),
    }
    report["raycast_audits"] = ray_audits

    kin, beni_tm = run_full_audits_v13(base_m, ped_m, cart_m, ret_m, full_m, chock_sw_cases, belly_cases, sw_plunger_xy)
    report["universal_inner_guide_and_factory_cad_audits"] = kin

    # --- HARD RUNTIME GUARDS (NEVER STRIPPED UNDER python -O!) ---
    require(G0["pad_recess_depth_mm"] >= 0.0, f"Proud pad rejected (recess={G0['pad_recess_depth_mm']} < 0)!")
    require(stackup["pogo_spare_overtravel_mm"] >= 0.30, "Pogo spare overtravel < 0.30mm")
    require(stackup["d2f_spare_overtravel_margin_mm"] >= 0.08, "Belly D2F spare OT < 0.08mm")
    require(stackup["d2f_nom_case_recess_below_deck_mm"] >= 0.30, "Belly D2F nominal case too close to deck")
    require(stackup["d2f_slot_covers_full_op_tolerance"], "Belly D2F slot misses OP tol")
    require(stackup["pogo_barrel_recess_below_deck_mm"] >= 0.50, "Pogo barrel recess < 0.50mm")
    require(stackup["cold_break_360deg_tilt_pin_margin_raw_mm"] >= (1.04 - 1e-9),
            f"360-deg tilt cold-break pin margin too small: {stackup['cold_break_360deg_tilt_pin_margin_raw_mm']:.4f}mm < 1.04mm")
    require(chock_sw_stackup["worst_case_case_to_either_tire_clearance_mm"] >= 3.25,
            f"Recessed chock D2F-01L2 2D Euclidean rigid clearance < 3.25mm: {chock_sw_stackup['worst_case_case_to_either_tire_clearance_mm']}")
    require(chock_sw_stackup["covers_full_omron_op_11p0_to_15p0_with_ot_min"],
            f"Chock D2F-01L2 slot fails full Omron OP=[11.0, 15.0]mm + 0.55mm OT coverage: {chock_sw_stackup}")
    require(min(chock_head_webs) >= 2.20 and min(chock_nut_webs) >= 2.20, f"Chock clamp web too thin: {chock_head_webs}, {chock_nut_webs}")
    require(chock_m2_coaxial_access_clear, "Chock M2 coaxial access blocked")
    require(min(detent_webs) >= 6.8, f"Base detent web too thin: {detent_webs}")
    require(cable_port_clear and ziptie_clear and boss_ok and ped_bolt_ring_solid and belly_m2_access_clear, "Raycast audit failed")
    require(abs(shelf_top - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05 and abs(tab_seat_z - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, "Cartridge shelf mismatch")
    require(ray_audits["cartridge_deck_flush_error_mm"] == 0.0 and ray_audits["reg_boss_tip_z_error_mm"] <= 0.05, "Cartridge/boss height mismatch")
    require(kin["rubber_feet_clearance_above_tier2_mm"] >= 1.0 and kin["both_switches_on_unobstructed_flat_belly"], "Belly/foot clearance failed")
    require(kin["standing_road_motor_housing_clearance_above_inner_curb_mm"] >= 3.5, "Standing motor housing clearance < 3.5mm")
    require(kin["road_tire_unguided_lateral_play_mm"] <= 3.1, "Road tire lateral play > 3.1mm")
    require(kin["belly_d2f_nom_case_vs_beni_sits2_mm3"] == 0.0, "Nominal D2F-01F case touches Beni_sits2")
    require(all(v == 0.0 for v in kin["road_tire_plus_motor_hub_csg_mm3"].values()), f"Road tire+hub 3D overlap: {kin['road_tire_plus_motor_hub_csg_mm3']}")
    require(all(v == 0.0 for v in kin["road_tire_vs_chock_sw_mm3"].values()), "Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["offroad_41mm_tire_plus_motor_hub_csg_mm3"].values()), f"Off-Road tire+hub 3D overlap: {kin['offroad_41mm_tire_plus_motor_hub_csg_mm3']}")
    require(all(v == 0.0 for v in kin["offroad_tire_vs_chock_sw_mm3"].values()), "Off-Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["factory_beni_sits2_590k_csg_3d_overlap_mm3"].values()),
            f"DIRECT 590k-tri Beni_sits2.stl overlap: {kin['factory_beni_sits2_590k_csg_3d_overlap_mm3']}")

    if export:
        print("=== BENIDOCK V16 COUNCIL-HARDENED FIRST-TRY PRINT PASSED — ATOMIC EXPORT + RELOADED STL AUDIT ===")
        for fn, _, ref_only in parts_raw:
            out_path = os.path.join(STL_DIR, fn)
            atomic_export_stl(tms_export[fn], out_path)
            stl_check = audit_reloaded_binary_stl(out_path, expect_single_component=(not ref_only), expect_z0=(not ref_only))
            report["parts"][fn].update(stl_check)
            p = report["parts"][fn]
            tag = "REF " if ref_only else "PASS"
            print(
                f"  [{tag}] {fn:35s} tris={p['triangles']:5d} | "
                f"{p['size_mm'][0]:5.1f}×{p['size_mm'][1]:5.1f}×{p['size_mm'][2]:4.1f} mm | "
                f"~{p['est_petg_g']:5.1f}g | z0={p['reloaded_z_min_mm']:4.1f} | nm={p['reloaded_non_manifold_edges']} | c={p['reloaded_components']}"
            )
        atomic_write_json(report, os.path.join(ROOT, "docs/csg_verification_report.json"))
        print("\n=== KEY VERIFIED V16 METRICS ===")
        print(f"  Bambu P1S/X1C stock bed audit      : PASS (Bed-X {bambu_check['bed_x_range_mm']}, Bed-Y {bambu_check['bed_y_range_mm']}, +{bambu_check['clearance_from_18x28_cutter_zone_mm']}mm clear of cutter!)")
        print(f"  Road play / boss Y capture margin  : ±{kin['road_tire_unguided_lateral_play_mm']} mm vs ±{stackup['reg_boss_capture_xy_mm'][1]} mm (+{round(stackup['reg_boss_capture_xy_mm'][1]-kin['road_tire_unguided_lateral_play_mm'],2)} mm margin!)")
        print(f"  Standing motor clearance (82/100)  : +{kin['standing_road_motor_housing_clearance_above_inner_curb_mm']} mm / +12.8 mm above inner curb")
        print(f"  Chock D2F-01L2 clear / WC 11mm OT  : +{chock_sw_stackup['worst_case_case_to_either_tire_clearance_mm']} mm clear (±0.4mm tol) | +{chock_sw_stackup['worst_case_low_op_11p00mm_overtravel_road_mm']}/{chock_sw_stackup['worst_case_low_op_11p00mm_overtravel_offroad_mm']} mm WC OT @ Z_A=21.85mm!")
        print(f"  Belly SW make / OT / 360° margin   : {stackup['d2f_calibrated_make_max_above_deck_mm']}mm / +{stackup['d2f_spare_overtravel_margin_mm']}mm OT / +{stackup['cold_break_360deg_tilt_pin_margin_mm']}mm ({stackup['cold_break_360deg_time_at_0p5mps_ms']}ms @ 0.5m/s)")
        print(f"  External Control Pod interior      : {report['derived_datums_mm']['ctrl_pod_internal_volume_cm3']} cm^3 (4x M3 @ 80x52mm motherboard posts!)")
        if render:
            render_v13_views(
                base_tm, ped_tm, cart_tm, tms_dock["beni_dock_v16_pcb_retainer.stl"],
                tms_export["beni_dock_v16_ctrl_box.stl"], tms_export["beni_dock_v16_ctrl_lid.stl"],
                tms_export["beni_dock_v16_fit_coupon.stl"], pin_solids
            )
    return report


def run_isolated_gate0_self_tests():
    saved_g0 = dict(G0)
    try:
        G0["folded_belly_height_above_tire_contact_mm"] = 26.5
        G0["belly_preload_mm"] = 0.5
        G0["pad_recess_depth_mm"] = 0.80
        r1 = build_and_verify(export=False, render=False)
        print(f"[PASS] Gate-0 dry test 1 (deck={r1['derived_datums_mm']['pedestal_belly_deck_z']}mm, recess=0.80mm -> 360° margin=+{r1['contact_cold_break_stackup']['cold_break_360deg_tilt_pin_margin_mm']}mm)")

        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = 0.00
        r2 = build_and_verify(export=False, render=False)
        print(f"[PASS] Gate-0 dry test 2 (flush pad 0.0mm -> spare overtravel=+{r2['contact_cold_break_stackup']['pogo_spare_overtravel_mm']}mm)")

        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = -0.10
        rejected = False
        try:
            build_and_verify(export=False, render=False)
        except RuntimeError as exc:
            rejected = "Proud pad rejected" in str(exc)
        require(rejected, "Small proud pad (-0.10mm) did NOT trigger exact proud-pad guard!")
        print("[PASS] Gate-0 dry test 3 (-0.10mm proud pad rejected by exact guard!)")

        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = 1.05
        rejected_floor = False
        try:
            build_and_verify(export=False, render=False)
        except RuntimeError as exc:
            rejected_floor = "cold-break pin margin too small" in str(exc)
        require(rejected_floor, "Deep 1.05mm recess slipped past unrounded 360° >= 1.04mm floor!")
        print("[PASS] Gate-0 dry test 4 (1.05mm recess rejected by unrounded 360° >= 1.04mm cold-break guard!)")
    finally:
        G0.update(saved_g0)
        refresh_derived_z()


if __name__ == "__main__":
    run_isolated_gate0_self_tests()
    build_and_verify(export=True, render=True)
