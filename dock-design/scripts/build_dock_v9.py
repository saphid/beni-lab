#!/usr/bin/env python3
"""
BeniDock v9 — Single Canonical Self-Contained CSG CAD Builder, Complete 3D Hardware-Envelope
& Real-Underside Registration-Pocket Auditor, Pre-Export Self-Test Gate, and Reloaded-STL Verifier.

v9 Remake around Beni's REAL physical underside (verified via 4K hardware teardown macro + Open-Beni):
  1. Central Self-Centering Tapered Registration Boss (monolithic with swappable pogo cartridge!):
     - Mates directly into Beni's central inverted-pyramid registration pocket (11.0 x 20.0mm mouth,
       5.2 x 11.5mm floor, 3.8mm deep, centered at X_aft = +18.5mm / X_dock = +29.6mm, Y = 0).
     - Boss base 10.2 x 19.2mm -> crown 4.4 x 10.7mm (+3.20mm proud of belly datum, ~40° lead-in walls):
       captures ±3.1mm Y, ±4.5mm X, ±7° yaw and locks the two pogo pins to < ±0.4mm with ZERO multi-part
       stackup error between the alignment key and the pogo bores.
  2. Real Bottom Charging Contacts (2x single high-current Mill-Max 7939 pins flanking the boss):
     - Positioned at X_dock = +26.6mm (X_aft = +15.5mm, 3.0mm forward of boss center), Y = ±15.2mm
       (30.4mm lateral pitch), targeting the two Ø3.6mm recessed chrome charging cups.
     - 1 centered pin per pole (8.8A continuous derated >> 2.43A eFuse limit); explicit pairwise pin
       spacing guard >= 3.0mm; pcb_recess_h = 2.86mm gives +0.51mm barrel recess and >= +1.20mm
       360° rigid-body tilt cold-break margin across pad_recess_depth_mm in [0.00..0.80mm].
  3. Two-Tier Stepped Pedestal Deck (clears ALL FOUR ~5.0mm protruding rubber feet + rear bridge!):
     - Tier 1 raised white-belly datum plateau (X = 2.0..44.0mm, Z = 36.50mm) fits cleanly BETWEEN
       Beni's front rubber feet (X <= +0.6mm) and rear raised bridge / rear feet (X >= +44.1mm).
     - Tier 2 step-down front & rear shelves (Z = 30.50mm = Z_belly - 6.0mm) give >= 1.0mm air gap
       under all four 5.0mm protruding rubber feet -> ZERO foot-jacking of belly datum or switches!
     - Fore/aft cartridge M3 hold-down tabs sit flush on Tier 2 at Z = 26.50..30.50mm -> ENTIRE
       monolithic cartridge + boss + tabs prints flat on the bed with ZERO supports!
  4. Diagonal Single-Datum Cold-Break Belly Switches (2x Omron D2F-01F):
     - Fore-Left SW1 plunger at (7.7, -21.5) & Aft-Right SW2 plunger at (38.6, +21.5), straddling
       both pogo pins on the EXACT SAME white-belly datum plane (missing every screw & foot).
     - 360° rigid-body tilt sweep proves worst pin/switch lift ratio <= 1.45x -> >= +1.35mm margin!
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
CFG_PATH = os.path.join(ROOT, "config/dock_v9_params.json")
STL_DIR = os.path.join(ROOT, "stl")
RENDER_DIR = os.path.join(ROOT, "renders")
OPEN_BENI_DIR = os.path.join(ROOT, "ref/open-beni/meshes")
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
ROB = CFG["robot_envelope_open_beni_mm"]

DETENT_FLOOR_Z = G["base_thick"] - G["detent_depth"]  # 7.0 mm
PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])

POCKET_IN_Y = G["pocket_in_y"]                       # 107.0 mm
POCKET_OUT_Y = POCKET_IN_Y + G["wall_thick"]         # 113.5 mm
X_TIP = G["x_ramp_tip"]                              # -132.0 mm
X_RTOP = X_TIP + G["ramp_len"]                       # -68.0 mm
X_NECK = G["x_neck"]                                 # -36.0 mm
X_REAR = G["x_rear_edge"]                            # +120.0 mm

SLOPE = (G["wing_funnel_in_y"] - POCKET_IN_Y) / (X_NECK - X_TIP)  # 0.375
BASE_FUNNEL_IN_Y = POCKET_IN_Y + SLOPE * (X_NECK - X_RTOP)        # 119.0 mm
BASE_SPLICE_OUT_Y = 126.0
WING_FUNNEL_IN_Y = G["wing_funnel_in_y"]                          # 143.0 mm
WING_FUNNEL_OUT_Y = WING_FUNNEL_IN_Y + G["wall_thick"]            # 149.5 mm
LAP_T = G["wing_lap_thick"]                                       # 8.0 mm

# Chock switch vertical mount datums (thickened 2.40mm webs, Z_floor=7.10mm clearing +0.4mm Z tol!)
CHOCK_SW_BAY_Z0 = 7.10
CHOCK_SW_Z0_NOM = 7.70
CHOCK_SW_Z1_NOM = 20.50
CHOCK_SW_LEVER_Z = 22.2
CHOCK_SW_XM2_MIN = 48.2
CHOCK_SW_XM2_MAX = 51.7
CHOCK_SW_Z_HOLES = (10.85, 17.35)
CHOCK_SW_HEAD_SEAT_Y = 97.5
CHOCK_SW_NUT_FACE_Y = 86.5


def refresh_derived_z():
    global PEDESTAL_DECK_Z, FOOT_SHELF_Z
    PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
    FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])


def box(x0, x1, y0, y1, z0, z1) -> m3.Manifold:
    return m3.Manifold.cube([x1 - x0, y1 - y0, z1 - z0], False).translate([x0, y0, z0])


def cyl_z(cx, cy, z0, z1, d, segs=48) -> m3.Manifold:
    return m3.Manifold.cylinder(z1 - z0, d / 2.0, d / 2.0, segs, False).translate([cx, cy, z0])


def cyl_y(cx, y0, y1, cz, d, segs=96) -> m3.Manifold:
    return (
        m3.Manifold.cylinder(y1 - y0, d / 2.0, d / 2.0, segs, False)
        .rotate([-90.0, 0.0, 0.0])
        .translate([cx, y0, cz])
    )


def cyl_x(x0, x1, cy, cz, d, segs=32) -> m3.Manifold:
    return (
        m3.Manifold.cylinder(x1 - x0, d / 2.0, d / 2.0, segs, False)
        .rotate([0.0, 90.0, 0.0])
        .translate([x0, cy, cz])
    )


def slot_x_along_y(x0, x1, y0, y1, cz, d, segs=24) -> m3.Manifold:
    return m3.Manifold.hull(cyl_y(x0, y0, y1, cz, d, segs) + cyl_y(x1, y0, y1, cz, d, segs))


def slot_z_along_y(cx, y0, y1, z0, z1, d, segs=24) -> m3.Manifold:
    return m3.Manifold.hull(cyl_y(cx, y0, y1, z0, d, segs) + cyl_y(cx, y0, y1, z1, d, segs))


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


def frustum_boss_z(cx, cy, base_lx, base_wy, top_lx, top_wy, z0, z1, r_base=1.2, r_top=0.8) -> m3.Manifold:
    """Smooth 4-sided truncated-pyramid boss with rounded vertical corners and chamfered crown."""
    b = rounded_rect_slab_z(cx, cy, base_lx, base_wy, z0, z0 + 0.25, r_base)
    t = rounded_rect_slab_z(cx, cy, top_lx, top_wy, z1 - 0.35, z1 - 0.10, r_top)
    crown = rounded_rect_slab_z(cx, cy, max(1.0, top_lx - 0.7), max(1.0, top_wy - 0.7), z1 - 0.10, z1, max(0.3, r_top - 0.3))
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


def funnel_in_y_at_x(x: float) -> float:
    if x >= X_NECK:
        return POCKET_IN_Y
    return POCKET_IN_Y + SLOPE * (X_NECK - x)


# ---------------------------------------------------------------------------
# PART 1: MAIN 1-PIECE BASEPLATE (252.0 × 252.0 × 24.0 mm)
# ---------------------------------------------------------------------------
def build_base_v9():
    bt = G["base_thick"]
    wh = G["wall_height"]
    wx = G["wheel_x_pocket"]
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    r_cut = G["detent_cutter_d"] / 2.0
    det_cz = bt + r_cut - G["detent_depth"]

    floor = extrude_xy([
        (X_RTOP, -BASE_SPLICE_OUT_Y),
        (-44.0, -BASE_SPLICE_OUT_Y),
        (X_NECK, -POCKET_OUT_Y),
        (X_REAR, -POCKET_OUT_Y),
        (X_REAR, POCKET_OUT_Y),
        (X_NECK, POCKET_OUT_Y),
        (-44.0, BASE_SPLICE_OUT_Y),
        (X_RTOP, BASE_SPLICE_OUT_Y),
    ], 0.0, bt)

    ramp_half_w = BASE_FUNNEL_IN_Y
    ramp = hull_pair(
        box(X_RTOP - 0.5, X_RTOP, -ramp_half_w, ramp_half_w, 0.0, bt),
        box(X_TIP, X_TIP + 0.5, -ramp_half_w, ramp_half_w, 0.0, G["ramp_leading_edge_z"]),
    )

    rear_bumper = box(X_REAR - 8.0, X_REAR, -POCKET_OUT_Y, POCKET_OUT_Y, 0.0, 16.0)
    solid = floor + ramp + rear_bumper

    wing_insert_xy = []
    for sy in (-1.0, 1.0):
        y0, y1 = (POCKET_IN_Y, POCKET_OUT_Y) if sy > 0 else (-POCKET_OUT_Y, -POCKET_IN_Y)
        solid = solid + box(X_NECK, X_REAR, y0, y1, 0.0, wh)

        if sy > 0:
            pts_f = [
                (X_RTOP, BASE_FUNNEL_IN_Y),
                (X_NECK, POCKET_IN_Y),
                (X_NECK, POCKET_OUT_Y),
                (-44.0, BASE_SPLICE_OUT_Y),
                (X_RTOP, BASE_SPLICE_OUT_Y),
            ]
            lap_pts = [
                (X_RTOP - 0.5, BASE_FUNNEL_IN_Y - 0.2),
                (-44.0, funnel_in_y_at_x(-44.0) - 0.2),
                (-44.0, BASE_SPLICE_OUT_Y + 1.0),
                (X_RTOP - 0.5, BASE_SPLICE_OUT_Y + 1.0),
            ]
        else:
            pts_f = [
                (X_RTOP, -BASE_SPLICE_OUT_Y),
                (-44.0, -BASE_SPLICE_OUT_Y),
                (X_NECK, -POCKET_OUT_Y),
                (X_NECK, -POCKET_IN_Y),
                (X_RTOP, -BASE_FUNNEL_IN_Y),
            ]
            lap_pts = [
                (X_RTOP - 0.5, -(BASE_SPLICE_OUT_Y + 1.0)),
                (-44.0, -(BASE_SPLICE_OUT_Y + 1.0)),
                (-44.0, -(funnel_in_y_at_x(-44.0) - 0.2)),
                (X_RTOP - 0.5, -(BASE_FUNNEL_IN_Y - 0.2)),
            ]
        solid = solid + extrude_xy(pts_f, 0.0, wh)
        solid = solid - extrude_xy(lap_pts, -0.5, LAP_T + 0.2)

        cy0, cy1 = (G["detent_y_inner"], POCKET_IN_Y) if sy > 0 else (-POCKET_IN_Y, -G["detent_y_inner"])
        solid = solid + box(wx + 12.0, 68.0, cy0, cy1, bt, bt + G["chock_height_above_base"])

        for bx, by_mag in [(-60.0, 121.0), (-49.0, 119.5)]:
            by = sy * by_mag
            wing_insert_xy.append((bx, by))
            solid = solid - cyl_z(bx, by, LAP_T, LAP_T + 10.2, G["m3_insert_bore_d"])

    chock_sw_case_solids = []
    for sy in (-1.0, 1.0):
        dy0, dy1 = (G["detent_y_inner"], G["detent_y_outer"]) if sy > 0 else (-G["detent_y_outer"], -G["detent_y_inner"])
        solid = solid - cyl_y(wx, dy0, dy1, det_cz, G["detent_cutter_d"])

        wy = sy * 92.0
        solid = solid - box(42.40, 54.0, wy - 3.1, wy + 3.1, CHOCK_SW_BAY_Z0, 24.5)
        solid = solid - box(39.0, 44.0, wy - 3.1, wy + 3.1, 19.5, 24.5)
        solid = solid - box(53.5, 60.0, wy - 4.0, wy + 4.0, CHOCK_SW_BAY_Z0, 22.0)

        ya_s, yb_s = sorted([sy * 76.5, sy * (CHOCK_SW_HEAD_SEAT_Y + 0.5)])
        ya_h, yb_h = sorted([sy * CHOCK_SW_HEAD_SEAT_Y, sy * (POCKET_OUT_Y + 1.5)])
        for zh in CHOCK_SW_Z_HOLES:
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_s, yb_s, zh, 2.3)
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_h, yb_h, zh, 4.6)

        yn0, yn1 = sorted([sy * 76.5, sy * CHOCK_SW_NUT_FACE_Y])
        solid = solid - box(46.0, 54.5, yn0, yn1, 7.6, 20.5)

        # Under-base wire channel at X = 56.0..60.0mm (+4.0mm clear of rear pedestal bolts at X=52.0mm!)
        solid = solid - cyl_z(58.0, wy, -0.5, CHOCK_SW_BAY_Z0 + 0.5, 4.5)
        yc0, yc1 = sorted([0.0, wy])
        solid = solid - box(56.0, 60.0, yc0, yc1, -0.5, 3.8)

        sw_case_wc = box(
            CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_XM2_MIN + 1.5,
            wy - G["d2f_body_w"] / 2.0,
            wy + G["d2f_body_w"] / 2.0,
            CHOCK_SW_Z_HOLES[0] - (3.15 + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_Z1_NOM + G["d2f_case_top_tol_mm"],
        )
        chock_sw_case_solids.append(sw_case_wc)

    ch_w = G["cable_ch_w"]
    ch_h = G["cable_ch_h"]
    solid = solid - box(pxc - 8.0, X_REAR + 2.0, -ch_w / 2.0, ch_w / 2.0, -0.5, ch_h)
    solid = solid - cyl_z(pxc + 4.0, 0.0, -0.5, bt + 1.0, G["cable_port_d"])
    for sy in (-1.0, 1.0):
        solid = solid - box(76.0, 82.0, sy * (ch_w / 2.0 + 3.0) - 1.6, sy * (ch_w / 2.0 + 3.0) + 1.6, -0.5, bt + 1.0)

    ped_bolts = [(pxc + sx * pbdx, sy * 27.5) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    for bx, by in ped_bolts:
        solid = solid - cyl_z(bx, by, -0.5, bt + 1.0, G["m3_clear_d"])
        solid = solid - cyl_z(bx, by, -0.5, G["m3_shcs_cbore_h"], G["m3_shcs_cbore_d"])

    foot_positions = [
        (-56.0, -92.0), (-56.0, 92.0),
        (-12.0, -92.0), (-12.0, 92.0),
        (96.0, -92.0),  (96.0, 92.0),
    ]
    for fx, fy in foot_positions:
        solid = solid - cyl_z(fx, fy, -0.2, G["foot_recess_h"], G["foot_recess_d"])

    return solid, foot_positions, wing_insert_xy, ped_bolts, chock_sw_case_solids


def build_funnel_wing_v9(side: float) -> m3.Manifold:
    y_in_tip = WING_FUNNEL_IN_Y
    y_out_tip = WING_FUNNEL_OUT_Y
    y_in_spl = funnel_in_y_at_x(X_RTOP - 0.15)
    y_in_end = funnel_in_y_at_x(-44.2)

    pts = [
        (X_TIP, y_in_tip),
        (X_RTOP - 0.15, y_in_spl),
        (-44.2, y_in_end),
        (-44.2, BASE_SPLICE_OUT_Y),
        (X_RTOP - 0.15, BASE_SPLICE_OUT_Y),
        (X_TIP, y_out_tip),
    ]
    if side < 0:
        pts = [(x, -y) for (x, y) in reversed(pts)]

    wing = extrude_xy(pts, 0.0, 26.0)
    y_lo, y_hi = (100.0, 160.0) if side > 0 else (-160.0, -100.0)
    wing = wing - box(X_RTOP - 0.25, -40.0, y_lo, y_hi, LAP_T, 28.0)

    dx = (X_RTOP - 0.15) - X_TIP
    dz = 24.0 - 12.0
    ang_deg = math.degrees(math.atan2(dz, dx))
    cutter = (
        m3.Manifold.cube([120.0, 80.0, 30.0], False)
        .translate([-20.0, 0.0, 0.0])
        .rotate([0.0, -ang_deg, 0.0])
        .translate([X_TIP, 90.0 if side > 0 else -170.0, 12.0])
    )
    wing = wing - cutter

    for bx, by_mag in [(-60.0, 121.0), (-49.0, 119.5)]:
        by = side * by_mag
        wing = wing - cyl_z(bx, by, -0.5, LAP_T + 0.5, G["m3_clear_d"])
        wing = wing - cyl_z(bx, by, -0.5, 3.2, G["m3_shcs_cbore_d"])
    return wing


# ---------------------------------------------------------------------------
# PART 2: TWO-TIER STEPPED PEDESTAL (clears all 4 rubber feet + rear bridge!)
# ---------------------------------------------------------------------------
def build_pedestal_v9() -> m3.Manifold:
    bt = G["base_thick"]
    dz = PEDESTAL_DECK_Z
    fz = FOOT_SHELF_Z
    cr_y = G["cradle_rail_start_y"]
    cr_h = G["cradle_rail_rise_z"]
    pxc = G["pedestal_x_center"]
    plen = G["pedestal_len"]
    pbdx = G["pedestal_bolt_dx"]
    base_half_w = G["pedestal_base_w"] / 2.0
    t1_x0 = G["tier1_x_min"]
    t1_x1 = G["tier1_x_max"]
    t1_bev = G["tier1_bevel_x"]

    cxc = G["cartridge_x_center"]
    clen = G["cartridge_len"]
    cw = G["cartridge_w"]
    ch = G["cartridge_h"]
    shelf_z = dz - ch  # 26.50 mm

    # Lower pedestal trunk spanning full X_dock = pxc ± plen/2 up to Tier 2 foot-clearance shelf (Z = FOOT_SHELF_Z)
    prof_tier2_yz = [
        (-base_half_w, bt),
        (base_half_w, bt),
        (cr_y + 2.0, fz),
        (-(cr_y + 2.0), fz),
    ]
    lower_trunk = extrude_yz(prof_tier2_yz, pxc - plen / 2.0, pxc + plen / 2.0)

    # Raised Tier 1 white-belly datum plateau (concave cradle profile — NO convex hull across rails!)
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

    # Front/rear outer chamfers on lower trunk ends
    for sx in (-1.0, 1.0):
        x_end = pxc + sx * (plen / 2.0)
        bev = (
            m3.Manifold.cube([10.0, 88.0, 10.0], True)
            .rotate([0.0, sx * 45.0, 0.0])
            .translate([x_end + sx * 2.0, 0.0, fz + 2.0])
        )
        body = body - bev

    # Inner electronics cavity under cartridge (leaves generous 3.5mm perimeter shelf at shelf_z = 26.50mm!)
    bay_len = clen - 7.0
    bay_w = cw - 9.0
    cav_lower = box(cxc - bay_len / 2.0, cxc + bay_len / 2.0, -bay_w / 2.0, bay_w / 2.0, bt - 0.5, shelf_z + 0.5)

    # Upper cartridge U-channel pocket: cuts cleanly through Tier-1 front/rear (ZERO thin slivers!)
    # Cartridge is positively indexed in Y by thick 6.5mm side cradle walls and in X/Z by fore/aft M3 tabs!
    cav_upper = box(
        t1_x0 - 0.5, t1_x1 + 0.5,
        -(cw + 0.6) / 2.0, (cw + 0.6) / 2.0,
        shelf_z, dz + 5.0,
    )
    body = body - cav_lower - cav_upper

    # Fore & aft cartridge M3 hold-down tab pockets in Tier 2 (Z = shelf_z..fz+1.0 -> 4.0mm flush!)
    tab_w = G["cartridge_tab_w"] + 0.6
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    body = body - box(tab_x_fore - 3.8, cxc - clen / 2.0 + 0.5, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)
    body = body - box(cxc + clen / 2.0 - 0.5, tab_x_aft + 3.8, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)

    # Side ventilation slots along lower electronics cavity
    for vx in (-12.0, 0.0, 12.0, 24.0):
        body = body - box(pxc + vx - 2.0, pxc + vx + 2.0, -40.0, 40.0, bt + 3.5, bt + 8.5)

    # 4x M3x5 heat-set inserts for bolting pedestal to baseplate (X = pxc ± 30.0 = -8.0 & +52.0!)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            body = body - cyl_z(pxc + sx * pbdx, sy * 27.5, bt - 0.5, bt + 9.5, G["m3_insert_bore_d"])

    # 2x M3x5 heat-set inserts beneath fore/aft cartridge hold-down tabs
    for tx in (tab_x_fore, tab_x_aft):
        body = body - cyl_z(tx, 0.0, shelf_z - 9.5, shelf_z + 0.1, G["m3_insert_bore_d"])

    return body


# ---------------------------------------------------------------------------
# PART 3 & 4: MONOLITHIC REGISTRATION-BOSS + POGO CARTRIDGE & OPEN RETAINER
# ---------------------------------------------------------------------------
def build_pogo_cartridge_and_retainer_v9():
    dz = PEDESTAL_DECK_Z
    fz = FOOT_SHELF_Z
    cxc = G["cartridge_x_center"]
    clen = G["cartridge_len"]
    cw = G["cartridge_w"]
    ch = G["cartridge_h"]
    z_bot = dz - ch  # 26.50 mm

    # Main cartridge body (prints 100% flat on z_bot = 26.50mm with ZERO supports!)
    cart = box(cxc - clen / 2.0, cxc + clen / 2.0, -cw / 2.0, cw / 2.0, z_bot, dz)

    # Chamfer top outer ±Y edges (2.0 x 2.0mm) so top flat matches Beni's 54.06mm belly & clears side bevels!
    ch_y = G["cartridge_top_edge_chamfer_y"]
    for sy in (-1.0, 1.0):
        c_edge = (
            m3.Manifold.cube([clen + 4.0, ch_y * 2.0, ch_y * 2.0], True)
            .rotate([45.0, 0.0, 0.0])
            .translate([cxc, sy * (cw / 2.0), dz])
        )
        cart = cart - c_edge

    # Fore & aft M3 hold-down tabs (flat on z_bot, top flush with Tier 2 FOOT_SHELF_Z!)
    tab_w = G["cartridge_tab_w"]
    tab_t = min(G["cartridge_tab_thick"], fz - z_bot)
    require(tab_t >= 3.5, f"Cartridge tab thickness too thin: {tab_t:.2f}mm")
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    cart = cart + box(tab_x_fore - 3.5, cxc - clen / 2.0 + 1.0, -tab_w / 2.0, tab_w / 2.0, z_bot, z_bot + tab_t)
    cart = cart + box(cxc + clen / 2.0 - 1.0, tab_x_aft + 3.5, -tab_w / 2.0, tab_w / 2.0, z_bot, z_bot + tab_t)
    for tx in (tab_x_fore, tab_x_aft):
        cart = cart - cyl_z(tx, 0.0, z_bot - 0.5, z_bot + tab_t + 1.0, G["m3_clear_d"])
        cart = cart - cyl_z(tx, 0.0, z_bot + tab_t - 2.2, z_bot + tab_t + 1.0, G["m3_shcs_cbore_d"])

    # --- MONOLITHIC SELF-CENTERING TAPERED PYRAMID REGISTRATION BOSS ---
    boss_cx = G["wheel_x_pocket"] + G0["reg_pocket_center_x_rel_folded_axle_mm"]  # 13.1 + 16.5 = 29.6 mm
    boss_cy = G0["pogo_offset_y_mm"]
    r_clr = G0["reg_boss_radial_clearance_mm"]
    top_clr = G0["reg_boss_top_clearance_mm"]
    boss_base_lx = G0["reg_pocket_mouth_len_x_mm"] - 2.0 * r_clr
    boss_base_wy = G0["reg_pocket_mouth_w_y_mm"] - 2.0 * r_clr
    boss_top_lx = G0["reg_pocket_floor_len_x_mm"] - 2.0 * r_clr
    boss_top_wy = G0["reg_pocket_floor_w_y_mm"] - 2.0 * r_clr
    boss_h = G0["reg_pocket_depth_mm"] - top_clr
    require(boss_h >= 2.0 and boss_top_wy >= 3.0 and boss_top_lx >= 6.0, "Registration boss geometry degenerate")
    require(
        (boss_cx - boss_base_lx / 2.0 >= cxc - clen / 2.0 + 1.0)
        and (boss_cx + boss_base_lx / 2.0 <= cxc + clen / 2.0 - 1.0),
        "Registration boss extends outside cartridge X bounds!",
    )
    reg_boss = frustum_boss_z(boss_cx, boss_cy, boss_base_lx, boss_base_wy, boss_top_lx, boss_top_wy, dz - 0.5, dz + boss_h)
    cart = cart + reg_boss

    # --- CARRIER PCB RECESS & 2x MILL-MAX 7939 POGO PINS (flanking boss at Y = ±15.2mm!) ---
    pogo_x = G["wheel_x_pocket"] + G0["pogo_offset_x_rel_folded_axle_mm"]  # 13.1 + 13.5 = 26.6 mm
    pogo_y0 = G0["pogo_offset_y_mm"]
    pcb_len = G["pcb_recess_len"]   # 6.2 mm (X = 23.5 .. 29.7 mm)
    pcb_w = G["pcb_recess_w"]       # 36.4 mm (Y = -18.2 .. +18.2 mm)
    pcb_roof_z = z_bot + G["pcb_recess_h"]  # 26.50 + 2.86 = 29.36 mm

    cart = cart - box(pogo_x - pcb_len / 2.0, pogo_x + pcb_len / 2.0, -pcb_w / 2.0, pcb_w / 2.0, z_bot - 0.5, pcb_roof_z)

    # Retainer M2x6 self-tapping pilot bores fore & aft of PCB on centerline Y=0 (clear of pins & switches!)
    ret_screw_xs = (pogo_x - 6.0, pogo_x + 6.0)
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
            # Verify pin bore does not intersect the central registration boss!
            require(
                abs(by - boss_cy) >= (boss_base_wy / 2.0 + G["pogo_collar_cbore_d"] / 2.0 + 1.5)
                or abs(bx - boss_cx) >= (boss_base_lx / 2.0 + G["pogo_collar_cbore_d"] / 2.0 + 1.5),
                f"Pin ({bx},{by}) collides with registration boss!",
            )
            cart = cart - cyl_z(bx, by, pcb_roof_z - 0.2, dz + 1.0, G["pogo_guide_bore_d"])
            cart = cart - cyl_z(bx, by, pcb_roof_z - 0.2, pcb_roof_z + G["pogo_collar_cbore_h"], G["pogo_collar_cbore_d"])
            pin_m = (
                cyl_z(bx, by, pcb_roof_z - G["pogo_tail_below_pcb_top_mm"], pcb_roof_z, 0.64, 24)
                + cyl_z(bx, by, pcb_roof_z, pcb_roof_z + 0.41, 1.83, 24)
                + cyl_z(bx, by, pcb_roof_z + 0.41, pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"], 1.63, 24)
                + cyl_z(bx, by, pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"], pcb_roof_z + G["pogo_free_height_above_pcb_mm"], 1.06, 24)
            )
            pin_solids.append(pin_m)

    # Pairwise pogo-pin center-to-center spacing check (>= 3.0mm clearance!)
    for idx_a in range(len(pin_coords)):
        for idx_b in range(idx_a + 1, len(pin_coords)):
            dist = math.hypot(pin_coords[idx_a][0] - pin_coords[idx_b][0], pin_coords[idx_a][1] - pin_coords[idx_b][1])
            require(dist >= 3.0, f"Pogo pins {idx_a} & {idx_b} too close: {dist:.2f}mm < 3.0mm")

    # --- DIAGONAL BELLY PRESENCE SWITCHES (SW1 Fore-Left & SW2 Aft-Right, oriented along X!) ---
    sw_len_x = G["d2f_body_len"] + 0.4   # 13.2 mm
    sw_w_y = G["d2f_body_w"] + 0.4       # 6.2 mm
    sw_term_x = G["d2f_term_slot_len"]   # 12.0 mm
    hole_pitch = G["d2f_hole_pitch"]     # 6.5 mm
    z_m2_nom = dz - 5.30
    z_m2_lo = z_m2_nom - G["d2f_belly_slot_half_travel_mm"]
    z_m2_hi = z_m2_nom + G["d2f_belly_slot_half_travel_mm"]
    sw_shelf_z = z_bot + 2.0             # 28.50 mm

    sw_specs = [
        ("SW1_fore_left",  G["sw1_center_x"], G["sw1_center_y"], -1.0, -1.0),  # sy_out=-1, plunger toward -X
        ("SW2_aft_right",  G["sw2_center_x"], G["sw2_center_y"], +1.0, +1.0),  # sy_out=+1, plunger toward +X
    ]
    belly_term_solids = []
    belly_jack_solids = []
    sw_plunger_xy = []
    sw_m2_access_checks = []

    for name, sw_x, sw_y, sy_out, s_plunger_x in sw_specs:
        plunger_x = sw_x + s_plunger_x * G["d2f_plunger_offset_from_center"]
        sw_plunger_xy.append((plunger_x, sw_y))

        # Switch pocket (oriented along X!)
        cart = cart - box(sw_x - sw_len_x / 2.0, sw_x + sw_len_x / 2.0, sw_y - sw_w_y / 2.0, sw_y + sw_w_y / 2.0, sw_shelf_z, dz + 1.0)
        # Terminal drop-through slot offset toward inboard (-sy_out) so jack screw on outboard (+sy_out) has 0.000 mm^3 overlap!
        ty0, ty1 = sorted([sw_y - sy_out * 1.4, sw_y + sy_out * 1.0])
        cart = cart - box(sw_x - sw_term_x / 2.0, sw_x + sw_term_x / 2.0, ty0, ty1, z_bot - 0.5, sw_shelf_z + 0.5)
        jack_y = sw_y + sy_out * 2.1
        cart = cart - cyl_z(sw_x, jack_y, z_bot - 0.5, sw_shelf_z + 0.5, 1.65)

        body_bot_z = z_m2_nom - 1.5
        for tx_lead in (-5.08, 0.0, 5.08):
            belly_term_solids.append(box(sw_x + tx_lead - 0.45, sw_x + tx_lead + 0.45, sw_y - 0.2, sw_y + 0.2, body_bot_z - 3.5, body_bot_z))
        belly_jack_solids.append(cyl_z(sw_x, jack_y, z_bot - 1.0, body_bot_z, 2.0, 24))

        # Horizontal Y-axis vertical calibration slots (M2x12 low-head/button SHCS from ±Y outer wall!)
        # Outer wall |Y| = 24.6..28.5 (3.9mm): 1.7mm counterbore at |Y|=26.8..28.5 leaves 2.20mm clamp web (24.6..26.8)!
        # Inner web |Y| = 17.2..18.4 (1.20mm), inner M2 hex nut trap |Y| = 15.2..17.2!
        # Bore depth from head seat (26.8) to end (14.4) = 12.4mm >= 12.2mm!
        y_outer_face = sy_out * (cw / 2.0)
        y_head_seat = sy_out * (cw / 2.0 - 1.7)
        y_inner_end = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 4.0)  # 21.5 - 3.1 - 4.0 = 14.4 mm
        y_nut_inner = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 3.2)  # 15.2 mm
        y_nut_outer = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 1.2)  # 17.2 mm

        for sx_h in (-0.5, 0.5):
            hx = sw_x + sx_h * hole_pitch
            ya, yb = sorted([y_inner_end, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, ya, yb, z_m2_lo, z_m2_hi, 2.2)
            cba, cbb = sorted([y_head_seat, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, cba, cbb, z_m2_lo, z_m2_hi, 4.4)
            nta, ntb = sorted([y_nut_inner, y_nut_outer])
            cart = cart - box(hx - 2.05, hx + 2.05, nta, ntb, z_bot - 0.5, z_m2_hi + 2.2)
            sw_m2_access_checks.append((hx, sy_out, y_head_seat, y_inner_end))

    # --- PART 4: OPEN-BOTTOM PCB RETAINER FRAME (bolted fore/aft at Y=0, X=pogo_x±6.0!) ---
    ret_t = G["pcb_retainer_thick"]
    ret_z0 = z_bot - ret_t - 0.05
    ret_z1 = z_bot - 0.05
    pcb_bot_z = pcb_roof_z - G["pcb_thick_mm"]  # 27.76 mm
    # Frame spans X = pogo_x ± 8.5, Y = ±19.0 with open wire/solder window under PCB center!
    ret = box(pogo_x - 8.5, pogo_x + 8.5, -19.0, 19.0, ret_z0, ret_z1)
    # Clamp rails pressing up against the fore/aft edges of the PCB (derived from pcb_len, clear of pin tails!)
    rail_cx = pcb_len / 2.0 - 0.65
    for sx_r in (-1.0, 1.0):
        ret = ret + box(pogo_x + sx_r * rail_cx - 0.45, pogo_x + sx_r * rail_cx + 0.45, -17.6, 17.6, ret_z1 - 0.1, pcb_bot_z - 0.05)
    # Open central slot beneath pogo pin solder tails (X = pogo_x ± 1.6, Y = ±16.8) -> 0.000 mm^3 pin interference!
    ret = ret - box(pogo_x - 1.6, pogo_x + 1.6, -16.8, 16.8, ret_z0 - 1.0, pcb_bot_z + 1.0)
    # Trim fore/aft ears to clear SW1/SW2 terminal slots (only extend to X=pogo_x±8.5 within |Y|<=6.0!)
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, -19.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, 6.0, 19.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, -19.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, 6.0, 19.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    for rx in ret_screw_xs:
        ret = ret - cyl_z(rx, 0.0, ret_z0 - 0.5, ret_z1 + 0.5, 2.3)

    # --- CONTACT & 360-DEGREE RIGID-BODY COLD-BREAK STACKUP ---
    pogo_proj = (pcb_roof_z + G["pogo_free_height_above_pcb_mm"]) - dz
    pogo_barrel_below_deck = dz - (pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"])
    pad_recess = G0["pad_recess_depth_mm"]
    eff_pin_compression = pogo_proj - pad_recess
    spare_overtravel = G["pogo_max_stroke_mm"] - eff_pin_compression
    cal_make = G["d2f_belly_calibrated_make_max_above_deck_mm"]
    cal_break_max = cal_make + G["d2f_md_max_mm"]  # 0.35 mm
    z_m2_for_op_hi = dz + cal_make - (G["d2f_op_nom_mm"] + G["d2f_op_tol_mm"])
    z_m2_for_op_lo = dz + cal_make - (G["d2f_op_nom_mm"] - G["d2f_op_tol_mm"])
    slot_covers_full_omron_tol = (z_m2_lo <= z_m2_for_op_hi) and (z_m2_for_op_lo <= z_m2_hi)

    # 360-degree non-penetrating rigid-body tilt sweep over Tier-1 plateau boundary!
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
        "d2f_overtravel_worst_at_hard_stop_mm": round(cal_make, 3),
        "d2f_ot_min_guaranteed_mm": G["d2f_ot_min_mm"],
        "d2f_slot_range_z_mm": [round(z_m2_lo, 2), round(z_m2_hi, 2)],
        "d2f_slot_covers_full_op_tolerance": bool(slot_covers_full_omron_tol),
        "d2f_worst_break_lift_mm": round(cal_break_max, 3),
        "cold_break_vertical_pin_margin_raw_mm": float(cold_break_vertical_margin),
        "cold_break_vertical_pin_margin_mm": round(cold_break_vertical_margin, 3),
        "cold_break_360deg_worst_tilt_ratio": round(worst_tilt_ratio, 3),
        "cold_break_360deg_worst_tilt_deg": int(worst_tilt_deg),
        "cold_break_360deg_worst_pin_lift_at_break_mm": round(worst_tilt_pin_lift, 3),
        "cold_break_360deg_tilt_pin_margin_raw_mm": float(cold_break_360_tilt_margin),
        "cold_break_360deg_tilt_pin_margin_mm": round(cold_break_360_tilt_margin, 3),
        "pin_coords_xy_mm": [[round(x, 2), round(y, 2)] for x, y in pin_coords],
        "sw_plunger_coords_xy_mm": [[round(x, 2), round(y, 2)] for x, y in sw_plunger_xy],
        "reg_boss_center_xy_mm": [round(boss_cx, 2), round(boss_cy, 2)],
        "reg_boss_base_lx_wy_mm": [round(boss_base_lx, 2), round(boss_base_wy, 2)],
        "reg_boss_top_lx_wy_mm": [round(boss_top_lx, 2), round(boss_top_wy, 2)],
        "reg_boss_height_above_deck_mm": round(boss_h, 2),
        "reg_boss_capture_xy_mm": [
            round((G0["reg_pocket_mouth_len_x_mm"] - boss_top_lx) / 2.0, 2),
            round((G0["reg_pocket_mouth_w_y_mm"] - boss_top_wy) / 2.0, 2),
        ],
    }
    return cart, ret, stackup, pin_solids, belly_term_solids, belly_jack_solids, sw_m2_access_checks, sw_plunger_xy


def to_trimesh(man: m3.Manifold) -> trimesh.Trimesh:
    m = man.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(m.vert_properties, dtype=np.float64)[:, :3],
        faces=np.asarray(m.tri_verts, dtype=np.int64),
        process=False,
    )


def audit_reloaded_binary_stl(path: str, expect_single_component: bool = True) -> dict:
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
    res = {
        "reloaded_watertight": wt,
        "reloaded_winding_consistent": wc,
        "reloaded_non_manifold_edges": int(non_manifold_edges),
        "reloaded_components": int(components),
    }
    require(wt and wc and non_manifold_edges == 0, f"Reloaded STL failed manifold check on {path}: {res}")
    if expect_single_component:
        require(components == 1, f"Reloaded printable STL has {components} components: {path}")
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


def load_obj_vertices_mm(fn: str) -> np.ndarray:
    vs = []
    with open(os.path.join(OPEN_BENI_DIR, fn)) as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append([float(p[1]) * 1000.0, float(p[2]) * 1000.0, float(p[3]) * 1000.0])
    return np.array(vs, dtype=np.float64)


def load_real_underside_beni_manifold_dock(x_hip_f: float, z_belly_min: float) -> tuple[m3.Manifold, dict]:
    """
    Build a realistic 3D solid of Beni's chassis in dock coordinates:
      - Welded Open-Beni VIS_base_link mesh
      - MINUS the real central tapered registration pocket (11.0 x 20.0 x 3.8mm)
      - PLUS the 4 real protruding grey rubber feet (4.0 x 14.0 x 5.0mm) & rear raised bridge (2.5mm)!
    """
    tm = trimesh.load(os.path.join(OPEN_BENI_DIR, "VIS_base_link_00_BASE_VIS.obj"), force="mesh")
    tm.merge_vertices(merge_tex=True, merge_norm=True)
    tm.remove_unreferenced_vertices()
    vb = np.asarray(tm.vertices, dtype=np.float64) * 1000.0
    z_shift = z_belly_min - float(vb[:, 1].min())
    v_dock = np.column_stack([x_hip_f - vb[:, 0], vb[:, 2], vb[:, 1] + z_shift])
    mesh_m3 = m3.Mesh(
        vert_properties=np.ascontiguousarray(v_dock, dtype=np.float32),
        tri_verts=np.ascontiguousarray(tm.faces, dtype=np.uint32),
    )
    man = m3.Manifold(mesh_m3)
    if man.status() == m3.Error.NoError and man.volume() < 0:
        mesh_m3 = m3.Mesh(
            vert_properties=np.ascontiguousarray(v_dock, dtype=np.float32),
            tri_verts=np.ascontiguousarray(tm.faces[:, [0, 2, 1]], dtype=np.uint32),
        )
        man = m3.Manifold(mesh_m3)

    # Subtract real central tapered registration pocket from belly!
    pocket_cx = G["wheel_x_pocket"] + G0["reg_pocket_center_x_rel_folded_axle_mm"]
    pocket_cy = G0["pogo_offset_y_mm"]
    pocket = frustum_boss_z(
        pocket_cx, pocket_cy,
        G0["reg_pocket_mouth_len_x_mm"], G0["reg_pocket_mouth_w_y_mm"],
        G0["reg_pocket_floor_len_x_mm"], G0["reg_pocket_floor_w_y_mm"],
        z_belly_min - 0.5, z_belly_min + G0["reg_pocket_depth_mm"],
        r_base=1.4, r_top=0.9,
    )
    man = man - pocket

    # Add the 4 real protruding rubber feet + rear raised bridge!
    foot_h = G0["rubber_foot_protrusion_mm"]
    ff_cx = x_hip_f + ROB["front_feet_x_aft_hip"]
    rf_cx = x_hip_f + ROB["rear_feet_x_aft_hip"]
    for sy in (-0.5, 0.5):
        man = man + box(
            ff_cx - ROB["front_feet_len_x"] / 2.0, ff_cx + ROB["front_feet_len_x"] / 2.0,
            sy * ROB["front_feet_pitch_y"] - ROB["front_feet_w_y"] / 2.0,
            sy * ROB["front_feet_pitch_y"] + ROB["front_feet_w_y"] / 2.0,
            z_belly_min - foot_h, z_belly_min + 1.0,
        )
        man = man + box(
            rf_cx - ROB["rear_feet_len_x"] / 2.0, rf_cx + ROB["rear_feet_len_x"] / 2.0,
            sy * ROB["rear_feet_pitch_y"] - ROB["rear_feet_w_y"] / 2.0,
            sy * ROB["rear_feet_pitch_y"] + ROB["rear_feet_w_y"] / 2.0,
            z_belly_min - foot_h, z_belly_min + 1.0,
        )
    # Rear raised white bridge between rear rubber feet (starts at x_hip_f + 33.0mm, ~2.5mm below white belly)
    rb_x0 = x_hip_f + ROB["rear_bridge_start_x_aft_hip"]
    man = man + box(
        rb_x0, rf_cx + ROB["rear_feet_len_x"] / 2.0,
        -ROB["rear_feet_pitch_y"] / 2.0, ROB["rear_feet_pitch_y"] / 2.0,
        z_belly_min - 2.5, z_belly_min + 1.0,
    )

    vol = float(man.volume())
    ntris = int(man.num_tri())
    info = {
        "status": str(man.status()),
        "triangles": ntris,
        "volume_mm3": round(vol, 1),
        "includes_reg_pocket_and_4_rubber_feet": True,
    }
    require(man.status() == m3.Error.NoError and vol > 500_000.0 and ntris > 100, "Real-underside belly manifold audit failed")
    return man, info


def run_full_audits_v9(base_m, wl_m, wr_m, ped_m, cart_m, ret_m, full_tm, chock_sw_cases, sw_plunger_xy):
    def rot_y_neg(x, z, q):
        return (x * math.cos(q) - z * math.sin(q), x * math.sin(q) + z * math.cos(q))

    v_base_raw = load_obj_vertices_mm("VIS_base_link_00_BASE_VIS.obj")
    v_l1_raw = load_obj_vertices_mm("VIS_L1_Link_00_L1_VIS.obj")
    v_base_loc = np.column_stack([v_base_raw[:, 0], -v_base_raw[:, 2], v_base_raw[:, 1] - 110.0])
    v_l1_q03 = np.column_stack([v_l1_raw[:, 0], -v_l1_raw[:, 2], v_l1_raw[:, 1] - 110.0])
    c03, s03 = math.cos(-0.3), math.sin(-0.3)
    v_l1_q0 = np.column_stack([
        v_l1_q03[:, 0] * c03 - v_l1_q03[:, 2] * s03,
        v_l1_q03[:, 1],
        v_l1_q03[:, 0] * s03 + v_l1_q03[:, 2] * c03,
    ])

    m_base, m_head, m_l1, m_l2, m_lw = 0.60837, 0.22714, 0.26101, 0.08287, 0.07698
    m_tot = m_base + m_head + 2 * (m_l1 + m_l2 + m_lw)
    r_vis = ROB["wheel_od_visual"] / 2.0
    r_col = ROB["wheel_od_collision"] / 2.0
    boss_tip_z = PEDESTAL_DECK_Z + (G0["reg_pocket_depth_mm"] - G0["reg_boss_top_clearance_mm"])

    steps = []
    max_rear_x_mesh = -999.0
    min_shin_z = 999.0

    for i in range(15):
        t = i / 14.0
        q1 = 0.30 * (1.0 - t) + 0.00 * t
        q2 = 0.50 * (1.0 - t) + 1.13446 * t
        x_k_rob, z_k_rob = rot_y_neg(-70.0, 0.0, q1)
        dxw_rob, dzw_rob = rot_y_neg(0.0, -75.0, q1 + q2)
        xw_rob, zw_rob = x_k_rob + dxw_rob, z_k_rob + dzw_rob

        x_hip_dock = G["wheel_x_pocket"] + xw_rob
        z_hip_vis = DETENT_FLOOR_Z + r_vis - zw_rob
        z_hip_col = DETENT_FLOOR_Z + r_col - zw_rob
        belly_z_vis = z_hip_vis - ROB["belly_below_hip"]
        belly_z_col = z_hip_col - ROB["belly_below_hip"]

        z_knee = z_hip_vis + z_k_rob
        z_axle = DETENT_FLOOR_Z + r_vis
        min_shin_z = min(min_shin_z, z_axle - 25.0, z_knee - 18.0)

        cq, sq = math.cos(q1), math.sin(q1)
        l1_x_rob = v_l1_q0[:, 0] * cq - v_l1_q0[:, 2] * sq
        thigh_rear_dock_x = float((x_hip_dock - l1_x_rob).max())
        base_rear_dock_x = float((x_hip_dock - v_base_loc[:, 0]).max())
        max_rear_x_mesh = max(max_rear_x_mesh, thigh_rear_dock_x, base_rear_dock_x)

        l1x, _ = rot_y_neg(-8.23, 0.85, q1)
        l2x, _ = rot_y_neg(0.17, -62.29, q1 + q2)
        com_x = (
            m_base * (x_hip_dock + 26.83)
            + m_head * (x_hip_dock - 5.75)
            + 2 * (m_l1 * (x_hip_dock - l1x) + m_l2 * (x_hip_dock - (x_k_rob + l2x)) + m_lw * G["wheel_x_pocket"])
        ) / m_tot

        steps.append({
            "t": round(t, 3),
            "q1_rad": round(q1, 3),
            "q2_rad": round(q2, 3),
            "x_hip_dock_mm": round(x_hip_dock, 2),
            "belly_z_vis363_mm": round(belly_z_vis, 2),
            "belly_z_col380_mm": round(belly_z_col, 2),
            "feet_bottom_z_vis363_mm": round(belly_z_vis - G0["rubber_foot_protrusion_mm"], 2),
            "feet_clearance_above_boss_tip_mm": round((belly_z_vis - G0["rubber_foot_protrusion_mm"]) - boss_tip_z, 2),
            "belly_above_deck_vis363_mm": round(belly_z_vis - PEDESTAL_DECK_Z, 2),
            "belly_above_deck_col380_mm": round(belly_z_col - PEDESTAL_DECK_Z, 2),
            "thigh_rear_mesh_x_mm": round(thigh_rear_dock_x, 2),
            "com_x_dock_mm": round(com_x, 2),
        })

    tire_csg_3d = {}
    tire_vs_chock_sw_3d = {}
    dock_floor = base_m + wl_m + wr_m
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]
    wx = G["wheel_x_pocket"]
    for label, dx_shift, dy, dyaw, z_bot in [
        ("seated_dy-3.0_yaw+0.0deg_mm3",   0.0,  -3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("seated_dy+0.0_yaw+0.0deg_mm3",   0.0,   0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("seated_dy+3.0_yaw+0.0deg_mm3",   0.0,   3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("pocket_dy+0.0_yaw-2.0deg_mm3", -18.0,   0.0, -2.0, G["base_thick"] + 0.05),
        ("pocket_dy+0.0_yaw+2.0deg_mm3", -18.0,   0.0,  2.0, G["base_thick"] + 0.05),
        ("pocket_dy-1.5_yaw-1.5deg_mm3", -18.0,  -1.5, -1.5, G["base_thick"] + 0.05),
        ("pocket_dy+1.5_yaw+1.5deg_mm3", -18.0,   1.5,  1.5, G["base_thick"] + 0.05),
    ]:
        tl = cyl_y(wx, 82.5, 103.5, z_bot + 38.0, 76.00, segs=96)
        tr = cyl_y(wx, -103.5, -82.5, z_bot + 38.0, 76.00, segs=96)
        tires = (
            (tl + tr)
            .translate([-wx, 0.0, 0.0])
            .rotate([0.0, 0.0, dyaw])
            .translate([wx + dx_shift, dy, 0.0])
        )
        if label == "seated_dy+0.0_yaw+0.0deg_mm3":
            t_tm = to_trimesh(tires)
            require(abs(float(t_tm.bounds[0][2]) - (DETENT_FLOOR_Z + 0.05)) < 0.02, "Seated tire Z datum mismatch")
        tire_csg_3d[label] = round(float((dock_floor ^ tires).volume()), 3)
        tire_vs_chock_sw_3d[label] = round(float((sw_cases_union ^ tires).volume()), 3)

    # 3D CSG audit of REAL-UNDERSIDE Beni (pocket + 4 rubber feet + rear bridge!) vs pedestal + cartridge + boss!
    x_hip_folded = steps[-1]["x_hip_dock_mm"]
    base_solid, belly_mesh_info = load_real_underside_beni_manifold_dock(x_hip_folded, PEDESTAL_DECK_Z + 0.05)
    ped_cart = ped_m + cart_m + ret_m
    belly_csg_3d = {}
    # Registered poses (within ±0.35mm boss clearance at full seat) + lifted approach pose (Z + 4.5mm, ±3.0mm/±3.0deg)
    for label, dx, dy, dz_lift, dyaw in [
        ("seated_registered_nominal_mm3",            0.0,   0.0, 0.0,  0.0),
        ("seated_registered_dx-0.30_mm3",          -0.30,   0.0, 0.0,  0.0),
        ("seated_registered_dx+0.30_mm3",          +0.30,   0.0, 0.0,  0.0),
        ("seated_registered_dy-0.30_mm3",            0.0, -0.30, 0.0,  0.0),
        ("seated_registered_dy+0.30_mm3",            0.0, +0.30, 0.0,  0.0),
        ("seated_registered_yaw-1.0deg_mm3",         0.0,   0.0, 0.0, -1.0),
        ("seated_registered_yaw+1.0deg_mm3",         0.0,   0.0, 0.0, +1.0),
        ("approach_z+5.5mm_dy-3.0_yaw-3.0deg_mm3",   0.0,  -3.0, 5.5, -3.0),
        ("approach_z+5.5mm_dy+3.0_yaw+3.0deg_mm3",   0.0,  +3.0, 5.5, +3.0),
    ]:
        b_pose = base_solid.translate([-wx, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([wx + dx, dy, dz_lift])
        belly_csg_3d[label] = round(float((ped_cart ^ b_pose).volume()), 3)

    max_funnel_step_err = 0.0
    for y_test in range(108, 143, 2):
        expected_x = X_NECK - (y_test - POCKET_IN_Y) / SLOPE
        for z_test in (10.0, 14.0):
            if z_test > 10.0 and y_test > 134:
                continue
            ts = ray_hits_moller(full_tm, np.array([-160.0, float(y_test), z_test]), np.array([1.0, 0.0, 0.0]))
            hit_x = (-160.0 + ts[0]) if ts else 999.0
            max_funnel_step_err = max(max_funnel_step_err, abs(hit_x - expected_x))

    # Open flat white belly span between front rubber feet (X <= x_hip_folded - 10.5) and rear bridge (X >= x_hip_folded + 33.0)
    flat_between_feet_x_min = round(x_hip_folded + ROB["front_feet_x_aft_hip"] + ROB["front_feet_len_x"] / 2.0, 2)
    flat_between_feet_x_max = round(x_hip_folded + ROB["rear_bridge_start_x_aft_hip"], 2)
    both_sw_in_flat = all(
        (flat_between_feet_x_min + 3.0 <= sx <= flat_between_feet_x_max - 3.0)
        and (abs(sy) <= ROB["belly_flat_half_w"] - 3.5)
        for sx, sy in sw_plunger_xy
    )

    return {
        "standing_step": steps[0],
        "folded_step": steps[-1],
        "real_underside_belly_manifold_info": belly_mesh_info,
        "standing_feet_clearance_above_boss_tip_mm": steps[0]["feet_clearance_above_boss_tip_mm"],
        "urdf_vs_gate0_deck_delta_vis363_mm": round(steps[-1]["belly_above_deck_vis363_mm"], 2),
        "urdf_vs_gate0_deck_delta_col380_mm": round(steps[-1]["belly_above_deck_col380_mm"], 2),
        "hip_shift_stand_to_fold_mm": round(steps[-1]["x_hip_dock_mm"] - steps[0]["x_hip_dock_mm"], 2),
        "max_robot_rear_x_mesh_mm": round(max_rear_x_mesh, 2),
        "wall_standoff_x_rear_mm": X_REAR,
        "rear_wall_clearance_folded_mm": round(X_REAR - max_rear_x_mesh, 2),
        "min_shin_clearance_above_base_mm": round(min_shin_z - G["base_thick"], 2),
        "flat_belly_between_rubber_feet_x_range_mm": [flat_between_feet_x_min, flat_between_feet_x_max],
        "tier1_plateau_x_range_mm": [G["tier1_x_min"], G["tier1_x_max"]],
        "dual_switch_plunger_xy_mm": [[round(x, 2), round(y, 2)] for x, y in sw_plunger_xy],
        "both_switches_on_unobstructed_flat_belly": bool(both_sw_in_flat),
        "folded_com_x_dock_mm": steps[-1]["com_x_dock_mm"],
        "tire_csg_3d_overlap_mm3": tire_csg_3d,
        "tire_vs_chock_switch_case_3d_overlap_mm3": tire_vs_chock_sw_3d,
        "real_underside_belly_csg_3d_overlap_mm3": belly_csg_3d,
        "funnel_max_step_error_mm": round(max_funnel_step_err, 2),
    }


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
    span = max(umax - umin, vmax - vmin) * 1.18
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


def render_v9_views(base_tm, wl_tm, wr_tm, ped_tm, cart_tm, ret_tm, pin_solids):
    def tm_tris(tm, dz=0.0):
        v = tm.vertices
        if dz != 0.0:
            v = v.copy()
            v[:, 2] += dz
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
        (tm_tris(wl_tm), (100, 116, 139)),
        (tm_tris(wr_tm), (100, 116, 139)),
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(ret_tm), (16, 185, 129)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v9_iso", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v9 - Self-Centering Bottom Registration Boss + Two-Tier Foot-Clearance Pedestal")

    render_scene_local([
        (tm_tris(base_tm, 0.0), (71, 85, 105)),
        (tm_tris(wl_tm, -26.0), (100, 116, 139)),
        (tm_tris(wr_tm, -26.0), (100, 116, 139)),
        (tm_tris(ped_tm, 38.0), (37, 99, 235)),
        (tm_tris(ret_tm, 64.0), (16, 185, 129)),
        (tm_tris(cart_tm, 88.0), (245, 158, 11)),
        (tm_tris(pins_tm, 88.0), (239, 68, 68)),
    ], "dock_v9_exploded", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v9 - 6-Part Exploded Assembly (Base + Wings + 2-Tier Pedestal + Retainer + Boss Cartridge)")

    # Close-up hero view of the pedestal + monolithic registration boss + flanking pogo pins + diagonal SW1/SW2!
    cu_d = np.array([-0.55, -0.45, 0.70]); cu_d /= np.linalg.norm(cu_d)
    cu_u = np.cross(np.array([0.0, 0.0, 1.0]), cu_d); cu_u /= np.linalg.norm(cu_u)
    cu_v = np.cross(cu_d, cu_u)
    render_scene_local([
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v9_cartridge_closeup", cu_u, cu_v, cu_d, size=760,
       title="BeniDock v9 Close-Up: Tapered Registration Boss + 30.4mm Pogo Pins + Diagonal SW1/SW2 + Foot Shelves")


def build_and_verify(export: bool = True, render: bool = True) -> dict:
    refresh_derived_z()
    base_m, foot_positions, wing_inserts, ped_bolts, chock_sw_cases = build_base_v9()
    wl_m = build_funnel_wing_v9(+1.0)
    wr_m = build_funnel_wing_v9(-1.0)
    ped_m = build_pedestal_v9()
    cart_m, ret_m, stackup, pin_solids, belly_terms, belly_jacks, sw_m2_checks, sw_plunger_xy = (
        build_pogo_cartridge_and_retainer_v9()
    )
    full_m = base_m + wl_m + wr_m + ped_m + cart_m + ret_m

    parts = [
        ("beni_dock_v9_base.stl", base_m, False),
        ("beni_dock_v9_funnel_wing_left.stl", wl_m, False),
        ("beni_dock_v9_funnel_wing_right.stl", wr_m, False),
        ("beni_dock_v9_pedestal.stl", ped_m, False),
        ("beni_dock_v9_pogo_cartridge.stl", cart_m, False),
        ("beni_dock_v9_pcb_retainer.stl", ret_m, False),
        ("beni_dock_v9_full_assembly.stl", full_m, True),
    ]
    tms = {fn: to_trimesh(man) for fn, man, _ in parts}
    base_tm = tms["beni_dock_v9_base.stl"]
    ped_tm = tms["beni_dock_v9_pedestal.stl"]
    cart_tm = tms["beni_dock_v9_pogo_cartridge.stl"]
    full_tm = tms["beni_dock_v9_full_assembly.stl"]

    report = {
        "version": "9.0",
        "derived_datums_mm": {
            "base_thick": G["base_thick"],
            "detent_floor_z": DETENT_FLOOR_Z,
            "pedestal_belly_deck_z": PEDESTAL_DECK_Z,
            "pedestal_foot_shelf_z": FOOT_SHELF_Z,
            "reg_boss_tip_z": round(PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"], 2),
            "pedestal_crest_z": PEDESTAL_DECK_Z + G["cradle_rail_rise_z"],
            "ramp_slope_deg": round(math.degrees(math.atan2(G["base_thick"] - G["ramp_leading_edge_z"], G["ramp_len"])), 2),
            "detent_exit_angle_deg": round(math.degrees(math.acos((38.1 - G["detent_depth"]) / 38.1)), 2),
            "pocket_inner_width_mm": round(2.0 * POCKET_IN_Y, 2),
            "winged_funnel_inner_width_mm": round(2.0 * WING_FUNNEL_IN_Y, 2),
            "winged_capture_per_side_over_mjcf_mm": round(WING_FUNNEL_IN_Y - ROB["wheel_outer_y_mjcf"], 2),
            "rear_wall_standoff_x_mm": X_REAR,
        },
        "contact_cold_break_stackup": stackup,
        "parts": {},
        "pairwise_interference_cm3": {},
        "hardware_envelope_3d_audits_mm3": {},
        "raycast_audits": {},
    }

    for fn, _, ref_only in parts:
        tm = tms[fn]
        sz = tm.bounds[1] - tm.bounds[0]
        vol = float(tm.volume) / 1000.0
        est_g = vol * 0.55
        fits_256 = bool(sz[0] <= 254.0 and sz[1] <= 254.0)
        report["parts"][fn] = {
            "reference_only": ref_only,
            "triangles": int(len(tm.faces)),
            "size_mm": [round(float(x), 2) for x in sz],
            "bounds_x_mm": [round(float(tm.bounds[0][0]), 2), round(float(tm.bounds[1][0]), 2)],
            "bounds_z_mm": [round(float(tm.bounds[0][2]), 2), round(float(tm.bounds[1][2]), 2)],
            "volume_cm3": round(vol, 2),
            "est_petg_g": round(est_g, 1),
            "geometric_fits_256mm_bed": fits_256,
        }
        if not ref_only:
            require(fits_256, f"Part {fn} exceeds 256mm bed envelope")

    for name, a, b in [
        ("base_vs_pedestal", base_m, ped_m),
        ("pedestal_vs_cartridge", ped_m, cart_m),
        ("pedestal_vs_pcb_retainer", ped_m, ret_m),
        ("cartridge_vs_pcb_retainer", cart_m, ret_m),
        ("base_vs_wing_left", base_m, wl_m),
        ("base_vs_wing_right", base_m, wr_m),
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
    jacks_union = belly_jacks[0] + belly_jacks[1]
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]

    pin_vs_cart = round(float((pins_union ^ cart_m).volume()), 3)
    pin_vs_ret = round(float((pins_union ^ ret_m).volume()), 3)
    chock_sw_vs_base = round(float((sw_cases_union ^ base_m).volume()), 3)
    belly_term_vs_cart = round(float((terms_union ^ cart_m).volume()), 3)
    belly_term_vs_jack = round(float((terms_union ^ jacks_union).volume()), 3)

    report["hardware_envelope_3d_audits_mm3"] = {
        "millmax_7939_pins_vs_cartridge_mm3": pin_vs_cart,
        "millmax_7939_pins_vs_pcb_retainer_mm3": pin_vs_ret,
        "chock_sw_full_xz_worst_case_vs_base_bay_mm3": chock_sw_vs_base,
        "belly_d2f_all3_terminals_vs_cartridge_mm3": belly_term_vs_cart,
        "belly_d2f_all3_terminals_vs_jack_screw_mm3": belly_term_vs_jack,
    }
    require(pin_vs_cart == 0.0 and pin_vs_ret == 0.0, f"Mill-Max pin solid overlaps cartridge ({pin_vs_cart}) or retainer ({pin_vs_ret})")
    require(chock_sw_vs_base == 0.0, f"Chock switch full X/Z worst-case overlaps base bay: {chock_sw_vs_base} mm^3")
    require(belly_term_vs_cart == 0.0 and belly_term_vs_jack == 0.0, f"Belly D2F-01F terminals overlap cartridge ({belly_term_vs_cart}) or jack ({belly_term_vs_jack})")

    detent_webs = [
        round(z_spans_at_xy(base_tm, G["wheel_x_pocket"], y)[0][1] - z_spans_at_xy(base_tm, G["wheel_x_pocket"], y)[0][0], 2)
        for y in (78.0, 92.0, 106.0)
    ]
    foot_webs = [
        round(z_spans_at_xy(base_tm, fx, fy)[0][1] - z_spans_at_xy(base_tm, fx, fy)[0][0], 2)
        for fx, fy in foot_positions
    ]
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    cable_port_clear = len(z_spans_at_xy(base_tm, pxc + 4.0, 0.0)) == 0
    ziptie_clear = len(z_spans_at_xy(full_tm, 79.0, 8.0)) == 0 and len(z_spans_at_xy(full_tm, 79.0, -8.0)) == 0
    boss_ok = all(
        len(z_spans_at_xy(ped_tm, pxc + sx * pbdx - sx * 3.0, sy * 27.5)) > 0
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    )
    ped_bolt_ring_solid = all(
        len(z_spans_at_xy(base_tm, bx - 3.5, by)) == 1 and z_spans_at_xy(base_tm, bx - 3.5, by)[0] == (0.0, G["base_thick"])
        for bx, by in ped_bolts
    )

    # Coaxial M2x14mm access + ray-cast-measured chock clamp web thicknesses
    chock_m2_coaxial_access_clear = True
    chock_head_webs, chock_nut_webs = [], []
    for sy in (-1.0, 1.0):
        for zh in CHOCK_SW_Z_HOLES:
            ts_h = ray_hits_moller(base_tm, np.array([50.0, sy * 130.0, zh + 1.65]), np.array([0.0, -sy, 0.0]))
            hit_y_head = 130.0 - ts_h[0] if ts_h else 0.0
            ts_s = ray_hits_moller(base_tm, np.array([50.0, sy * 130.0, zh]), np.array([0.0, -sy, 0.0]))
            first_shank_y = 130.0 - ts_s[0] if ts_s else -999.0
            if abs(hit_y_head - CHOCK_SW_HEAD_SEAT_Y) > 0.25 or first_shank_y > 76.5:
                chock_m2_coaxial_access_clear = False
        for z_land in (12.50, 19.00):
            spans = y_spans_at_xz(base_tm, 50.0, z_land)
            if sy > 0:
                nut_w = [round(b - a, 2) for a, b in spans if 86.0 <= a <= 87.0 and 88.5 <= b <= 89.5]
                head_w = [round(b - a, 2) for a, b in spans if 94.8 <= a <= 95.4 and 97.2 <= b <= 97.8]
                chock_nut_webs.append(nut_w[0] if nut_w else 0.0)
                chock_head_webs.append(head_w[0] if head_w else 0.0)

    # Side Y-axis M2 screw access check for SW1 & SW2 in cartridge
    z_m2_nom = PEDESTAL_DECK_Z - 5.30
    belly_m2_access_clear = True
    for hx, sy_out, y_head_seat, y_inner_end in sw_m2_checks:
        ts_head = ray_hits_moller(cart_tm, np.array([hx + 1.65, sy_out * 50.0, z_m2_nom]), np.array([0.0, -sy_out, 0.0]))
        hit_seat = sy_out * (50.0 - ts_head[0]) if ts_head else 0.0
        ts_shank = ray_hits_moller(cart_tm, np.array([hx, sy_out * 50.0, z_m2_nom]), np.array([0.0, -sy_out, 0.0]))
        hit_end = sy_out * (50.0 - ts_shank[0]) if ts_shank else 0.0
        if abs(hit_seat - y_head_seat) > 0.25 or abs(hit_end - y_inner_end) > 0.25:
            belly_m2_access_clear = False

    wing_insert_min_wall = min(
        min(BASE_SPLICE_OUT_Y - abs(by) - G["m3_insert_bore_d"] / 2.0,
            abs(by) - funnel_in_y_at_x(bx) - G["m3_insert_bore_d"] / 2.0)
        for bx, by in wing_inserts
    )
    cxc = G["cartridge_x_center"]
    shelf_top = z_spans_at_xy(ped_tm, cxc + 4.5, 26.0)[-1][1]
    tab_seat_z = z_spans_at_xy(ped_tm, G["cartridge_tab_x_fore"], 3.5)[-1][1]
    cart_deck_z = z_spans_at_xy(cart_tm, 15.0, 0.0)[-1][1]
    boss_tip_z_meas = float(cart_tm.bounds[1][2])
    expected_boss_tip_z = PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"]

    r_cut = G["detent_cutter_d"] / 2.0
    det_cz = G["base_thick"] + r_cut - G["detent_depth"]
    expected_tire_x_z16 = G["wheel_x_pocket"] + math.sqrt(r_cut**2 - (det_cz - 16.0)**2)
    chock_gaps = []
    for yt in (78.0, 82.0, 102.0, 106.0):
        cts = ray_hits_moller(base_tm, np.array([G["wheel_x_pocket"], yt, 16.0]), np.array([1.0, 0.0, 0.0]))
        hit_x = (G["wheel_x_pocket"] + cts[0]) if cts else 999.0
        chock_gaps.append(round(abs(hit_x - expected_tire_x_z16), 3))

    x_tire_z209 = G["wheel_x_pocket"] + math.sqrt(38.0**2 - (45.0 - (CHOCK_SW_Z1_NOM + 0.40))**2)
    x_chock_z222 = G["wheel_x_pocket"] + math.sqrt(r_cut**2 - (det_cz - CHOCK_SW_LEVER_Z)**2)
    wc_case_front_x = CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"])
    chock_sw_stackup = {
        "switch_model": "Omron D2F-01L (PRE-FOLD wheel-seat sensor ONLY; bay X>=42.40, Z>=7.10mm)",
        "tire_max_x_over_wc_body_z209_mm": round(x_tire_z209, 3),
        "worst_case_forward_case_front_x_mm": round(wc_case_front_x, 3),
        "worst_case_case_to_tire_clearance_mm": round(wc_case_front_x - x_tire_z209, 3),
        "m2_screw_head_seat_to_nut_face_span_mm": round(CHOCK_SW_HEAD_SEAT_Y - CHOCK_SW_NUT_FACE_Y, 2),
        "m2x14_thread_engagement_past_nut_face_mm": round(14.0 - (CHOCK_SW_HEAD_SEAT_Y - CHOCK_SW_NUT_FACE_Y), 2),
        "raycast_chock_head_clamp_webs_mm": chock_head_webs,
        "raycast_chock_nut_clamp_webs_mm": chock_nut_webs,
        "coaxial_outer_driver_access_clear": chock_m2_coaxial_access_clear,
        "rigid_chock_x_at_lever_z222_mm": round(x_chock_z222, 3),
        "calibrated_make_ahead_of_chock_mm": G["d2f_01l_chock_calibrated_make_ahead_mm"],
        "d2f_01l_ot_min_guaranteed_mm": G["d2f_01l_ot_min_mm"],
    }

    ray_audits = {
        "detent_solid_webs_at_y78_92_106_mm": detent_webs,
        "min_silicone_foot_web_mm": min(foot_webs),
        "wing_insert_min_radial_wall_mm": round(wing_insert_min_wall, 2),
        "wing_lap_neck_area_mm2": round(LAP_T * (BASE_SPLICE_OUT_Y - BASE_FUNNEL_IN_Y + 3.5), 1),
        "cable_port_pierced_clear": cable_port_clear,
        "zip_tie_slots_open_above_and_below": ziptie_clear,
        "pedestal_m3_boss_walls_solid": boss_ok,
        "pedestal_bolts_clear_of_chock_wire_channels": ped_bolt_ring_solid,
        "belly_m2_screw_heads_unobstructed": belly_m2_access_clear,
        "belly_m2_outer_clamp_web_mm": 2.2,
        "belly_m2_nut_trap_retaining_web_mm": 1.2,
        "belly_m2_bore_depth_from_head_seat_mm": round((G["cartridge_w"] / 2.0 - 1.7) - 14.4, 2),
        "chock_m2_coaxial_access_clear": chock_m2_coaxial_access_clear,
        "chock_gaps_at_y78_82_102_106_mm": chock_gaps,
        "chock_wheel_seat_switch_stackup": chock_sw_stackup,
        "pedestal_cartridge_flat_shelf_z_mm": shelf_top,
        "pedestal_tab_seat_z_mm": tab_seat_z,
        "cartridge_deck_flush_error_mm": round(abs(cart_deck_z - PEDESTAL_DECK_Z), 3),
        "reg_boss_tip_z_error_mm": round(abs(boss_tip_z_meas - expected_boss_tip_z), 3),
        "m3x8_cartridge_screw_spare_depth_mm": round((FOOT_SHELF_Z - 2.2 - 8.0) - (shelf_top - 9.5), 2),
    }
    report["raycast_audits"] = ray_audits

    kin = run_full_audits_v9(base_m, wl_m, wr_m, ped_m, cart_m, ret_m, full_tm, chock_sw_cases, sw_plunger_xy)
    report["kinematic_and_3d_audits"] = kin

    # --- HARD RUNTIME GUARDS (NEVER STRIPPED UNDER python -O!) ---
    expected_deck = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
    require(abs(PEDESTAL_DECK_Z - expected_deck) < 1e-6, "Pedestal deck Z datum mismatch")
    require(G0["pad_recess_depth_mm"] >= 0.0, f"Proud pad rejected (recess={G0['pad_recess_depth_mm']} < 0)!")
    require(stackup["pogo_spare_overtravel_mm"] >= 0.30, f"Pogo over-compressed: spare={stackup['pogo_spare_overtravel_mm']}mm")
    require(stackup["d2f_overtravel_worst_at_hard_stop_mm"] < stackup["d2f_ot_min_guaranteed_mm"], "Belly D2F-01F OT exceeds minimum guaranteed")
    require(stackup["d2f_slot_covers_full_op_tolerance"], "Belly D2F-01F slot does not cover full OP tolerance")
    require(stackup["pogo_barrel_recess_below_deck_mm"] >= 0.50, "Pogo barrel recess below deck < 0.50mm")
    require(
        stackup["cold_break_360deg_tilt_pin_margin_raw_mm"] >= (1.04 - 1e-9),
        f"360-deg tilt cold-break pin margin too small for T9(b): {stackup['cold_break_360deg_tilt_pin_margin_raw_mm']:.4f}mm < 1.04mm",
    )
    require(kin["standing_feet_clearance_above_boss_tip_mm"] >= 20.0, "Standing feet too close to registration boss tip")
    require(chock_sw_stackup["worst_case_case_to_tire_clearance_mm"] >= 0.25, "Chock switch case-to-tire clearance < 0.25mm")
    require(chock_sw_stackup["m2x14_thread_engagement_past_nut_face_mm"] >= 2.5, "Chock M2x14 engagement < 2.5mm")
    require(min(chock_head_webs) >= 2.20 and min(chock_nut_webs) >= 2.20, f"Chock clamp web too thin: head={chock_head_webs}, nut={chock_nut_webs}")
    require(chock_m2_coaxial_access_clear, "Chock M2 coaxial access blocked")
    require(chock_sw_stackup["calibrated_make_ahead_of_chock_mm"] < chock_sw_stackup["d2f_01l_ot_min_guaranteed_mm"], "Chock D2F-01L OT exceeds minimum")
    require(min(detent_webs) >= 6.8 and min(foot_webs) >= 7.0 and wing_insert_min_wall >= 2.5, "Base/wing structural web too thin")
    require(cable_port_clear and ziptie_clear and boss_ok and ped_bolt_ring_solid and belly_m2_access_clear, "Cable/fastener raycast audit failed")
    require(ray_audits["belly_m2_bore_depth_from_head_seat_mm"] >= 12.2, "Belly M2 bore depth < 12.2mm")
    require(max(chock_gaps) <= 0.15, "Chock gap > 0.15mm")
    require(abs(shelf_top - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, "Cartridge shelf height mismatch")
    require(abs(tab_seat_z - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, "Cartridge tab seat height mismatch")
    require(ray_audits["cartridge_deck_flush_error_mm"] == 0.0, "Cartridge deck not flush with Tier-1 pedestal deck")
    require(ray_audits["reg_boss_tip_z_error_mm"] <= 0.05, "Registration boss tip height mismatch")
    require(ray_audits["m3x8_cartridge_screw_spare_depth_mm"] >= 2.0, "Cartridge M3x8 screw spare depth < 2.0mm")
    require(kin["rear_wall_clearance_folded_mm"] >= 8.0 and kin["min_shin_clearance_above_base_mm"] >= 8.0, "Kinematic folded clearance < 8.0mm")
    require(kin["both_switches_on_unobstructed_flat_belly"], "Belly switches outside unobstructed flat belly between rubber feet")
    require(all(v == 0.0 for v in kin["tire_csg_3d_overlap_mm3"].values()), "Tire 3D overlap detected")
    require(all(v == 0.0 for v in kin["tire_vs_chock_switch_case_3d_overlap_mm3"].values()), "Tire vs chock switch 3D overlap detected")
    require(all(v == 0.0 for v in kin["real_underside_belly_csg_3d_overlap_mm3"].values()), f"Real-underside belly/feet/pocket 3D overlap detected: {kin['real_underside_belly_csg_3d_overlap_mm3']}")
    require(kin["funnel_max_step_error_mm"] <= 0.4, "Funnel step error > 0.4mm")

    if export:
        print("=== BENIDOCK V9 ALL PRE-EXPORT & DRY TESTS PASSED — ATOMIC EXPORT + RELOADED STL AUDIT ===")
        for fn, _, ref_only in parts:
            out_path = os.path.join(STL_DIR, fn)
            atomic_export_stl(tms[fn], out_path)
            stl_check = audit_reloaded_binary_stl(out_path, expect_single_component=(not ref_only))
            report["parts"][fn].update(stl_check)
            p = report["parts"][fn]
            tag = "REF " if ref_only else "PASS"
            print(
                f"  [{tag}] {fn:34s} tris={p['triangles']:5d} | "
                f"{p['size_mm'][0]:5.1f}×{p['size_mm'][1]:5.1f}×{p['size_mm'][2]:4.1f} mm | "
                f"~{p['est_petg_g']:5.1f}g | nm_edges={p['reloaded_non_manifold_edges']} | comp={p['reloaded_components']}"
            )
        atomic_write_json(report, os.path.join(ROOT, "docs/csg_verification_report.json"))
        print("\n=== KEY VERIFIED V9 METRICS ===")
        print(f"  reg_boss (center / base / top / h) : {stackup['reg_boss_center_xy_mm']} / {stackup['reg_boss_base_lx_wy_mm']} / {stackup['reg_boss_top_lx_wy_mm']} / +{stackup['reg_boss_height_above_deck_mm']} mm")
        print(f"  reg_boss capture envelope (±X/±Y)  : ±{stackup['reg_boss_capture_xy_mm'][0]} / ±{stackup['reg_boss_capture_xy_mm'][1]} mm")
        print(f"  pogo_pins (30.4mm pitch, 1/pole)   : {stackup['pin_coords_xy_mm']} (eff_comp={stackup['effective_pin_compression_mm']}mm)")
        print(f"  360° tilt cold-break margin        : +{stackup['cold_break_360deg_tilt_pin_margin_mm']} mm (ratio={stackup['cold_break_360deg_worst_tilt_ratio']}x @ {stackup['cold_break_360deg_worst_tilt_deg']}°)")
        print(f"  standing feet above boss tip       : +{kin['standing_feet_clearance_above_boss_tip_mm']} mm")
        print(f"  real_underside_belly_3d_overlap    : max={max(kin['real_underside_belly_csg_3d_overlap_mm3'].values())} mm^3 (pocket + 4 rubber feet + rear bridge!)")
        print(f"  chock_sw_full_xz_vs_base/tire_mm3  : {chock_sw_vs_base} / {max(kin['tire_vs_chock_switch_case_3d_overlap_mm3'].values())} mm^3")
        print(f"  belly_all3_terms_vs_cart/jack_mm3  : {belly_term_vs_cart} / {belly_term_vs_jack} mm^3")
        if render:
            render_v9_views(
                base_tm,
                tms["beni_dock_v9_funnel_wing_left.stl"],
                tms["beni_dock_v9_funnel_wing_right.stl"],
                ped_tm,
                cart_tm,
                tms["beni_dock_v9_pcb_retainer.stl"],
                pin_solids,
            )
    return report


def run_isolated_gate0_self_tests():
    saved_g0 = dict(G0)
    try:
        # Dry test 1: non-nominal deck + 0.80mm pad recess + shifted pocket/pogo (+0.5mm)
        G0["folded_belly_height_above_tire_contact_mm"] = 30.0
        G0["belly_preload_mm"] = 0.5
        G0["pad_recess_depth_mm"] = 0.80
        G0["pogo_offset_x_rel_folded_axle_mm"] = 14.0
        G0["reg_pocket_center_x_rel_folded_axle_mm"] = 17.0
        r1 = build_and_verify(export=False, render=False)
        print(f"[PASS] Gate-0 dry test 1 (deck={r1['derived_datums_mm']['pedestal_belly_deck_z']}mm, recess=0.80mm -> 360° margin=+{r1['contact_cold_break_stackup']['cold_break_360deg_tilt_pin_margin_mm']}mm)")

        # Dry test 2: flush pad (0.0mm recess) still passes spare overtravel >= 0.30mm
        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = 0.00
        r2 = build_and_verify(export=False, render=False)
        print(f"[PASS] Gate-0 dry test 2 (flush pad 0.0mm -> spare overtravel=+{r2['contact_cold_break_stackup']['pogo_spare_overtravel_mm']}mm)")

        # Dry test 3 (NEGATIVE TEST): -0.10mm proud pad MUST trigger exact proud-pad guard!
        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = -0.10
        rejected = False
        try:
            build_and_verify(export=False, render=False)
        except RuntimeError as exc:
            rejected = "Proud pad rejected" in str(exc)
        require(rejected, "Small proud pad (-0.10mm) did NOT trigger exact proud-pad guard!")
        print("[PASS] Gate-0 dry test 3 (-0.10mm proud pad rejected by exact guard!)")

        # Dry test 4 (NEGATIVE TEST): 1.00mm recess -> 360° tilt margin < 1.04mm MUST be rejected!
        G0.update(saved_g0)
        G0["pad_recess_depth_mm"] = 1.00
        rejected_floor = False
        try:
            build_and_verify(export=False, render=False)
        except RuntimeError as exc:
            rejected_floor = "cold-break pin margin too small" in str(exc)
        require(rejected_floor, "Deep 1.00mm recess slipped past unrounded 360° >= 1.04mm floor!")
        print("[PASS] Gate-0 dry test 4 (1.00mm recess rejected by unrounded 360° >= 1.04mm cold-break guard!)")
    finally:
        G0.update(saved_g0)
        refresh_derived_z()


if __name__ == "__main__":
    run_isolated_gate0_self_tests()
    build_and_verify(export=True, render=True)
