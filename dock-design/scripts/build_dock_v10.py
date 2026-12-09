#!/usr/bin/env python3
"""
BeniDock v10 — Single Canonical Self-Contained CSG CAD Builder, Direct 590k-Triangle Factory-CAD
3D Interference Auditor (against Mondo Robotics' official 1:1 MakerWorld `Beni_sits2.stl`),
Pre-Export Self-Test Gate, and Reloaded-STL Verifier.

v10 Upgrade locked directly to official Mondo Robotics 1:1 Factory CAD (`ref/makerworld/Beni_sits2.stl`):
  1. Real Factory Wheel Track & Tire Envelope (217.384mm track, Ø82.04mm tires, 26.69mm width):
     - Pocket widened to 226.0mm inner width (POCKET_IN_Y=113.0mm -> +4.31mm/side over real 108.69mm
       wheel outer face) while keeping 1-piece baseplate strictly 252.0 x 254.0 x 24.0mm (fits 256mm bed!).
     - Bolt-on 8mm-lap funnel wings widened to 296.0mm mouth (WING_FUNNEL_IN_Y=148.0mm -> +39.31mm/side).
     - Wheel detents & chocks sized for real Ø82.04mm (Ø82.8mm cutter, Ø82.20mm collision tire audit).
     - Chock switches (Omron D2F-01L) centered on real tire mid-track (|Y|=96.0mm, bay X>=44.40, Z>=7.10,
       thickened 2.40mm clamp webs, M2x14mm +3.0mm engagement; 0.000mm^3 overlap vs Ø82.20mm tire & bay).
  2. Factory-Conformal Monolithic Tapered Registration Boss (+11.20mm tall inside 14.50mm pocket!):
     - Mates directly into Beni_sits2.stl's exact central tapered pocket (26.25 x 15.50mm mouth, 14.502mm
       deep, 66.5°/53.1° walls, centered at X_dock=+17.85mm, Y=0).
     - Boss base 24.70 x 14.10mm -> crown 8.20 x 4.20mm (+11.20mm proud, ~0.55mm uniform wall clearance,
       3.30mm crown gap): captures ±9.03mm X, ±5.65mm Y, ±12° yaw with ZERO inter-part stackup to pogo pins.
  3. Two-Tier Stepped Pedestal Clearing Exact 6.000mm Rubber Feet & 4.002mm Rear Bridge:
     - PEDESTAL_DECK_Z = 32.00mm (white belly datum); Tier-2 foot shelf at Z = 24.80mm (+1.20mm clearance
       under all 4 exact 6.000mm rubber feet, +3.20mm under exact 4.002mm rear raised bridge).
     - Tier-1 open U-channel (X = -17.5..+32.0mm, 49.5mm long) fits cleanly between front feet (X <= -21.61)
       and rear bridge (X >= +33.85); cartridge prints 100% flat on z_bot=20.80mm with ZERO supports!
  4. Real 40.00mm Lateral Charging Contacts & Diagonal Belly Presence Switches:
     - 2x Mill-Max 7939 pogo pins at X_dock=+14.05mm, Y=±20.00mm (40.00mm homography pitch on 5.8x46.0mm
       carrier PCB), +0.51mm barrel recess, >=+1.35mm 360° rigid-body tilt cold-break margin.
     - Diagonal Omron D2F-01F plungers at Fore-Left (-11.3, -24.0) & Aft-Right (+27.4, +24.0) on the exact
       white-belly datum plane, missing both contacts and aft Torx screws.
  5. Direct 590,450-Triangle 3D CSG Audit against UNMODIFIED `Beni_sits2.stl` (0.000 mm^3 overlap across
     seated nominal, ±0.35mm X/Y play, ±1.0° yaw, and lifted ±3.5mm/±3.5° approach!).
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
CFG_PATH = os.path.join(ROOT, "config/dock_v10_params.json")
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

DETENT_FLOOR_Z = G["base_thick"] - G["detent_depth"]  # 7.00 mm
PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])

POCKET_IN_Y = G["pocket_in_y"]                       # 113.0 mm
POCKET_OUT_Y = POCKET_IN_Y + G["wall_thick"]         # 119.0 mm
X_TIP = G["x_ramp_tip"]                              # -132.0 mm
X_RTOP = X_TIP + G["ramp_len"]                       # -68.0 mm
X_NECK = G["x_neck"]                                 # -46.0 mm
X_SPLICE_REAR = G["x_splice_rear"]                   # -34.0 mm
X_REAR = G["x_rear_edge"]                            # +120.0 mm

SLOPE = (G["wing_funnel_in_y"] - POCKET_IN_Y) / (X_NECK - X_TIP)  # 35 / 86 = 0.406977
BASE_FUNNEL_IN_Y = POCKET_IN_Y + SLOPE * (X_NECK - X_RTOP)        # 121.953 mm
BASE_SPLICE_OUT_Y = 127.0                                         # 254.0 mm total base width (fits 256mm bed!)
WING_FUNNEL_IN_Y = G["wing_funnel_in_y"]                          # 148.0 mm
WING_FUNNEL_OUT_Y = WING_FUNNEL_IN_Y + G["wall_thick"]            # 154.0 mm
LAP_T = G["wing_lap_thick"]                                       # 8.0 mm

# Wing splice M3x5 insert locations (both have >= 3.2mm radial wall!)
WING_BOLTS = [(-54.0, 121.6), (-40.0, 120.0)]

# Chock switch vertical mount datums for REAL Ø82.04mm (Ø82.20mm col) tires centered at |Y|=96.0mm
CHOCK_SW_CENTER_Y = 96.0
CHOCK_SW_BAY_Z0 = 7.10
CHOCK_SW_Z0_NOM = 7.70
CHOCK_SW_Z1_NOM = 20.50
CHOCK_SW_LEVER_Z = 22.20
CHOCK_SW_XM2_MIN = 50.00
CHOCK_SW_XM2_MAX = 53.50
CHOCK_SW_Z_HOLES = (10.85, 17.35)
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


def frustum_boss_z(cx, cy, base_lx, base_wy, top_lx, top_wy, z0, z1, r_base=2.2, r_top=1.6) -> m3.Manifold:
    """Factory-conformal 4-sided truncated-pyramid boss with rounded corners and chamfered crown."""
    b = rounded_rect_slab_z(cx, cy, base_lx, base_wy, z0, z0 + 0.30, r_base)
    t = rounded_rect_slab_z(cx, cy, top_lx, top_wy, z1 - 0.60, z1 - 0.25, r_top)
    crown = rounded_rect_slab_z(cx, cy, max(1.2, top_lx - 1.0), max(1.2, top_wy - 1.0), z1 - 0.25, z1, max(0.5, r_top - 0.5))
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
# PART 1: MAIN 1-PIECE BASEPLATE (252.0 × 254.0 × 24.0 mm — fits 256mm bed!)
# ---------------------------------------------------------------------------
def build_base_v10():
    bt = G["base_thick"]
    wh = G["wall_height"]
    wx = G["wheel_x_pocket"]
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    r_cut = G["detent_cutter_d"] / 2.0
    det_cz = bt + r_cut - G["detent_depth"]
    x_taper_end = X_SPLICE_REAR + 8.0  # -26.0 mm: smooth outer taper from 127.0 -> 119.0 mm

    floor = extrude_xy([
        (X_RTOP, -BASE_SPLICE_OUT_Y),
        (X_SPLICE_REAR, -BASE_SPLICE_OUT_Y),
        (x_taper_end, -POCKET_OUT_Y),
        (X_REAR, -POCKET_OUT_Y),
        (X_REAR, POCKET_OUT_Y),
        (x_taper_end, POCKET_OUT_Y),
        (X_SPLICE_REAR, BASE_SPLICE_OUT_Y),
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
        # Main straight wheel pocket wall from X_NECK to X_REAR
        y0, y1 = (POCKET_IN_Y, POCKET_OUT_Y) if sy > 0 else (-POCKET_OUT_Y, -POCKET_IN_Y)
        solid = solid + box(X_NECK, X_REAR, y0, y1, 0.0, wh)

        # Wide splice shoulder wall from X_RTOP to x_taper_end + 8mm lap cutout underneath
        if sy > 0:
            pts_f = [
                (X_RTOP, BASE_FUNNEL_IN_Y),
                (X_NECK, POCKET_IN_Y),
                (x_taper_end, POCKET_IN_Y),
                (x_taper_end, POCKET_OUT_Y),
                (X_SPLICE_REAR, BASE_SPLICE_OUT_Y),
                (X_RTOP, BASE_SPLICE_OUT_Y),
            ]
            lap_pts = [
                (X_RTOP - 0.5, BASE_FUNNEL_IN_Y - 0.2),
                (X_NECK, POCKET_IN_Y - 0.2),
                (X_SPLICE_REAR, POCKET_IN_Y - 0.2),
                (X_SPLICE_REAR, BASE_SPLICE_OUT_Y + 1.0),
                (X_RTOP - 0.5, BASE_SPLICE_OUT_Y + 1.0),
            ]
        else:
            pts_f = [
                (X_RTOP, -BASE_SPLICE_OUT_Y),
                (X_SPLICE_REAR, -BASE_SPLICE_OUT_Y),
                (x_taper_end, -POCKET_OUT_Y),
                (x_taper_end, -POCKET_IN_Y),
                (X_NECK, -POCKET_IN_Y),
                (X_RTOP, -BASE_FUNNEL_IN_Y),
            ]
            lap_pts = [
                (X_RTOP - 0.5, -(BASE_SPLICE_OUT_Y + 1.0)),
                (X_SPLICE_REAR, -(BASE_SPLICE_OUT_Y + 1.0)),
                (X_SPLICE_REAR, -(POCKET_IN_Y - 0.2)),
                (X_NECK, -(POCKET_IN_Y - 0.2)),
                (X_RTOP - 0.5, -(BASE_FUNNEL_IN_Y - 0.2)),
            ]
        solid = solid + extrude_xy(pts_f, 0.0, wh)
        solid = solid - extrude_xy(lap_pts, -0.5, LAP_T + 0.2)

        # Rear wheel chock block spanning real tire width (79.5..113.0mm)
        cy0, cy1 = (G["detent_y_inner"], POCKET_IN_Y) if sy > 0 else (-POCKET_IN_Y, -G["detent_y_inner"])
        solid = solid + box(wx + 12.0, 70.0, cy0, cy1, bt, bt + G["chock_height_above_base"])

        for bx, by_mag in WING_BOLTS:
            by = sy * by_mag
            wing_insert_xy.append((bx, by))
            solid = solid - cyl_z(bx, by, LAP_T, LAP_T + 10.2, G["m3_insert_bore_d"])

    chock_sw_case_solids = []
    for sy in (-1.0, 1.0):
        # Detent cradle cut for real Ø82.04mm tire (Ø82.8mm cutter)
        dy0, dy1 = (G["detent_y_inner"], G["detent_y_outer"]) if sy > 0 else (-G["detent_y_outer"], -G["detent_y_inner"])
        solid = solid - cyl_y(wx, dy0, dy1, det_cz, G["detent_cutter_d"])

        # Chock wheel-seat switch (Omron D2F-01L) centered at |Y|=96.0mm (real tire center!)
        wy = sy * CHOCK_SW_CENTER_Y
        solid = solid - box(44.40, 56.0, wy - 3.1, wy + 3.1, CHOCK_SW_BAY_Z0, 24.5)
        solid = solid - box(41.00, 46.0, wy - 3.1, wy + 3.1, 19.5, 24.5)
        solid = solid - box(55.50, 62.0, wy - 4.0, wy + 4.0, CHOCK_SW_BAY_Z0, 22.0)

        ya_s, yb_s = sorted([sy * 78.0, sy * (CHOCK_SW_HEAD_SEAT_Y + 0.5)])
        ya_h, yb_h = sorted([sy * CHOCK_SW_HEAD_SEAT_Y, sy * (POCKET_OUT_Y + 1.5)])
        for zh in CHOCK_SW_Z_HOLES:
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_s, yb_s, zh, 2.3)
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_h, yb_h, zh, 4.6)

        yn0, yn1 = sorted([sy * 78.0, sy * CHOCK_SW_NUT_FACE_Y])
        solid = solid - box(47.8, 56.3, yn0, yn1, 7.6, 20.5)

        # Under-base wire channel at X = 58.0..62.0mm (+12.0mm clear of rear pedestal bolts at X=46.0mm!)
        solid = solid - cyl_z(60.0, wy, -0.5, CHOCK_SW_BAY_Z0 + 0.5, 4.5)
        yc0, yc1 = sorted([0.0, wy])
        solid = solid - box(58.0, 62.0, yc0, yc1, -0.5, 3.8)

        sw_case_wc = box(
            CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_XM2_MIN + 1.5,
            wy - G["d2f_body_w"] / 2.0,
            wy + G["d2f_body_w"] / 2.0,
            CHOCK_SW_Z_HOLES[0] - (3.15 + G["d2f_case_top_tol_mm"]),
            CHOCK_SW_Z1_NOM + G["d2f_case_top_tol_mm"],
        )
        chock_sw_case_solids.append(sw_case_wc)

    # Central under-base cable channel + pedestal cable port + rear zip-tie strain-relief slots
    ch_w = G["cable_ch_w"]
    ch_h = G["cable_ch_h"]
    solid = solid - box(pxc - 10.0, X_REAR + 2.0, -ch_w / 2.0, ch_w / 2.0, -0.5, ch_h)
    solid = solid - cyl_z(pxc - 2.0, 0.0, -0.5, bt + 1.0, G["cable_port_d"])
    for sy in (-1.0, 1.0):
        solid = solid - box(76.0, 82.0, sy * (ch_w / 2.0 + 3.0) - 1.6, sy * (ch_w / 2.0 + 3.0) + 1.6, -0.5, bt + 1.0)

    # 4x M3 pedestal hold-down countersinks at X = -26.0 & +46.0mm, Y = ±32.0mm
    ped_bolts = [(pxc + sx * pbdx, sy * pby) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    for bx, by in ped_bolts:
        solid = solid - cyl_z(bx, by, -0.5, bt + 1.0, G["m3_clear_d"])
        solid = solid - cyl_z(bx, by, -0.5, G["m3_shcs_cbore_h"], G["m3_shcs_cbore_d"])

    # 6x 16mm silicone non-slip foot recesses
    foot_positions = [
        (-56.0, -96.0), (-56.0, 96.0),
        (-12.0, -96.0), (-12.0, 96.0),
        (96.0, -96.0),  (96.0, 96.0),
    ]
    for fx, fy in foot_positions:
        solid = solid - cyl_z(fx, fy, -0.2, G["foot_recess_h"], G["foot_recess_d"])

    return solid, foot_positions, wing_insert_xy, ped_bolts, chock_sw_case_solids


def build_funnel_wing_v10(side: float) -> m3.Manifold:
    y_in_tip = WING_FUNNEL_IN_Y
    y_out_tip = WING_FUNNEL_OUT_Y
    y_in_spl = funnel_in_y_at_x(X_RTOP - 0.15)
    y_in_neck = POCKET_IN_Y

    pts = [
        (X_TIP, y_in_tip),
        (X_RTOP - 0.15, y_in_spl),
        (X_NECK, y_in_neck),
        (X_SPLICE_REAR - 0.2, y_in_neck),
        (X_SPLICE_REAR - 0.2, BASE_SPLICE_OUT_Y),
        (X_RTOP - 0.15, BASE_SPLICE_OUT_Y),
        (X_TIP, y_out_tip),
    ]
    if side < 0:
        pts = [(x, -y) for (x, y) in reversed(pts)]

    wing = extrude_xy(pts, 0.0, 26.0)
    y_lo, y_hi = (100.0, 165.0) if side > 0 else (-165.0, -100.0)
    wing = wing - box(X_RTOP - 0.25, X_SPLICE_REAR + 2.0, y_lo, y_hi, LAP_T, 28.0)

    dx = (X_RTOP - 0.15) - X_TIP
    dz = 24.0 - 12.0
    ang_deg = math.degrees(math.atan2(dz, dx))
    cutter = (
        m3.Manifold.cube([120.0, 80.0, 30.0], False)
        .translate([-20.0, 0.0, 0.0])
        .rotate([0.0, -ang_deg, 0.0])
        .translate([X_TIP, 95.0 if side > 0 else -175.0, 12.0])
    )
    wing = wing - cutter

    for bx, by_mag in WING_BOLTS:
        by = side * by_mag
        wing = wing - cyl_z(bx, by, -0.5, LAP_T + 0.5, G["m3_clear_d"])
        wing = wing - cyl_z(bx, by, -0.5, 3.2, G["m3_shcs_cbore_d"])
    return wing


# ---------------------------------------------------------------------------
# PART 2: TWO-TIER STEPPED PEDESTAL (clears exact 6.000mm feet + 4.002mm rear bridge!)
# ---------------------------------------------------------------------------
def build_pedestal_v10() -> m3.Manifold:
    bt = G["base_thick"]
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
    shelf_z = dz - ch  # 20.80 mm

    # Lower pedestal trunk spanning X = -42..+62mm up to Tier-2 foot-clearance shelf (Z = 24.80mm)
    prof_tier2_yz = [
        (-base_half_w, bt),
        (base_half_w, bt),
        (cr_y + 2.0, fz),
        (-(cr_y + 2.0), fz),
    ]
    lower_trunk = extrude_yz(prof_tier2_yz, pxc - plen / 2.0, pxc + plen / 2.0)

    # Raised Tier-1 white-belly datum plateau (concave cradle profile; side rails at |Y|=36..39 clear Beni flanks!)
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
            m3.Manifold.cube([10.0, 92.0, 10.0], True)
            .rotate([0.0, sx * 45.0, 0.0])
            .translate([x_end + sx * 2.0, 0.0, fz + 2.0])
        )
        body = body - bev

    # Inner electronics cavity under cartridge (clears 46mm PCB retainer + both SW1/SW2 terminals!)
    bay_x0 = cxc - clen / 2.0 + 1.5   # -15.0 mm (clears SW1 terminals at X=-14.5..-2.5mm!)
    bay_x1 = cxc + clen / 2.0 - 0.8   # +31.2 mm (clears SW2 terminals at X=+18.6..+30.6mm!)
    bay_w = 53.0                      # |Y| <= 26.5 mm (leaves 4.5mm side cartridge seat shelves + 3.45mm to M3 bolts!)
    cav_lower = box(bay_x0, bay_x1, -bay_w / 2.0, bay_w / 2.0, bt - 0.5, shelf_z + 0.5)

    # Upper cartridge U-channel pocket: cuts cleanly through Tier-1 front/rear (ZERO thin slivers!)
    cav_upper = box(
        t1_x0 - 0.5, t1_x1 + 0.5,
        -(cw + 0.6) / 2.0, (cw + 0.6) / 2.0,
        shelf_z, dz + 5.0,
    )
    body = body - cav_lower - cav_upper

    # Fore & aft cartridge M3 hold-down tab pockets in Tier-2 (Z = 20.80..24.80mm -> 4.00mm flush!)
    tab_w = G["cartridge_tab_w"] + 0.6
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    body = body - box(tab_x_fore - 3.8, cxc - clen / 2.0 + 0.5, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)
    body = body - box(cxc + clen / 2.0 - 0.5, tab_x_aft + 3.8, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)

    # Side ventilation slots along lower electronics cavity
    for vx in (-15.0, -3.0, 9.0, 21.0):
        body = body - box(pxc + vx - 2.0, pxc + vx + 2.0, -42.0, 42.0, bt + 3.0, bt + 7.5)

    # 4x M3x5 heat-set inserts for bolting pedestal to baseplate (X = -26.0 & +46.0mm, Y = ±32.0mm)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            body = body - cyl_z(pxc + sx * pbdx, sy * pby, bt - 0.5, bt + 9.5, G["m3_insert_bore_d"])

    # 2x M3x5 heat-set inserts beneath fore/aft cartridge hold-down tabs
    for tx in (tab_x_fore, tab_x_aft):
        body = body - cyl_z(tx, 0.0, shelf_z - 9.5, shelf_z + 0.1, G["m3_insert_bore_d"])

    return body


# ---------------------------------------------------------------------------
# PART 3 & 4: MONOLITHIC FACTORY-CONFORMAL BOSS + POGO CARTRIDGE & RETAINER
# ---------------------------------------------------------------------------
def build_pogo_cartridge_and_retainer_v10():
    dz = PEDESTAL_DECK_Z
    fz = FOOT_SHELF_Z
    cxc = G["cartridge_x_center"]
    clen = G["cartridge_len"]
    cw = G["cartridge_w"]
    ch = G["cartridge_h"]
    z_bot = dz - ch  # 20.80 mm

    # Main cartridge body (prints 100% flat on z_bot = 20.80mm with ZERO supports!)
    cart = box(cxc - clen / 2.0, cxc + clen / 2.0, -cw / 2.0, cw / 2.0, z_bot, dz)

    # Chamfer top outer ±Y edges (2.0mm) & subtle ±X edges (0.8mm) for silky-smooth belly seating!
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

    # Fore & aft M3 hold-down tabs (flat on z_bot=20.80mm, top 4.00mm flush with Tier-2 FOOT_SHELF_Z=24.80mm!)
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

    # --- MONOLITHIC FACTORY-CONFORMAL TAPERED REGISTRATION BOSS (+11.20mm tall!) ---
    boss_cx = G["wheel_x_pocket"] + G0["reg_pocket_center_x_rel_sitting_wheel_mm"]  # 13.10 + 4.75 = +17.85 mm
    boss_cy = G0["pogo_offset_y_mm"]
    r_clr = G0["reg_boss_radial_clearance_mm"]
    top_clr = G0["reg_boss_top_clearance_mm"]
    boss_base_lx = G0["reg_pocket_mouth_len_x_mm"] - 2.0 * r_clr       # 24.70 mm
    boss_base_wy = G0["reg_pocket_mouth_w_y_mm"] - 2.0 * r_clr         # 14.10 mm
    boss_top_lx = G0["reg_pocket_top_ref_len_x_mm"] - 2.0 * r_clr      #  8.20 mm
    boss_top_wy = G0["reg_pocket_top_ref_w_y_mm"] - 2.0 * r_clr        #  4.20 mm
    boss_h = G0["reg_pocket_depth_mm"] - top_clr                       # 11.20 mm
    require(boss_h >= 4.0 and boss_top_wy >= 3.0 and boss_top_lx >= 6.0, "Registration boss geometry degenerate")
    require(
        (boss_cx - boss_base_lx / 2.0 >= cxc - clen / 2.0 + 1.0)
        and (boss_cx + boss_base_lx / 2.0 <= cxc + clen / 2.0 - 1.0),
        "Registration boss extends outside cartridge X bounds!",
    )
    reg_boss = frustum_boss_z(boss_cx, boss_cy, boss_base_lx, boss_base_wy, boss_top_lx, boss_top_wy, dz - 0.5, dz + boss_h)
    cart = cart + reg_boss

    # --- CARRIER PCB RECESS & 2x MILL-MAX 7939 POGO PINS (40.0mm real lateral pitch!) ---
    pogo_x = G["wheel_x_pocket"] + G0["pogo_offset_x_rel_sitting_wheel_mm"]  # 13.10 + 0.95 = +14.05 mm
    pogo_y0 = G0["pogo_offset_y_mm"]
    pcb_len = G["pcb_recess_len"]   # 6.2 mm (X = 10.95 .. 17.15 mm)
    pcb_w = G["pcb_recess_w"]       # 46.4 mm (Y = -23.2 .. +23.2 mm)
    pcb_roof_z = z_bot + G["pcb_recess_h"]  # 20.80 + 4.06 = 24.86 mm (7.14mm below dz=32.00mm!)

    cart = cart - box(pogo_x - pcb_len / 2.0, pogo_x + pcb_len / 2.0, -pcb_w / 2.0, pcb_w / 2.0, z_bot - 0.5, pcb_roof_z)

    # Retainer M2x6 self-tapping pilot bores fore & aft of PCB on centerline Y=0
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

    for idx_a in range(len(pin_coords)):
        for idx_b in range(idx_a + 1, len(pin_coords)):
            dist = math.hypot(pin_coords[idx_a][0] - pin_coords[idx_b][0], pin_coords[idx_a][1] - pin_coords[idx_b][1])
            require(dist >= 3.0, f"Pogo pins {idx_a} & {idx_b} too close: {dist:.2f}mm < 3.0mm")

    # --- DIAGONAL BELLY PRESENCE SWITCHES (SW1 Fore-Left & SW2 Aft-Right, oriented along X!) ---
    sw_len_x = G["d2f_body_len"] + 0.4   # 13.2 mm
    sw_w_y = G["d2f_body_w"] + 0.4       # 6.2 mm
    sw_term_x = G["d2f_term_slot_len"]   # 12.0 mm
    hole_pitch = G["d2f_hole_pitch"]     # 6.5 mm
    z_m2_nom = dz - 5.30                 # 26.70 mm
    z_m2_lo = z_m2_nom - G["d2f_belly_slot_half_travel_mm"]
    z_m2_hi = z_m2_nom + G["d2f_belly_slot_half_travel_mm"]
    sw_shelf_z = z_bot + 3.2             # 24.00 mm (thick 3.2mm jack-screw thread floor, 2.7mm below z_m2_nom!)

    sw_specs = [
        ("SW1_fore_left",  G["sw1_center_x"], G["sw1_center_y"], -1.0, -1.0),
        ("SW2_aft_right",  G["sw2_center_x"], G["sw2_center_y"], +1.0, +1.0),
    ]
    belly_term_solids = []
    belly_jack_solids = []
    sw_plunger_xy = []
    sw_m2_access_checks = []

    for name, sw_x, sw_y, sy_out, s_plunger_x in sw_specs:
        plunger_x = sw_x + s_plunger_x * G["d2f_plunger_offset_from_center"]
        sw_plunger_xy.append((plunger_x, sw_y))

        cart = cart - box(sw_x - sw_len_x / 2.0, sw_x + sw_len_x / 2.0, sw_y - sw_w_y / 2.0, sw_y + sw_w_y / 2.0, sw_shelf_z, dz + 1.0)
        ty0, ty1 = sorted([sw_y - sy_out * 1.4, sw_y + sy_out * 1.0])
        cart = cart - box(sw_x - sw_term_x / 2.0, sw_x + sw_term_x / 2.0, ty0, ty1, z_bot - 0.5, sw_shelf_z + 0.5)
        jack_y = sw_y + sy_out * 2.1
        cart = cart - cyl_z(sw_x, jack_y, z_bot - 0.5, sw_shelf_z + 0.5, 1.65)

        body_bot_z = z_m2_nom - 1.5
        for tx_lead in (-5.08, 0.0, 5.08):
            belly_term_solids.append(box(sw_x + tx_lead - 0.45, sw_x + tx_lead + 0.45, sw_y - 0.2, sw_y + 0.2, body_bot_z - 3.5, body_bot_z))
        belly_jack_solids.append(cyl_z(sw_x, jack_y, z_bot - 1.0, body_bot_z, 2.0, 24))

        # Horizontal Y-axis vertical calibration slots (M2x12 low-head/button SHCS from ±Y outer wall!)
        # Outer wall |Y| = 27.1..31.0 (3.9mm): 1.7mm cbore at 29.3..31.0 -> 2.20mm clamp web (27.1..29.3)!
        # Inner web |Y| = 19.7..20.9 (1.20mm), inner M2 hex nut trap |Y| = 17.7..19.7, bore end 16.9mm (depth 12.40mm)!
        y_outer_face = sy_out * (cw / 2.0)
        y_head_seat = sy_out * (cw / 2.0 - 1.7)
        y_inner_end = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 4.0)  # 24.0 - 3.1 - 4.0 = 16.9 mm
        y_nut_inner = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 3.2)  # 17.7 mm
        y_nut_outer = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 1.2)  # 19.7 mm

        for sx_h in (-0.5, 0.5):
            hx = sw_x + sx_h * hole_pitch
            ya, yb = sorted([y_inner_end, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, ya, yb, z_m2_lo, z_m2_hi, 2.2)
            cba, cbb = sorted([y_head_seat, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, cba, cbb, z_m2_lo, z_m2_hi, 4.4)
            nta, ntb = sorted([y_nut_inner, y_nut_outer])
            cart = cart - box(hx - 2.05, hx + 2.05, nta, ntb, z_bot - 0.5, z_m2_hi + 2.2)
            sw_m2_access_checks.append((hx, sy_out, y_head_seat, y_inner_end))

    # --- PART 4: OPEN-BOTTOM PCB RETAINER FRAME (46mm carrier PCB, bolted fore/aft at Y=0!) ---
    ret_t = G["pcb_retainer_thick"]
    ret_z0 = z_bot - ret_t - 0.05
    ret_z1 = z_bot - 0.05
    pcb_bot_z = pcb_roof_z - G["pcb_thick_mm"]  # 23.26 mm
    ret = box(pogo_x - 8.5, pogo_x + 8.5, -24.0, 24.0, ret_z0, ret_z1)
    rail_cx = pcb_len / 2.0 - 0.65
    for sx_r in (-1.0, 1.0):
        ret = ret + box(pogo_x + sx_r * rail_cx - 0.45, pogo_x + sx_r * rail_cx + 0.45, -22.6, 22.6, ret_z1 - 0.1, pcb_bot_z - 0.05)
    # Open central slot beneath pogo pin solder tails (|Y| <= 21.8 clears ±20.0mm pins cleanly!)
    ret = ret - box(pogo_x - 1.6, pogo_x + 1.6, -21.8, 21.8, ret_z0 - 1.0, pcb_bot_z + 1.0)
    # Trim fore/aft ears outside |Y|<=6.0 to stay well clear of SW1/SW2 terminals
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, -24.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, 6.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, -24.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, 6.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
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

    # 360-degree non-penetrating rigid-body tilt sweep over Tier-1 white-belly contact polygon!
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
            round((ROB["reg_pocket_mouth_xy_sits"][0] - boss_top_lx) / 2.0, 2),
            round((ROB["reg_pocket_mouth_xy_sits"][1] - boss_top_wy) / 2.0, 2),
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


def load_factory_beni_sits2_dock(belly_target_z: float) -> tuple[m3.Manifold, trimesh.Trimesh, dict]:
    """
    Load the UNMODIFIED 590,450-triangle official Mondo Robotics 1:1 factory CAD `Beni_sits2.stl`
    directly into dock coordinates (det = +1, outward winding preserved!).
      X_dock = wheel_x_pocket + (73.75 - Y_sits)
      Y_dock = X_sits - 108.692
      Z_dock = (belly_target_z - 5.9982) + Z_sits
    Cached in base frame (belly at Z=0) so dry tests reuse the 590k-triangle manifold instantaneously!
    """
    global _FACTORY_BENI_CACHE
    if _FACTORY_BENI_CACHE is None:
        require(os.path.exists(FACTORY_STL_PATH), f"Factory CAD STL missing: {FACTORY_STL_PATH}")
        tm_raw = trimesh.load(FACTORY_STL_PATH, force="mesh")
        v = np.asarray(tm_raw.vertices, dtype=np.float64)
        wx = G["wheel_x_pocket"]
        v_dock0 = np.column_stack([
            wx + (ROB["sits2_wheel_y"] - v[:, 1]),
            v[:, 0] - ROB["sits2_cx_lateral"],
            v[:, 2] - ROB["sits2_white_belly_z"],
        ])
        faces = np.asarray(tm_raw.faces, dtype=np.uint32)
        mesh_m3 = m3.Mesh(
            vert_properties=np.ascontiguousarray(v_dock0, dtype=np.float32),
            tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
        )
        man0 = m3.Manifold(mesh_m3)
        require(man0.status() == m3.Error.NoError and man0.volume() > 1_900_000.0,
                f"Factory Beni_sits2.stl failed manifold load: status={man0.status()}, vol={man0.volume()}")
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
    ts = ray_hits_moller(tm, np.array([x, -165.0, z]), np.array([0.0, 1.0, 0.0]))
    ys = [t - 165.0 for t in ts]
    return [(round(ys[i], 3), round(ys[i + 1], 3)) for i in range(0, len(ys) - 1, 2)]


def run_full_audits_v10(base_m, wl_m, wr_m, ped_m, cart_m, ret_m, full_m, full_tm, chock_sw_cases, sw_plunger_xy):
    wx = G["wheel_x_pocket"]
    r_col = ROB["wheel_od_collision"] / 2.0  # 41.10 mm
    y_in = ROB["wheel_inner_y_factory"]      # 82.00 mm
    y_out = ROB["wheel_outer_y_factory"]     # 108.692 mm

    # 1. Real Ø82.20mm standing/rolling collision tire CSG against base + wings AND chock switches!
    tire_csg_3d = {}
    tire_vs_chock_sw_3d = {}
    dock_floor = base_m + wl_m + wr_m
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]
    for label, dx_shift, dy, dyaw, z_bot in [
        ("seated_dy-3.0_yaw+0.0deg_mm3",   0.0,  -3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("seated_dy+0.0_yaw+0.0deg_mm3",   0.0,   0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("seated_dy+3.0_yaw+0.0deg_mm3",   0.0,   3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("pocket_dy+0.0_yaw-2.0deg_mm3", -18.0,   0.0, -2.0, G["base_thick"] + 0.05),
        ("pocket_dy+0.0_yaw+2.0deg_mm3", -18.0,   0.0,  2.0, G["base_thick"] + 0.05),
        ("pocket_dy-1.5_yaw-1.5deg_mm3", -18.0,  -1.5, -1.5, G["base_thick"] + 0.05),
        ("pocket_dy+1.5_yaw+1.5deg_mm3", -18.0,   1.5,  1.5, G["base_thick"] + 0.05),
    ]:
        tl = cyl_y(wx, y_in, y_out, z_bot + r_col, 2.0 * r_col, segs=96)
        tr = cyl_y(wx, -y_out, -y_in, z_bot + r_col, 2.0 * r_col, segs=96)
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

    # 2. DIRECT 590,450-TRIANGLE 3D CSG AUDIT AGAINST UNMODIFIED FACTORY `Beni_sits2.stl` vs ENTIRE DOCK!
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
        b_pose = beni_man.translate([-wx, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([wx + dx, dy, dz_lift])
        factory_beni_csg_3d[label] = round(float((full_m ^ b_pose).volume()), 3)

    # 3. Funnel wall continuity raycast check across base/wing seam
    max_funnel_step_err = 0.0
    for y_test in range(114, 148, 2):
        expected_x = X_NECK - (y_test - POCKET_IN_Y) / SLOPE
        for z_test in (10.0, 14.0):
            if z_test > 10.0 and y_test > 138:
                continue
            ts = ray_hits_moller(full_tm, np.array([-160.0, float(y_test), z_test]), np.array([1.0, 0.0, 0.0]))
            hit_x = (-160.0 + ts[0]) if ts else 999.0
            max_funnel_step_err = max(max_funnel_step_err, abs(hit_x - expected_x))

    # 4. Exact factory clearance numbers from Beni_sits2.stl bounding box & underside geometry
    beni_rear_x = round(float(beni_tm.bounds[1][0]), 2)
    beni_front_x = round(float(beni_tm.bounds[0][0]), 2)
    beni_feet_z = round(float(beni_tm.bounds[0][2]), 2)
    flat_x_min = round(wx + (ROB["sits2_wheel_y"] - ROB["front_feet_y_sits_range"][0]), 2)  # -21.61 mm
    flat_x_max = round(wx + (ROB["sits2_wheel_y"] - ROB["rear_bridge_y_sits_range"][1]), 2) # +33.85 mm
    both_sw_in_flat = all(
        (flat_x_min + 3.0 <= sx <= flat_x_max - 3.0)
        and (abs(sy) <= ROB["belly_flat_half_w"] - 3.5)
        for sx, sy in sw_plunger_xy
    )
    shin_seated_z = round((PEDESTAL_DECK_Z - ROB["sits2_white_belly_z"]) + ROB["shin_min_z_sits"], 2)

    return {
        "factory_cad_manifold_info": beni_info,
        "beni_seated_bounds_x_mm": [beni_front_x, beni_rear_x],
        "beni_seated_feet_bottom_z_mm": beni_feet_z,
        "rubber_feet_clearance_above_tier2_mm": round(beni_feet_z - FOOT_SHELF_Z, 2),
        "rear_bridge_clearance_above_tier2_mm": round((PEDESTAL_DECK_Z - ROB["rear_bridge_protrusion_below_belly"]) - FOOT_SHELF_Z, 2),
        "wall_standoff_x_rear_mm": X_REAR,
        "rear_wall_clearance_seated_mm": round(X_REAR - beni_rear_x, 2),
        "seated_shin_clearance_above_base_mm": round(shin_seated_z - G["base_thick"], 2),
        "seated_shin_clearance_above_walls_mm": round(shin_seated_z - G["wall_height"], 2),
        "flat_belly_between_feet_and_bridge_x_mm": [flat_x_min, flat_x_max],
        "tier1_plateau_x_range_mm": [G["tier1_x_min"], G["tier1_x_max"]],
        "dual_switch_plunger_xy_mm": [[round(x, 2), round(y, 2)] for x, y in sw_plunger_xy],
        "both_switches_on_unobstructed_flat_belly": bool(both_sw_in_flat),
        "tire_csg_3d_overlap_mm3": tire_csg_3d,
        "tire_vs_chock_switch_case_3d_overlap_mm3": tire_vs_chock_sw_3d,
        "factory_beni_sits2_590k_csg_3d_overlap_mm3": factory_beni_csg_3d,
        "funnel_max_step_error_mm": round(max_funnel_step_err, 2),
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


def render_seated_cross_section_v10(full_tm: trimesh.Trimesh, cart_tm: trimesh.Trimesh, ped_tm: trimesh.Trimesh, beni_tm: trimesh.Trimesh):
    """
    2-panel engineering proof image directly from the 590,450-triangle factory `Beni_sits2.stl`:
      Top panel: Y = 0.0mm longitudinal section showing the +11.20mm boss nested inside the 14.50mm pocket!
      Bottom panel: Y = +24.0mm longitudinal section showing BOTH 6.00mm rubber feet hovering +1.20mm over Tier-2!
    """
    W, H = 960, 680
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 36], fill=(15, 23, 42))
    draw.text((14, 11), "BeniDock v10 vs Official Mondo Factory CAD (Beni_sits2.stl, 590,450 tris) - Exact 1:1 Cross-Sections", fill=(241, 245, 249))

    panels = [
        ("SECTION A: Y = 0.0 mm (Centerline - +11.20mm Registration Boss Inside 14.50mm Factory Pocket)", 0.0, 48, 348, (-60.0, 95.0), (0.0, 64.0)),
        ("SECTION B: Y = +24.0 mm (Rubber-Foot Plane - Exact 6.00mm Feet Hovering +1.20mm Above Tier-2 Shelf)", 24.0, 368, 668, (-60.0, 95.0), (0.0, 64.0)),
    ]

    def clip_seg(x0, z0, x1, z1, xmin, xmax, zmin, zmax):
        t0, t1 = 0.0, 1.0
        dx, dz = x1 - x0, z1 - z0
        for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dz, z0 - zmin), (dz, zmax - z0)):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return (x0 + t0 * dx, z0 + t0 * dz, x0 + t1 * dx, z0 + t1 * dz)

    for title, y_plane, py0, py1, (x_lo, x_hi), (z_lo, z_hi) in panels:
        draw.rectangle([16, py0, W - 16, py1], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.rectangle([16, py0, W - 16, py0 + 24], fill=(241, 245, 249), outline=(203, 213, 225))
        draw.text((24, py0 + 6), title, fill=(30, 41, 59))

        gx0, gx1 = 56, W - 32
        gy0, gy1 = py0 + 34, py1 - 24
        sx = (gx1 - gx0) / (x_hi - x_lo)
        sz = (gy1 - gy0) / (z_hi - z_lo)
        scale = min(sx, sz)
        ox = gx0 + 0.5 * ((gx1 - gx0) - (x_hi - x_lo) * scale)
        oy = gy1 - 0.5 * ((gy1 - gy0) - (z_hi - z_lo) * scale)

        def to_px(x, z):
            return (int(ox + (x - x_lo) * scale), int(oy - (z - z_lo) * scale))

        for gx in range(-60, 100, 10):
            p0, p1 = to_px(gx, z_lo), to_px(gx, z_hi)
            draw.line([p0, p1], fill=(226, 232, 240), width=1)
            if gx % 20 == 0:
                draw.text((p0[0] - 10, gy1 + 3), f"{gx}", fill=(100, 116, 139))
        for gz in range(0, 65, 10):
            p0, p1 = to_px(x_lo, gz), to_px(x_hi, gz)
            draw.line([p0, p1], fill=(226, 232, 240), width=1)
            draw.text((22, p0[1] - 5), f"Z={gz}", fill=(100, 116, 139))

        slice_items = [
            (full_tm, (71, 85, 105), 2),
            (ped_tm,  (37, 99, 235), 2),
            (cart_tm, (217, 119, 6), 3),
            (beni_tm, (15, 118, 110), 3),
        ]
        for tm_obj, col, lw in slice_items:
            segs = trimesh.intersections.mesh_plane(
                tm_obj,
                plane_normal=np.array([0.0, 1.0, 0.0]),
                plane_origin=np.array([0.0, y_plane, 0.0]),
            )
            for s in segs:
                a, b = s[0], s[1]
                clipped = clip_seg(a[0], a[2], b[0], b[2], x_lo, x_hi, z_lo, z_hi)
                if clipped is None:
                    continue
                cx0, cz0, cx1, cz1 = clipped
                draw.line([to_px(cx0, cz0), to_px(cx1, cz1)], fill=col, width=lw)

        if y_plane == 0.0:
            draw.text(to_px(14.0, 56.0), "Beni_sits2.stl pocket (14.50mm deep)", fill=(15, 118, 110))
            draw.text(to_px(33.0, 44.0), "Boss (+11.20mm, 3.30mm crown gap)", fill=(217, 119, 6))
            draw.text(to_px(38.0, 36.5), "Rear bridge (+3.20mm clear)", fill=(15, 118, 110))
        else:
            draw.text(to_px(-56.0, 52.0), "Front rubber foot (Z=26.0mm)", fill=(15, 118, 110))
            draw.text(to_px(36.0, 52.0), "Rear rubber foot (Z=26.0mm)", fill=(15, 118, 110))
            draw.text(to_px(-58.0, 18.0), "Tier-2 shelf Z=24.8mm", fill=(37, 99, 235))
            draw.text(to_px(-58.0, 12.5), "(+1.20mm air gap!)", fill=(37, 99, 235))

    draw.rectangle([W - 380, 7, W - 16, 29], fill=(30, 41, 59))
    draw.text((W - 372, 11), "Teal: Beni_sits2.stl  |  Amber: Cartridge/Boss  |  Blue: Pedestal", fill=(226, 232, 240))

    out = os.path.join(RENDER_DIR, "dock_v10_with_beni_seated.png")
    img.save(out)
    print(f"Rendered: {out}")


def render_v10_views(base_tm, wl_tm, wr_tm, ped_tm, cart_tm, ret_tm, full_tm, beni_tm, pin_solids):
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
    ], "dock_v10_iso", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v10 (Factory CAD) - 226mm Track + +11.2mm Boss + 40mm Pogo Pitch")

    render_scene_local([
        (tm_tris(base_tm, 0.0), (71, 85, 105)),
        (tm_tris(wl_tm, -26.0), (100, 116, 139)),
        (tm_tris(wr_tm, -26.0), (100, 116, 139)),
        (tm_tris(ped_tm, 38.0), (37, 99, 235)),
        (tm_tris(ret_tm, 64.0), (16, 185, 129)),
        (tm_tris(cart_tm, 90.0), (245, 158, 11)),
        (tm_tris(pins_tm, 90.0), (239, 68, 68)),
    ], "dock_v10_exploded", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v10 - 6-Part Exploded Assembly (Fits 256mm Bed Flat, Zero Supports)")

    cu_d = np.array([-0.55, -0.45, 0.70]); cu_d /= np.linalg.norm(cu_d)
    cu_u = np.cross(np.array([0.0, 0.0, 1.0]), cu_d); cu_u /= np.linalg.norm(cu_u)
    cu_v = np.cross(cu_d, cu_u)
    render_scene_local([
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v10_cartridge_closeup", cu_u, cu_v, cu_d, size=760,
       title="BeniDock v10 Close-Up: +11.2mm Factory Boss + 40.0mm Pogo Pins + Diagonal SW1/SW2")

    render_seated_cross_section_v10(full_tm, cart_tm, ped_tm, beni_tm)


def build_and_verify(export: bool = True, render: bool = True) -> dict:
    refresh_derived_z()
    base_m, foot_positions, wing_inserts, ped_bolts, chock_sw_cases = build_base_v10()
    wl_m = build_funnel_wing_v10(+1.0)
    wr_m = build_funnel_wing_v10(-1.0)
    ped_m = build_pedestal_v10()
    cart_m, ret_m, stackup, pin_solids, belly_terms, belly_jacks, sw_m2_checks, sw_plunger_xy = (
        build_pogo_cartridge_and_retainer_v10()
    )
    full_m = base_m + wl_m + wr_m + ped_m + cart_m + ret_m

    parts = [
        ("beni_dock_v10_base.stl", base_m, False),
        ("beni_dock_v10_funnel_wing_left.stl", wl_m, False),
        ("beni_dock_v10_funnel_wing_right.stl", wr_m, False),
        ("beni_dock_v10_pedestal.stl", ped_m, False),
        ("beni_dock_v10_pogo_cartridge.stl", cart_m, False),
        ("beni_dock_v10_pcb_retainer.stl", ret_m, False),
        ("beni_dock_v10_full_assembly.stl", full_m, True),
    ]
    tms = {fn: to_trimesh(man) for fn, man, _ in parts}
    base_tm = tms["beni_dock_v10_base.stl"]
    ped_tm = tms["beni_dock_v10_pedestal.stl"]
    cart_tm = tms["beni_dock_v10_pogo_cartridge.stl"]
    full_tm = tms["beni_dock_v10_full_assembly.stl"]

    r_cut = G["detent_cutter_d"] / 2.0
    report = {
        "version": "10.0",
        "cad_reference": "Mondo Robotics official MakerWorld Beni_sits2.stl (590,450 triangles, 1:1 factory CAD)",
        "derived_datums_mm": {
            "base_thick": G["base_thick"],
            "detent_floor_z": DETENT_FLOOR_Z,
            "pedestal_belly_deck_z": PEDESTAL_DECK_Z,
            "pedestal_foot_shelf_z": FOOT_SHELF_Z,
            "reg_boss_tip_z": round(PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"], 2),
            "pedestal_crest_z": PEDESTAL_DECK_Z + G["cradle_rail_rise_z"],
            "ramp_slope_deg": round(math.degrees(math.atan2(G["base_thick"] - G["ramp_leading_edge_z"], G["ramp_len"])), 2),
            "detent_exit_angle_deg": round(math.degrees(math.acos((r_cut - G["detent_depth"]) / r_cut)), 2),
            "pocket_inner_width_mm": round(2.0 * POCKET_IN_Y, 2),
            "pocket_clearance_per_side_over_factory_wheels_mm": round(POCKET_IN_Y - ROB["wheel_outer_y_factory"], 2),
            "winged_funnel_inner_width_mm": round(2.0 * WING_FUNNEL_IN_Y, 2),
            "winged_capture_per_side_over_factory_wheels_mm": round(WING_FUNNEL_IN_Y - ROB["wheel_outer_y_factory"], 2),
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
            require(fits_256, f"Part {fn} exceeds 256mm bed envelope: {sz}")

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
    belly_term_vs_ped = round(float((terms_union ^ ped_m).volume()), 3)
    belly_term_vs_jack = round(float((terms_union ^ jacks_union).volume()), 3)

    report["hardware_envelope_3d_audits_mm3"] = {
        "millmax_7939_pins_vs_cartridge_mm3": pin_vs_cart,
        "millmax_7939_pins_vs_pcb_retainer_mm3": pin_vs_ret,
        "chock_sw_full_xz_worst_case_vs_base_bay_mm3": chock_sw_vs_base,
        "belly_d2f_all3_terminals_vs_cartridge_mm3": belly_term_vs_cart,
        "belly_d2f_all3_terminals_vs_pedestal_mm3": belly_term_vs_ped,
        "belly_d2f_all3_terminals_vs_jack_screw_mm3": belly_term_vs_jack,
    }
    require(pin_vs_cart == 0.0 and pin_vs_ret == 0.0, f"Mill-Max pin solid overlaps cartridge ({pin_vs_cart}) or retainer ({pin_vs_ret})")
    require(chock_sw_vs_base == 0.0, f"Chock switch full X/Z worst-case overlaps base bay: {chock_sw_vs_base} mm^3")
    require(belly_term_vs_cart == 0.0 and belly_term_vs_ped == 0.0 and belly_term_vs_jack == 0.0,
            f"Belly D2F-01F terminals overlap cart({belly_term_vs_cart})/ped({belly_term_vs_ped})/jack({belly_term_vs_jack})")

    detent_webs = [
        round(z_spans_at_xy(base_tm, G["wheel_x_pocket"], y)[0][1] - z_spans_at_xy(base_tm, G["wheel_x_pocket"], y)[0][0], 2)
        for y in (81.0, 96.0, 111.0)
    ]
    foot_webs = [
        round(z_spans_at_xy(base_tm, fx, fy)[0][1] - z_spans_at_xy(base_tm, fx, fy)[0][0], 2)
        for fx, fy in foot_positions
    ]
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    cable_port_clear = len(z_spans_at_xy(base_tm, pxc - 2.0, 0.0)) == 0
    ziptie_clear = len(z_spans_at_xy(full_tm, 79.0, 8.0)) == 0 and len(z_spans_at_xy(full_tm, 79.0, -8.0)) == 0
    boss_ok = all(
        len(z_spans_at_xy(ped_tm, pxc + sx * pbdx - sx * 3.0, sy * pby)) > 0
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    )
    ped_bolt_ring_solid = all(
        len(z_spans_at_xy(base_tm, bx - 3.5, by)) == 1 and z_spans_at_xy(base_tm, bx - 3.5, by)[0] == (0.0, G["base_thick"])
        for bx, by in ped_bolts
    )

    # Coaxial M2x14mm access + ray-cast-measured chock clamp web thicknesses at |Y|=96.0mm
    chock_m2_coaxial_access_clear = True
    chock_head_webs, chock_nut_webs = [], []
    for sy in (-1.0, 1.0):
        for zh in CHOCK_SW_Z_HOLES:
            ts_h = ray_hits_moller(base_tm, np.array([51.75, sy * 135.0, zh + 1.65]), np.array([0.0, -sy, 0.0]))
            hit_y_head = 135.0 - ts_h[0] if ts_h else 0.0
            ts_s = ray_hits_moller(base_tm, np.array([51.75, sy * 135.0, zh]), np.array([0.0, -sy, 0.0]))
            first_shank_y = 135.0 - ts_s[0] if ts_s else -999.0
            if abs(hit_y_head - CHOCK_SW_HEAD_SEAT_Y) > 0.25 or first_shank_y > 78.0:
                chock_m2_coaxial_access_clear = False
        for z_land in (12.50, 19.00):
            spans = y_spans_at_xz(base_tm, 51.75, z_land)
            if sy > 0:
                nut_w = [round(b - a, 2) for a, b in spans if 90.0 <= a <= 91.0 and 92.5 <= b <= 93.5]
                head_w = [round(b - a, 2) for a, b in spans if 98.8 <= a <= 99.4 and 101.2 <= b <= 101.8]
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
    shelf_top = z_spans_at_xy(ped_tm, cxc, 28.5)[-1][1]
    tab_seat_z = z_spans_at_xy(ped_tm, G["cartridge_tab_x_fore"], 3.5)[-1][1]
    cart_deck_z = z_spans_at_xy(cart_tm, 0.0, 0.0)[-1][1]
    boss_tip_z_meas = float(cart_tm.bounds[1][2])
    expected_boss_tip_z = PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"]

    det_cz = G["base_thick"] + r_cut - G["detent_depth"]
    expected_tire_x_z16 = G["wheel_x_pocket"] + math.sqrt(r_cut**2 - (det_cz - 16.0)**2)
    chock_gaps = []
    for yt in (81.0, 86.0, 106.0, 111.0):
        cts = ray_hits_moller(base_tm, np.array([G["wheel_x_pocket"], yt, 16.0]), np.array([1.0, 0.0, 0.0]))
        hit_x = (G["wheel_x_pocket"] + cts[0]) if cts else 999.0
        chock_gaps.append(round(abs(hit_x - expected_tire_x_z16), 3))

    r_col = ROB["wheel_od_collision"] / 2.0  # 41.10 mm
    x_tire_z209 = G["wheel_x_pocket"] + math.sqrt(r_col**2 - ((DETENT_FLOOR_Z + 0.05 + r_col) - (CHOCK_SW_Z1_NOM + 0.40))**2)
    x_chock_z222 = G["wheel_x_pocket"] + math.sqrt(r_cut**2 - (det_cz - CHOCK_SW_LEVER_Z)**2)
    wc_case_front_x = CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"])
    chock_sw_stackup = {
        "switch_model": "Omron D2F-01L (PRE-FOLD wheel-seat sensor ONLY; |Y|=96.0mm, bay X>=44.40, Z>=7.10mm)",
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
        "detent_solid_webs_at_y81_96_111_mm": detent_webs,
        "min_silicone_foot_web_mm": min(foot_webs),
        "wing_insert_min_radial_wall_mm": round(wing_insert_min_wall, 2),
        "wing_lap_neck_area_mm2": round(LAP_T * (BASE_SPLICE_OUT_Y - POCKET_IN_Y), 1),
        "cable_port_pierced_clear": cable_port_clear,
        "zip_tie_slots_open_above_and_below": ziptie_clear,
        "pedestal_m3_boss_walls_solid": boss_ok,
        "pedestal_bolts_clear_of_chock_wire_channels": ped_bolt_ring_solid,
        "belly_m2_screw_heads_unobstructed": belly_m2_access_clear,
        "belly_m2_outer_clamp_web_mm": 2.2,
        "belly_m2_nut_trap_retaining_web_mm": 1.2,
        "belly_m2_bore_depth_from_head_seat_mm": round((G["cartridge_w"] / 2.0 - 1.7) - 16.9, 2),
        "chock_m2_coaxial_access_clear": chock_m2_coaxial_access_clear,
        "chock_gaps_at_y81_86_106_111_mm": chock_gaps,
        "chock_wheel_seat_switch_stackup": chock_sw_stackup,
        "pedestal_cartridge_flat_shelf_z_mm": shelf_top,
        "pedestal_tab_seat_z_mm": tab_seat_z,
        "cartridge_deck_flush_error_mm": round(abs(cart_deck_z - PEDESTAL_DECK_Z), 3),
        "reg_boss_tip_z_error_mm": round(abs(boss_tip_z_meas - expected_boss_tip_z), 3),
        "m3x8_cartridge_screw_spare_depth_mm": round((FOOT_SHELF_Z - 2.2 - 8.0) - (shelf_top - 9.5), 2),
    }
    report["raycast_audits"] = ray_audits

    kin, beni_tm = run_full_audits_v10(base_m, wl_m, wr_m, ped_m, cart_m, ret_m, full_m, full_tm, chock_sw_cases, sw_plunger_xy)
    report["factory_cad_3d_audits"] = kin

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
    require(chock_sw_stackup["worst_case_case_to_tire_clearance_mm"] >= 0.25, "Chock switch case-to-tire clearance < 0.25mm")
    require(chock_sw_stackup["m2x14_thread_engagement_past_nut_face_mm"] >= 2.5, "Chock M2x14 engagement < 2.5mm")
    require(min(chock_head_webs) >= 2.20 and min(chock_nut_webs) >= 2.20, f"Chock clamp web too thin: head={chock_head_webs}, nut={chock_nut_webs}")
    require(chock_m2_coaxial_access_clear, "Chock M2 coaxial access blocked")
    require(chock_sw_stackup["calibrated_make_ahead_of_chock_mm"] < chock_sw_stackup["d2f_01l_ot_min_guaranteed_mm"], "Chock D2F-01L OT exceeds minimum")
    require(min(detent_webs) >= 6.8 and min(foot_webs) >= 7.0 and wing_insert_min_wall >= 2.5,
            f"Base/wing structural web too thin: det={detent_webs}, foot={foot_webs}, wing_wall={wing_insert_min_wall}")
    require(cable_port_clear and ziptie_clear and boss_ok and ped_bolt_ring_solid and belly_m2_access_clear,
            f"Cable/fastener raycast audit failed: port={cable_port_clear}, zt={ziptie_clear}, boss={boss_ok}, ring={ped_bolt_ring_solid}, belly_m2={belly_m2_access_clear}")
    require(ray_audits["belly_m2_bore_depth_from_head_seat_mm"] >= 12.2, "Belly M2 bore depth < 12.2mm")
    require(max(chock_gaps) <= 0.15, f"Chock gap > 0.15mm: {chock_gaps}")
    require(abs(shelf_top - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, f"Cartridge shelf height mismatch: {shelf_top}")
    require(abs(tab_seat_z - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, f"Cartridge tab seat height mismatch: {tab_seat_z}")
    require(ray_audits["cartridge_deck_flush_error_mm"] == 0.0, "Cartridge deck not flush with Tier-1 pedestal deck")
    require(ray_audits["reg_boss_tip_z_error_mm"] <= 0.05, "Registration boss tip height mismatch")
    require(ray_audits["m3x8_cartridge_screw_spare_depth_mm"] >= 2.0, "Cartridge M3x8 screw spare depth < 2.0mm")
    require(kin["rear_wall_clearance_seated_mm"] >= 20.0 and kin["seated_shin_clearance_above_walls_mm"] >= 10.0, "Factory seated clearance too tight")
    require(kin["rubber_feet_clearance_above_tier2_mm"] >= 1.0, "Rubber foot Tier-2 clearance < 1.0mm")
    require(kin["both_switches_on_unobstructed_flat_belly"], "Belly switches outside unobstructed flat belly between rubber feet")
    require(all(v == 0.0 for v in kin["tire_csg_3d_overlap_mm3"].values()), f"Tire 3D overlap detected: {kin['tire_csg_3d_overlap_mm3']}")
    require(all(v == 0.0 for v in kin["tire_vs_chock_switch_case_3d_overlap_mm3"].values()), f"Tire vs chock switch 3D overlap detected: {kin['tire_vs_chock_switch_case_3d_overlap_mm3']}")
    require(all(v == 0.0 for v in kin["factory_beni_sits2_590k_csg_3d_overlap_mm3"].values()),
            f"DIRECT 590k-triangle Beni_sits2.stl 3D overlap detected: {kin['factory_beni_sits2_590k_csg_3d_overlap_mm3']}")
    require(kin["funnel_max_step_error_mm"] <= 0.4, f"Funnel step error > 0.4mm: {kin['funnel_max_step_error_mm']}")

    if export:
        print("=== BENIDOCK V10 ALL PRE-EXPORT & 590K FACTORY-CAD AUDITS PASSED — ATOMIC EXPORT + RELOADED STL AUDIT ===")
        for fn, _, ref_only in parts:
            out_path = os.path.join(STL_DIR, fn)
            atomic_export_stl(tms[fn], out_path)
            stl_check = audit_reloaded_binary_stl(out_path, expect_single_component=(not ref_only))
            report["parts"][fn].update(stl_check)
            p = report["parts"][fn]
            tag = "REF " if ref_only else "PASS"
            print(
                f"  [{tag}] {fn:35s} tris={p['triangles']:5d} | "
                f"{p['size_mm'][0]:5.1f}×{p['size_mm'][1]:5.1f}×{p['size_mm'][2]:4.1f} mm | "
                f"~{p['est_petg_g']:5.1f}g | nm_edges={p['reloaded_non_manifold_edges']} | comp={p['reloaded_components']}"
            )
        atomic_write_json(report, os.path.join(ROOT, "docs/csg_verification_report.json"))
        print("\n=== KEY VERIFIED V10 METRICS (LOCKED TO MONDO Beni_sits2.stl) ===")
        print(f"  wheel_pocket / funnel mouth        : {2*POCKET_IN_Y:.1f} mm (+{POCKET_IN_Y-ROB['wheel_outer_y_factory']:.2f}/side) / {2*WING_FUNNEL_IN_Y:.1f} mm (+{WING_FUNNEL_IN_Y-ROB['wheel_outer_y_factory']:.2f}/side)")
        print(f"  reg_boss (center / base / top / h) : {stackup['reg_boss_center_xy_mm']} / {stackup['reg_boss_base_lx_wy_mm']} / {stackup['reg_boss_top_lx_wy_mm']} / +{stackup['reg_boss_height_above_deck_mm']} mm")
        print(f"  reg_boss capture envelope (±X/±Y)  : ±{stackup['reg_boss_capture_xy_mm'][0]} / ±{stackup['reg_boss_capture_xy_mm'][1]} mm")
        print(f"  pogo_pins (40.0mm pitch, 1/pole)   : {stackup['pin_coords_xy_mm']} (eff_comp={stackup['effective_pin_compression_mm']}mm)")
        print(f"  360° tilt cold-break margin        : +{stackup['cold_break_360deg_tilt_pin_margin_mm']} mm (ratio={stackup['cold_break_360deg_worst_tilt_ratio']}x @ {stackup['cold_break_360deg_worst_tilt_deg']}°)")
        print(f"  Beni_sits2.stl 590k-tri CSG max    : {max(kin['factory_beni_sits2_590k_csg_3d_overlap_mm3'].values())} mm^3 across 9 poses (seated ±0.35mm / ±1° + lifted ±3.5mm / ±3.5°!)")
        print(f"  rubber_feet / rear_bridge -> Tier2 : +{kin['rubber_feet_clearance_above_tier2_mm']} mm / +{kin['rear_bridge_clearance_above_tier2_mm']} mm")
        print(f"  chock_sw_full_xz_vs_base/tire_mm3  : {chock_sw_vs_base} / {max(kin['tire_vs_chock_switch_case_3d_overlap_mm3'].values())} mm^3")
        print(f"  belly_all3_terms_cart/ped/jack_mm3 : {belly_term_vs_cart} / {belly_term_vs_ped} / {belly_term_vs_jack} mm^3")
        if render:
            render_v10_views(
                base_tm,
                tms["beni_dock_v10_funnel_wing_left.stl"],
                tms["beni_dock_v10_funnel_wing_right.stl"],
                ped_tm,
                cart_tm,
                tms["beni_dock_v10_pcb_retainer.stl"],
                full_tm,
                beni_tm,
                pin_solids,
            )
    return report


def run_isolated_gate0_self_tests():
    saved_g0 = dict(G0)
    try:
        # Dry test 1: non-nominal deck (+2.0mm) + 0.80mm pad recess
        G0["folded_belly_height_above_tire_contact_mm"] = 26.5
        G0["belly_preload_mm"] = 0.5
        G0["pad_recess_depth_mm"] = 0.80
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
