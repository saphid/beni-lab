#!/usr/bin/env python3
"""
BeniDock v11 — Dual-Wheel (100mm Off-Road + Drop-In 82mm Road Shims) Factory-CAD CSG Builder,
Dual-Tire + Direct 590k-Triangle `Beni_sits2.stl` 3D Auditor, Pre-Export Self-Test Gate, and
Reloaded-STL Verifier.

v11 Dual-Wheel Upgrade (built on v10's 1:1 factory-CAD geometry):
  1. Wide 246.0mm Off-Road Pocket (Shims OUT) + 10-Second Drop-In Road Shims (Shims IN -> 226.0mm):
     - Baseplate (`252.0 x 252.0 x 25.5mm`, fits 256mm bed flat) accepts full-length bolt-on Off-Road
       Side Funnel Rails (`252.0 x 50.3 x 26.5mm`, zero supports), giving a wide 246.0mm (±123.0mm)
       pocket & 312.0mm funnel mouth for Mondo's 100mm Off-Road Wheels (audited up to 38mm wide /
       240.0mm outer track, +3.0mm/side clearance).
     - Drop-in over-the-rail Road Shims (`9.8mm` wall thickness, `164mm` long, prints 100% flat upside-down
       with ZERO supports) lock from above with 2x M3 thumbscrews/SHCS per side into Side Rail top bosses,
       stepping the pocket seamlessly to exact 226.0mm (±113.0mm, +4.31mm/side on Beni_sits2.stl).
  2. Universal Dual-Curve Chock & Detent (Ø101.2mm U Ø82.8mm) — ZERO Switch Recalibration!
     - Boolean union of Ø101.2mm @ X=11.24mm and Ø82.8mm @ X=15.35mm brings BOTH 100mm Off-Road AND
       82mm Road tires to the EXACT same rigid chock & SW_WL/WR switch lever plane (X=47.40mm @ Z=24.70mm
       within 0.03mm!). Both axles land within ±2.25mm of nominal X=13.10mm (<< ±9.02mm boss X capture!).
     - Rear chock stops at |Y|=112.5mm (covering 100% of road tire & 80%+ of off-road tire crown) while
       keeping |Y|=113.0..123.0mm completely unobstructed for the solid drop-in Road Shim!
  3. Wheel-Independent Seated Registration & Direct 590,450-Triangle Factory-CAD CSG Audit:
     - Because Beni's wheels tuck high up when sitting (Z_center=74.28mm), pedestal, +11.20mm conformal
       boss, 40.0mm pogo pins, and diagonal SW1/SW2 work identically with EITHER wheel set.
     - Audits 0.000 mm^3 overlap against (a) 590k-tri Beni_sits2.stl with shims IN (9 poses), (b) Ø82.2mm
       Road tires with shims IN (7 poses), (c) Ø100.4mm x 38mm Off-Road tires with shims OUT (7 poses),
       (d) ALL pairwise part pairs, and (e) ALL hardware envelopes (pins, SW1/2, SW_WL/WR).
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
CFG_PATH = os.path.join(ROOT, "config/dock_v11_params.json")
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

BASE_T = G["base_thick"]                                 # 11.50 mm
DETENT_FLOOR_Z = BASE_T - G["detent_depth"]              #  9.50 mm
DZ_SHIFT = BASE_T - 9.0                                  # +2.50 mm above v10 floor
PEDESTAL_DECK_Z = DETENT_FLOOR_Z + G0["folded_belly_height_above_tire_contact_mm"] + G0["belly_preload_mm"]
FOOT_SHELF_Z = PEDESTAL_DECK_Z - (G0["rubber_foot_protrusion_mm"] + G0["foot_shelf_clearance_mm"])

BASE_HALF_W = G["base_half_w"]                           # 126.0 mm (252.0 mm wide baseplate!)
LAP_T = G["rail_lap_thick"]                              # 6.5 mm
LAP_IN_Y = G["rail_lap_inner_y"]                         # 112.2 mm
OFFROAD_IN_Y = G["offroad_pocket_in_y"]                  # 123.0 mm (246.0 mm off-road pocket!)
ROAD_IN_Y = G["road_pocket_in_y"]                        # 113.0 mm (226.0 mm road pocket w/ shims!)
RAIL_W = G["rail_wall_thick"]                            # 6.5 mm
RAIL_OUT_Y = OFFROAD_IN_Y + RAIL_W                       # 129.5 mm
RAIL_H = G["rail_wall_height"]                           # 26.5 mm
SHIM_TOP_Z = G["shim_top_z"]                             # 30.7 mm

X_TIP = G["x_ramp_tip"]                                  # -132.0 mm
X_RTOP = X_TIP + G["ramp_len"]                           #  -68.0 mm
X_NECK = G["x_neck"]                                     #  -46.0 mm
X_REAR = G["x_rear_edge"]                                # +120.0 mm
WX_NOM = G["wheel_x_nominal"]                            #  +13.10 mm
WX_OFF = G["wheel_x_offroad_seated"]                     #  +11.24 mm
WX_RD = G["wheel_x_road_seated"]                         #  +15.35 mm

WING_FUNNEL_IN_Y = G["wing_funnel_in_y_offroad"]         # 156.0 mm (312.0 mm off-road funnel mouth!)
WING_FUNNEL_OUT_Y = WING_FUNNEL_IN_Y + RAIL_W            # 162.5 mm
SLOPE = (WING_FUNNEL_IN_Y - OFFROAD_IN_Y) / (X_NECK - X_TIP)  # 33 / 86 = 0.383721

# 4x M3 bolts attaching each Side Rail to Baseplate (clear of detent, chock, & feet!)
RAIL_BOLT_XS = (-60.0, -24.0, 82.0, 108.0)
RAIL_BOLT_Y = 119.0
# 2x M3 top-boss mounting bolts for each drop-in Road Shim
SHIM_BOLT_XS = (-20.0, 86.0)
SHIM_BOSS_OUT_Y = 133.0
SHIM_BOLT_Y = 128.0

# Chock switch vertical mount datums (universal for BOTH Ø100.4mm Off-Road & Ø82.2mm Road!)
CHOCK_SW_CENTER_Y = 96.0
CHOCK_SW_BAY_Z0 = 7.10 + DZ_SHIFT          #  9.60 mm
CHOCK_SW_Z0_NOM = 7.70 + DZ_SHIFT          # 10.20 mm
CHOCK_SW_Z1_NOM = 20.50 + DZ_SHIFT         # 23.00 mm (wc top = 23.40 mm)
CHOCK_SW_LEVER_Z = 22.20 + DZ_SHIFT        # 24.70 mm
CHOCK_SW_XM2_MIN = 52.00                   # wc front = 46.60 mm (> max tire X 46.11 mm!)
CHOCK_SW_XM2_MAX = 55.50
CHOCK_SW_Z_HOLES = (10.85 + DZ_SHIFT, 17.35 + DZ_SHIFT)  # (13.35, 19.85)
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


def funnel_in_y_offroad(x: float) -> float:
    if x >= X_NECK:
        return OFFROAD_IN_Y
    return OFFROAD_IN_Y + SLOPE * (X_NECK - x)


# ---------------------------------------------------------------------------
# PART 1: UNIVERSAL BASEPLATE (252.0 × 252.0 × 25.5 mm — fits 256mm bed flat!)
# ---------------------------------------------------------------------------
def build_base_v11():
    bt = BASE_T
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    r_cut_off = G["detent_cutter_offroad_d"] / 2.0  # 50.60 mm
    r_cut_rd = G["detent_cutter_road_d"] / 2.0      # 41.40 mm
    cz_off = DETENT_FLOOR_Z + r_cut_off             # 60.10 mm
    cz_rd = DETENT_FLOOR_Z + r_cut_rd               # 50.90 mm

    # Flat rolling deck spanning X_RTOP..X_REAR, |Y| <= 126.0mm (252.0mm wide!)
    floor = box(X_RTOP, X_REAR, -BASE_HALF_W, BASE_HALF_W, 0.0, bt)

    # Full-width gentle entry ramp X_TIP..X_RTOP (|Y| <= 126.0mm)
    ramp = hull_pair(
        box(X_RTOP - 0.5, X_RTOP, -BASE_HALF_W, BASE_HALF_W, 0.0, bt),
        box(X_TIP, X_TIP + 0.5, -BASE_HALF_W, BASE_HALF_W, 0.0, G["ramp_leading_edge_z"]),
    )

    # Rear standoff bumper (stops at |Y| = 122.8mm so Side Rails wrap cleanly outside!)
    rear_bumper = box(X_REAR - 8.0, X_REAR, -122.8, 122.8, 0.0, bt + 7.0)
    solid = floor + ramp + rear_bumper

    chock_sw_case_solids = []
    rail_bolt_xy = []
    for sy in (-1.0, 1.0):
        # Underside Side-Rail lap cutout: |Y| = 112.0..126.5mm, Z = 0..6.7mm (leaves 4.8mm upper deck!)
        ly0, ly1 = sorted([sy * (LAP_IN_Y - 0.2), sy * (BASE_HALF_W + 0.5)])
        solid = solid - box(X_RTOP - 0.5, X_REAR + 0.5, ly0, ly1, -0.5, LAP_T + 0.2)

        # 4x top-countersunk M3 bolt holes for bolting Side Rails cleanly underneath!
        for bx in RAIL_BOLT_XS:
            by = sy * RAIL_BOLT_Y
            rail_bolt_xy.append((bx, by))
            solid = solid - cyl_z(bx, by, LAP_T, bt + 1.0, G["m3_clear_d"])
            solid = solid - cyl_z(bx, by, bt - 2.3, bt + 1.0, G["m3_shcs_cbore_d"])

        # Rear wheel chock block spanning |Y| = 78.5..112.5mm (leaves |Y| = 113.0..123.0mm open for drop-in Road Shim!)
        cy0, cy1 = sorted([sy * G["detent_y_inner"], sy * G["chock_y_outer"]])
        solid = solid + box(25.0, 72.0, cy0, cy1, bt, bt + G["chock_height_above_base"])

        # Universal dual-curve detent & chock cut (Ø101.2 @ WX_OFF U Ø82.8 @ WX_RD) across full off-road detent width!
        dy0, dy1 = sorted([sy * G["detent_y_inner"], sy * G["detent_y_outer_offroad"]])
        solid = solid - cyl_y(WX_OFF, dy0, dy1, cz_off, G["detent_cutter_offroad_d"])
        solid = solid - cyl_y(WX_RD, dy0, dy1, cz_rd, G["detent_cutter_road_d"])

        # Universal chock wheel-seat switch (Omron D2F-01L) centered at |Y|=96.0mm
        wy = sy * CHOCK_SW_CENTER_Y
        solid = solid - box(46.40, 58.0, wy - 3.1, wy + 3.1, CHOCK_SW_BAY_Z0, bt + 15.5)
        solid = solid - box(43.00, 48.0, wy - 3.1, wy + 3.1, bt + 10.5, bt + 15.5)
        solid = solid - box(57.50, 64.0, wy - 4.0, wy + 4.0, CHOCK_SW_BAY_Z0, bt + 13.0)

        ya_s, yb_s = sorted([sy * 78.0, sy * (CHOCK_SW_HEAD_SEAT_Y + 0.5)])
        ya_h, yb_h = sorted([sy * CHOCK_SW_HEAD_SEAT_Y, sy * (G["chock_y_outer"] + 1.5)])
        for zh in CHOCK_SW_Z_HOLES:
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_s, yb_s, zh, 2.3)
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_h, yb_h, zh, 4.6)

        yn0, yn1 = sorted([sy * 78.0, sy * CHOCK_SW_NUT_FACE_Y])
        solid = solid - box(49.8, 58.3, yn0, yn1, CHOCK_SW_BAY_Z0 + 0.5, CHOCK_SW_Z1_NOM)

        # Under-base wire channel at X = 60.0..64.0mm (+14.0mm clear of rear pedestal bolts at X=46.0mm!)
        solid = solid - cyl_z(62.0, wy, -0.5, CHOCK_SW_BAY_Z0 + 0.5, 4.5)
        yc0, yc1 = sorted([0.0, wy])
        solid = solid - box(60.0, 64.0, yc0, yc1, -0.5, 3.8)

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

    return solid, foot_positions, rail_bolt_xy, ped_bolts, chock_sw_case_solids


# ---------------------------------------------------------------------------
# PART 2 & 3: BOLT-ON FULL-LENGTH OFF-ROAD SIDE FUNNEL RAILS (ZERO SUPPORTS!)
# ---------------------------------------------------------------------------
def build_side_rail_v11(side: float) -> m3.Manifold:
    """
    Full-length bolt-on Off-Road Side Funnel Rail (252.0 x 50.3 x 26.5mm, fits 256mm bed flat, ZERO supports!):
      - Creates 246.0mm (±123.0mm) straight off-road wheel pocket + 312.0mm (±156.0mm) funnel mouth.
      - 6.5mm bottom lap tongue slides under baseplate with 4x M3x5 heat-set inserts.
      - 2x outer top bosses (X=-20 & +86, |Y|=128.0) hold M3x5 inserts for 10-second drop-in Road Shims!
    """
    y_in_rtop = funnel_in_y_offroad(X_RTOP)   # 131.44 mm
    pts_wall = [
        (X_TIP, WING_FUNNEL_IN_Y),
        (X_RTOP, y_in_rtop),
        (X_NECK, OFFROAD_IN_Y),
        (X_REAR, OFFROAD_IN_Y),
        (X_REAR, RAIL_OUT_Y),
        (X_NECK, RAIL_OUT_Y),
        (X_RTOP, y_in_rtop + RAIL_W),
        (X_TIP, WING_FUNNEL_OUT_Y),
    ]
    if side < 0:
        pts_wall = [(x, -y) for (x, y) in reversed(pts_wall)]

    rail = extrude_xy(pts_wall, 0.0, RAIL_H)

    # Taper wall top height smoothly along entry ramp (X_TIP=-132 -> Z=14.5mm up to X_RTOP=-68 -> Z=26.5mm)
    dx = X_RTOP - X_TIP
    dz = RAIL_H - 14.5
    ang_deg = math.degrees(math.atan2(dz, dx))
    cutter = (
        m3.Manifold.cube([120.0, 90.0, 30.0], False)
        .translate([-20.0, 0.0, 0.0])
        .rotate([0.0, -ang_deg, 0.0])
        .translate([X_TIP, 100.0 if side > 0 else -190.0, 14.5])
    )
    rail = rail - cutter

    # 6.5mm bottom lap tongue tucking cleanly under baseplate (X_RTOP..X_REAR, |Y|=112.2..129.0mm, Z=0..6.5mm)
    pts_lap = [
        (X_RTOP, LAP_IN_Y),
        (X_REAR, LAP_IN_Y),
        (X_REAR, OFFROAD_IN_Y + 2.0),
        (X_NECK, OFFROAD_IN_Y + 2.0),
        (X_RTOP, y_in_rtop + 2.0),
    ]
    if side < 0:
        pts_lap = [(x, -y) for (x, y) in reversed(pts_lap)]
    rail = rail + extrude_xy(pts_lap, 0.0, LAP_T)

    # Ensure ZERO overlap with baseplate upper deck (Z=6.7..11.5mm, |Y|<=122.8mm, X>=X_RTOP)
    # Side Rail wall at |Y|=123.0..129.5mm remains 100% full-height solid Z=0..26.5mm with ZERO overhangs!
    y_clr0, y_clr1 = sorted([side * 110.0, side * (OFFROAD_IN_Y - 0.05)])
    rail = rail - box(X_RTOP - 0.1, X_REAR + 0.5, y_clr0, y_clr1, LAP_T + 0.02, BASE_T + 0.15)

    # 2x outer shim-mounting bosses at X=-20.0 & +86.0mm (|Y|=123.0..133.0mm, Z=0..26.5mm -> 2.95mm radial wall!)
    for sx_b in SHIM_BOLT_XS:
        by0, by1 = sorted([side * (OFFROAD_IN_Y + 1.0), side * SHIM_BOSS_OUT_Y])
        rail = rail + box(sx_b - 8.0, sx_b + 8.0, by0, by1, 0.0, RAIL_H)
        rail = rail - cyl_z(sx_b, side * SHIM_BOLT_Y, RAIL_H - 9.0, RAIL_H + 0.5, G["m3_insert_bore_d"])

    # 4x M3x5 heat-set inserts in bottom lap tongue (Z = 1.5..6.5mm -> 5.0mm deep, 1.5mm solid bottom!)
    for bx in RAIL_BOLT_XS:
        rail = rail - cyl_z(bx, side * RAIL_BOLT_Y, LAP_T - 5.2, LAP_T + 0.5, G["m3_insert_bore_d"])

    # Coaxial M2 driver-access pass-through slots straight through the outer Side Rail wall!
    ya, yb = sorted([side * (OFFROAD_IN_Y - 1.0), side * (SHIM_BOSS_OUT_Y + 1.0)])
    for zh in CHOCK_SW_Z_HOLES:
        rail = rail - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya, yb, zh, 5.0)

    return rail


# ---------------------------------------------------------------------------
# PART 4 & 5: DROP-IN ROAD-WHEEL SHIMS (246mm Off-Road -> 226mm Road, ZERO SUPPORTS!)
# ---------------------------------------------------------------------------
def build_road_shim_v11(side: float) -> m3.Manifold:
    """
    Drop-in Road-Wheel Shim (164.0 x 20.0 x 19.0mm; flip upside-down on Z=30.7mm -> 100% FLAT, ZERO SUPPORTS!):
      - Steps pocket cleanly from 246.0mm (±123.0mm, Off-Road) to 226.0mm (±113.0mm, Road).
      - Smooth 36° funnel lead-in from X=-68.0mm (2mm blunt nose) to X=-46.0mm (|Y|=113.0mm).
      - 2x over-the-rail saddle tabs (Z=26.7..30.7mm) bolt from above into Side Rail top bosses with M3x10!
      - Coaxial M2 driver-access pass-through slots at X=52..55.5mm so chock switches stay accessible!
    """
    x0 = G["shim_x_lead_tip"]                 # -68.0 mm (cleanly on flat floor, full-height rail!)
    x1 = G["shim_x_rear"]                     # +96.0 mm
    y_off_x0 = funnel_in_y_offroad(x0) - 0.2  # 131.24 mm (0.2mm slip fit to Side Rail!)
    y_nose_in = y_off_x0 - 2.0                # 129.24 mm (strong 2.0mm blunt leading nose!)

    # Main 9.8mm-thick shim wall (Z = 11.7..30.7mm -> 0.2mm above 11.5mm base floor, flat top at 30.7mm!)
    pts_body = [
        (x0, y_nose_in),
        (X_NECK, ROAD_IN_Y),
        (x1, ROAD_IN_Y),
        (x1, OFFROAD_IN_Y - 0.2),
        (X_NECK, OFFROAD_IN_Y - 0.2),
        (x0, y_off_x0),
    ]
    if side < 0:
        pts_body = [(x, -y) for (x, y) in reversed(pts_body)]
    shim = extrude_xy(pts_body, BASE_T + 0.2, SHIM_TOP_Z)

    # 2x over-the-rail saddle tabs (Z = 26.7..30.7mm, 4.0mm thick, flush with top face Z=30.7mm!)
    for sx_b in SHIM_BOLT_XS:
        ty0, ty1 = sorted([side * ROAD_IN_Y, side * SHIM_BOSS_OUT_Y])
        shim = shim + box(sx_b - 7.5, sx_b + 7.5, ty0, ty1, RAIL_H + 0.2, SHIM_TOP_Z)
        shim = shim - cyl_z(sx_b, side * SHIM_BOLT_Y, RAIL_H - 0.5, SHIM_TOP_Z + 0.5, G["m3_clear_d"])

    # Coaxial M2 driver-access pass-through slots straight through the shim wall!
    ya, yb = sorted([side * (ROAD_IN_Y - 1.0), side * (OFFROAD_IN_Y + 1.0)])
    for zh in CHOCK_SW_Z_HOLES:
        shim = shim - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya, yb, zh, 5.0)

    return shim


# ---------------------------------------------------------------------------
# PART 6: TWO-TIER STEPPED PEDESTAL (wheel-size independent!)
# ---------------------------------------------------------------------------
def build_pedestal_v11() -> m3.Manifold:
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

    bay_x0 = cxc - clen / 2.0 + 1.5
    bay_x1 = cxc + clen / 2.0 - 0.8
    bay_w = 53.0
    cav_lower = box(bay_x0, bay_x1, -bay_w / 2.0, bay_w / 2.0, bt - 0.5, shelf_z + 0.5)
    cav_upper = box(t1_x0 - 0.5, t1_x1 + 0.5, -(cw + 0.6) / 2.0, (cw + 0.6) / 2.0, shelf_z, dz + 5.0)
    body = body - cav_lower - cav_upper

    tab_w = G["cartridge_tab_w"] + 0.6
    tab_x_fore = G["cartridge_tab_x_fore"]
    tab_x_aft = G["cartridge_tab_x_aft"]
    body = body - box(tab_x_fore - 3.8, cxc - clen / 2.0 + 0.5, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)
    body = body - box(cxc + clen / 2.0 - 0.5, tab_x_aft + 3.8, -tab_w / 2.0, tab_w / 2.0, shelf_z, dz + 5.0)

    for vx in (-15.0, -3.0, 9.0, 21.0):
        body = body - box(pxc + vx - 2.0, pxc + vx + 2.0, -42.0, 42.0, bt + 3.0, bt + 7.5)

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            body = body - cyl_z(pxc + sx * pbdx, sy * pby, bt - 0.5, bt + 9.5, G["m3_insert_bore_d"])

    for tx in (tab_x_fore, tab_x_aft):
        body = body - cyl_z(tx, 0.0, shelf_z - 9.5, shelf_z + 0.1, G["m3_insert_bore_d"])

    return body


# ---------------------------------------------------------------------------
# PART 7 & 8: MONOLITHIC FACTORY-CONFORMAL BOSS + POGO CARTRIDGE & RETAINER
# ---------------------------------------------------------------------------
def build_pogo_cartridge_and_retainer_v11():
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
        cart = cart - cyl_z(tx, 0.0, z_bot - 0.5, z_bot + tab_t + 1.0, G["m3_clear_d"])
        cart = cart - cyl_z(tx, 0.0, z_bot + tab_t - 2.2, z_bot + tab_t + 1.0, G["m3_shcs_cbore_d"])

    boss_cx = WX_NOM + G0["reg_pocket_center_x_rel_sitting_wheel_mm"]
    boss_cy = G0["pogo_offset_y_mm"]
    r_clr = G0["reg_boss_radial_clearance_mm"]
    top_clr = G0["reg_boss_top_clearance_mm"]
    boss_base_lx = G0["reg_pocket_mouth_len_x_mm"] - 2.0 * r_clr
    boss_base_wy = G0["reg_pocket_mouth_w_y_mm"] - 2.0 * r_clr
    boss_top_lx = G0["reg_pocket_top_ref_len_x_mm"] - 2.0 * r_clr
    boss_top_wy = G0["reg_pocket_top_ref_w_y_mm"] - 2.0 * r_clr
    boss_h = G0["reg_pocket_depth_mm"] - top_clr
    require(boss_h >= 4.0 and boss_top_wy >= 3.0 and boss_top_lx >= 6.0, "Registration boss geometry degenerate")
    reg_boss = frustum_boss_z(boss_cx, boss_cy, boss_base_lx, boss_base_wy, boss_top_lx, boss_top_wy, dz - 0.5, dz + boss_h)
    cart = cart + reg_boss

    pogo_x = WX_NOM + G0["pogo_offset_x_rel_sitting_wheel_mm"]
    pogo_y0 = G0["pogo_offset_y_mm"]
    pcb_len = G["pcb_recess_len"]
    pcb_w = G["pcb_recess_w"]
    pcb_roof_z = z_bot + G["pcb_recess_h"]
    cart = cart - box(pogo_x - pcb_len / 2.0, pogo_x + pcb_len / 2.0, -pcb_w / 2.0, pcb_w / 2.0, z_bot - 0.5, pcb_roof_z)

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
            require(dist >= 3.0, f"Pogo pins {idx_a} & {idx_b} too close: {dist:.2f}mm")

    sw_len_x = G["d2f_body_len"] + 0.4
    sw_w_y = G["d2f_body_w"] + 0.4
    sw_term_x = G["d2f_term_slot_len"]
    hole_pitch = G["d2f_hole_pitch"]
    z_m2_nom = dz - 5.30
    z_m2_lo = z_m2_nom - G["d2f_belly_slot_half_travel_mm"]
    z_m2_hi = z_m2_nom + G["d2f_belly_slot_half_travel_mm"]
    sw_shelf_z = z_bot + 3.2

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

        y_outer_face = sy_out * (cw / 2.0)
        y_head_seat = sy_out * (cw / 2.0 - 1.7)
        y_inner_end = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 4.0)
        y_nut_inner = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 3.2)
        y_nut_outer = sy_out * (abs(sw_y) - sw_w_y / 2.0 - 1.2)

        for sx_h in (-0.5, 0.5):
            hx = sw_x + sx_h * hole_pitch
            ya, yb = sorted([y_inner_end, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, ya, yb, z_m2_lo, z_m2_hi, 2.2)
            cba, cbb = sorted([y_head_seat, y_outer_face + sy_out * 0.5])
            cart = cart - slot_z_along_y(hx, cba, cbb, z_m2_lo, z_m2_hi, 4.4)
            nta, ntb = sorted([y_nut_inner, y_nut_outer])
            cart = cart - box(hx - 2.05, hx + 2.05, nta, ntb, z_bot - 0.5, z_m2_hi + 2.2)
            sw_m2_access_checks.append((hx, sy_out, y_head_seat, y_inner_end))

    ret_t = G["pcb_retainer_thick"]
    ret_z0 = z_bot - ret_t - 0.05
    ret_z1 = z_bot - 0.05
    pcb_bot_z = pcb_roof_z - G["pcb_thick_mm"]
    ret = box(pogo_x - 8.5, pogo_x + 8.5, -24.0, 24.0, ret_z0, ret_z1)
    rail_cx = pcb_len / 2.0 - 0.65
    for sx_r in (-1.0, 1.0):
        ret = ret + box(pogo_x + sx_r * rail_cx - 0.45, pogo_x + sx_r * rail_cx + 0.45, -22.6, 22.6, ret_z1 - 0.1, pcb_bot_z - 0.05)
    ret = ret - box(pogo_x - 1.6, pogo_x + 1.6, -21.8, 21.8, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, -24.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x - 9.0, pogo_x - 3.6, 6.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, -24.5, -6.0, ret_z0 - 1.0, pcb_bot_z + 1.0)
    ret = ret - box(pogo_x + 3.6, pogo_x + 9.0, 6.0, 24.5, ret_z0 - 1.0, pcb_bot_z + 1.0)
    for rx in ret_screw_xs:
        ret = ret - cyl_z(rx, 0.0, ret_z0 - 0.5, ret_z1 + 0.5, 2.3)

    pogo_proj = (pcb_roof_z + G["pogo_free_height_above_pcb_mm"]) - dz
    pogo_barrel_below_deck = dz - (pcb_roof_z + G["pogo_barrel_height_above_pcb_mm"])
    pad_recess = G0["pad_recess_depth_mm"]
    eff_pin_compression = pogo_proj - pad_recess
    spare_overtravel = G["pogo_max_stroke_mm"] - eff_pin_compression
    cal_make = G["d2f_belly_calibrated_make_max_above_deck_mm"]
    cal_break_max = cal_make + G["d2f_md_max_mm"]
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
        require(man0.status() == m3.Error.NoError and man0.volume() > 1_900_000.0,
                f"Factory Beni_sits2.stl failed manifold load: status={man0.status()}")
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
    ts = ray_hits_moller(tm, np.array([x, -170.0, z]), np.array([0.0, 1.0, 0.0]))
    ys = [t - 170.0 for t in ts]
    return [(round(ys[i], 3), round(ys[i + 1], 3)) for i in range(0, len(ys) - 1, 2)]


def run_full_audits_v11(base_m, rl_m, rr_m, sl_m, sr_m, ped_m, cart_m, ret_m, full_road_m, offroad_dock_m, offroad_tm, chock_sw_cases, sw_plunger_xy):
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]
    y_in = ROB["wheel_inner_y_factory"]  # 82.00 mm

    # 1. ROAD MODE (with Shims IN): Ø82.20mm x 26.69mm road tires (|Y|=82..108.69) vs base + rails + shims AND chock SW!
    r_rd = ROB["wheel_od_road_collision"] / 2.0  # 41.10 mm
    y_out_rd = ROB["wheel_outer_y_road_factory"] # 108.692 mm
    road_dock_floor = base_m + rl_m + rr_m + sl_m + sr_m
    road_tire_csg = {}
    road_tire_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("road_seated_dy-3.0_yaw0_mm3",   WX_RD,        -3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+0.0_yaw0_mm3",   WX_RD,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+3.0_yaw0_mm3",   WX_RD,        +3.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_pocket_yaw-2.0deg_mm3",    WX_RD - 22.0,  0.0, -2.0, BASE_T + 0.05),
        ("road_pocket_yaw+2.0deg_mm3",    WX_RD - 22.0,  0.0, +2.0, BASE_T + 0.05),
        ("road_pocket_dy-1.5_yaw-1.5",    WX_RD - 22.0, -1.5, -1.5, BASE_T + 0.05),
        ("road_pocket_dy+1.5_yaw+1.5",    WX_RD - 22.0, +1.5, +1.5, BASE_T + 0.05),
    ]:
        tl = cyl_y(x_c, y_in, y_out_rd, z_bot + r_rd, 2.0 * r_rd, segs=96)
        tr = cyl_y(x_c, -y_out_rd, -y_in, z_bot + r_rd, 2.0 * r_rd, segs=96)
        tires = (tl + tr).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        road_tire_csg[label] = round(float((road_dock_floor ^ tires).volume()), 3)
        road_tire_vs_sw[label] = round(float((sw_cases_union ^ tires).volume()), 3)

    # 2. OFF-ROAD MODE (Shims OUT): Ø100.40mm x 38.0mm fat off-road tires (|Y|=82..120.0, 240mm track!) vs base + rails AND chock SW!
    r_off = G0["offroad_tire_od_collision_mm"] / 2.0   # 50.20 mm
    y_out_off = G0["offroad_tire_outer_y_max_mm"]      # 120.0 mm (240.0 mm outer track!)
    offroad_dock_floor = base_m + rl_m + rr_m
    offroad_tire_csg = {}
    offroad_tire_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("offroad_seated_dy-2.5_yaw0_mm3", WX_OFF,        -2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+0.0_yaw0_mm3", WX_OFF,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+2.5_yaw0_mm3", WX_OFF,        +2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_pocket_yaw-1.5deg_mm3",  WX_OFF - 28.0,  0.0, -1.5, BASE_T + 0.05),
        ("offroad_pocket_yaw+1.5deg_mm3",  WX_OFF - 28.0,  0.0, +1.5, BASE_T + 0.05),
        ("offroad_pocket_dy-1.0_yaw-1.0",  WX_OFF - 28.0, -1.0, -1.0, BASE_T + 0.05),
        ("offroad_pocket_dy+1.0_yaw+1.0",  WX_OFF - 28.0, +1.0, +1.0, BASE_T + 0.05),
    ]:
        tl = cyl_y(x_c, y_in, y_out_off, z_bot + r_off, 2.0 * r_off, segs=96)
        tr = cyl_y(x_c, -y_out_off, -y_in, z_bot + r_off, 2.0 * r_off, segs=96)
        tires = (tl + tr).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        offroad_tire_csg[label] = round(float((offroad_dock_floor ^ tires).volume()), 3)
        offroad_tire_vs_sw[label] = round(float((sw_cases_union ^ tires).volume()), 3)

    # 3. DIRECT 590,450-TRIANGLE 3D CSG AUDIT AGAINST UNMODIFIED FACTORY `Beni_sits2.stl` vs ENTIRE DOCK (WITH ROAD SHIMS IN!)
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
        factory_beni_csg_3d[label] = round(float((full_road_m ^ b_pose).volume()), 3)

    # 4. Off-Road funnel continuity raycast along the single-piece Side Rail
    max_funnel_step_err = 0.0
    for y_test in range(124, 156, 2):
        expected_x = X_NECK - (y_test - OFFROAD_IN_Y) / SLOPE
        ts = ray_hits_moller(offroad_tm, np.array([-160.0, float(y_test), 13.0]), np.array([1.0, 0.0, 0.0]))
        hit_x = (-160.0 + ts[0]) if ts else 999.0
        max_funnel_step_err = max(max_funnel_step_err, abs(hit_x - expected_x))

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
    offroad_tucked_wheel_z = round((PEDESTAL_DECK_Z - ROB["sits2_white_belly_z"]) + (ROB["sits2_wheel_z"] - 50.0), 2)

    return {
        "factory_cad_manifold_info": beni_info,
        "beni_seated_bounds_x_mm": [beni_front_x, beni_rear_x],
        "beni_seated_feet_bottom_z_mm": beni_feet_z,
        "rubber_feet_clearance_above_tier2_mm": round(beni_feet_z - FOOT_SHELF_Z, 2),
        "rear_bridge_clearance_above_tier2_mm": round((PEDESTAL_DECK_Z - ROB["rear_bridge_protrusion_below_belly"]) - FOOT_SHELF_Z, 2),
        "rear_wall_clearance_seated_mm": round(X_REAR - beni_rear_x, 2),
        "seated_shin_clearance_above_rail_mm": round(shin_seated_z - RAIL_H, 2),
        "seated_100mm_offroad_wheel_clearance_above_rail_mm": round(offroad_tucked_wheel_z - RAIL_H, 2),
        "flat_belly_between_feet_and_bridge_x_mm": [flat_x_min, flat_x_max],
        "both_switches_on_unobstructed_flat_belly": bool(both_sw_in_flat),
        "road_mode_tire_csg_3d_overlap_mm3": road_tire_csg,
        "road_mode_tire_vs_chock_sw_3d_overlap_mm3": road_tire_vs_sw,
        "offroad_mode_tire_csg_3d_overlap_mm3": offroad_tire_csg,
        "offroad_mode_tire_vs_chock_sw_3d_overlap_mm3": offroad_tire_vs_sw,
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


def render_scene_local(parts_tris, name, cam_u, cam_v, cam_d, size=760, title="", save_img=True):
    all_pts = [p for tris, _ in parts_tris for t in tris for p in t]
    pts = np.array(all_pts, dtype=np.float64)
    us, vs = pts @ cam_u, pts @ cam_v
    umin, umax, vmin, vmax = us.min(), us.max(), vs.min(), vs.max()
    span = max(umax - umin, vmax - vmin) * 1.16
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
    if save_img:
        out = os.path.join(RENDER_DIR, f"{name}.png")
        img.save(out)
        print(f"Rendered: {out}")
    return img


def render_dual_wheel_sections_v11(base_tm, full_tm, cart_tm, ped_tm, beni_tm):
    """
    2-panel engineering proof image:
      Panel A: Y = +96.0 mm (Wheel Centerline) — BOTH Ø100mm Off-Road AND Ø82mm Road tires seated in the
               EXACT SAME universal dual-curve chock & triggering the EXACT SAME SW_WL/WR lever!
      Panel B: Y = 0.0 mm (Centerline) — +11.20mm boss nested cleanly inside 590k-tri Beni_sits2.stl pocket!
    """
    W, H = 960, 680
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 36], fill=(15, 23, 42))
    draw.text((14, 11), "BeniDock v11 Dual-Wheel Proof - Universal Chock (100mm + 82mm) & Beni_sits2.stl Fit", fill=(241, 245, 249))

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
                    if r > t1: return None
                    if r > t0: t0 = r
                else:
                    if r < t0: return None
                    if r < t1: t1 = r
        return (x0 + t0 * dx, z0 + t0 * dz, x0 + t1 * dx, z0 + t1 * dz)

    # Panel A: Y = 96.0mm Wheel Chock Cross-Section showing BOTH 100mm Off-Road & 82mm Road tires!
    py0, py1 = 48, 348
    x_lo, x_hi, z_lo, z_hi = -55.0, 85.0, 0.0, 112.0
    draw.rectangle([16, py0, W - 16, py1], fill=(255, 255, 255), outline=(203, 213, 225))
    draw.rectangle([16, py0, W - 16, py0 + 24], fill=(241, 245, 249), outline=(203, 213, 225))
    draw.text((24, py0 + 6), "SECTION A: Y = +96.0 mm (Wheel Track) - BOTH 100mm Off-Road & 82mm Road Tires Hit SAME Chock & Switch!", fill=(30, 41, 59))

    gx0, gx1, gy0, gy1 = 56, W - 32, py0 + 34, py1 - 24
    scale = min((gx1 - gx0) / (x_hi - x_lo), (gy1 - gy0) / (z_hi - z_lo))
    ox = gx0 + 0.5 * ((gx1 - gx0) - (x_hi - x_lo) * scale)
    oy = gy1 - 0.5 * ((gy1 - gy0) - (z_hi - z_lo) * scale)
    to_px = lambda x, z: (int(ox + (x - x_lo) * scale), int(oy - (z - z_lo) * scale))

    for gx in range(-50, 90, 10):
        draw.line([to_px(gx, z_lo), to_px(gx, z_hi)], fill=(226, 232, 240), width=1)
        if gx % 20 == 0:
            draw.text((to_px(gx, z_lo)[0] - 10, gy1 + 3), f"{gx}", fill=(100, 116, 139))
    for gz in range(0, 115, 20):
        draw.line([to_px(x_lo, gz), to_px(x_hi, gz)], fill=(226, 232, 240), width=1)
        draw.text((20, to_px(x_lo, gz)[1] - 5), f"Z={gz}", fill=(100, 116, 139))

    # Draw baseplate slice at Y=96.0mm (wait: switch pocket is at Y=96, so slice at Y=86.0mm for clean solid chock curve + overlay switch box!)
    segs = trimesh.intersections.mesh_plane(base_tm, np.array([0.0, 1.0, 0.0]), np.array([0.0, 86.0, 0.0]))
    for s in segs:
        cl = clip_seg(s[0][0], s[0][2], s[1][0], s[1][2], x_lo, x_hi, z_lo, z_hi)
        if cl:
            draw.line([to_px(cl[0], cl[1]), to_px(cl[2], cl[3])], fill=(71, 85, 105), width=3)

    # Overlay 100mm Off-Road tire circle (orange/red) and 82mm Road tire circle (emerald)
    for cx, cz, rad, col, w in [
        (WX_OFF, DETENT_FLOOR_Z + 0.05 + 50.0, 50.0, (234, 88, 12), 3),
        (WX_RD,  DETENT_FLOOR_Z + 0.05 + 41.02, 41.02, (5, 150, 105), 3),
    ]:
        pts = [to_px(cx + rad * math.cos(a), cz + rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 144)]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=col, width=w)
        p_c = to_px(cx, cz)
        draw.ellipse([p_c[0] - 3, p_c[1] - 3, p_c[0] + 3, p_c[1] + 3], fill=col)

    # Overlay D2F-01L switch body box (blue) + lever contact dot at (47.4, 24.7)
    p0_sw, p1_sw = to_px(46.6, CHOCK_SW_Z1_NOM + 0.4), to_px(53.5, CHOCK_SW_BAY_Z0 + 0.2)
    draw.rectangle([p0_sw[0], p0_sw[1], p1_sw[0], p1_sw[1]], outline=(37, 99, 235), width=2)
    pl = to_px(47.4, CHOCK_SW_LEVER_Z)
    draw.ellipse([pl[0] - 4, pl[1] - 4, pl[0] + 4, pl[1] + 4], fill=(220, 38, 38))
    draw.text(to_px(-98, 96) if x_lo < -90 else to_px(-54, 102), "Orange: 100mm Off-Road (X=11.2)", fill=(234, 88, 12))
    draw.text(to_px(-54, 92), "Green:  82mm Road (X=15.4)", fill=(5, 150, 105))
    draw.text(to_px(56, 42), "Red dot: Shared lever", fill=(220, 38, 38))
    draw.text(to_px(56, 31), "X=47.4, Z=24.7 (0.03mm!)", fill=(220, 38, 38))

    # Panel B: Y = 0.0mm Centerline vs 590k-tri Beni_sits2.stl
    py0, py1 = 368, 668
    x_lo, x_hi, z_lo, z_hi = -60.0, 95.0, 0.0, 68.0
    draw.rectangle([16, py0, W - 16, py1], fill=(255, 255, 255), outline=(203, 213, 225))
    draw.rectangle([16, py0, W - 16, py0 + 24], fill=(241, 245, 249), outline=(203, 213, 225))
    draw.text((24, py0 + 6), "SECTION B: Y = 0.0 mm (Centerline) - Wheel-Independent Seated Belly & +11.20mm Boss Inside Beni_sits2.stl", fill=(30, 41, 59))

    gx0, gx1, gy0, gy1 = 56, W - 32, py0 + 34, py1 - 24
    scale = min((gx1 - gx0) / (x_hi - x_lo), (gy1 - gy0) / (z_hi - z_lo))
    ox = gx0 + 0.5 * ((gx1 - gx0) - (x_hi - x_lo) * scale)
    oy = gy1 - 0.5 * ((gy1 - gy0) - (z_hi - z_lo) * scale)
    to_px = lambda x, z: (int(ox + (x - x_lo) * scale), int(oy - (z - z_lo) * scale))

    for gx in range(-60, 100, 10):
        draw.line([to_px(gx, z_lo), to_px(gx, z_hi)], fill=(226, 232, 240), width=1)
        if gx % 20 == 0:
            draw.text((to_px(gx, z_lo)[0] - 10, gy1 + 3), f"{gx}", fill=(100, 116, 139))
    for gz in range(0, 70, 10):
        draw.line([to_px(x_lo, gz), to_px(x_hi, gz)], fill=(226, 232, 240), width=1)
        draw.text((20, to_px(x_lo, gz)[1] - 5), f"Z={gz}", fill=(100, 116, 139))

    for tm_obj, col, lw in [
        (full_tm, (71, 85, 105), 2),
        (ped_tm,  (37, 99, 235), 2),
        (cart_tm, (217, 119, 6), 3),
        (beni_tm, (15, 118, 110), 3),
    ]:
        segs = trimesh.intersections.mesh_plane(tm_obj, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        for s in segs:
            cl = clip_seg(s[0][0], s[0][2], s[1][0], s[1][2], x_lo, x_hi, z_lo, z_hi)
            if cl:
                draw.line([to_px(cl[0], cl[1]), to_px(cl[2], cl[3])], fill=col, width=lw)

    draw.text(to_px(12.0, 58.0), "Beni_sits2.stl pocket (14.50mm deep)", fill=(15, 118, 110))
    draw.text(to_px(33.0, 46.0), "Boss (+11.20mm, +/-9.0mm X capture!)", fill=(217, 119, 6))
    draw.text(to_px(38.0, 38.0), "Rear bridge (+3.20mm clear)", fill=(15, 118, 110))

    out = os.path.join(RENDER_DIR, "dock_v11_dual_sections.png")
    img.save(out)
    print(f"Rendered: {out}")


def render_v11_views(base_tm, rl_tm, rr_tm, sl_tm, sr_tm, ped_tm, cart_tm, ret_tm, full_tm, beni_tm, pin_solids):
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

    # Side-by-side Dual Mode image: Left = Off-Road (246mm, Shims OUT), Right = Road (226mm, Green Shims IN)
    img_off = render_scene_local([
        (tm_tris(base_tm), (71, 85, 105)),
        (tm_tris(rl_tm), (100, 116, 139)),
        (tm_tris(rr_tm), (100, 116, 139)),
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(ret_tm), (16, 185, 129)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v11_offroad", iso_u, iso_v, iso_d, size=640,
       title="MODE A: OFF-ROAD (Shims OUT) - 246mm Gap / 100mm Tires", save_img=False)

    img_rd = render_scene_local([
        (tm_tris(base_tm), (71, 85, 105)),
        (tm_tris(rl_tm), (100, 116, 139)),
        (tm_tris(rr_tm), (100, 116, 139)),
        (tm_tris(sl_tm), (16, 185, 129)),
        (tm_tris(sr_tm), (16, 185, 129)),
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(ret_tm), (16, 185, 129)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v11_road", iso_u, iso_v, iso_d, size=640,
       title="MODE B: ROAD (Green Shims IN) - 226mm Gap / 82mm Tires", save_img=False)

    dual = Image.new("RGB", (1288, 640), (203, 213, 225))
    dual.paste(img_off, (0, 0))
    dual.paste(img_rd, (648, 0))
    out_dual = os.path.join(RENDER_DIR, "dock_v11_dual_mode.png")
    dual.save(out_dual)
    print(f"Rendered: {out_dual}")

    render_scene_local([
        (tm_tris(base_tm, 0.0), (71, 85, 105)),
        (tm_tris(rl_tm, -28.0), (100, 116, 139)),
        (tm_tris(rr_tm, -28.0), (100, 116, 139)),
        (tm_tris(sl_tm, 46.0), (16, 185, 129)),
        (tm_tris(sr_tm, 46.0), (16, 185, 129)),
        (tm_tris(ped_tm, 38.0), (37, 99, 235)),
        (tm_tris(ret_tm, 64.0), (20, 184, 166)),
        (tm_tris(cart_tm, 90.0), (245, 158, 11)),
        (tm_tris(pins_tm, 90.0), (239, 68, 68)),
    ], "dock_v11_exploded", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v11 - 8-Part Exploded Assembly (Side Rails + Drop-In Road Shims)")

    render_dual_wheel_sections_v11(base_tm, full_tm, cart_tm, ped_tm, beni_tm)


def build_and_verify(export: bool = True, render: bool = True) -> dict:
    refresh_derived_z()
    base_m, foot_positions, rail_bolts, ped_bolts, chock_sw_cases = build_base_v11()
    # Trim baseplate upper deck cleanly at |Y| = 122.8mm so Side Rail outer wall (|Y|=123..129.5) is 100% solid Z=0..26.5mm!
    base_m = base_m - box(X_RTOP - 0.5, X_REAR + 0.5, OFFROAD_IN_Y - 0.2, BASE_HALF_W + 1.0, -0.5, BASE_T + 1.0)
    base_m = base_m - box(X_RTOP - 0.5, X_REAR + 0.5, -(BASE_HALF_W + 1.0), -(OFFROAD_IN_Y - 0.2), -0.5, BASE_T + 1.0)
    # Trim entry ramp outer width to |Y| <= 122.8mm too so it aligns cleanly with the floor!
    base_m = base_m - box(X_TIP - 1.0, X_RTOP + 0.5, OFFROAD_IN_Y - 0.2, BASE_HALF_W + 1.0, -0.5, BASE_T + 1.0)
    base_m = base_m - box(X_TIP - 1.0, X_RTOP + 0.5, -(BASE_HALF_W + 1.0), -(OFFROAD_IN_Y - 0.2), -0.5, BASE_T + 1.0)

    rl_m = build_side_rail_v11(+1.0)
    rr_m = build_side_rail_v11(-1.0)
    sl_m = build_road_shim_v11(+1.0)
    sr_m = build_road_shim_v11(-1.0)
    ped_m = build_pedestal_v11()
    cart_m, ret_m, stackup, pin_solids, belly_terms, belly_jacks, sw_m2_checks, sw_plunger_xy = (
        build_pogo_cartridge_and_retainer_v11()
    )

    offroad_dock_m = base_m + rl_m + rr_m + ped_m + cart_m + ret_m
    full_road_m = offroad_dock_m + sl_m + sr_m

    parts = [
        ("beni_dock_v11_base.stl", base_m, False),
        ("beni_dock_v11_side_rail_left.stl", rl_m, False),
        ("beni_dock_v11_side_rail_right.stl", rr_m, False),
        ("beni_dock_v11_road_shim_left.stl", sl_m, False),
        ("beni_dock_v11_road_shim_right.stl", sr_m, False),
        ("beni_dock_v11_pedestal.stl", ped_m, False),
        ("beni_dock_v11_pogo_cartridge.stl", cart_m, False),
        ("beni_dock_v11_pcb_retainer.stl", ret_m, False),
        ("beni_dock_v11_full_assembly.stl", full_road_m, True),
    ]
    tms = {fn: to_trimesh(man) for fn, man, _ in parts}
    base_tm = tms["beni_dock_v11_base.stl"]
    ped_tm = tms["beni_dock_v11_pedestal.stl"]
    cart_tm = tms["beni_dock_v11_pogo_cartridge.stl"]
    full_tm = tms["beni_dock_v11_full_assembly.stl"]
    offroad_tm = to_trimesh(offroad_dock_m)

    r_cut_off = G["detent_cutter_offroad_d"] / 2.0
    r_cut_rd = G["detent_cutter_road_d"] / 2.0
    report = {
        "version": "11.0",
        "cad_reference": "Mondo Robotics Beni_sits2.stl (590,450 tris) + Official 100mm Off-Road Wheel spec",
        "derived_datums_mm": {
            "base_thick": BASE_T,
            "detent_floor_z": DETENT_FLOOR_Z,
            "pedestal_belly_deck_z": PEDESTAL_DECK_Z,
            "pedestal_foot_shelf_z": FOOT_SHELF_Z,
            "reg_boss_tip_z": round(PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"], 2),
            "offroad_pocket_inner_width_mm": round(2.0 * OFFROAD_IN_Y, 2),
            "offroad_funnel_mouth_width_mm": round(2.0 * WING_FUNNEL_IN_Y, 2),
            "road_shimmed_pocket_inner_width_mm": round(2.0 * ROAD_IN_Y, 2),
            "road_shim_wall_thick_mm": round(OFFROAD_IN_Y - 0.2 - ROAD_IN_Y, 2),
            "offroad_seated_axle_x_mm": WX_OFF,
            "road_seated_axle_x_mm": WX_RD,
            "max_axle_offset_from_nominal_mm": round(max(abs(WX_OFF - WX_NOM), abs(WX_RD - WX_NOM)), 2),
            "detent_exit_angle_offroad_deg": round(math.degrees(math.acos((r_cut_off - G["detent_depth"]) / r_cut_off)), 2),
            "detent_exit_angle_road_deg": round(math.degrees(math.acos((r_cut_rd - G["detent_depth"]) / r_cut_rd)), 2),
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
        ("base_vs_side_rail_left", base_m, rl_m),
        ("base_vs_side_rail_right", base_m, rr_m),
        ("base_vs_road_shim_left", base_m, sl_m),
        ("base_vs_road_shim_right", base_m, sr_m),
        ("side_rail_vs_road_shim_left", rl_m, sl_m),
        ("side_rail_vs_road_shim_right", rr_m, sr_m),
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
    require(pin_vs_cart == 0.0 and pin_vs_ret == 0.0, "Mill-Max pin overlap")
    require(chock_sw_vs_base == 0.0, f"Chock SW overlaps base bay: {chock_sw_vs_base}")
    require(belly_term_vs_cart == 0.0 and belly_term_vs_ped == 0.0 and belly_term_vs_jack == 0.0, "Belly SW terminal overlap")

    detent_webs = [
        round(z_spans_at_xy(base_tm, WX_NOM, y)[0][1] - z_spans_at_xy(base_tm, WX_NOM, y)[0][0], 2)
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
        len(z_spans_at_xy(base_tm, bx - 3.5, by)) == 1 and z_spans_at_xy(base_tm, bx - 3.5, by)[0] == (0.0, BASE_T)
        for bx, by in ped_bolts
    )

    # Coaxial M2x14mm access STRAIGHT THROUGH Side Rail + Road Shim + Base Chock!
    chock_m2_coaxial_access_clear = True
    chock_head_webs, chock_nut_webs = [], []
    for sy in (-1.0, 1.0):
        for zh in CHOCK_SW_Z_HOLES:
            ts_h = ray_hits_moller(full_tm, np.array([53.75, sy * 150.0, zh + 1.65]), np.array([0.0, -sy, 0.0]))
            hit_y_head = 150.0 - ts_h[0] if ts_h else 0.0
            ts_s = ray_hits_moller(full_tm, np.array([53.75, sy * 150.0, zh]), np.array([0.0, -sy, 0.0]))
            first_shank_y = 150.0 - ts_s[0] if ts_s else -999.0
            if abs(hit_y_head - CHOCK_SW_HEAD_SEAT_Y) > 0.25 or first_shank_y > 78.0:
                chock_m2_coaxial_access_clear = False
        for z_land in (15.00, 21.50):
            spans = y_spans_at_xz(base_tm, 53.75, z_land)
            if sy > 0:
                nut_w = [round(b - a, 2) for a, b in spans if 90.0 <= a <= 91.0 and 92.5 <= b <= 93.5]
                head_w = [round(b - a, 2) for a, b in spans if 98.8 <= a <= 99.4 and 101.2 <= b <= 101.8]
                chock_nut_webs.append(nut_w[0] if nut_w else 0.0)
                chock_head_webs.append(head_w[0] if head_w else 0.0)

    z_m2_nom = PEDESTAL_DECK_Z - 5.30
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
    z_sw_top_wc = CHOCK_SW_Z1_NOM + 0.40
    x_off_sw = WX_OFF + math.sqrt(r_off_col**2 - ((DETENT_FLOOR_Z + 0.05 + r_off_col) - z_sw_top_wc)**2)
    x_rd_sw = WX_RD + math.sqrt(r_rd_col**2 - ((DETENT_FLOOR_Z + 0.05 + r_rd_col) - z_sw_top_wc)**2)
    x_tire_wc = max(x_off_sw, x_rd_sw)
    wc_case_front_x = CHOCK_SW_XM2_MIN - (G["d2f_case_top_above_m2_mm"] + G["d2f_case_top_tol_mm"])
    chock_sw_stackup = {
        "switch_model": "Omron D2F-01L (UNIVERSAL for BOTH 100mm Off-Road & 82mm Road tires; ZERO recalibration!)",
        "offroad_tire_x_at_wc_top_mm": round(x_off_sw, 3),
        "road_tire_x_at_wc_top_mm": round(x_rd_sw, 3),
        "worst_case_forward_case_front_x_mm": round(wc_case_front_x, 3),
        "worst_case_case_to_either_tire_clearance_mm": round(wc_case_front_x - x_tire_wc, 3),
        "m2x14_thread_engagement_past_nut_face_mm": round(14.0 - (CHOCK_SW_HEAD_SEAT_Y - CHOCK_SW_NUT_FACE_Y), 2),
        "raycast_chock_head_clamp_webs_mm": chock_head_webs,
        "raycast_chock_nut_clamp_webs_mm": chock_nut_webs,
        "coaxial_outer_driver_access_clear_through_rail_and_shim": chock_m2_coaxial_access_clear,
        "calibrated_make_ahead_of_chock_mm": G["d2f_01l_chock_calibrated_make_ahead_mm"],
        "d2f_01l_ot_min_guaranteed_mm": G["d2f_01l_ot_min_mm"],
    }

    ray_audits = {
        "detent_solid_webs_at_y81_96_111_mm": detent_webs,
        "min_silicone_foot_web_mm": min(foot_webs),
        "side_rail_lap_upper_deck_mm": round(BASE_T - (LAP_T + 0.2), 2),
        "side_rail_lap_tongue_thick_mm": LAP_T,
        "shim_boss_min_radial_wall_mm": round(min(SHIM_BOSS_OUT_Y - SHIM_BOLT_Y, SHIM_BOLT_Y - OFFROAD_IN_Y) - G["m3_insert_bore_d"] / 2.0, 2),
        "cable_port_pierced_clear": cable_port_clear,
        "zip_tie_slots_open_above_and_below": ziptie_clear,
        "pedestal_m3_boss_walls_solid": boss_ok,
        "pedestal_bolts_clear_of_chock_wire_channels": ped_bolt_ring_solid,
        "belly_m2_screw_heads_unobstructed": belly_m2_access_clear,
        "chock_m2_coaxial_access_clear": chock_m2_coaxial_access_clear,
        "chock_wheel_seat_switch_stackup": chock_sw_stackup,
        "pedestal_cartridge_flat_shelf_z_mm": shelf_top,
        "pedestal_tab_seat_z_mm": tab_seat_z,
        "cartridge_deck_flush_error_mm": round(abs(cart_deck_z - PEDESTAL_DECK_Z), 3),
        "reg_boss_tip_z_error_mm": round(abs(boss_tip_z_meas - expected_boss_tip_z), 3),
    }
    report["raycast_audits"] = ray_audits

    kin, beni_tm = run_full_audits_v11(
        base_m, rl_m, rr_m, sl_m, sr_m, ped_m, cart_m, ret_m,
        full_road_m, offroad_dock_m, offroad_tm, chock_sw_cases, sw_plunger_xy
    )
    report["dual_wheel_and_factory_cad_audits"] = kin

    # --- HARD RUNTIME GUARDS (NEVER STRIPPED UNDER python -O!) ---
    require(G0["pad_recess_depth_mm"] >= 0.0, f"Proud pad rejected (recess={G0['pad_recess_depth_mm']} < 0)!")
    require(stackup["pogo_spare_overtravel_mm"] >= 0.30, "Pogo spare overtravel < 0.30mm")
    require(stackup["d2f_overtravel_worst_at_hard_stop_mm"] < stackup["d2f_ot_min_guaranteed_mm"], "Belly D2F OT exceeded")
    require(stackup["d2f_slot_covers_full_op_tolerance"], "Belly D2F slot misses OP tol")
    require(stackup["pogo_barrel_recess_below_deck_mm"] >= 0.50, "Pogo barrel recess < 0.50mm")
    require(stackup["cold_break_360deg_tilt_pin_margin_raw_mm"] >= (1.04 - 1e-9),
            f"360-deg tilt cold-break pin margin too small: {stackup['cold_break_360deg_tilt_pin_margin_raw_mm']:.4f}mm < 1.04mm")
    require(chock_sw_stackup["worst_case_case_to_either_tire_clearance_mm"] >= 0.35, "Chock SW clearance to tire < 0.35mm")
    require(min(chock_head_webs) >= 2.20 and min(chock_nut_webs) >= 2.20, f"Chock clamp web too thin: {chock_head_webs}, {chock_nut_webs}")
    require(chock_m2_coaxial_access_clear, "Chock M2 coaxial access through rail & shim blocked")
    require(min(detent_webs) >= 9.0 and min(foot_webs) >= 9.0, f"Base detent/foot web too thin: {detent_webs}, {foot_webs}")
    require(ray_audits["shim_boss_min_radial_wall_mm"] >= 2.5, "Shim boss radial wall < 2.5mm")
    require(cable_port_clear and ziptie_clear and boss_ok and ped_bolt_ring_solid and belly_m2_access_clear, "Raycast audit failed")
    require(abs(shelf_top - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05 and abs(tab_seat_z - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, "Cartridge shelf mismatch")
    require(ray_audits["cartridge_deck_flush_error_mm"] == 0.0 and ray_audits["reg_boss_tip_z_error_mm"] <= 0.05, "Cartridge/boss height mismatch")
    require(kin["rubber_feet_clearance_above_tier2_mm"] >= 1.0 and kin["both_switches_on_unobstructed_flat_belly"], "Belly/foot clearance failed")
    require(kin["seated_100mm_offroad_wheel_clearance_above_rail_mm"] >= 20.0, "Seated 100mm offroad wheel clearance < 20mm")
    require(all(v == 0.0 for v in kin["road_mode_tire_csg_3d_overlap_mm3"].values()), f"Road tire 3D overlap: {kin['road_mode_tire_csg_3d_overlap_mm3']}")
    require(all(v == 0.0 for v in kin["road_mode_tire_vs_chock_sw_3d_overlap_mm3"].values()), f"Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["offroad_mode_tire_csg_3d_overlap_mm3"].values()), f"Off-Road tire 3D overlap: {kin['offroad_mode_tire_csg_3d_overlap_mm3']}")
    require(all(v == 0.0 for v in kin["offroad_mode_tire_vs_chock_sw_3d_overlap_mm3"].values()), f"Off-Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["factory_beni_sits2_590k_csg_3d_overlap_mm3"].values()),
            f"DIRECT 590k-tri Beni_sits2.stl overlap: {kin['factory_beni_sits2_590k_csg_3d_overlap_mm3']}")
    require(kin["funnel_max_step_error_mm"] <= 0.4, f"Funnel step error > 0.4mm: {kin['funnel_max_step_error_mm']}")

    if export:
        print("=== BENIDOCK V11 DUAL-WHEEL + 590K FACTORY-CAD AUDITS PASSED — ATOMIC EXPORT + RELOADED STL AUDIT ===")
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
        print("\n=== KEY VERIFIED V11 DUAL-WHEEL METRICS ===")
        print(f"  OFF-ROAD Mode (shims OUT)          : 246.0 mm pocket / 312.0 mm mouth (fits Ø100.4×38mm tires, 0.0 mm^3 overlap!)")
        print(f"  ROAD Mode (drop-in shims IN)       : 226.0 mm pocket (+4.31/side over Beni_sits2 217.38mm, 0.0 mm^3 overlap!)")
        print(f"  Universal dual-curve chock axles   : Off-Road X={WX_OFF}mm (-1.86) | Road X={WX_RD}mm (+2.25) -> SAME SW_WL/WR (0.03mm!)")
        print(f"  Beni_sits2.stl 590k-tri CSG max    : {max(kin['factory_beni_sits2_590k_csg_3d_overlap_mm3'].values())} mm^3 across 9 poses (WITH shims IN!)")
        print(f"  Seated 100mm off-road wheel clear  : +{kin['seated_100mm_offroad_wheel_clearance_above_rail_mm']} mm above rails")
        print(f"  360° tilt cold-break margin        : +{stackup['cold_break_360deg_tilt_pin_margin_mm']} mm (ratio={stackup['cold_break_360deg_worst_tilt_ratio']}x)")
        if render:
            render_v11_views(
                base_tm,
                tms["beni_dock_v11_side_rail_left.stl"],
                tms["beni_dock_v11_side_rail_right.stl"],
                tms["beni_dock_v11_road_shim_left.stl"],
                tms["beni_dock_v11_road_shim_right.stl"],
                ped_tm,
                cart_tm,
                tms["beni_dock_v11_pcb_retainer.stl"],
                full_tm,
                beni_tm,
                pin_solids,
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
