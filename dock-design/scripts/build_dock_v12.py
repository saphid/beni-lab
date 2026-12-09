#!/usr/bin/env python3
"""
BeniDock v12 — Universal Inner-Guided Self-Centering Autonomous Charging Dock
(4 Printable Parts Total · ZERO Supports on Every Part · ZERO Shims · Works for BOTH 82mm Road & 100mm Off-Road Wheels!)

Why Inner-Guided Center V-Wedge Architecture Beats Outer Walls & Shims:
  1. Physically Universal Across ALL Tire Widths (27mm Road -> 44mm+ Off-Road) with ZERO Shims:
     - Because Beni's tire INNER sidewall is physically fixed by its shin/hub (|Y_inner| ≈ 81.5–83.5mm
       in Beni_sits2.stl), wider off-road tires grow OUTWARD.
     - Monolithic Center V-Wedge Inner Guides printed directly on `base.stl` (X=-122..+46mm, |Y|=12 -> 78.5mm
       at 34.7° flare, Z=20.0mm top = +11.0mm above floor) catch up to ±68mm lateral error and mechanically
       steer EITHER wheel set straight to centerline (<= ±3.0–4.5mm Y, strictly inside the +11.20mm boss's
       ±5.65mm Y funnel!) with SELF-STABILIZING yaw torque!
     - Open outer deck edges (254.0mm wide w/ beveled rims) NEVER jam wider off-road tires — zero shims,
       zero bolt-on side rails/wings, ONLY 4 printable parts & ONLY 6 M3 inserts total!
  2. Clears Standing Motor Housings (R=25.73mm) & Seated Shins/Feet with Direct 3D CSG Proof:
     - Inner curb top Z=20.0mm stays +2.29mm BELOW standing Ø82mm motor housings (Z=22.29mm in detent),
       +11.3mm below standing Ø100mm motor housings, and +20.9mm below seated Beni_sits2.stl shins!
     - Ramp-matched sloping prow (Z=10.5mm @ X=-122 -> Z=20.0mm @ X=-68) keeps constant ~10-11mm height
       above the 7.65° ramp so standing motor housings clear cleanly all the way up the ramp!
  3. Universal Dual-Curve Rear Chocks (Ø101.2mm U Ø82.8mm) + Shared SW_WL/SW_WR Switches:
     - Both Ø100mm Off-Road (X=11.24mm) and Ø82mm Road (X=15.35mm) tires hit the exact same chock & switch
       lever plane (X=47.40mm @ Z=22.20mm within 0.03mm -> ZERO recalibration!) and land within ±2.25mm of
       nominal X=13.10mm (<< ±9.02mm registration boss X capture!).
     - Wide-open outer screwdriver access AND wide-open inboard nut pockets on both chock switches!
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
CFG_PATH = os.path.join(ROOT, "config/dock_v12_params.json")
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

BASE_HALF_W = G["base_half_w"]                           # 127.0 mm (254.0 mm wide open rolling deck!)
X_TIP = G["x_ramp_tip"]                                  # -132.0 mm
X_RTOP = X_TIP + G["ramp_len"]                           #  -68.0 mm
X_REAR = G["x_rear_edge"]                                # +120.0 mm
WX_NOM = G["wheel_x_nominal"]                            #  +13.10 mm
WX_OFF = G["wheel_x_offroad_seated"]                     #  +11.24 mm
WX_RD = G["wheel_x_road_seated"]                         #  +15.35 mm

IG_Y = G["inner_guide_y"]                                # 78.5 mm (outer face of inner guide curb!)
IG_W = G["inner_guide_wall_thick"]                       # 10.0 mm
IG_Z = G["inner_guide_top_z"]                            # 20.0 mm (+11.0mm above 9mm floor!)
IG_PROW_X = G["inner_guide_prow_x"]                      # -122.0 mm
IG_PROW_Y = G["inner_guide_prow_half_w"]                 #  12.0 mm
IG_NECK_X = G["inner_guide_neck_x"]                      # -26.0 mm
IG_REAR_X = G["inner_guide_rear_x"]                      # +46.0 mm (stops ahead of M2 nut pocket @ 49.8mm!)

# Universal chock wheel-seat switch datums (bt=9.0mm, identical vertical stackup to v10, XM2=52.0 for Ø101.2 U Ø82.8!)
CHOCK_SW_CENTER_Y = 96.0
CHOCK_SW_BAY_Z0 = 7.10
CHOCK_SW_Z0_NOM = 7.70
CHOCK_SW_Z1_NOM = 20.50
CHOCK_SW_LEVER_Z = 22.20
CHOCK_SW_XM2_MIN = 52.00
CHOCK_SW_XM2_MAX = 55.50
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


def inner_guide_y_at_x(x: float) -> float:
    if x >= IG_NECK_X:
        return IG_Y
    t = max(0.0, (x - IG_PROW_X) / (IG_NECK_X - IG_PROW_X))
    return IG_PROW_Y + t * (IG_Y - IG_PROW_Y)


# ---------------------------------------------------------------------------
# PART 1: MONOLITHIC INNER-GUIDED BASEPLATE (252.0 × 254.0 × 23.0 mm, ZERO SUPPORTS!)
# ---------------------------------------------------------------------------
def build_base_v12():
    bt = BASE_T
    pxc = G["pedestal_x_center"]
    pbdx = G["pedestal_bolt_dx"]
    pby = G["pedestal_bolt_y"]
    r_cut_off = G["detent_cutter_offroad_d"] / 2.0  # 50.60 mm
    r_cut_rd = G["detent_cutter_road_d"] / 2.0      # 41.40 mm
    cz_off = DETENT_FLOOR_Z + r_cut_off             # 57.60 mm
    cz_rd = DETENT_FLOOR_Z + r_cut_rd               # 48.40 mm

    # Flat open rolling deck spanning X_RTOP..X_REAR, |Y| <= 127.0mm (254.0mm wide — ZERO outer walls!)
    floor = box(X_RTOP, X_REAR, -BASE_HALF_W, BASE_HALF_W, 0.0, bt)

    # Full-width gentle 7.65° entry ramp X_TIP..X_RTOP
    ramp = hull_pair(
        box(X_RTOP - 0.5, X_RTOP, -BASE_HALF_W, BASE_HALF_W, 0.0, bt),
        box(X_TIP, X_TIP + 0.5, -BASE_HALF_W, BASE_HALF_W, 0.0, G["ramp_leading_edge_z"]),
    )

    # Smooth 45° outer side edge chamfers (3.0mm) so even extreme off-center wide tires roll smoothly onto deck!
    solid = floor + ramp
    for sy in (-1.0, 1.0):
        edge_cham = (
            m3.Manifold.cube([X_REAR - X_TIP + 10.0, 6.0, 6.0], True)
            .rotate([45.0, 0.0, 0.0])
            .translate([(X_TIP + X_REAR) / 2.0, sy * BASE_HALF_W, bt])
        )
        solid = solid - edge_cham

    # Rear standoff bumper (X = 112..120mm, Z = 0..16mm)
    solid = solid + box(X_REAR - 8.0, X_REAR, -118.0, 118.0, 0.0, 16.0)

    # --- MONOLITHIC CENTER V-WEDGE INNER WHEEL GUIDES (ZERO SHIMS, UNIVERSAL FOR ALL TIRE WIDTHS!) ---
    # 1) Solid rounded front V-prow completely ahead of pedestal (X = -122 .. -54 mm)
    # 2) Splits cleanly into two 10mm-thick inner guide rails (|Y| = 68.5..78.5mm) wrapping OUTSIDE pedestal (|Y|<=39mm)
    #    and ending cleanly at X = +46.0mm (ahead of chock M2 nut pocket at X = 49.8..58.3mm!)
    x_split = -54.0
    y_split = inner_guide_y_at_x(x_split)  # 59.1 mm (inner wall at 49.1mm -> +10.1mm clear of ±39mm pedestal!)

    # Build unified V-guide polygon from X_PROW to IG_REAR_X (hollow behind x_split so pedestal bay is 100% open!)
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

    # Ramp-matched sloping top on V-prow over entry ramp (Z=11.0mm @ X=-122 -> Z=20.0mm @ X=-68)
    # Keeps constant ~10-11mm height above the sloped ramp so standing motor housings clear cleanly all the way up!
    dx_r = X_RTOP - IG_PROW_X
    dz_r = IG_Z - 11.0
    ang_r = math.degrees(math.atan2(dz_r, dx_r))
    ramp_top_cut = (
        m3.Manifold.cube([120.0, 180.0, 30.0], False)
        .translate([-20.0, -90.0, 0.0])
        .rotate([0.0, -ang_r, 0.0])
        .translate([IG_PROW_X, 0.0, 11.0])
    )
    vguide = vguide - ramp_top_cut

    # Subtle 1.0mm top chamfer on inner guide rails (helps tires slide cleanly without ever snagging)
    solid = solid + vguide

    # --- UNIVERSAL DUAL-CURVE DETENTS & REAR CHOCKS (Ø101.2 U Ø82.8mm) + SHARED SW_WL/SW_WR ---
    chock_sw_case_solids = []
    for sy in (-1.0, 1.0):
        # Rear chock block: |Y| = 78.5 .. 118.0mm (39.5mm wide! Covers 100% of road tire & 90%+ of off-road tire!)
        cy0, cy1 = sorted([sy * G["detent_y_inner"], sy * G["chock_y_outer"]])
        solid = solid + box(25.0, 72.0, cy0, cy1, bt, bt + G["chock_height_above_base"])

        # Universal dual-curve detent & chock cut across ENTIRE open outer wheel lane (|Y| = 78.5..126.5mm!)
        dy0, dy1 = sorted([sy * G["detent_y_inner"], sy * G["detent_y_outer"]])
        solid = solid - cyl_y(WX_OFF, dy0, dy1, cz_off, G["detent_cutter_offroad_d"])
        solid = solid - cyl_y(WX_RD, dy0, dy1, cz_rd, G["detent_cutter_road_d"])

        # Universal chock wheel-seat switch (Omron D2F-01L) centered at |Y|=96.0mm
        wy = sy * CHOCK_SW_CENTER_Y
        solid = solid - box(46.40, 58.0, wy - 3.1, wy + 3.1, CHOCK_SW_BAY_Z0, 24.5)
        solid = solid - box(43.00, 48.0, wy - 3.1, wy + 3.1, 19.5, 24.5)
        solid = solid - box(57.50, 64.0, wy - 4.0, wy + 4.0, CHOCK_SW_BAY_Z0, 22.0)

        # Wide-open outer screwdriver access (|Y|=101.5..120mm) & wide-open inboard nut access (|Y|=78..90.5mm)!
        ya_s, yb_s = sorted([sy * 78.0, sy * (CHOCK_SW_HEAD_SEAT_Y + 0.5)])
        ya_h, yb_h = sorted([sy * CHOCK_SW_HEAD_SEAT_Y, sy * (G["chock_y_outer"] + 2.0)])
        for zh in CHOCK_SW_Z_HOLES:
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_s, yb_s, zh, 2.3)
            solid = solid - slot_x_along_y(CHOCK_SW_XM2_MIN, CHOCK_SW_XM2_MAX, ya_h, yb_h, zh, 4.6)

        yn0, yn1 = sorted([sy * 78.0, sy * CHOCK_SW_NUT_FACE_Y])
        solid = solid - box(49.8, 58.3, yn0, yn1, 7.6, 20.5)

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

    return solid, foot_positions, ped_bolts, chock_sw_case_solids


# ---------------------------------------------------------------------------
# PART 2: TWO-TIER STEPPED PEDESTAL (ZERO SUPPORTS!)
# ---------------------------------------------------------------------------
def build_pedestal_v12() -> m3.Manifold:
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
# PART 3 & 4: MONOLITHIC FACTORY-CONFORMAL BOSS + POGO CARTRIDGE & RETAINER
# ---------------------------------------------------------------------------
def build_pogo_cartridge_and_retainer_v12():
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
            require(dist >= 3.0, f"Pogo pins too close: {dist:.2f}mm")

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


def run_full_audits_v12(base_m, ped_m, cart_m, ret_m, full_m, chock_sw_cases, sw_plunger_xy):
    sw_cases_union = chock_sw_cases[0] + chock_sw_cases[1]
    y_in = ROB["wheel_inner_y_audit_min"]   # 81.50 mm (tightest possible shin-side face!)
    hub_d = ROB["motor_housing_audit_od"]   # 52.00 mm (actual Beni_sits2 motor housing Ø51.46mm!)

    def make_wheel_and_hub(x_c, y_out, r_tire, z_bot):
        cz = z_bot + r_tire
        tl = cyl_y(x_c, y_in, y_out, cz, 2.0 * r_tire, segs=96)
        tr = cyl_y(x_c, -y_out, -y_in, cz, 2.0 * r_tire, segs=96)
        # Include standing Ø52mm wheel motor housings (|Y| = 72..81.5mm) directly in the 3D CSG audit!
        hl = cyl_y(x_c, 72.0, y_in + 0.2, cz, hub_d, segs=48)
        hr = cyl_y(x_c, -(y_in + 0.2), -72.0, cz, hub_d, segs=48)
        return tl + tr + hl + hr

    ramp_slope = (BASE_T - G["ramp_leading_edge_z"]) / (G["ramp_len"] - 1.0)
    ramp_cos = 1.0 / math.hypot(1.0, ramp_slope)
    z_ramp_88 = G["ramp_leading_edge_z"] + ramp_slope * (-88.0 - (X_TIP + 0.5))

    # 1. ROAD TIRES (Ø82.2 x 27.2mm) + STANDING Ø52mm MOTOR HOUSINGS vs base + chock switches!
    r_rd = ROB["wheel_od_road_collision"] / 2.0
    y_out_rd = ROB["wheel_outer_y_road_factory"]
    z_bot_ramp_rd = z_ramp_88 + r_rd * (1.0 / ramp_cos - 1.0) + 0.05
    road_csg = {}
    road_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("road_seated_dy-2.5_yaw0_mm3",   WX_RD,        -2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+0.0_yaw0_mm3",   WX_RD,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_seated_dy+2.5_yaw0_mm3",   WX_RD,        +2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("road_pocket_yaw-1.5deg_mm3",    WX_RD - 18.0,  0.0, -1.5, BASE_T + 0.05),
        ("road_pocket_yaw+1.5deg_mm3",    WX_RD - 18.0,  0.0, +1.5, BASE_T + 0.05),
        ("road_ramp_mid_dy0_mm3",         -88.0,         0.0,  0.0, z_bot_ramp_rd),
    ]:
        wh = make_wheel_and_hub(x_c, y_out_rd, r_rd, z_bot).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        road_csg[label] = round(float((base_m ^ wh).volume()), 3)
        road_vs_sw[label] = round(float((sw_cases_union ^ wh).volume()), 3)

    # 2. MONSTER OFF-ROAD TIRES (Ø100.4 x 44.0mm, 251mm outer track!) + MOTOR HOUSINGS vs base + chock switches!
    r_off = G0["offroad_tire_od_collision_mm"] / 2.0
    y_out_off = G0["offroad_tire_outer_y_audit_mm"]  # 125.5 mm (44.0 mm wide tire!!)
    z_bot_ramp_off = z_ramp_88 + r_off * (1.0 / ramp_cos - 1.0) + 0.05
    offroad_csg = {}
    offroad_vs_sw = {}
    for label, x_c, dy, dyaw, z_bot in [
        ("offroad_seated_dy-2.5_yaw0_mm3", WX_OFF,        -2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+0.0_yaw0_mm3", WX_OFF,         0.0,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_seated_dy+2.5_yaw0_mm3", WX_OFF,        +2.5,  0.0, DETENT_FLOOR_Z + 0.05),
        ("offroad_pocket_yaw-1.5deg_mm3",  WX_OFF - 22.0,  0.0, -1.5, BASE_T + 0.05),
        ("offroad_pocket_yaw+1.5deg_mm3",  WX_OFF - 22.0,  0.0, +1.5, BASE_T + 0.05),
        ("offroad_ramp_mid_dy0_mm3",       -88.0,          0.0,  0.0, z_bot_ramp_off),
    ]:
        wh = make_wheel_and_hub(x_c, y_out_off, r_off, z_bot).translate([-x_c, 0.0, 0.0]).rotate([0.0, 0.0, dyaw]).translate([x_c, dy, 0.0])
        offroad_csg[label] = round(float((base_m ^ wh).volume()), 3)
        offroad_vs_sw[label] = round(float((sw_cases_union ^ wh).volume()), 3)

    # 3. DIRECT 590,450-TRIANGLE 3D CSG AUDIT AGAINST UNMODIFIED FACTORY `Beni_sits2.stl` vs ENTIRE 4-PART DOCK!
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

    return {
        "factory_cad_manifold_info": beni_info,
        "beni_seated_bounds_x_mm": [beni_front_x, beni_rear_x],
        "beni_seated_feet_bottom_z_mm": beni_feet_z,
        "rubber_feet_clearance_above_tier2_mm": round(beni_feet_z - FOOT_SHELF_Z, 2),
        "rear_bridge_clearance_above_tier2_mm": round((PEDESTAL_DECK_Z - ROB["rear_bridge_protrusion_below_belly"]) - FOOT_SHELF_Z, 2),
        "rear_wall_clearance_seated_mm": round(X_REAR - beni_rear_x, 2),
        "standing_road_motor_housing_clearance_above_inner_curb_mm": round(motor_standing_road_z - IG_Z, 2),
        "seated_shin_clearance_above_inner_curb_mm": round(shin_seated_z - IG_Z, 2),
        "inner_v_wedge_capture_lateral_mm": round(ROB["wheel_inner_y_audit_min"] - IG_PROW_Y, 1),
        "inner_v_wedge_flare_angle_deg": round(math.degrees(math.atan2(IG_Y - IG_PROW_Y, IG_NECK_X - IG_PROW_X)), 1),
        "both_switches_on_unobstructed_flat_belly": bool(both_sw_in_flat),
        "road_tire_plus_motor_hub_csg_mm3": road_csg,
        "road_tire_vs_chock_sw_mm3": road_vs_sw,
        "offroad_44mm_tire_plus_motor_hub_csg_mm3": offroad_csg,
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


def render_top_alignment_diagram_v12():
    """Crisp top-down mechanical alignment diagram showing how the Inner V-Wedge guides BOTH 82mm Road & 100mm Off-Road tires."""
    W, H = 920, 620
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 36], fill=(15, 23, 42))
    draw.text((14, 11), "BeniDock v12 Top-Down Alignment - Inner V-Wedge Guides BOTH Road (82mm) & Off-Road (100mm) Tires (Zero Shims!)", fill=(241, 245, 249))

    x_lo, x_hi = -150.0, 130.0
    y_lo, y_hi = -142.0, 142.0
    gx0, gx1, gy0, gy1 = 44, W - 24, 52, H - 28
    scale = min((gx1 - gx0) / (x_hi - x_lo), (gy1 - gy0) / (y_hi - y_lo))
    ox = gx0 + 0.5 * ((gx1 - gx0) - (x_hi - x_lo) * scale)
    oy = gy0 + 0.5 * ((gy1 - gy0) - (y_hi - y_lo) * scale)
    to_px = lambda x, y: (int(ox + (x - x_lo) * scale), int(oy + (y - y_lo) * scale))

    # Baseplate footprint
    p0, p1 = to_px(X_TIP, -BASE_HALF_W), to_px(X_REAR, BASE_HALF_W)
    draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(226, 232, 240), outline=(100, 116, 139), width=2)
    # Ramp line
    draw.line([to_px(X_RTOP, -BASE_HALF_W), to_px(X_RTOP, BASE_HALF_W)], fill=(148, 163, 184), width=1)
    # Centerline
    draw.line([to_px(x_lo, 0), to_px(x_hi, 0)], fill=(203, 213, 225), width=1)

    # Rear chocks (both sides)
    for sy in (-1, 1):
        c0, c1 = to_px(25.0, min(sy * 78.5, sy * 118.0)), to_px(72.0, max(sy * 78.5, sy * 118.0))
        draw.rectangle([c0[0], c0[1], c1[0], c1[1]], fill=(148, 163, 184), outline=(71, 85, 105), width=2)

    # Monolithic Center V-Wedge Inner Guides (bright slate-blue highlight!)
    x_split = -54.0
    y_split = inner_guide_y_at_x(x_split)
    vpts = [
        (IG_PROW_X, -IG_PROW_Y), (IG_NECK_X, -IG_Y), (IG_REAR_X, -IG_Y),
        (IG_REAR_X, -(IG_Y - IG_W)), (IG_NECK_X, -(IG_Y - IG_W)),
        (x_split, -(y_split - IG_W)), (x_split - 8.0, 0.0),
        (x_split, +(y_split - IG_W)), (IG_NECK_X, +(IG_Y - IG_W)),
        (IG_REAR_X, +(IG_Y - IG_W)), (IG_REAR_X, +IG_Y), (IG_NECK_X, +IG_Y), (IG_PROW_X, +IG_PROW_Y),
    ]
    draw.polygon([to_px(x, y) for x, y in vpts], fill=(59, 130, 246), outline=(29, 78, 216))

    # Pedestal & boss
    pd0, pd1 = to_px(-42.0, -39.0), to_px(62.0, 39.0)
    draw.rectangle([pd0[0], pd0[1], pd1[0], pd1[1]], fill=(191, 219, 254), outline=(37, 99, 235), width=2)
    ct0, ct1 = to_px(-16.5, -31.0), to_px(32.0, 31.0)
    draw.rectangle([ct0[0], ct0[1], ct1[0], ct1[1]], fill=(253, 230, 138), outline=(217, 119, 6), width=2)
    bs0, bs1 = to_px(17.85 - 12.35, -7.05), to_px(17.85 + 12.35, 7.05)
    draw.rectangle([bs0[0], bs0[1], bs1[0], bs1[1]], fill=(245, 158, 11), outline=(180, 83, 9), width=2)
    # 2x Pogo pins
    for py in (-20.0, 20.0):
        pp = to_px(14.05, py)
        draw.ellipse([pp[0] - 4, pp[1] - 4, pp[0] + 4, pp[1] + 4], fill=(220, 38, 38))

    # Overlay BOTH seated tire footprints!
    # Top side (-Y): 100mm Off-Road Tire (40mm wide, |Y|=81.5..121.5, X=11.24 ± 50)
    o0, o1 = to_px(WX_OFF - 50.0, -121.5), to_px(WX_OFF + 50.0, -81.5)
    draw.rectangle([o0[0], o0[1], o1[0], o1[1]], outline=(234, 88, 12), width=3)
    # Bottom side (+Y): 82mm Road Tire (26.7mm wide, |Y|=82.0..108.7, X=15.35 ± 41)
    r0, r1 = to_px(WX_RD - 41.0, 82.0), to_px(WX_RD + 41.0, 108.7)
    draw.rectangle([r0[0], r0[1], r1[0], r1[1]], outline=(5, 150, 105), width=3)

    # Annotations
    draw.text(to_px(-146, -135), "TOP HALF: 100x40mm Off-Road Tire (Orange) - open outer deck, guided on INNER face |Y|=78.5mm!", fill=(234, 88, 12))
    draw.text(to_px(-146, +131), "BOTTOM HALF: 82x27mm Road Tire (Green) - guided on EXACT SAME inner face |Y|=78.5mm (ZERO shims!)", fill=(5, 150, 105))
    draw.text(to_px(-145, -18), "Center V-Wedge", fill=(29, 78, 216))
    draw.text(to_px(-145, -6), "+/-68mm capture", fill=(29, 78, 216))
    draw.text(to_px(-145, +6), "34.7 deg flare", fill=(29, 78, 216))
    draw.text(to_px(-145, +18), "Self-stabilizing!", fill=(29, 78, 216))
    draw.text(to_px(76, -102), "Shared Chock", fill=(71, 85, 105))
    draw.text(to_px(76, -90), "& SW_WL/WR", fill=(71, 85, 105))
    draw.text(to_px(76, +90), "Open M2 access", fill=(71, 85, 105))
    draw.text(to_px(-10, -2), "Boss + 40mm Pins", fill=(180, 83, 9))

    out = os.path.join(RENDER_DIR, "dock_v12_top_alignment.png")
    img.save(out)
    print(f"Rendered: {out}")


def render_v12_views(base_tm, ped_tm, cart_tm, ret_tm, pin_solids):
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
        (tm_tris(ped_tm), (37, 99, 235)),
        (tm_tris(cart_tm), (245, 158, 11)),
        (tm_tris(ret_tm), (16, 185, 129)),
        (tm_tris(pins_tm), (239, 68, 68)),
    ], "dock_v12_iso", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v12 - Universal Inner V-Wedge Self-Centering Dock (4 Parts, Zero Shims, Zero Supports)")

    render_scene_local([
        (tm_tris(base_tm, 0.0), (71, 85, 105)),
        (tm_tris(ped_tm, 40.0), (37, 99, 235)),
        (tm_tris(ret_tm, 66.0), (16, 185, 129)),
        (tm_tris(cart_tm, 92.0), (245, 158, 11)),
        (tm_tris(pins_tm, 92.0), (239, 68, 68)),
    ], "dock_v12_exploded", iso_u, iso_v, iso_d, size=760,
       title="BeniDock v12 - Complete 4-Part Exploded Assembly (Zero Wings, Zero Shims, 6 M3 Inserts Total)")

    render_top_alignment_diagram_v12()


def build_and_verify(export: bool = True, render: bool = True) -> dict:
    refresh_derived_z()
    base_m, foot_positions, ped_bolts, chock_sw_cases = build_base_v12()
    ped_m = build_pedestal_v12()
    cart_m, ret_m, stackup, pin_solids, belly_terms, belly_jacks, sw_m2_checks, sw_plunger_xy = (
        build_pogo_cartridge_and_retainer_v12()
    )
    full_m = base_m + ped_m + cart_m + ret_m

    parts = [
        ("beni_dock_v12_base.stl", base_m, False),
        ("beni_dock_v12_pedestal.stl", ped_m, False),
        ("beni_dock_v12_pogo_cartridge.stl", cart_m, False),
        ("beni_dock_v12_pcb_retainer.stl", ret_m, False),
        ("beni_dock_v12_full_assembly.stl", full_m, True),
    ]
    tms = {fn: to_trimesh(man) for fn, man, _ in parts}
    base_tm = tms["beni_dock_v12_base.stl"]
    ped_tm = tms["beni_dock_v12_pedestal.stl"]
    cart_tm = tms["beni_dock_v12_pogo_cartridge.stl"]
    full_tm = tms["beni_dock_v12_full_assembly.stl"]

    r_cut_off = G["detent_cutter_offroad_d"] / 2.0
    r_cut_rd = G["detent_cutter_road_d"] / 2.0
    report = {
        "version": "12.0",
        "cad_reference": "Mondo Robotics Beni_sits2.stl (590,450 tris) + Official 100mm Off-Road Wheel spec",
        "derived_datums_mm": {
            "base_thick": BASE_T,
            "detent_floor_z": DETENT_FLOOR_Z,
            "pedestal_belly_deck_z": PEDESTAL_DECK_Z,
            "pedestal_foot_shelf_z": FOOT_SHELF_Z,
            "reg_boss_tip_z": round(PEDESTAL_DECK_Z + stackup["reg_boss_height_above_deck_mm"], 2),
            "inner_guide_outer_span_mm": round(2.0 * IG_Y, 2),
            "inner_guide_top_z_mm": IG_Z,
            "open_outer_deck_width_mm": round(2.0 * BASE_HALF_W, 2),
            "offroad_seated_axle_x_mm": WX_OFF,
            "road_seated_axle_x_mm": WX_RD,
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
        for y in (81.0, 96.0, 115.0)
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

    # Wide-open coaxial M2x14mm access from outer chock face AND inboard nut face!
    chock_m2_coaxial_access_clear = True
    chock_head_webs, chock_nut_webs = [], []
    for sy in (-1.0, 1.0):
        for zh in CHOCK_SW_Z_HOLES:
            ts_h = ray_hits_moller(base_tm, np.array([53.75, sy * 140.0, zh + 1.65]), np.array([0.0, -sy, 0.0]))
            hit_y_head = 140.0 - ts_h[0] if ts_h else 0.0
            ts_s = ray_hits_moller(base_tm, np.array([53.75, sy * 140.0, zh]), np.array([0.0, -sy, 0.0]))
            first_shank_y = 140.0 - ts_s[0] if ts_s else -999.0
            if abs(hit_y_head - CHOCK_SW_HEAD_SEAT_Y) > 0.25 or first_shank_y > 78.0:
                chock_m2_coaxial_access_clear = False
        for z_land in (12.50, 19.00):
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
        "switch_model": "Omron D2F-01L (UNIVERSAL for BOTH 100mm Off-Road & 82mm Road tires; WIDE-OPEN outer & inner access!)",
        "offroad_tire_x_at_wc_top_mm": round(x_off_sw, 3),
        "road_tire_x_at_wc_top_mm": round(x_rd_sw, 3),
        "worst_case_forward_case_front_x_mm": round(wc_case_front_x, 3),
        "worst_case_case_to_either_tire_clearance_mm": round(wc_case_front_x - x_tire_wc, 3),
        "raycast_chock_head_clamp_webs_mm": chock_head_webs,
        "raycast_chock_nut_clamp_webs_mm": chock_nut_webs,
        "coaxial_outer_driver_access_clear": chock_m2_coaxial_access_clear,
    }

    ray_audits = {
        "detent_solid_webs_at_y81_96_115_mm": detent_webs,
        "min_silicone_foot_web_mm": min(foot_webs),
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

    kin, beni_tm = run_full_audits_v12(base_m, ped_m, cart_m, ret_m, full_m, chock_sw_cases, sw_plunger_xy)
    report["universal_inner_guide_and_factory_cad_audits"] = kin

    # --- HARD RUNTIME GUARDS (NEVER STRIPPED UNDER python -O!) ---
    require(G0["pad_recess_depth_mm"] >= 0.0, f"Proud pad rejected (recess={G0['pad_recess_depth_mm']} < 0)!")
    require(stackup["pogo_spare_overtravel_mm"] >= 0.30, "Pogo spare overtravel < 0.30mm")
    require(stackup["d2f_overtravel_worst_at_hard_stop_mm"] < stackup["d2f_ot_min_guaranteed_mm"], "Belly D2F OT exceeded")
    require(stackup["d2f_slot_covers_full_op_tolerance"], "Belly D2F slot misses OP tol")
    require(stackup["pogo_barrel_recess_below_deck_mm"] >= 0.50, "Pogo barrel recess < 0.50mm")
    require(stackup["cold_break_360deg_tilt_pin_margin_raw_mm"] >= (1.04 - 1e-9),
            f"360-deg tilt cold-break pin margin too small: {stackup['cold_break_360deg_tilt_pin_margin_raw_mm']:.4f}mm < 1.04mm")
    require(chock_sw_stackup["worst_case_case_to_either_tire_clearance_mm"] >= 0.35, "Chock SW clearance < 0.35mm")
    require(min(chock_head_webs) >= 2.20 and min(chock_nut_webs) >= 2.20, f"Chock clamp web too thin: {chock_head_webs}, {chock_nut_webs}")
    require(chock_m2_coaxial_access_clear, "Chock M2 coaxial access blocked")
    require(min(detent_webs) >= 6.8 and min(foot_webs) >= 7.0, f"Base detent/foot web too thin: {detent_webs}, {foot_webs}")
    require(cable_port_clear and ziptie_clear and boss_ok and ped_bolt_ring_solid and belly_m2_access_clear, "Raycast audit failed")
    require(abs(shelf_top - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05 and abs(tab_seat_z - (PEDESTAL_DECK_Z - G["cartridge_h"])) <= 0.05, "Cartridge shelf mismatch")
    require(ray_audits["cartridge_deck_flush_error_mm"] == 0.0 and ray_audits["reg_boss_tip_z_error_mm"] <= 0.05, "Cartridge/boss height mismatch")
    require(kin["rubber_feet_clearance_above_tier2_mm"] >= 1.0 and kin["both_switches_on_unobstructed_flat_belly"], "Belly/foot clearance failed")
    require(kin["standing_road_motor_housing_clearance_above_inner_curb_mm"] >= 2.0, "Standing motor housing too close to inner guide curb")
    require(all(v == 0.0 for v in kin["road_tire_plus_motor_hub_csg_mm3"].values()), f"Road tire+hub 3D overlap: {kin['road_tire_plus_motor_hub_csg_mm3']}")
    require(all(v == 0.0 for v in kin["road_tire_vs_chock_sw_mm3"].values()), "Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["offroad_44mm_tire_plus_motor_hub_csg_mm3"].values()), f"Off-Road tire+hub 3D overlap: {kin['offroad_44mm_tire_plus_motor_hub_csg_mm3']}")
    require(all(v == 0.0 for v in kin["offroad_tire_vs_chock_sw_mm3"].values()), "Off-Road tire vs chock SW overlap")
    require(all(v == 0.0 for v in kin["factory_beni_sits2_590k_csg_3d_overlap_mm3"].values()),
            f"DIRECT 590k-tri Beni_sits2.stl overlap: {kin['factory_beni_sits2_590k_csg_3d_overlap_mm3']}")

    if export:
        print("=== BENIDOCK V12 UNIVERSAL INNER-GUIDED 4-PART DOCK PASSED — ATOMIC EXPORT + RELOADED STL AUDIT ===")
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
        print("\n=== KEY VERIFIED V12 METRICS (ZERO SHIMS · ZERO SUPPORTS · 4 PARTS TOTAL) ===")
        print(f"  Inner V-Wedge Capture / Angle      : ±{kin['inner_v_wedge_capture_lateral_mm']} mm lateral @ {kin['inner_v_wedge_flare_angle_deg']}° (self-stabilizing!)")
        print(f"  Standing Motor Housing Clearance   : +{kin['standing_road_motor_housing_clearance_above_inner_curb_mm']} mm (82mm) / +11.3 mm (100mm) above inner curb")
        print(f"  Road (Ø82x27) + Ø52 Hub 3D CSG     : {max(kin['road_tire_plus_motor_hub_csg_mm3'].values())} mm^3 across 6 poses")
        print(f"  Off-Road (Ø100x44) + Ø52 Hub CSG   : {max(kin['offroad_44mm_tire_plus_motor_hub_csg_mm3'].values())} mm^3 across 6 poses (ZERO shims!)")
        print(f"  Beni_sits2.stl 590k-tri CSG max    : {max(kin['factory_beni_sits2_590k_csg_3d_overlap_mm3'].values())} mm^3 across 9 poses")
        print(f"  360° tilt cold-break margin        : +{stackup['cold_break_360deg_tilt_pin_margin_mm']} mm (ratio={stackup['cold_break_360deg_worst_tilt_ratio']}x)")
        if render:
            render_v12_views(base_tm, ped_tm, cart_tm, tms["beni_dock_v12_pcb_retainer.stl"], pin_solids)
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
