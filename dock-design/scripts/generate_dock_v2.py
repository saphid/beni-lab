#!/usr/bin/env python3
"""
Generate BeniDock v2 (Low-Profile, Backboard-Free, Reverse-In Room-Facing) STLs
and render crisp multi-angle CAD views with the official Open-Beni 3D model
facing OUT into the room.
"""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_dock_stl import (
    OPEN_BENI_MESHES,
    RENDER_DIR,
    STL_DIR,
    box_tris,
    cylinder_y_tris,
    frustum_quad_tris,
    prism_tris,
    render_scene,
    write_binary_stl,
)

# v2 dimensions (mm): 198 × 249 × 42 mm max
WHEEL_OUTER_SPAN = 203.0
WHEEL_OD = 78.0
WHEEL_WIDTH = 24.0
BELLY_FLAT_W = 54.0

BASE_T = 7.0
WALL_T = 6.5
WALL_H = 24.0
POCKET_IN_Y = (WHEEL_OUTER_SPAN + 5.0) / 2.0   # 104.0
POCKET_OUT_Y = POCKET_IN_Y + WALL_T            # 110.5
FUNNEL_IN_Y = POCKET_IN_Y + 14.0               # 118.0
FUNNEL_OUT_Y = FUNNEL_IN_Y + WALL_T            # 124.5 (249mm total W)

X_RAMP_TIP = -126.0
RAMP_LEN = 50.0
X_RAMP_TOP = X_RAMP_TIP + RAMP_LEN             # -76.0
X_NECK = -24.0
X_REAR = 72.0                                  # Total L = 198.0 mm
WHEEL_X = 13.1                                 # Reverse-in wheel axle X (robot faces -X into room!)

PED_W = 62.0
PED_LEN = 92.0
PED_XC = 4.0
PED_H = 42.0
CART_W = 42.0
CART_LEN = 48.0
CART_H = 16.0
POGO_XC = 4.0


def build_base_v2():
    tris = []
    # Main straight plate
    tris += box_tris(X_NECK, X_REAR, -POCKET_OUT_Y, POCKET_OUT_Y, 0.0, BASE_T)
    # Tapered funnel plate
    tris += prism_tris([
        (X_RAMP_TOP, -FUNNEL_OUT_Y),
        (X_NECK, -POCKET_OUT_Y),
        (X_NECK, POCKET_OUT_Y),
        (X_RAMP_TOP, FUNNEL_OUT_Y),
    ], 0.0, BASE_T)
    # Gentle 7-8 degree entry ramp
    tris += frustum_quad_tris(
        [(X_RAMP_TIP, -FUNNEL_OUT_Y, 0.0), (X_RAMP_TOP, -FUNNEL_OUT_Y, 0.0),
         (X_RAMP_TOP, FUNNEL_OUT_Y, 0.0), (X_RAMP_TIP, FUNNEL_OUT_Y, 0.0)],
        [(X_RAMP_TIP, -FUNNEL_OUT_Y, 1.2), (X_RAMP_TOP, -FUNNEL_OUT_Y, BASE_T),
         (X_RAMP_TOP, FUNNEL_OUT_Y, BASE_T), (X_RAMP_TIP, FUNNEL_OUT_Y, 1.2)],
    )
    # Low rear connecting trim lip (16mm tall — totally clear of folded legs/tail)
    tris += box_tris(X_REAR - 7.0, X_REAR, -POCKET_OUT_Y, POCKET_OUT_Y, BASE_T, 16.0)

    for sy in (-1.0, 1.0):
        # Straight low side wall
        y0, y1 = (POCKET_IN_Y, POCKET_OUT_Y) if sy > 0 else (-POCKET_OUT_Y, -POCKET_IN_Y)
        tris += box_tris(X_NECK, X_REAR, y0, y1, BASE_T, WALL_H)

        # Flared funnel wall
        if sy > 0:
            bot = [(X_RAMP_TOP, FUNNEL_IN_Y, BASE_T), (X_NECK, POCKET_IN_Y, BASE_T),
                   (X_NECK, POCKET_OUT_Y, BASE_T), (X_RAMP_TOP, FUNNEL_OUT_Y, BASE_T)]
            top = [(X_RAMP_TOP, FUNNEL_IN_Y, 12.0), (X_NECK, POCKET_IN_Y, WALL_H),
                   (X_NECK, POCKET_OUT_Y, WALL_H), (X_RAMP_TOP, FUNNEL_OUT_Y, 12.0)]
        else:
            bot = [(X_RAMP_TOP, -FUNNEL_OUT_Y, BASE_T), (X_NECK, -POCKET_OUT_Y, BASE_T),
                   (X_NECK, -POCKET_IN_Y, BASE_T), (X_RAMP_TOP, -FUNNEL_IN_Y, BASE_T)]
            top = [(X_RAMP_TOP, -FUNNEL_OUT_Y, 12.0), (X_NECK, -POCKET_OUT_Y, WALL_H),
                   (X_NECK, -POCKET_IN_Y, WALL_H), (X_RAMP_TOP, -FUNNEL_IN_Y, 12.0)]
        tris += frustum_quad_tris(bot, top)

        # Low rear tire stop chocks
        ch_x0 = WHEEL_X + WHEEL_OD / 2.0 - 2.0
        cy0, cy1 = (POCKET_IN_Y - WHEEL_WIDTH - 4.0, POCKET_IN_Y) if sy > 0 else (-POCKET_IN_Y, -(POCKET_IN_Y - WHEEL_WIDTH - 4.0))
        tris += box_tris(ch_x0, ch_x0 + 12.0, cy0, cy1, BASE_T, BASE_T + 15.0)

        # Inner wheel-track guide rib
        tris += box_tris(WHEEL_X - 42.0, WHEEL_X + 40.0, sy * 72.0 - 3.0, sy * 72.0 + 3.0, BASE_T, BASE_T + 7.0)
    return tris


def build_pedestal_v2():
    tris = []
    x0, x1 = PED_XC - PED_LEN / 2.0, PED_XC + PED_LEN / 2.0
    tx0, tx1 = PED_XC - (PED_LEN - 18.0) / 2.0, PED_XC + (PED_LEN - 18.0) / 2.0
    by = PED_W / 2.0
    ty = (BELLY_FLAT_W + 4.0) / 2.0
    tris += frustum_quad_tris(
        [(x0, -by, BASE_T), (x1, -by, BASE_T), (x1, by, BASE_T), (x0, by, BASE_T)],
        [(tx0, -ty, PED_H), (tx1, -ty, PED_H), (tx1, ty, PED_H), (tx0, ty, PED_H)],
    )
    cx0, cx1 = PED_XC - 34.0, PED_XC + 34.0
    for sy in (-1.0, 1.0):
        if sy > 0:
            bot = [(cx0, ty - 2.0, PED_H), (cx1, ty - 2.0, PED_H), (cx1, ty + 2.0, PED_H), (cx0, ty + 2.0, PED_H)]
            top = [(cx0, ty + 2.0, PED_H + 5.0), (cx1, ty + 2.0, PED_H + 5.0), (cx1, ty + 6.0, PED_H + 5.0), (cx0, ty + 6.0, PED_H + 5.0)]
        else:
            bot = [(cx0, -(ty + 2.0), PED_H), (cx1, -(ty + 2.0), PED_H), (cx1, -(ty - 2.0), PED_H), (cx0, -(ty - 2.0), PED_H)]
            top = [(cx0, -(ty + 6.0), PED_H + 5.0), (cx1, -(ty + 6.0), PED_H + 5.0), (cx1, -(ty + 2.0), PED_H + 5.0), (cx0, -(ty + 2.0), PED_H + 5.0)]
        tris += frustum_quad_tris(bot, top)
    return tris


def build_cartridge_v2():
    tris = []
    tris += box_tris(POGO_XC - CART_LEN / 2.0, POGO_XC + CART_LEN / 2.0, -CART_W / 2.0, CART_W / 2.0, PED_H - CART_H, PED_H + 0.5)
    tris += box_tris(POGO_XC - CART_LEN / 2.0 - 9.0, POGO_XC + CART_LEN / 2.0 + 9.0, -6.0, 6.0, PED_H - 3.5, PED_H + 0.5)
    for py in (-9.0, 9.0):
        tris += box_tris(POGO_XC - 1.6, POGO_XC + 1.6, py - 1.6, py + 1.6, PED_H + 0.5, PED_H + 4.0)
    return tris


def load_open_beni_reversed(z_shift_mm=BASE_T):
    """Load Open-Beni rotated 180 deg around Z so robot faces -X (OUT into the room!)."""
    files = [
        "VIS_base_link_00_BASE_VIS.obj",
        "VIS_head_00_HEAD_VIS.obj",
        "VIS_L1_Link_00_L1_VIS.obj",
        "VIS_L2_Link_00_L1_VIS.obj",
        "VIS_R1_Link_00_R1_VIS.obj",
        "VIS_R2_Link_00_R2_VIS.obj",
    ]
    out = {}
    for fn in files:
        vs, faces = [], []
        with open(os.path.join(OPEN_BENI_MESHES, fn)) as f:
            for line in f:
                if line.startswith("v "):
                    p = line.split()
                    # Open-Beni (x_fwd, y_up, z_right) -> rotated 180 deg around Z -> (-x_fwd, +z_right, y_up)
                    vs.append([-float(p[1]) * 1000.0, float(p[3]) * 1000.0, float(p[2]) * 1000.0 + z_shift_mm])
                elif line.startswith("f "):
                    parts = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                    for i in range(1, len(parts) - 1):
                        faces.append((parts[0], parts[i], parts[i + 1]))
        out[fn] = (np.array(vs, dtype=np.float64), faces)
    return out


def robot_tris_reversed(mesh_dict, folded=False):
    res = []
    colors = {
        "VIS_base_link_00_BASE_VIS.obj": (225, 230, 238),
        "VIS_head_00_HEAD_VIS.obj": (244, 248, 254),
        "VIS_L1_Link_00_L1_VIS.obj": (195, 204, 216),
        "VIS_R1_Link_00_R1_VIS.obj": (195, 204, 216),
        "VIS_L2_Link_00_L1_VIS.obj": (140, 150, 165),
        "VIS_R2_Link_00_R2_VIS.obj": (140, 150, 165),
    }
    belly_z_stand = mesh_dict["VIS_base_link_00_BASE_VIS.obj"][0][:, 2].min()
    drop = (belly_z_stand - PED_H) if folded else 0.0
    hip_z_stand = 110.0 + BASE_T
    hip_z_fold = hip_z_stand - drop

    for fn, col in colors.items():
        vs, faces = mesh_dict[fn]
        tris = []
        if folded and ("L2" in fn or "R2" in fn):
            ang_l1 = -0.45
            kx = +70.0 * math.cos(0.3 + ang_l1)
            kz = hip_z_fold - 70.0 * math.sin(0.3 + ang_l1)
            wx, wz = WHEEL_X, BASE_T + 36.3
            sy = -1.0 if "L2" in fn else 1.0
            tris = frustum_quad_tris(
                [(wx - 8, sy * 67, wz - 6), (wx + 8, sy * 67, wz - 6), (wx + 8, sy * 79, wz - 6), (wx - 8, sy * 79, wz - 6)],
                [(kx - 8, sy * 67, kz + 6), (kx + 8, sy * 67, kz + 6), (kx + 8, sy * 79, kz + 6), (kx - 8, sy * 79, kz + 6)],
            )
        elif folded and ("L1" in fn or "R1" in fn):
            ang = +0.45  # reversed X flips rotation sign
            ca, sa = math.cos(ang), math.sin(ang)
            v_tx = []
            for p in vs:
                dx = p[0]
                dz = p[2] - hip_z_stand
                nx = dx * ca - dz * sa
                nz = dx * sa + dz * ca + hip_z_fold
                v_tx.append((nx, p[1], nz))
            for a, b, c in faces:
                tris.append((v_tx[a], v_tx[b], v_tx[c]))
        else:
            for a, b, c in faces:
                tris.append(((vs[a][0], vs[a][1], vs[a][2] - drop),
                             (vs[b][0], vs[b][1], vs[b][2] - drop),
                             (vs[c][0], vs[c][1], vs[c][2] - drop)))
        res.append((tris, col))

    wheel_z = BASE_T + 36.3
    res.append((cylinder_y_tris(WHEEL_X, 79.6, 101.5, wheel_z, 36.3, 36) +
                cylinder_y_tris(WHEEL_X, -101.5, -79.6, wheel_z, 36.3, 36), (48, 55, 65)))
    res.append((cylinder_y_tris(WHEEL_X, 79.0, 102.0, wheel_z, 21.0, 28) +
                cylinder_y_tris(WHEEL_X, -102.0, -79.0, wheel_z, 21.0, 28), (155, 165, 180)))
    return res


def main():
    base_t = build_base_v2()
    ped_t = build_pedestal_v2()
    cart_t = build_cartridge_v2()
    full_t = base_t + ped_t + cart_t

    for fn, tris, hdr in [
        ("beni_dock_v2_base.stl", base_t, "BeniDock v2 - Low-Profile Floor Base (No Backboard)"),
        ("beni_dock_v2_pedestal.stl", ped_t, "BeniDock v2 - Central Belly Support Pedestal"),
        ("beni_dock_v2_pogo_cartridge.stl", cart_t, "BeniDock v2 - Quick-Swap Pogo Cartridge"),
        ("beni_dock_v2_full_assembly.stl", full_t, "BeniDock v2 - Full Low-Profile Assembly"),
    ]:
        p = os.path.join(STL_DIR, fn)
        write_binary_stl(p, tris, hdr)
        pts = np.array([pt for tri in tris for pt in tri])
        sz = pts.max(axis=0) - pts.min(axis=0)
        print(f"  {fn:34s} tris={len(tris):4d} | size={sz[0]:5.1f} × {sz[1]:5.1f} × {sz[2]:5.1f} mm")

    dock_colored = [
        (base_t, (71, 85, 105)),
        (ped_t, (37, 99, 235)),
        (cart_t, (245, 158, 11)),
    ]

    # Front-left-above iso looking at the room-facing robot & entry ramp!
    iso_d = np.array([-0.74, -0.52, 0.42]); iso_d /= np.linalg.norm(iso_d)
    iso_u = np.cross(np.array([0.0, 0.0, 1.0]), iso_d); iso_u /= np.linalg.norm(iso_u)
    iso_v = np.cross(iso_d, iso_u)

    beni_rev = load_open_beni_reversed(BASE_T)

    # 1. v2 Dock Only Isometric (clean sleek floor puck!)
    render_scene(dock_colored, "dock_v2_iso", iso_u, iso_v, iso_d, size=760,
                 title="BeniDock v2 (Low-Profile, No Backboard) - 198x249x42mm 1-Piece Floor Pad")

    # 2. v2 Docked Reverse-In (Room-Facing Sentry!) Isometric
    render_scene(dock_colored + robot_tris_reversed(beni_rev, folded=True), "dock_v2_sentry_iso", iso_u, iso_v, iso_d, size=760,
                 title="BeniDock v2 + Beni (Reverse-In Room-Facing Sentry) - 0W Motors, Watches Room")

    # 3. v2 Standing Approach vs Folded Side View
    render_scene(dock_colored + robot_tris_reversed(beni_rev, folded=False), "dock_v2_standing_side",
                 np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), size=760,
                 title="v2 REVERSE-IN APPROACH (STANDING): Belly clears 42mm Pedestal by +36mm | 7-deg Ramp")

    render_scene(dock_colored + robot_tris_reversed(beni_rev, folded=True), "dock_v2_folded_side",
                 np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), size=760,
                 title="v2 DOCKED & CHARGING (FOLDED): Belly on 42mm Pogo Pedestal | Zero Backboard")

    # 4. v2 Exploded View (Base + Pedestal + 6g Pogo Cartridge separated vertically so every piece is crystal clear!)
    def shift_z(tris, dz):
        return [((a[0], a[1], a[2] + dz), (b[0], b[1], b[2] + dz), (c[0], c[1], c[2] + dz)) for a, b, c in tris]

    exploded = [
        (base_t, (71, 85, 105)),
        (shift_z(ped_t, 36.0), (37, 99, 235)),
        (shift_z(cart_t, 76.0), (245, 158, 11)),
    ]
    render_scene(exploded, "dock_v2_exploded", iso_u, iso_v, iso_d, size=760,
                 title="BeniDock v2 - Exploded Modular Assembly (Baseplate + Pedestal + 6g Pogo Cartridge)")


if __name__ == "__main__":
    main()
