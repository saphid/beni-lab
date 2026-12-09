#!/usr/bin/env python3
"""
Exact CSG Boolean STL Builder & Automated Verification Suite for BeniDock v2
(Low-Profile, Backboard-Free, Reverse-In Room-Facing Bottom-Contact Pogo Dock).

Uses `manifold3d` (exact watertight boolean CSG, same kernel as modern OpenSCAD)
+ `trimesh` to export production-ready binary STLs with every real bore, detent,
electronics cavity, cable channel, foot recess, and microswitch pocket, then
runs automated watertightness, print-bed, and Open-Beni 3D clearance audits.
"""

import json
import math
import os
import numpy as np
import manifold3d as m3
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_DIR = os.path.join(ROOT, "stl")
OPEN_BENI_DIR = os.path.join(ROOT, "ref/open-beni/meshes")
os.makedirs(STL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Synchronized Parametric Dimensions (mm, Z-up; robot faces -X out into room)
# ---------------------------------------------------------------------------
P = {
    "wheel_outer_span": 203.0,
    "wheel_od": 78.0,
    "wheel_width": 24.0,
    "belly_flat_w": 54.0,
    "pogo_center_x": 4.0,
    "pogo_count": 2,
    "pogo_pitch_y": 18.0,
    "pogo_barrel_od": 3.2,
    "base_thick": 7.0,
    "channel_clearance": 5.0,
    "wall_thick": 6.5,
    "wall_height": 24.0,
    "funnel_extra_y": 14.0,
    "ramp_len": 50.0,
    "x_ramp_tip": -126.0,
    "x_rear_edge": 72.0,
    "wheel_x_pocket": 13.1,
    "pedestal_w": 62.0,
    "pedestal_len": 92.0,
    "pedestal_x_center": 4.0,
    "pedestal_h": 42.0,
    "cartridge_w": 42.0,
    "cartridge_len": 48.0,
    "cartridge_h": 16.0,
    "m3_insert_d": 4.6,
    "m3_clear_d": 3.4,
}


def box(x0, x1, y0, y1, z0, z1) -> m3.Manifold:
    return m3.Manifold.cube([x1 - x0, y1 - y0, z1 - z0], False).translate([x0, y0, z0])


def cyl_z(cx, cy, z0, z1, d, segs=48) -> m3.Manifold:
    return m3.Manifold.cylinder(z1 - z0, d / 2.0, d / 2.0, segs, False).translate([cx, cy, z0])


def cyl_y(cx, y0, y1, cz, d, segs=64) -> m3.Manifold:
    # Cylinder along +Z rotated -90 deg around X -> aligns along +Y
    return (
        m3.Manifold.cylinder(y1 - y0, d / 2.0, d / 2.0, segs, False)
        .rotate([-90.0, 0.0, 0.0])
        .translate([cx, y0, cz])
    )


def extrude_poly(pts_xy, z0, z1) -> m3.Manifold:
    cs = m3.CrossSection([pts_xy])
    return m3.Manifold.extrude(cs, z1 - z0).translate([0.0, 0.0, z0])


def hull_boxes(b1, b2) -> m3.Manifold:
    return m3.Manifold.hull(b1 + b2)


def build_base_v2() -> m3.Manifold:
    bt = P["base_thick"]
    wt = P["wall_thick"]
    wh = P["wall_height"]
    pocket_in_y = (P["wheel_outer_span"] + P["channel_clearance"]) / 2.0   # 104.0
    pocket_out_y = pocket_in_y + wt                                        # 110.5
    funnel_in_y = pocket_in_y + P["funnel_extra_y"]                        # 118.0
    funnel_out_y = funnel_in_y + wt                                        # 124.5 (249mm W)
    x_tip = P["x_ramp_tip"]                                                # -126.0
    x_rtop = x_tip + P["ramp_len"]                                         # -76.0
    x_neck = -24.0
    x_rear = P["x_rear_edge"]                                              # 72.0
    wx = P["wheel_x_pocket"]                                               # 13.1
    pxc = P["pedestal_x_center"]

    # 1. Main tapered floor polygon
    floor = extrude_poly([
        (x_rtop, -funnel_out_y),
        (x_neck, -pocket_out_y),
        (x_rear, -pocket_out_y),
        (x_rear, pocket_out_y),
        (x_neck, pocket_out_y),
        (x_rtop, funnel_out_y),
    ], 0.0, bt)

    # 2. Gentle ~7-deg entry ramp
    ramp = hull_boxes(
        box(x_rtop - 0.5, x_rtop, -funnel_out_y, funnel_out_y, 0.0, bt),
        box(x_tip, x_tip + 0.5, -funnel_out_y, funnel_out_y, 0.0, 1.2),
    )

    # 3. Rear low connecting lip (16mm tall — clears folded thighs by >60mm)
    rear_lip = box(x_rear - 7.0, x_rear, -pocket_out_y, pocket_out_y, 0.0, 16.0)

    solid = floor + ramp + rear_lip

    # 4. Left & right side walls, flared funnels, rear wheel chocks, inner tire ribs
    for sy in (-1.0, 1.0):
        y0, y1 = (pocket_in_y, pocket_out_y) if sy > 0 else (-pocket_out_y, -pocket_in_y)
        solid = solid + box(x_neck, x_rear, y0, y1, 0.0, wh)

        # Flared funnel guide rail
        fy_in = sy * funnel_in_y
        fy_out = sy * funnel_out_y
        py_in = sy * pocket_in_y
        py_out = sy * pocket_out_y
        b_front = box(x_rtop, x_rtop + 2.0, min(fy_in, fy_out), max(fy_in, fy_out), 0.0, 12.0)
        b_neck = box(x_neck - 2.0, x_neck, min(py_in, py_out), max(py_in, py_out), 0.0, wh)
        solid = solid + hull_boxes(b_front, b_neck)

        # Rear tire stop chock (stops rubber tire cleanly at wheel_x_pocket)
        ch_x0 = wx + P["wheel_od"] / 2.0 - 2.0
        cy0, cy1 = (pocket_in_y - P["wheel_width"] - 4.0, pocket_in_y) if sy > 0 else (-pocket_in_y, -(pocket_in_y - P["wheel_width"] - 4.0))
        solid = solid + box(ch_x0, ch_x0 + 12.0, cy0, cy1, bt, bt + 15.0)

        # Subtle inner tire-track guide rib
        solid = solid + box(wx - 42.0, wx + 40.0, sy * 72.0 - 3.0, sy * 72.0 + 3.0, bt, bt + 7.0)

    # --- SUBTRACTIONS (REAL BOOLEAN FEATURES) ---
    cuts = []
    # A. Shallow 4.5mm cylindrical tire detent pockets (keeps Beni locked in place!)
    for sy in (-1.0, 1.0):
        ty0 = sy * 91.0 - (P["wheel_width"] + 8.0) / 2.0
        ty1 = sy * 91.0 + (P["wheel_width"] + 8.0) / 2.0
        cuts.append(cyl_y(wx, ty0, ty1, bt + P["wheel_od"] / 2.0 - 4.5, P["wheel_od"] + 2.0))

    # B. Under-plate USB-C cable routing channel out the rear edge (+X)
    cuts.append(box(pxc - 10.0, x_rear + 2.0, -5.0, 5.0, -0.2, 5.2))

    # C. 4× M3 brass heat-set insert bores for pedestal attachment
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cuts.append(cyl_z(pxc + sx * 34.0, sy * 22.0, -0.2, bt + 0.5, P["m3_insert_d"]))

    # D. 6× Ø16 × 1.5 mm silicone anti-slip foot recesses
    for fx, fy in [
        (x_rear - 14.0, -92.0), (x_rear - 14.0, 92.0),
        (wx, -96.0), (wx, 96.0),
        (x_rtop + 10.0, -104.0), (x_rtop + 10.0, 104.0),
    ]:
        cuts.append(cyl_z(fx, fy, -0.2, 1.5, 16.0))

    for c in cuts:
        solid = solid - c
    return solid


def build_pedestal_v2() -> m3.Manifold:
    bt = P["base_thick"]
    ph = P["pedestal_h"]
    pw = P["pedestal_w"]
    plen = P["pedestal_len"]
    pxc = P["pedestal_x_center"]
    bfw = P["belly_flat_w"]
    cw = P["cartridge_w"]
    clen = P["cartridge_len"]
    ch = P["cartridge_h"]
    pogo_x = P["pogo_center_x"]

    # Tapered central pedestal block (Z = bt .. ph)
    body = hull_boxes(
        box(pxc - plen / 2.0, pxc + plen / 2.0, -pw / 2.0, pw / 2.0, bt, bt + 2.0),
        box(pxc - (plen - 18.0) / 2.0, pxc + (plen - 18.0) / 2.0, -(bfw + 4.0) / 2.0, (bfw + 4.0) / 2.0, ph - 2.0, ph),
    )

    # 45-deg side cradle rails matching Beni's 45-deg lower body chamfers
    for sy in (-1.0, 1.0):
        rail = (
            m3.Manifold.cube([plen - 24.0, 6.0, 4.0], True)
            .rotate([sy * -45.0, 0.0, 0.0])
            .translate([pxc, sy * (bfw / 2.0 + 2.5), ph])
        )
        body = body + rail

    # Subtractions:
    # 1. Top-loading quick-swap pogo cartridge pocket (+0.3mm clearance per side)
    body = body - box(
        pogo_x - (clen + 0.6) / 2.0, pogo_x + (clen + 0.6) / 2.0,
        -(cw + 0.6) / 2.0, (cw + 0.6) / 2.0,
        ph - ch, ph + 4.0,
    )
    # 2. Retention tab recess on top deck so cartridge sits flush
    body = body - box(
        pogo_x - (clen + 18.6) / 2.0, pogo_x + (clen + 18.6) / 2.0,
        -6.4, 6.4,
        ph - 4.2, ph + 4.0,
    )
    # 3. Hollow internal electronics cavity (CH224K PD decoy + 3A PPTC + TVS + P-MOSFET)
    body = body - box(
        pxc - (plen - 24.0) / 2.0, pxc + (plen - 24.0) / 2.0,
        -(pw - 16.0) / 2.0, (pw - 16.0) / 2.0,
        bt - 0.5, ph - ch + 1.0,
    )
    # 4. 4× M3 mounting clearance holes into baseplate (counterbored from bottom/inside)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            body = body - cyl_z(pxc + sx * 34.0, sy * 22.0, bt - 0.5, bt + 14.0, P["m3_clear_d"])
    # 5. 2× M3 heat-set bores for securing Pogo Cartridge
    for sx in (-1.0, 1.0):
        body = body - cyl_z(pogo_x + sx * (clen / 2.0 + 5.0), 0.0, ph - 12.0, ph + 1.0, P["m3_insert_d"])

    return body


def build_pogo_cartridge_v2() -> m3.Manifold:
    ph = P["pedestal_h"]
    cw = P["cartridge_w"]
    clen = P["cartridge_len"]
    ch = P["cartridge_h"]
    px = P["pogo_center_x"]

    cart = box(px - clen / 2.0, px + clen / 2.0, -cw / 2.0, cw / 2.0, ph - ch, ph)
    tabs = box(px - (clen + 18.0) / 2.0, px + (clen + 18.0) / 2.0, -6.0, 6.0, ph - 4.0, ph)
    cart = cart + tabs

    # Press-fit / solder-cup pogo pin through-bores
    n = P["pogo_count"]
    for i in range(n):
        oy = (i - (n - 1) / 2.0) * P["pogo_pitch_y"]
        cart = cart - cyl_z(px, oy, ph - ch - 1.0, ph + 1.0, P["pogo_barrel_od"])

    # Recessed SPDT weight-actuated presence microswitch plunger pocket (0V safety interlock!)
    cart = cart - box(px - 14.0 - 6.5, px - 14.0 + 6.5, -3.1, 3.1, ph - ch - 1.0, ph + 1.0)

    # 2× M3 retention screw clearance holes
    for sx in (-1.0, 1.0):
        cart = cart - cyl_z(px + sx * (clen / 2.0 + 5.0), 0.0, ph - 5.0, ph + 1.0, P["m3_clear_d"])

    return cart


def manifold_to_trimesh(man: m3.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def main():
    base_m = build_base_v2()
    ped_m = build_pedestal_v2()
    cart_m = build_pogo_cartridge_v2()
    full_m = base_m + ped_m + cart_m

    parts = [
        ("beni_dock_v2_base.stl", base_m),
        ("beni_dock_v2_pedestal.stl", ped_m),
        ("beni_dock_v2_pogo_cartridge.stl", cart_m),
        ("beni_dock_v2_full_assembly.stl", full_m),
    ]

    petg_density = 1.27  # g/cm^3 (effective ~0.42× solid at 4 walls / 20% gyroid -> ~0.55 g/cm^3)
    report = {"parts": {}, "clearances": {}}
    print("=== EXACT MANIFOLD3D CSG EXPORT & PRINTABILITY AUDIT ===")
    for fn, man in parts:
        tm = manifold_to_trimesh(man)
        out_path = os.path.join(STL_DIR, fn)
        tm.export(out_path, file_type="stl")
        bounds = tm.bounds
        sz = bounds[1] - bounds[0]
        vol_cm3 = float(tm.volume) / 1000.0
        est_g = vol_cm3 * 0.55  # 20% gyroid + 4 perimeters PETG heuristic
        wt = bool(tm.is_watertight)
        wc = bool(tm.is_winding_consistent)
        status = "PASS" if (wt and wc and sz[0] <= 250.0 and sz[1] <= 252.0) else "CHECK"
        print(
            f"  [{status}] {fn:32s} tris={len(tm.faces):5d} | "
            f"{sz[0]:5.1f}×{sz[1]:5.1f}×{sz[2]:4.1f} mm | "
            f"vol={vol_cm3:5.1f} cm³ (~{est_g:4.0f}g PETG) | watertight={wt}"
        )
        report["parts"][fn] = {
            "triangles": int(len(tm.faces)),
            "size_mm": [round(float(x), 2) for x in sz],
            "volume_cm3": round(vol_cm3, 2),
            "est_petg_g": round(est_g, 1),
            "watertight": wt,
            "winding_consistent": wc,
        }

    # --- Real 3D Clearance Verification vs Official Open-Beni Meshes (Reverse-In) ---
    base_obj = trimesh.load(os.path.join(OPEN_BENI_DIR, "VIS_base_link_00_BASE_VIS.obj"), force="mesh")
    l2_obj = trimesh.load(os.path.join(OPEN_BENI_DIR, "VIS_L2_Link_00_L1_VIS.obj"), force="mesh")
    lw_obj = trimesh.load(os.path.join(OPEN_BENI_DIR, "VIS_LW_Link_00_LW_VIS.obj"), force="mesh")

    def to_rev_dock(mesh_obj, z_shift):
        v = np.asarray(mesh_obj.vertices, dtype=np.float64) * 1000.0
        return np.column_stack([-v[:, 0], v[:, 2], v[:, 1] + z_shift])

    vb = to_rev_dock(base_obj, P["base_thick"])
    vl2 = to_rev_dock(l2_obj, P["base_thick"])
    vlw = to_rev_dock(lw_obj, P["base_thick"])

    belly_z = float(vb[:, 2].min())
    shin_in = float(np.abs(vl2[:, 1]).min())
    wheel_out = float(np.abs(vlw[:, 1]).max())
    wheel_in = float(np.abs(vlw[:, 1]).min())
    pocket_in = (P["wheel_outer_span"] + P["channel_clearance"]) / 2.0
    funnel_in = pocket_in + P["funnel_extra_y"]

    checks = {
        "standing_belly_above_pedestal_mm": round(belly_z - P["pedestal_h"], 2),
        "shin_to_pedestal_lateral_per_side_mm": round(shin_in - P["pedestal_w"] / 2.0, 2),
        "wheel_to_pocket_wall_per_side_mm": round(pocket_in - wheel_out, 2),
        "wheel_to_funnel_mouth_per_side_mm": round(funnel_in - wheel_out, 2),
        "wheel_to_inner_rib_per_side_mm": round(wheel_in - 75.0, 2),
        "base_pedestal_interference_cm3": round(float((base_m ^ ped_m).volume()) / 1000.0, 4),
        "pedestal_cartridge_interference_cm3": round(float((ped_m ^ cart_m).volume()) / 1000.0, 4),
    }
    report["clearances"] = checks
    print("\n=== AUTOMATED CSG INTERFERENCE & OPEN-BENI CLEARANCE AUDIT ===")
    for k, v in checks.items():
        print(f"  {k:42s}: {v}")

    rep_path = os.path.join(ROOT, "docs/csg_verification_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved verification report: {rep_path}")


if __name__ == "__main__":
    main()
