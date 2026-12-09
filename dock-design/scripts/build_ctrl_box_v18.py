#!/usr/bin/env python3
"""
BeniDock v18 control box: the v16 108 x 78 x 28 mm pod without the unused +Y ESP32 USB-C window, plus a
fit check of the v18 eFuse base connectors against the remaining wall cutouts.
Outputs stl/beni_dock_v18_ctrl_box.stl and stl/beni_dock_v18_ctrl_lid.stl (lid unchanged from v16).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_dock_v16 as v16  # noqa: E402
import generate_modular_base_v18 as v18  # noqa: E402


def main() -> None:
    v16.refresh_derived_z()
    pod_m, lid_m = v16.build_external_control_pod_v13(esp32_window=False, pcb_clear_xy=(88.0, 60.0))
    out = {}
    for fn, man in (("beni_dock_v18_ctrl_box.stl", pod_m), ("beni_dock_v18_ctrl_lid.stl", lid_m)):
        tm = v16.rest_on_z0(v16.to_trimesh(man))
        require_watertight = tm.is_watertight
        if not require_watertight:
            raise RuntimeError(f"{fn} is not watertight")
        tm.export(os.path.join(ROOT, "stl", fn))
        out[fn] = {"watertight": True, "extents_mm": [round(float(v), 2) for v in tm.extents]}

    # Y-alignment check only (board centre (44, 30) sits at box (0, 0); PCB top at Z = 10.1 mm).
    # Full plug insertion with the lid fitted still needs a physical check on the printed box (spec Gate 0).
    G = v16.G
    L, W, t = G["ctrl_box_len"], G["ctrl_box_w"], G["ctrl_box_wall"]
    _, _, comps = v18.build_modular_base_v18()
    pos = {c.ref: (c.x - 44.0, c.y - 30.0) for c in comps}
    cut = {
        "J1 (+X wall, Y -17.5..-2.5)": (pos["J1"][1], -17.5, -2.5, 9.0),     # DC-005 body ~9 mm wide
        "J2 (-X wall, Y -16.5..-0.5)": (pos["J2"][1], -16.5, -0.5, 13.3),    # XT30 full footprint envelope
        "J3 (-X wall, Y 2.0..22.0)": (pos["J3"][1], 2.0, 22.0, 14.9),        # 5P JST-XH ~14.9 mm wide
    }
    fit = {}
    for k, (yc, lo, hi, width) in cut.items():
        margin = min(yc - width / 2.0 - lo, hi - (yc + width / 2.0))
        fit[k] = {"connector_centre_y_mm": round(yc, 2), "side_margin_mm": round(margin, 2)}
        if margin < 0.5:
            raise RuntimeError(f"{k}: connector does not clear its cutout (margin {margin:.2f} mm)")
    fit["usb_c_window_+Y"] = "removed (v18 has no USB-C)"
    fit["board_edge_to_inner_wall_x_mm"] = round(L / 2.0 - t - 44.0, 2)
    # Lid-boss clearance to the PCB outline (bosses Ø8 at ±(L/2-t-3.5), ±(W/2-t-3.5)); shaved to board + 0.6 mm
    bx, by = L / 2.0 - t - 3.5, W / 2.0 - t - 3.5
    corner_gap = math.hypot(bx - 44.0, by - 30.0) - 4.0
    fit["pcb_corner_to_unshaved_boss_mm"] = round(corner_gap, 2)
    fit["boss_shaved_to_board_plus_mm"] = 0.6
    fit["note"] = "Y-alignment and drop-in clearance only; verify plug insertion with the lid on (Gate 0)."
    out["connector_fit_y_alignment"] = fit
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
