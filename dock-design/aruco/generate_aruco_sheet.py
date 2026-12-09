#!/usr/bin/env python3
"""
Generate exact 1:1 millimeter-calibrated A4 vector PDF sheets of OpenCV
DICT_4X4_50 ArUco tags for Beni room localization & docking, plus
round-trip OpenCV detection & millimeter-scale verification.
"""

import json
import math
import os
import sys
import numpy as np
import cv2

MM_TO_PT = 72.0 / 25.4
PAGE_W_MM = 210.0  # A4 width
PAGE_H_MM = 297.0  # A4 height

# Tag layout: (page_idx, id, size_mm, role, cx_mm, cy_mm_from_top)
# Each cut card includes a full 1-bit white quiet border on all 4 sides
# plus a 5mm bottom caption strip OUTSIDE the quiet zone.
LAYOUT = [
    # --- PAGE 1: Dock + Primary Room Pack (IDs 0..6) ---
    # Row 1: 1× 80mm (ID 0: y=13.7..124.5mm) + 1× 60mm (ID 1: y=27.0..111.2mm)
    (0, 0, 80.0, "primary_room_or_dock", 62.0, 67.0),
    (0, 1, 60.0, "room_baseboard",       160.0, 67.0),

    # Row 2: 2× 60mm (ID 2, ID 3: y=130.0..214.2mm) -> +5.5mm clean gap below Row 1
    (0, 2, 60.0, "room_baseboard",       62.0, 170.0),
    (0, 3, 60.0, "room_baseboard",       148.0, 170.0),

    # Row 3: 3× 40mm (ID 4 & ID 5 = matched dock pair, ID 6 = doorway: y=219.3..276.9mm)
    (0, 4, 40.0, "dock_pair_left",       48.0, 246.0),
    (0, 5, 40.0, "dock_pair_right",      105.0, 246.0),
    (0, 6, 40.0, "doorway_jamb",         162.0, 246.0),

    # --- PAGE 2: Extended Room Baseboard + Dock-Lip Pack (IDs 7..17) ---
    # Row 1: 2× 60mm (y=14.0..98.2mm)
    (1, 7, 60.0, "room_baseboard",       62.0, 54.0),
    (1, 8, 60.0, "room_baseboard",       148.0, 54.0),

    # Row 2: 2× 60mm (y=101.0..185.2mm)
    (1, 9,  60.0, "room_baseboard",      62.0, 141.0),
    (1, 10, 60.0, "room_baseboard",      148.0, 141.0),

    # Row 3: 3× 40mm (y=187.3..244.9mm)
    (1, 11, 40.0, "doorway_or_dock",     48.0, 214.0),
    (1, 12, 40.0, "doorway_or_dock",     105.0, 214.0),
    (1, 13, 40.0, "doorway_or_dock",     162.0, 214.0),

    # Row 4: 4× 25mm (y=247.3..284.8mm — clean gap above 290mm ruler!)
    (1, 14, 25.0, "dock_lip_micro",      42.0, 264.0),
    (1, 15, 25.0, "dock_lip_micro",      84.0, 264.0),
    (1, 16, 25.0, "dock_lip_micro",      126.0, 264.0),
    (1, 17, 25.0, "dock_lip_micro",      168.0, 264.0),
]


def pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def get_marker_grid(aruco_dict, marker_id: int) -> np.ndarray:
    """Return 6×6 uint8 grid (0=black, 255=white) for DICT_4X4_50."""
    img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6)
    return img


def build_page_stream(page_idx: int, grids: dict[int, np.ndarray]) -> str:
    cmds: list[str] = []

    def y_pdf(y_top_mm: float) -> float:
        return (PAGE_H_MM - y_top_mm) * MM_TO_PT

    def rect_mm(x_mm: float, y_top_mm: float, w_mm: float, h_mm: float, fill: bool = True, stroke: bool = False):
        x = x_mm * MM_TO_PT
        y = (PAGE_H_MM - (y_top_mm + h_mm)) * MM_TO_PT
        w = w_mm * MM_TO_PT
        h = h_mm * MM_TO_PT
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        cmds.append(f"{x:.3f} {y:.3f} {w:.3f} {h:.3f} re {op}")

    def text_mm(x_mm: float, y_top_mm: float, text: str, size_pt: float = 7.5, gray: float = 0.45):
        cmds.append(f"BT {gray:.2f} g /F1 {size_pt:.1f} Tf {x_mm*MM_TO_PT:.3f} {y_pdf(y_top_mm):.3f} Td ({pdf_escape(text)}) Tj ET")

    # Subtle page header at very top margin
    title = (
        f"Beni ArUco Localization Pack - Sheet {page_idx + 1}/2  |  OpenCV DICT_4X4_50  |  "
        f"Print at 100% Scale (A4, No Fit-to-Page)  |  Mount 12-28 cm above floor"
    )
    text_mm(10.0, 9.0, title, size_pt=7.5, gray=0.40)

    # Render tags on this page
    for p, tid, size_mm, role, cx_mm, cy_mm in LAYOUT:
        if p != page_idx:
            continue
        grid = grids[tid]  # 6x6
        cell_mm = size_mm / 6.0
        quiet_mm = cell_mm  # full 1-bit quiet zone on all 4 sides
        caption_mm = 4.2    # caption strip strictly outside quiet zone

        # Black marker square bounds (centered at cx_mm, cy_mm)
        mx0 = cx_mm - size_mm / 2.0
        my0 = cy_mm - size_mm / 2.0

        # Outer cut-line bounds (includes quiet zone + bottom caption)
        cut_x0 = mx0 - quiet_mm
        cut_y0 = my0 - quiet_mm
        cut_w = size_mm + 2.0 * quiet_mm
        cut_h = size_mm + 2.0 * quiet_mm + caption_mm

        # Draw faint dashed cut guide around the quiet-zone card
        cmds.append("q 0.72 G 0.45 w [3 3] 0 d")
        rect_mm(cut_x0, cut_y0, cut_w, cut_h, fill=False, stroke=True)
        cmds.append("Q")

        # Draw exact vector black squares for each 0-cell (0.16mm overlap eliminates hairline anti-aliasing seams)
        cmds.append("q 0 g")
        eps = 0.16
        for r in range(6):
            for c in range(6):
                if grid[r, c] == 0:
                    rect_mm(
                        mx0 + c * cell_mm - eps / 2.0,
                        my0 + r * cell_mm - eps / 2.0,
                        cell_mm + eps,
                        cell_mm + eps,
                        fill=True,
                        stroke=False,
                    )
        cmds.append("Q")

        # Small crisp ID & size caption at bottom of cut card (outside quiet zone)
        lbl = f"ID {tid:02d} | {int(size_mm)}mm | 4x4_50"
        fs = 6.0 if size_mm <= 25.0 else 7.0
        text_mm(cut_x0 + 1.5, cut_y0 + cut_h - 1.2, lbl, size_pt=fs, gray=0.42)

    # Bottom 100mm scale verification ruler (y = 290 mm)
    rx0, ry0 = 15.0, 290.0
    cmds.append("q 0.25 G 0.7 w")
    # Horizontal bar 0..100mm
    cmds.append(f"{rx0*MM_TO_PT:.3f} {y_pdf(ry0):.3f} m {(rx0+100.0)*MM_TO_PT:.3f} {y_pdf(ry0):.3f} l S")
    for tick_mm in range(0, 101, 10):
        th = 3.0 if (tick_mm % 50 == 0) else 1.8
        tx = (rx0 + tick_mm) * MM_TO_PT
        cmds.append(f"{tx:.3f} {y_pdf(ry0):.3f} m {tx:.3f} {y_pdf(ry0 - th):.3f} l S")
    cmds.append("Q")
    text_mm(rx0 - 1.0, ry0 + 3.2, "0", size_pt=6.5, gray=0.30)
    text_mm(rx0 + 47.0, ry0 + 3.2, "50mm", size_pt=6.5, gray=0.30)
    text_mm(rx0 + 95.0, ry0 + 3.2, "100mm", size_pt=6.5, gray=0.30)
    text_mm(132.0, ry0 + 3.2, "Cut on dashed lines (keeps quiet border)", size_pt=6.5, gray=0.45)

    return "\n".join(cmds)


def write_pdf(path: str, page_streams: list[str]) -> None:
    """Write a minimal, standards-compliant vector PDF with Helvetica font."""
    objects: list[bytes] = []

    def add_obj(body: bytes | str) -> int:
        if isinstance(body, str):
            body = body.encode("latin-1")
        objects.append(body)
        return len(objects)

    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id_placeholder = add_obj("")  # object 2 -> replaced below

    page_ids = []
    for stream_str in page_streams:
        sbytes = stream_str.encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(sbytes)} >>\nstream\n".encode("latin-1") + sbytes + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id_placeholder} 0 R "
            f"/MediaBox [0 0 {PAGE_W_MM*MM_TO_PT:.4f} {PAGE_H_MM*MM_TO_PT:.4f}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id_placeholder - 1] = (
        f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_ids)} >>"
    ).encode("latin-1")
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id_placeholder} 0 R >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("latin-1"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    with open(path, "wb") as f:
        f.write(out)


def render_and_verify_pages(out_dir: str, grids: dict[int, np.ndarray], aruco_dict) -> None:
    """Render exact 150-DPI twin PNGs and run OpenCV ArUco detection to verify all 18 tags."""
    px_per_mm = 150.0 / 25.4
    W = int(round(PAGE_W_MM * px_per_mm))
    H = int(round(PAGE_H_MM * px_per_mm))

    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    all_found: dict[int, float] = {}

    for page_idx in (0, 1):
        img = np.full((H, W, 3), 255, dtype=np.uint8)
        expected_on_page = []
        for p, tid, size_mm, role, cx_mm, cy_mm in LAYOUT:
            if p != page_idx:
                continue
            expected_on_page.append((tid, size_mm))
            grid = grids[tid]
            cell_mm = size_mm / 6.0
            quiet_mm = cell_mm
            mx0 = cx_mm - size_mm / 2.0
            my0 = cy_mm - size_mm / 2.0

            # Draw faint cut rectangle
            cx0 = int(round((mx0 - quiet_mm) * px_per_mm))
            cy0 = int(round((my0 - quiet_mm) * px_per_mm))
            cx1 = int(round((mx0 + size_mm + quiet_mm) * px_per_mm))
            cy1 = int(round((my0 + size_mm + quiet_mm + 4.2) * px_per_mm))
            cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (190, 190, 190), 1)

            # Draw black squares
            for r in range(6):
                for c in range(6):
                    if grid[r, c] == 0:
                        x0 = int(round((mx0 + c * cell_mm) * px_per_mm))
                        y0 = int(round((my0 + r * cell_mm) * px_per_mm))
                        x1 = int(round((mx0 + (c + 1) * cell_mm) * px_per_mm))
                        y1 = int(round((my0 + (r + 1) * cell_mm) * px_per_mm))
                        img[y0:y1, x0:x1] = 0

            cv2.putText(
                img,
                f"ID {tid:02d} | {int(size_mm)}mm",
                (cx0 + 6, cy1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (110, 110, 110),
                1,
                cv2.LINE_AA,
            )

        # Draw 100mm scale bar
        rx0 = int(round(15.0 * px_per_mm))
        ry0 = int(round(290.0 * px_per_mm))
        rx1 = int(round(115.0 * px_per_mm))
        cv2.line(img, (rx0, ry0), (rx1, ry0), (60, 60, 60), 2)
        for t in range(0, 101, 10):
            tx = int(round((15.0 + t) * px_per_mm))
            th = int(round((3.5 if t % 50 == 0 else 2.0) * px_per_mm))
            cv2.line(img, (tx, ry0), (tx, ry0 - th), (60, 60, 60), 2)
        cv2.putText(img, "0         50mm        100mm SCALE CHECK", (rx0, ry0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1, cv2.LINE_AA)

        # Verify OpenCV detection on this page!
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        found = {}
        if ids is not None:
            for c_arr, mid in zip(corners, ids.flatten()):
                pts = c_arr[0]
                side_px = float(np.mean([
                    np.linalg.norm(pts[1] - pts[0]),
                    np.linalg.norm(pts[2] - pts[1]),
                    np.linalg.norm(pts[3] - pts[2]),
                    np.linalg.norm(pts[0] - pts[3]),
                ]))
                found[int(mid)] = side_px / px_per_mm

        for tid, nom_mm in expected_on_page:
            assert tid in found, f"FAILED: Tag ID {tid} not detected on page {page_idx+1}!"
            err_mm = abs(found[tid] - nom_mm)
            assert err_mm < 0.6, f"FAILED: Tag ID {tid} scale error {err_mm:.2f} mm!"
            all_found[tid] = found[tid]
        assert len(found) == len(expected_on_page), f"Unexpected extra detections on page {page_idx+1}: {found}"

        png_path = os.path.join(out_dir, f"aruco_sheet_page{page_idx + 1}.png")
        cv2.imwrite(png_path, img)
        print(f"[PASS] Page {page_idx+1}: {len(found)}/{len(expected_on_page)} tags decoded cleanly -> {png_path}")

    print(f"[PASS] ALL {len(all_found)}/18 DICT_4X4_50 tags verified with <0.6mm scale error!")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    grids = {tid: get_marker_grid(aruco_dict, tid) for _, tid, *_ in LAYOUT}

    streams = [build_page_stream(0, grids), build_page_stream(1, grids)]
    pdf_path = os.path.join(out_dir, "beni_aruco_tags_a4.pdf")
    write_pdf(pdf_path, streams)
    print(f"Wrote vector A4 PDF: {pdf_path} ({os.path.getsize(pdf_path)} bytes)")

    # Write machine-readable catalog for beni-droid
    catalog = {
        "dictionary": "DICT_4X4_50",
        "paper": "A4",
        "tags": {
            str(tid): {"id": tid, "size_m": round(size_mm / 1000.0, 4), "size_mm": size_mm, "role": role, "sheet": p + 1}
            for p, tid, size_mm, role, _, _ in LAYOUT
        },
    }
    cat_path = os.path.join(out_dir, "aruco_tag_catalog.json")
    with open(cat_path, "w") as f:
        json.dump(catalog, f, indent=2)
    print(f"Wrote tag catalog:   {cat_path}")

    render_and_verify_pages(out_dir, grids, aruco_dict)


if __name__ == "__main__":
    main()
