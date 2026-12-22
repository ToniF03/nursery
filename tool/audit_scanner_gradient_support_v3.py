#!/usr/bin/env python3
"""
Ground-truth-aware Sobel gradient audit for Nursery document scanner.

Samples Sobel magnitude along the visible GT boundary and the detector's
initial quadrilateral. GT coordinates are scaled from source-image resolution
to detector resolution using pixel-center mapping. Image-frame GT segments are
retained but labelled separately because they may be clipped page boundaries.

Run from the Nursery repository root:
python tool/audit_scanner_gradient_support_v3.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DOC_IDS = (
    "nursing_0002",
    "vitals_0017",
    "laboratory_0006",
)


def xy(p: Any) -> tuple[float, float]:
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def load_gt(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["document_id"]] = row
    return rows


def load_report(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("results", raw.get("documents", []))
    if isinstance(rows, dict):
        return {str(k): v for k, v in rows.items()}
    return {r["document_id"]: r for r in rows}


def frame_label(a, b, width, height, eps=1.5):
    if abs(a[0]) <= eps and abs(b[0]) <= eps:
        return "left"
    if abs(a[0] - (width - 1)) <= eps and abs(b[0] - (width - 1)) <= eps:
        return "right"
    if abs(a[1]) <= eps and abs(b[1]) <= eps:
        return "top"
    if abs(a[1] - (height - 1)) <= eps and abs(b[1] - (height - 1)) <= eps:
        return "bottom"
    return ""


def sample_side(mag: np.ndarray, a, b, radius: int, count: int):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    # Consistent unit normal for the directed segment.
    nx, ny = -dy / length, dx / length
    h, w = mag.shape
    offsets = np.arange(-radius, radius + 1, dtype=int)
    result = []
    for idx, t in enumerate(np.linspace(0.02, 0.98, count)):
        x, y = a[0] + t * dx, a[1] + t * dy
        xs = np.rint(x + offsets * nx).astype(int)
        ys = np.rint(y + offsets * ny).astype(int)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(valid):
            continue
        vals = mag[ys[valid], xs[valid]].astype(float)
        valid_offsets = offsets[valid]
        best = int(np.argmax(vals))
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        result.append({
            "sample_index": idx,
            "t": float(t),
            "gradient_on_boundary": float(mag[iy, ix]),
            "peak_gradient": float(vals[best]),
            "peak_offset_px": int(valid_offsets[best]),
        })
    return result


def main():
    base = Path("ml/ocr/dataset/real_world_synthetic_v2")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sobel-dir", type=Path, default=base / "scanner_gradient_refinement_v7_2_test")
    ap.add_argument("--report", type=Path, default=base / "scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json")
    ap.add_argument("--ground-truth", type=Path, default=base / "scanner_geometry_audit/geometry_test_ground_truth.jsonl")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--radius", type=int, default=30)
    ap.add_argument("--samples-per-side", type=int, default=180)
    ap.add_argument("--documents", nargs="*", default=list(DOC_IDS))
    args = ap.parse_args()

    out = args.output_dir or (args.sobel_dir / "gradient_support_v3")
    out.mkdir(parents=True, exist_ok=True)
    gt_map, report_map = load_gt(args.ground_truth), load_report(args.report)
    summaries, samples_out = [], []

    for doc_id in args.documents:
        if doc_id not in gt_map or doc_id not in report_map:
            raise SystemExit(f"{doc_id}: missing GT/report record")
        row, report = gt_map[doc_id], report_map[doc_id]
        width, height = int(report["image_width"]), int(report["image_height"])
        src_w, src_h = float(row["image_width"]), float(row["image_height"])
        sx = (width - 1) / max(src_w - 1, 1.0)
        sy = (height - 1) / max(src_h - 1, 1.0)
        gt_poly = [(x * sx, y * sy) for x, y in
                   map(xy, row["visible_ground_truth_polygon"])]
        c = report["initial_corners"]
        det_poly = [(float(c[k]["x"]), float(c[k]["y"])) for k in
                    ("top_left", "top_right", "bottom_right", "bottom_left")]

        image_path = args.sobel_dir / doc_id / "sobel_magnitude.png"
        if not image_path.exists():
            raise SystemExit(f"Missing Sobel image: {image_path}")
        mag = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        if mag.shape != (height, width):
            raise SystemExit(
                f"{doc_id}: Sobel dimensions {mag.shape[1]}x{mag.shape[0]} "
                f"do not match report {width}x{height}"
            )

        for boundary_name, poly in (("ground_truth", gt_poly),
                                    ("detector", det_poly)):
            for side_idx, a in enumerate(poly):
                b = poly[(side_idx + 1) % len(poly)]
                label = frame_label(a, b, width, height) if boundary_name == "ground_truth" else ""
                side_samples = sample_side(mag, a, b, args.radius, args.samples_per_side)
                if not side_samples:
                    continue
                peaks = np.array([s["peak_gradient"] for s in side_samples])
                offsets = np.array([s["peak_offset_px"] for s in side_samples], dtype=float)
                on_line = np.array([s["gradient_on_boundary"] for s in side_samples])
                summaries.append({
                    "document_id": doc_id,
                    "boundary": boundary_name,
                    "side_index": side_idx,
                    "gt_frame_edge": label,
                    "side_length_px": math.dist(a, b),
                    "median_gradient_on_boundary": float(np.median(on_line)),
                    "median_local_peak_gradient": float(np.median(peaks)),
                    "p90_local_peak_gradient": float(np.percentile(peaks, 90)),
                    "peak_ge_80_ratio": float(np.mean(peaks >= 80)),
                    "peak_ge_120_ratio": float(np.mean(peaks >= 120)),
                    "median_signed_peak_offset_px": float(np.median(offsets)),
                    "median_abs_peak_offset_px": float(np.median(np.abs(offsets))),
                    "peak_within_3px_ratio": float(np.mean(np.abs(offsets) <= 3)),
                    "sample_count": len(side_samples),
                })
                for s in side_samples:
                    samples_out.append({
                        "document_id": doc_id,
                        "boundary": boundary_name,
                        "side_index": side_idx,
                        "gt_frame_edge": label,
                        **s,
                    })

    def write_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(out / "gradient_support_summary_v3.csv", summaries)
    write_csv(out / "gradient_support_samples_v3.csv", samples_out)
    (out / "gradient_support_metadata_v3.json").write_text(json.dumps({
        "documents": list(args.documents),
        "radius_px": args.radius,
        "samples_per_side": args.samples_per_side,
        "gt_to_detector_scale": "pixel-center mapping: (detector_dim-1)/(source_dim-1)",
        "frame_edges": "retained and explicitly labelled; interpret separately",
        "note": "Peak offset is signed relative to each polygon segment's directed normal."
    }, indent=2), encoding="utf-8")

    print(f"Audited documents: {len(args.documents)}")
    print(f"Summary rows: {len(summaries)}")
    print(f"Sample rows: {len(samples_out)}")
    print(f"Output: {out}")
    print("Compare ground_truth vs detector rows; interpret GT frame edges separately.")


if __name__ == "__main__":
    main()
