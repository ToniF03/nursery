#!/usr/bin/env python3
"""
Visible-boundary audit V3.

No forced one-to-one side assignment and no removal of image-frame segments.
The stored visible GT polygon is scaled into detector coordinates, then both
boundaries are compared as complete polylines. Each detector side is also
compared independently with the nearest GT polygon segment for diagnosis.

Run from the Nursery repository root:
    python tool/audit_scanner_visible_sides_v3.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def read_jsonl(path):
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["document_id"]] = row
    return rows


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def sample_segment(a, b, count):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = np.linspace(0.0, 1.0, count)
    return a[None, :] + t[:, None] * (b - a)[None, :]


def distances_to_segment(points, a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = b - a
    denom = float(v @ v)
    if denom < 1e-12:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ v) / denom, 0.0, 1.0)
    projection = a + t[:, None] * v
    return np.linalg.norm(points - projection, axis=1)


def distances_to_polyline(points, polygon):
    all_dist = []
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        all_dist.append(distances_to_segment(points, a, b))
    return np.min(np.stack(all_dist, axis=0), axis=0)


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


def summarize(values, prefix, tolerance):
    return {
        f"{prefix}_mean_px": float(np.mean(values)),
        f"{prefix}_median_px": float(np.median(values)),
        f"{prefix}_p90_px": float(np.percentile(values, 90)),
        f"{prefix}_within_3px_ratio": float(np.mean(values <= tolerance)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("ml/ocr/dataset/real_world_synthetic_v2")
    parser.add_argument("--report", type=Path, default=base / "scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json")
    parser.add_argument("--ground-truth", type=Path, default=base / "scanner_geometry_audit/geometry_test_ground_truth.jsonl")
    parser.add_argument("--output-dir", type=Path, default=base / "scanner_gradient_refinement_v7_2_test/visible_side_audit_v3")
    parser.add_argument("--documents", nargs="*", default=[
        "nursing_0002", "vitals_0017", "medication_0027",
        "medication_0026", "medication_0011", "nursing_0009",
        "nursing_0014", "laboratory_0006",
    ])
    parser.add_argument("--samples-per-edge", type=int, default=250)
    parser.add_argument("--tolerance", type=float, default=3.0)
    args = parser.parse_args()

    raw_report = json.loads(args.report.read_text(encoding="utf-8"))
    report_rows = raw_report["results"] if isinstance(raw_report, dict) else raw_report
    report = {r["document_id"]: r for r in report_rows}
    gt = read_jsonl(args.ground_truth)

    side_rows = []
    document_rows = []
    detail = []

    for doc_id in args.documents:
        if doc_id not in report or doc_id not in gt:
            raise KeyError(f"{doc_id}: missing from report or ground truth")
        r = report[doc_id]
        g = gt[doc_id]
        width, height = int(r["image_width"]), int(r["image_height"])
        gt_width, gt_height = float(g["image_width"]), float(g["image_height"])

        # Pixel-center mapping from source GT resolution to detector resolution.
        sx = (width - 1) / max(gt_width - 1, 1.0)
        sy = (height - 1) / max(gt_height - 1, 1.0)
        polygon = [(x * sx, y * sy) for x, y in map(xy, g["visible_ground_truth_polygon"])]

        c = r["initial_corners"]
        det = [
            (float(c[k]["x"]), float(c[k]["y"]))
            for k in ("top_left", "top_right", "bottom_right", "bottom_left")
        ]

        gt_edge_labels = []
        gt_samples = []
        for i, a in enumerate(polygon):
            b = polygon[(i + 1) % len(polygon)]
            gt_edge_labels.append(frame_label(a, b, width, height))
            gt_samples.append(sample_segment(a, b, args.samples_per_edge))
        gt_samples = np.concatenate(gt_samples, axis=0)

        det_samples = []
        for i, a in enumerate(det):
            b = det[(i + 1) % 4]
            pts = sample_segment(a, b, args.samples_per_edge)
            det_samples.append(pts)
            d = distances_to_polyline(pts, polygon)
            nearest_gt_edge = None
            nearest_edge_median = float("inf")
            for j, ga in enumerate(polygon):
                gb = polygon[(j + 1) % len(polygon)]
                edge_d = distances_to_segment(pts, ga, gb)
                med = float(np.median(edge_d))
                if med < nearest_edge_median:
                    nearest_edge_median = med
                    nearest_gt_edge = j
            row = {
                "document_id": doc_id,
                "initial_iou": r.get("initial_ground_truth_iou"),
                "detector_side_index": i,
                "nearest_gt_edge_index": nearest_gt_edge,
                "nearest_gt_edge_frame_label": gt_edge_labels[nearest_gt_edge],
                "detector_side_length_px": float(np.linalg.norm(np.asarray(b) - np.asarray(a))),
                **summarize(d, "detector_to_gt_boundary", args.tolerance),
            }
            side_rows.append(row)

        det_samples = np.concatenate(det_samples, axis=0)
        gt_to_det = distances_to_polyline(gt_samples, det)
        det_to_gt = distances_to_polyline(det_samples, polygon)
        global_metrics = {
            **summarize(gt_to_det, "gt_to_detector_boundary", args.tolerance),
            **summarize(det_to_gt, "detector_to_gt_boundary", args.tolerance),
            "symmetric_mean_distance_px": float((np.mean(gt_to_det) + np.mean(det_to_gt)) / 2),
            "symmetric_median_distance_px": float(np.median(np.concatenate([gt_to_det, det_to_gt]))),
            "symmetric_p90_distance_px": float(np.percentile(np.concatenate([gt_to_det, det_to_gt]), 90)),
        }
        doc_row = {
            "document_id": doc_id,
            "initial_iou": r.get("initial_ground_truth_iou"),
            "image_width": width,
            "image_height": height,
            "gt_source_width": gt_width,
            "gt_source_height": gt_height,
            "scale_x": sx,
            "scale_y": sy,
            "gt_vertex_count": len(polygon),
            "gt_frame_edge_count": sum(bool(x) for x in gt_edge_labels),
            **global_metrics,
        }
        document_rows.append(doc_row)
        detail.append({
            **doc_row,
            "gt_polygon_scaled": polygon,
            "detector_corners": det,
            "gt_edge_frame_labels": gt_edge_labels,
            "method": "Complete visible polygon boundary comparison; no frame-edge exclusion and no forced side assignment.",
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(name, rows):
        if not rows:
            return
        with (args.output_dir / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("visible_boundary_document_metrics.csv", document_rows)
    write_csv("visible_boundary_detector_sides.csv", side_rows)
    (args.output_dir / "visible_boundary_audit.json").write_text(
        json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Documents audited: {len(document_rows)}")
    print(f"Detector-side rows: {len(side_rows)}")
    print(f"Output directory: {args.output_dir}")
    print("No GT segments are discarded; no one-to-one side assignment is forced.")
    print("Review per-side nearest GT edge labels together with global boundary distances.")


if __name__ == "__main__":
    main()
