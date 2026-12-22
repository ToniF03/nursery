#!/usr/bin/env python3
"""
Corrected scanner side audit.

Uses the stored visible_ground_truth_polygon directly. It does NOT reconstruct
the original page rectangle from the image canvas. Polygon edges lying on the
image frame are classified as crop/frame edges and excluded from physical-page
side matching, while the complete visible polygon remains the IoU reference.

Run from the Nursery repository root:
    python tool/audit_scanner_visible_sides.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                result[row["document_id"]] = row
    return result


def point_xy(p: Any) -> tuple[float, float]:
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def is_frame_edge(a, b, width, height, eps=1.5) -> str | None:
    """Return which image-frame boundary contains this segment, if any."""
    if abs(a[0]) <= eps and abs(b[0]) <= eps:
        return "left"
    if abs(a[0] - (width - 1)) <= eps and abs(b[0] - (width - 1)) <= eps:
        return "right"
    if abs(a[1]) <= eps and abs(b[1]) <= eps:
        return "top"
    if abs(a[1] - (height - 1)) <= eps and abs(b[1] - (height - 1)) <= eps:
        return "bottom"
    return None


def sample_segment(a, b, count=200):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = np.linspace(0.0, 1.0, count)
    return a[None, :] + t[:, None] * (b - a)[None, :]


def directed_distances(points, a, b):
    """Distance from each point to the finite segment a-b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = b - a
    denom = float(np.dot(v, v))
    if denom <= 1e-12:
        return np.linalg.norm(points - a[None, :], axis=1)
    t = np.clip(((points - a[None, :]) @ v) / denom, 0.0, 1.0)
    projection = a[None, :] + t[:, None] * v[None, :]
    return np.linalg.norm(points - projection, axis=1)


def compare_segments(gt_a, gt_b, det_a, det_b, tolerance=3.0):
    gt_samples = sample_segment(gt_a, gt_b)
    det_samples = sample_segment(det_a, det_b)
    gt_to_det = directed_distances(gt_samples, det_a, det_b)
    det_to_gt = directed_distances(det_samples, gt_a, gt_b)
    combined = np.concatenate([gt_to_det, det_to_gt])
    return {
        "gt_to_detection_mean_px": float(np.mean(gt_to_det)),
        "detection_to_gt_mean_px": float(np.mean(det_to_gt)),
        "symmetric_mean_distance_px": float(np.mean(combined)),
        "symmetric_median_distance_px": float(np.median(combined)),
        "symmetric_p90_distance_px": float(np.percentile(combined, 90)),
        "gt_coverage_within_3px": float(np.mean(gt_to_det <= tolerance)),
        "detector_coverage_within_3px": float(np.mean(det_to_gt <= tolerance)),
        "gt_visible_length_px": float(np.linalg.norm(np.asarray(gt_b) - np.asarray(gt_a))),
        "detector_length_px": float(np.linalg.norm(np.asarray(det_b) - np.asarray(det_a))),
    }


def angle_difference(a, b, c, d):
    u = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    v = np.asarray(d, dtype=float) - np.asarray(c, dtype=float)
    au = math.degrees(math.atan2(u[1], u[0])) % 180.0
    av = math.degrees(math.atan2(v[1], v[0])) % 180.0
    diff = abs(au - av)
    return min(diff, 180.0 - diff)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    base = Path("ml/ocr/dataset/real_world_synthetic_v2")
    ap.add_argument("--report", type=Path, default=base / "scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json")
    ap.add_argument("--ground-truth", type=Path, default=base / "scanner_geometry_audit/geometry_test_ground_truth.jsonl")
    ap.add_argument("--output-dir", type=Path, default=base / "scanner_gradient_refinement_v7_2_test/visible_side_audit_v2")
    ap.add_argument("--documents", nargs="*", default=[
        "nursing_0002", "vitals_0017", "medication_0027",
        "medication_0026", "medication_0011", "nursing_0009",
        "nursing_0014", "laboratory_0006",
    ])
    ap.add_argument("--frame-epsilon", type=float, default=1.5)
    ap.add_argument("--samples", type=int, default=200)
    args = ap.parse_args()

    report_data = json.loads(args.report.read_text(encoding="utf-8"))
    report_rows = report_data["results"] if isinstance(report_data, dict) else report_data
    report_by_id = {r["document_id"]: r for r in report_rows}
    gt_by_id = read_jsonl(args.ground_truth)

    pair_rows = []
    assignment_rows = []
    detail_json = []

    for doc_id in args.documents:
        if doc_id not in report_by_id or doc_id not in gt_by_id:
            raise KeyError(f"{doc_id}: missing from report or ground truth")
        r, gt = report_by_id[doc_id], gt_by_id[doc_id]
        width = int(r["image_width"])
        height = int(r["image_height"])

        # Keep the stored clipped polygon as the authoritative visible GT.
        # Ground truth is stored at source resolution (typically 1275x1800),
        # while the detector report may use a resized image (e.g. 708x1000).
        # Transform GT pixel coordinates into the detector/report coordinate space.
        gt_width = float(gt.get("image_width", width))
        gt_height = float(gt.get("image_height", height))
        scale_x = (width - 1) / max(gt_width - 1, 1.0)
        scale_y = (height - 1) / max(gt_height - 1, 1.0)
        polygon = [
            (point_xy(p)[0] * scale_x, point_xy(p)[1] * scale_y)
            for p in gt["visible_ground_truth_polygon"]
        ]
        gt_edges = []
        frame_edges = []
        for i, a in enumerate(polygon):
            b = polygon[(i + 1) % len(polygon)]
            frame = is_frame_edge(a, b, width, height, args.frame_epsilon)
            edge = {"gt_edge_index": i, "a": a, "b": b, "frame_boundary": frame}
            (frame_edges if frame else gt_edges).append(edge)

        corners = r["initial_corners"]
        det_points = [
            (float(corners[k]["x"]), float(corners[k]["y"]))
            for k in ("top_left", "top_right", "bottom_right", "bottom_left")
        ]
        det_edges = [
            {"detector_side_index": i, "a": det_points[i], "b": det_points[(i + 1) % 4]}
            for i in range(4)
        ]

        if len(gt_edges) < 4:
            raise ValueError(
                f"{doc_id}: only {len(gt_edges)} non-frame GT edges found; "
                "inspect polygon ordering/classification before interpreting results."
            )

        # Pair each detector side to a distinct visible physical GT side.
        # Evaluate every 4-edge combination and all assignments.
        best = None
        for selected in itertools.combinations(gt_edges, 4):
            for perm in itertools.permutations(selected):
                pairs = []
                total = 0.0
                for det in det_edges:
                    gt_edge = perm[det["detector_side_index"]]
                    metrics = compare_segments(
                        gt_edge["a"], gt_edge["b"], det["a"], det["b"]
                    )
                    angle = angle_difference(
                        gt_edge["a"], gt_edge["b"], det["a"], det["b"]
                    )
                    # Symmetric mean distance dominates; angle is a small tie-breaker.
                    cost = metrics["symmetric_mean_distance_px"] + 0.5 * angle
                    total += cost
                    pairs.append((gt_edge, det, metrics, angle, cost))
                if best is None or total < best[0]:
                    best = (total, pairs)

        assignment = []
        for gt_edge, det, metrics, angle, cost in best[1]:
            row = {
                "document_id": doc_id,
                "initial_iou": r.get("initial_ground_truth_iou"),
                "gt_edge_index": gt_edge["gt_edge_index"],
                "detector_side_index": det["detector_side_index"],
                "angle_difference_deg": angle,
                "assignment_cost": cost,
                **metrics,
            }
            assignment.append(row)
            assignment_rows.append(row)

        # Keep all pairwise candidate metrics for independent inspection.
        for gt_edge in gt_edges:
            for det in det_edges:
                metrics = compare_segments(gt_edge["a"], gt_edge["b"], det["a"], det["b"])
                pair_rows.append({
                    "document_id": doc_id,
                    "gt_edge_index": gt_edge["gt_edge_index"],
                    "detector_side_index": det["detector_side_index"],
                    "angle_difference_deg": angle_difference(
                        gt_edge["a"], gt_edge["b"], det["a"], det["b"]
                    ),
                    **metrics,
                })

        detail_json.append({
            "document_id": doc_id,
            "initial_iou": r.get("initial_ground_truth_iou"),
            "image_width": width,
            "image_height": height,
            "stored_gt_vertex_count": len(polygon),
            "visible_physical_edge_count": len(gt_edges),
            "excluded_frame_edge_count": len(frame_edges),
            "excluded_frame_edges": [
                {"gt_edge_index": e["gt_edge_index"], "frame_boundary": e["frame_boundary"]}
                for e in frame_edges
            ],
            "assignment": assignment,
            "gt_source_width": gt_width,
            "gt_source_height": gt_height,
            "gt_to_detector_scale_x": scale_x,
            "gt_to_detector_scale_y": scale_y,
            "method_note": (
                "Uses visible_ground_truth_polygon directly, first scaling source GT "
                "pixel coordinates into detector/report resolution. Image-frame edges "
                "are then excluded from physical-side matching."
            ),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "visible_side_assignments_v2.csv", assignment_rows)
    write_csv(args.output_dir / "visible_side_pairs_v2.csv", pair_rows)
    (args.output_dir / "visible_side_audit_v2.json").write_text(
        json.dumps(detail_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Documents audited: {len(detail_json)}")
    print(f"Assignment rows: {len(assignment_rows)}")
    print(f"Pair rows: {len(pair_rows)}")
    print(f"Output directory: {args.output_dir}")
    print("Important: crop/frame edges are excluded from side matching, but remain part of the stored visible polygon used for IoU.")


if __name__ == "__main__":
    main()
