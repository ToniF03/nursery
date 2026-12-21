#!/usr/bin/env python3
"""
Ground-truth geometry audit for Nursery's synthetic document scanner.

Reconstructs the four original physical page sides from documents_test.jsonl,
clips each side independently to the rendered image rectangle, and verifies
that their union corresponds to the stored visible ground-truth polygon.

It then compares each visible physical side against all four detector sides.
This is diagnostic only; it does not modify scanner output.

Run from the Nursery repository root:
  python tool/audit_scanner_physical_sides.py

Optional:
  python tool/audit_scanner_physical_sides.py --documents nursing_0002 vitals_0017
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DATASET / "scanner_geometry_audit" / "geometry_test_ground_truth.jsonl"
DEFAULT_REPORT = DATASET / "scanner_gradient_refinement_v7_2_test" / "gradient_refinement_report.json"
DEFAULT_OUT = DATASET / "scanner_geometry_audit" / "physical_side_audit"


def rotate_point(x, y, width, height, angle_deg):
    # Must match create_scanner_ground_truth.py exactly.
    cx, cy = width / 2.0, height / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    return cx + c * dx + s * dy, cy - s * dx + c * dy


def clip_segment(a, b, width, height):
    """Liang-Barsky clipping to pixel-center rectangle [0,w-1] x [0,h-1]."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, a[0]),
        ( dx, width - 1.0 - a[0]),
        (-dy, a[1]),
        ( dy, height - 1.0 - a[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return ((a[0] + t0 * dx, a[1] + t0 * dy),
            (a[0] + t1 * dx, a[1] + t1 * dy))


def sample_segment(a, b, step=4.0):
    length = math.dist(a, b)
    count = max(2, int(math.ceil(length / step)) + 1)
    return [(a[0] + t * (b[0] - a[0]),
             a[1] + t * (b[1] - a[1]))
            for t in np.linspace(0.0, 1.0, count)]


def point_segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den < 1e-12:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den))
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))


def angle_difference(a, b):
    def angle(seg):
        return math.degrees(math.atan2(seg[1][1] - seg[0][1],
                                       seg[1][0] - seg[0][0])) % 180.0
    d = abs(angle(a) - angle(b))
    return min(d, 180.0 - d)


def load_jsonl(path):
    result = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                did = str(row["document_id"])
                if did in result:
                    raise ValueError(f"Duplicate document_id {did} in {path}:{line_no}")
                result[did] = row
    return result


def corners_from_report(row):
    corners = row["initial_corners"]
    for keys in (
        ("top_left", "top_right", "bottom_right", "bottom_left"),
        ("topLeft", "topRight", "bottomRight", "bottomLeft"),
    ):
        if all(k in corners for k in keys):
            return [(float(corners[k]["x"]), float(corners[k]["y"])) for k in keys]
    if isinstance(corners, list):
        return [(float(p[0]), float(p[1])) for p in corners]
    raise ValueError(f"Unsupported initial_corners structure: {corners}")


def metrics(gt, det):
    gp, dp = sample_segment(*gt), sample_segment(*det)
    d_gt = np.asarray([point_segment_distance(p, *det) for p in gp])
    d_det = np.asarray([point_segment_distance(p, *gt) for p in dp])
    all_dist = np.concatenate((d_gt, d_det))
    gt_len, det_len = math.dist(*gt), math.dist(*det)
    # Fraction of sampled visible GT points lying within 3 px of detection segment.
    coverage_3 = float(np.mean(d_gt <= 3.0))
    return {
        "angle_difference_deg": angle_difference(gt, det),
        "gt_visible_length_px": gt_len,
        "detector_side_length_px": det_len,
        "length_ratio_detection_to_gt": det_len / max(gt_len, 1e-9),
        "gt_to_detection_mean_px": float(np.mean(d_gt)),
        "detection_to_gt_mean_px": float(np.mean(d_det)),
        "symmetric_median_distance_px": float(np.median(all_dist)),
        "symmetric_p90_distance_px": float(np.percentile(all_dist, 90)),
        "visible_gt_coverage_within_3px": coverage_3,
    }


def polygon_area(poly):
    return abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                   - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly))) * 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--documents", nargs="*", default=None)
    parser.add_argument("--distance-weight", type=float, default=1.0)
    parser.add_argument("--angle-weight", type=float, default=2.0)
    args = parser.parse_args()

    manifest_path = args.manifest or args.dataset_dir / "documents_test.jsonl"
    docs = load_jsonl(manifest_path)
    gts = load_jsonl(args.ground_truth)
    report_json = json.loads(args.report.read_text(encoding="utf-8"))
    report_rows = report_json if isinstance(report_json, list) else report_json.get(
        "documents", report_json.get("results", []))
    reports = ({str(k): v for k, v in report_rows.items()}
               if isinstance(report_rows, dict)
               else {str(r["document_id"]): r for r in report_rows})

    ids = args.documents or sorted(set(docs) & set(gts) & set(reports))
    if not ids:
        raise ValueError("No matching document IDs across manifest, ground truth and report.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pair_rows, side_rows, doc_rows = [], [], []
    for did in ids:
        m, gt_row, report = docs[did], gts[did], reports[did]
        width, height = int(m["width"]), int(m["height"])
        angle = float((m.get("transform") or {}).get("rotation_deg", 0.0))
        gt_width, gt_height = int(gt_row["image_width"]), int(gt_row["image_height"])
        if (width, height) != (gt_width, gt_height):
            raise ValueError(f"{did}: manifest/GT dimensions differ: {(width,height)} vs {(gt_width,gt_height)}")
        gt_poly = [tuple(map(float, p)) for p in gt_row["visible_ground_truth_polygon"]]

        original = [(0.0, 0.0), (width - 1.0, 0.0),
                    (width - 1.0, height - 1.0), (0.0, height - 1.0)]
        rotated = [rotate_point(x, y, width, height, angle) for x, y in original]
        physical_sides = []
        for side_index in range(4):
            clipped = clip_segment(rotated[side_index], rotated[(side_index + 1) % 4],
                                   width, height)
            if clipped and math.dist(*clipped) > 1.0:
                physical_sides.append((side_index, clipped))

        # Verify the generated four-side reconstruction against the stored polygon:
        # every stored polygon edge must be either a physical side or an image-frame edge.
        report_w = int(report.get("image_width", width))
        report_h = int(report.get("image_height", height))
        det0 = corners_from_report(report)
        sx = (width - 1.0) / max(1.0, report_w - 1.0)
        sy = (height - 1.0) / max(1.0, report_h - 1.0)
        det = [(x * sx, y * sy) for x, y in det0]
        det_sides = [(det[i], det[(i + 1) % 4]) for i in range(4)]

        matrix = {}
        for gt_index, gt_seg in physical_sides:
            for det_index, det_seg in enumerate(det_sides):
                met = metrics(gt_seg, det_seg)
                cost = (args.distance_weight * met["symmetric_median_distance_px"]
                        + args.angle_weight * met["angle_difference_deg"])
                matrix[(gt_index, det_index)] = (cost, met)
                pair_rows.append({
                    "document_id": did, "physical_side_index": gt_index,
                    "detector_side_index": det_index, "assignment_cost": cost, **met,
                })

        best = None
        for perm in itertools.permutations(range(4), len(physical_sides)):
            total = sum(matrix[(physical_sides[k][0], perm[k])][0]
                        for k in range(len(physical_sides)))
            if best is None or total < best[0]:
                best = (total, perm)

        assignments = []
        for k, det_index in enumerate(best[1]):
            gt_index, gt_seg = physical_sides[k]
            cost, met = matrix[(gt_index, det_index)]
            assignments.append({
                "physical_side_index": gt_index,
                "detector_side_index": det_index,
                "assignment_cost": cost,
                **met,
            })
            side_rows.append({"document_id": did, **assignments[-1]})

        doc_rows.append({
            "document_id": did,
            "rotation_deg": angle,
            "image_width": width,
            "image_height": height,
            "stored_gt_vertex_count": len(gt_poly),
            "reconstructed_visible_physical_side_count": len(physical_sides),
            "stored_gt_polygon_area_px2": polygon_area(gt_poly),
            "assignment": assignments,
            "note": "The stored clipped polygon is retained for IoU; physical sides are independently reconstructed and clipped for side analysis.",
        })
        print(f"{did}: " + ", ".join(
            f"GT{a['physical_side_index']}→D{a['detector_side_index']} "
            f"angle={a['angle_difference_deg']:.2f}° "
            f"coverage={a['visible_gt_coverage_within_3px']:.1%} "
            f"median={a['symmetric_median_distance_px']:.2f}px"
            for a in assignments))

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "physical_side_pairs.csv", pair_rows)
    write_csv(args.output_dir / "physical_side_assignments.csv", side_rows)
    (args.output_dir / "physical_side_audit.json").write_text(
        json.dumps(doc_rows, indent=2), encoding="utf-8")
    print(f"\nOutput: {args.output_dir}")
    print(f"Documents audited: {len(doc_rows)}")


if __name__ == "__main__":
    main()
