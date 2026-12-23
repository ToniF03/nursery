#!/usr/bin/env python3
"""
Nursery Boundary Geometry V1 — diagnostic quadrilateral hypothesis benchmark.

Pipeline:
  grayscale -> Canny -> HoughLinesP -> line-pair hypotheses
  -> intersections -> convex quadrilateral validation -> geometric score
  -> compare candidates with visible GT polygon using polygon IoU.

This is an offline experiment. It does NOT change DocumentScannerCore or the
production QuadrilateralDetector.

Dependencies:
  pip install numpy pillow opencv-python

Run from repository root:
  python tool/boundary_geometry_v1.py

Outputs:
  tool/output/boundary_geometry_v1/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"


def load_gt(path):
    result = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                result[r["document_id"]] = r
    return result


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def signed_area(poly):
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def polygon_iou(a, b, w, h):
    aa = np.zeros((h, w), np.uint8)
    bb = np.zeros((h, w), np.uint8)
    pa = np.asarray([[round(x), round(y)] for x, y in a], np.int32)
    pb = np.asarray([[round(x), round(y)] for x, y in b], np.int32)
    cv2.fillPoly(aa, [pa], 1)
    cv2.fillPoly(bb, [pb], 1)
    inter = int(np.logical_and(aa, bb).sum())
    union = int(np.logical_or(aa, bb).sum())
    return inter / union if union else 0.0


def line_from_segment(seg):
    x1, y1, x2, y2 = map(float, seg)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return None
    # Normalized line ax + by + c = 0.
    a, b = -dy / length, dx / length
    c = -(a * x1 + b * y1)
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return {"a": a, "b": b, "c": c, "angle": angle,
            "length": length, "p1": (x1, y1), "p2": (x2, y2)}


def angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def intersect(l1, l2):
    det = l1["a"] * l2["b"] - l2["a"] * l1["b"]
    if abs(det) < 1e-5:
        return None
    x = (l1["b"] * l2["c"] - l2["b"] * l1["c"]) / det
    y = (l1["c"] * l2["a"] - l2["c"] * l1["a"]) / det
    return (x, y)


def order_quad(points):
    p = np.asarray(points, dtype=np.float32)
    center = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
    ordered = p[np.argsort(angles)]
    if signed_area(ordered.tolist()) < 0:
        ordered = ordered[::-1]
    return ordered.tolist()


def is_convex_quad(q):
    p = np.asarray(q, np.float32)
    if len(p) != 4:
        return False
    cross = []
    for i in range(4):
        v1 = p[(i + 1) % 4] - p[i]
        v2 = p[(i + 2) % 4] - p[(i + 1) % 4]
        cross.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    return all(x > 1e-3 for x in cross) or all(x < -1e-3 for x in cross)


def side_lengths(q):
    p = np.asarray(q, float)
    return [float(np.linalg.norm(p[(i + 1) % 4] - p[i])) for i in range(4)]


def interior_angles(q):
    p = np.asarray(q, float)
    result = []
    for i in range(4):
        u = p[(i - 1) % 4] - p[i]
        v = p[(i + 1) % 4] - p[i]
        den = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-9)
        cosv = np.clip(float(np.dot(u, v) / den), -1.0, 1.0)
        result.append(math.degrees(math.acos(cosv)))
    return result


def parallelism_error(q):
    p = np.asarray(q, float)
    dirs = []
    for i in range(4):
        v = p[(i + 1) % 4] - p[i]
        dirs.append(math.degrees(math.atan2(v[1], v[0])) % 180.0)
    return 0.5 * (angle_diff(dirs[0], dirs[2]) +
                  angle_diff(dirs[1], dirs[3]))


def line_support(q, segments, tolerance=5.0):
    """Fraction of candidate sides supported by at least one nearby Hough segment."""
    p = np.asarray(q, float)
    supported = 0
    support_lengths = []
    for i in range(4):
        a, b = p[i], p[(i + 1) % 4]
        v = b - a
        length = max(float(np.linalg.norm(v)), 1e-9)
        n = np.array([-v[1], v[0]]) / length
        best = 0.0
        for s in segments:
            s1, s2 = np.asarray(s["p1"]), np.asarray(s["p2"])
            # Both segment endpoints should be close to the candidate side.
            d1, d2 = abs(float(np.dot(s1 - a, n))), abs(float(np.dot(s2 - a, n)))
            if max(d1, d2) > tolerance:
                continue
            t1, t2 = float(np.dot(s1 - a, v) / (length * length)), float(np.dot(s2 - a, v) / (length * length))
            overlap = max(0.0, min(1.0, max(t1, t2)) -
                          max(0.0, min(t1, t2)))
            best = max(best, overlap)
        support_lengths.append(best)
        if best >= 0.15:
            supported += 1
    return supported / 4.0, float(np.mean(support_lengths))


def clip_quad(q, w, h):
    p = np.asarray(q, float)
    return bool(np.all(p[:, 0] >= 0) and np.all(p[:, 0] <= w - 1)
                and np.all(p[:, 1] >= 0) and np.all(p[:, 1] <= h - 1))


def geometric_score(area_ratio, parallel_error, angle_values,
                    support_ratio, support_coverage):
    # Transparent heuristic score in [0,1], not trained or calibrated.
    angle_penalty = np.mean([max(0.0, abs(a - 90.0) - 25.0) / 65.0
                             for a in angle_values])
    parallel_score = math.exp(-parallel_error / 15.0)
    angle_score = max(0.0, 1.0 - float(angle_penalty))
    size_score = min(1.0, max(0.0, area_ratio) / 0.35)
    return (0.30 * parallel_score + 0.20 * angle_score
            + 0.25 * support_ratio + 0.15 * support_coverage
            + 0.10 * size_score)


def generate_candidates(segments, w, h, max_candidates):
    # Candidate pairs are approximately parallel, sufficiently separated,
    # and represented by long Hough segments.
    pairs = []
    for i in range(len(segments)):
        for j in range(i + 1, len(segments)):
            l1, l2 = segments[i], segments[j]
            if angle_diff(l1["angle"], l2["angle"]) > 12.0:
                continue
            mid1 = ((l1["p1"][0] + l1["p2"][0]) / 2,
                    (l1["p1"][1] + l1["p2"][1]) / 2)
            mid2 = ((l2["p1"][0] + l2["p2"][0]) / 2,
                    (l2["p1"][1] + l2["p2"][1]) / 2)
            normal = np.array([l1["a"], l1["b"]])
            separation = abs(float(np.dot(np.array(mid2) - np.array(mid1), normal)))
            if separation < min(w, h) * 0.08:
                continue
            pairs.append((i, j, separation))
    pairs.sort(key=lambda x: segments[x[0]]["length"] +
                segments[x[1]]["length"], reverse=True)
    pairs = pairs[:160]

    candidates = []
    for pi in range(len(pairs)):
        i, j, _ = pairs[pi]
        for pj in range(pi + 1, len(pairs)):
            k, m, _ = pairs[pj]
            # The two line-pairs should have substantially different orientations.
            if angle_diff(segments[i]["angle"], segments[k]["angle"]) < 55.0:
                continue
            ls = [segments[i], segments[j], segments[k], segments[m]]
            corners = [
                intersect(ls[0], ls[2]), intersect(ls[0], ls[3]),
                intersect(ls[1], ls[3]), intersect(ls[1], ls[2])
            ]
            if any(c is None for c in corners):
                continue
            q = order_quad(corners)
            if not is_convex_quad(q) or not clip_quad(q, w, h):
                continue
            area = abs(signed_area(q))
            area_ratio = area / (w * h)
            if area_ratio < 0.08 or area_ratio > 0.98:
                continue
            lengths = side_lengths(q)
            if min(lengths) < min(w, h) * 0.08:
                continue
            angles = interior_angles(q)
            if min(angles) < 20 or max(angles) > 160:
                continue
            perr = parallelism_error(q)
            support_ratio, support_cov = line_support(q, segments)
            score = geometric_score(area_ratio, perr, angles,
                                    support_ratio, support_cov)
            candidates.append({
                "quad": q, "area_ratio": area_ratio,
                "parallelism_error_deg": perr,
                "min_angle_deg": min(angles), "max_angle_deg": max(angles),
                "support_ratio": support_ratio,
                "support_coverage": support_cov,
                "geometric_score": score,
            })
    candidates.sort(key=lambda x: x["geometric_score"], reverse=True)
    # Deduplicate similar candidates by corner proximity.
    unique = []
    for c in candidates:
        q = np.asarray(c["quad"])
        duplicate = False
        for u in unique:
            uq = np.asarray(u["quad"])
            if np.mean(np.linalg.norm(q - uq, axis=1)) < 12:
                duplicate = True
                break
        if not duplicate:
            unique.append(c)
        if len(unique) >= max_candidates:
            break
    return unique


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=None)
    ap.add_argument("--max-lines", type=int, default=90)
    ap.add_argument("--max-candidates", type=int, default=250)
    ap.add_argument("--min-line-length", type=int, default=45)
    ap.add_argument("--hough-threshold", type=int, default=30)
    ap.add_argument("--max-line-gap", type=int, default=14)
    ap.add_argument("--canny-low", type=int, default=35)
    ap.add_argument("--canny-high", type=int, default=110)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_geometry_v1"))
    args = ap.parse_args()

    gt = load_gt(args.ground_truth)
    doc_ids = args.documents if args.documents else sorted(gt)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows, doc_rows = [], []

    for doc_id in doc_ids:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT document: {doc_id}")
        rec = gt[doc_id]
        image_path = args.dataset_root / rec["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing image: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        poly = [xy(p) for p in rec["visible_ground_truth_polygon"]]
        edges = cv2.Canny(gray, args.canny_low, args.canny_high, L2gradient=True)
        raw = cv2.HoughLinesP(
            edges, 1, np.pi / 180.0, args.hough_threshold,
            minLineLength=args.min_line_length, maxLineGap=args.max_line_gap
        )
        lines = []
        if raw is not None:
            for seg in np.asarray(raw).reshape(-1, 4):
                line = line_from_segment(seg)
                if line is not None:
                    lines.append(line)
        lines.sort(key=lambda x: x["length"], reverse=True)
        lines = lines[:args.max_lines]
        candidates = generate_candidates(lines, w, h, args.max_candidates)

        for rank, c in enumerate(candidates, 1):
            iou = polygon_iou(c["quad"], poly, w, h)
            candidate_rows.append({
                "document_id": doc_id,
                "rank_by_geometric_score": rank,
                "geometric_score": c["geometric_score"],
                "iou_vs_visible_gt": iou,
                "area_ratio": c["area_ratio"],
                "parallelism_error_deg": c["parallelism_error_deg"],
                "min_angle_deg": c["min_angle_deg"],
                "max_angle_deg": c["max_angle_deg"],
                "supported_side_ratio": c["support_ratio"],
                "mean_side_support_coverage": c["support_coverage"],
                "corners_json": json.dumps(c["quad"]),
            })

        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        gt_pts = np.asarray([[round(x), round(y)] for x, y in poly], np.int32)
        cv2.polylines(overlay, [gt_pts], True, (0, 220, 0), 3)
        for c in candidates[:10]:
            qpts = np.asarray([[round(x), round(y)] for x, y in c["quad"]], np.int32)
            cv2.polylines(overlay, [qpts], True, (0, 0, 255), 1)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_geometry_overlay.png"),
                    overlay)

        best = max(candidates, key=lambda x: x["geometric_score"]) if candidates else None
        best_iou = max((r["iou_vs_visible_gt"] for r in candidate_rows
                        if r["document_id"] == doc_id), default=float("nan"))
        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "hough_line_count_used": len(lines),
            "quadrilateral_candidate_count": len(candidates),
            "best_geometric_score": best["geometric_score"] if best else float("nan"),
            "iou_of_top_geometric_candidate": (
                polygon_iou(best["quad"], poly, w, h) if best else float("nan")
            ),
            "best_candidate_iou_oracle": best_iou,
            "image_path": str(image_path),
        })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "quadrilateral_candidates_v1.csv", candidate_rows)
    write_csv(args.output_dir / "document_summary_v1.csv", doc_rows)

    metadata = {
        "version": "boundary_geometry_v1",
        "documents": doc_ids,
        "hough": {
            "canny_thresholds": [args.canny_low, args.canny_high],
            "hough_threshold": args.hough_threshold,
            "min_line_length_px": args.min_line_length,
            "max_line_gap_px": args.max_line_gap,
            "max_lines_used": args.max_lines,
        },
        "candidate_generation": (
            "pair approximately parallel Hough lines, combine two line pairs, "
            "intersect to form convex quadrilaterals"
        ),
        "score_definition": {
            "parallelism": 0.30,
            "angle_plausibility": 0.20,
            "supported_side_ratio": 0.25,
            "side_support_coverage": 0.15,
            "area_prior": 0.10,
        },
        "limitations": [
            "The geometric score is a hand-designed exploratory heuristic, not trained.",
            "Hough lines are image-mined and may include text/table structures.",
            "Top score and oracle best IoU are both reported; oracle IoU is not deployable.",
            "Candidate generation is limited by the Hough line cap and pair pruning.",
            "GT is used only for evaluation, not candidate generation or score calculation.",
            "A high geometric score does not guarantee a high document IoU."
        ],
        "output_directory": str(args.output_dir),
    }
    (args.output_dir / "metadata_v1.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Documents: {len(doc_rows)}")
    print(f"Quadrilateral candidates: {len(candidate_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
