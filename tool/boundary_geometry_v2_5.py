#!/usr/bin/env python3
"""Boundary Geometry V2.5 — candidate-generation recall and failure-stage audit.

This is an offline diagnostic only. It does not modify Nursery production code.
Ground truth is used only to evaluate generated quadrilaterals and sample edge support.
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

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_OUTPUT = Path("tool/output/boundary_geometry_v2_5")

# Profiles change one or more generation constraints to expose where recall is lost.
PROFILES = [
    dict(name="baseline_v1_2", canny_low=35, canny_high=110, hough_threshold=25,
         min_line_length=35, max_line_gap=18, max_lines=300, bin_deg=10,
         pairs_per_bin=35, min_sep_ratio=.04, min_orientation_delta=50),
    dict(name="more_lines", canny_low=35, canny_high=110, hough_threshold=22,
         min_line_length=25, max_line_gap=22, max_lines=600, bin_deg=10,
         pairs_per_bin=60, min_sep_ratio=.025, min_orientation_delta=50),
    dict(name="more_pairs", canny_low=35, canny_high=110, hough_threshold=25,
         min_line_length=35, max_line_gap=18, max_lines=300, bin_deg=10,
         pairs_per_bin=100, min_sep_ratio=.025, min_orientation_delta=50),
    dict(name="fine_bins_5deg", canny_low=35, canny_high=110, hough_threshold=22,
         min_line_length=25, max_line_gap=22, max_lines=600, bin_deg=5,
         pairs_per_bin=60, min_sep_ratio=.025, min_orientation_delta=45),
    dict(name="wide_bins_15deg", canny_low=35, canny_high=110, hough_threshold=22,
         min_line_length=25, max_line_gap=22, max_lines=600, bin_deg=15,
         pairs_per_bin=60, min_sep_ratio=.025, min_orientation_delta=45),
    dict(name="permissive_hough", canny_low=25, canny_high=90, hough_threshold=18,
         min_line_length=20, max_line_gap=28, max_lines=800, bin_deg=10,
         pairs_per_bin=80, min_sep_ratio=.02, min_orientation_delta=40),
]


def read_gt(path):
    records = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records[row["document_id"]] = row
    return records


def resolve_image(dataset_root, image_value):
    path = Path(image_value)
    options = [path] if path.is_absolute() else [dataset_root / path, Path.cwd() / path]
    for option in options:
        if option.is_file():
            return option.resolve()
    raise FileNotFoundError(
        f"Image {image_value!r} not found. Tried: " +
        " | ".join(str(x.resolve()) for x in options)
    )


def point_xy(point):
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    return float(point[0]), float(point[1])


def angle_delta(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def make_line(segment):
    x1, y1, x2, y2 = map(float, segment)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return None
    a, b = -dy / length, dx / length
    return {
        "a": a, "b": b, "c": -(a * x1 + b * y1),
        "angle": math.degrees(math.atan2(dy, dx)) % 180,
        "length": length, "p1": (x1, y1), "p2": (x2, y2),
    }


def intersection(line1, line2):
    det = line1["a"] * line2["b"] - line2["a"] * line1["b"]
    if abs(det) < 1e-5:
        return None
    return (
        (line1["b"] * line2["c"] - line2["b"] * line1["c"]) / det,
        (line1["c"] * line2["a"] - line2["c"] * line1["a"]) / det,
    )


def order_quad(points):
    p = np.asarray(points, np.float32)
    center = p.mean(axis=0)
    return p[np.argsort(np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0]))]


def is_convex_quad(points):
    p = np.asarray(points, np.float32)
    signs = []
    for i in range(4):
        a = p[(i + 1) % 4] - p[i]
        b = p[(i + 2) % 4] - p[(i + 1) % 4]
        signs.append(float(a[0] * b[1] - a[1] * b[0]))
    return all(x > 1e-3 for x in signs) or all(x < -1e-3 for x in signs)


def polygon_area(points):
    return abs(float(cv2.contourArea(np.asarray(points, np.float32))))


def quad_shape_ok(q, width, height):
    angles, lengths = [], []
    for i in range(4):
        u = q[(i - 1) % 4] - q[i]
        v = q[(i + 1) % 4] - q[i]
        denom = np.linalg.norm(u) * np.linalg.norm(v) + 1e-9
        angles.append(math.degrees(math.acos(float(np.clip(np.dot(u, v) / denom, -1, 1)))))
        lengths.append(float(np.linalg.norm(q[(i + 1) % 4] - q[i])))
    return min(angles) >= 12 and max(angles) <= 168 and min(lengths) >= min(width, height) * .04


def polygon_iou(poly_a, poly_b, width, height):
    ma = np.zeros((height, width), np.uint8)
    mb = np.zeros((height, width), np.uint8)
    pa = np.round(np.asarray(poly_a, np.float32)).astype(np.int32)
    pb = np.round(np.asarray(poly_b, np.float32)).astype(np.int32)
    cv2.fillPoly(ma, [pa], 1)
    cv2.fillPoly(mb, [pb], 1)
    inter = int(np.logical_and(ma != 0, mb != 0).sum())
    union = int(np.logical_or(ma != 0, mb != 0).sum())
    return inter / union if union else 0.0


def gt_edge_support(edges, polygon, width, height):
    """Sample Canny support near each visible GT polygon side."""
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    result = []
    for side_idx, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(20, min(500, int(length / 4)))
        xs = np.linspace(a[0], b[0], n)
        ys = np.linspace(a[1], b[1], n)
        xi = np.clip(np.round(xs).astype(int), 0, width - 1)
        yi = np.clip(np.round(ys).astype(int), 0, height - 1)
        d = distance[yi, xi]
        result.append({
            "side_index": side_idx,
            "side_length_px": length,
            "canny_within_2px_ratio": float(np.mean(d <= 2)),
            "canny_within_5px_ratio": float(np.mean(d <= 5)),
            "median_nearest_canny_px": float(np.median(d)),
        })
    return result


def generate_candidates(gray, profile, max_candidates):
    height, width = gray.shape
    edges = cv2.Canny(gray, profile["canny_low"], profile["canny_high"], L2gradient=True)
    raw = cv2.HoughLinesP(
        edges, 1, np.pi / 180, profile["hough_threshold"],
        minLineLength=profile["min_line_length"], maxLineGap=profile["max_line_gap"],
    )
    raw = np.asarray(raw).reshape(-1, 4) if raw is not None else np.empty((0, 4))
    lines = [make_line(segment) for segment in raw]
    lines = [line for line in lines if line]
    lines.sort(key=lambda item: item["length"], reverse=True)
    lines = lines[:profile["max_lines"]]

    bins = {}
    for idx, line in enumerate(lines):
        key = int(line["angle"] // profile["bin_deg"])
        bins.setdefault(key, []).append(idx)

    pair_bins, raw_pair_count = {}, 0
    for key, indices in bins.items():
        pairs = []
        for pos, i in enumerate(indices):
            for j in indices[pos + 1:]:
                li, lj = lines[i], lines[j]
                if angle_delta(li["angle"], lj["angle"]) > 15:
                    continue
                mid_i = np.mean([li["p1"], li["p2"]], axis=0)
                mid_j = np.mean([lj["p1"], lj["p2"]], axis=0)
                separation = abs(float(np.dot(mid_j - mid_i, np.array([li["a"], li["b"]]))))
                if separation >= min(width, height) * profile["min_sep_ratio"]:
                    pairs.append((i, j, separation, (li["angle"] + lj["angle"]) / 2 % 180,
                                  li["length"] + lj["length"]))
        pairs.sort(key=lambda x: x[4], reverse=True)
        raw_pair_count += len(pairs)
        if pairs:
            pair_bins[key] = pairs[:profile["pairs_per_bin"]]

    keys = sorted(pair_bins)
    counts = dict(
        raw_hough_lines=len(raw), lines_used=len(lines),
        orientation_bins_with_lines=len(bins), orientation_bins_with_pairs=len(pair_bins),
        raw_parallel_pairs_before_cap=raw_pair_count,
        retained_parallel_pairs=sum(len(v) for v in pair_bins.values()),
        orientation_pair_combinations=sum(
            1 for i, k1 in enumerate(keys) for k2 in keys[i + 1:]
            if angle_delta(k1 * profile["bin_deg"], k2 * profile["bin_deg"])
            >= profile["min_orientation_delta"]
        ),
    )

    candidates = []
    counts.update(valid_intersections=0, convex_quads=0, in_frame_quads=0,
                  area_valid_quads=0, shape_valid_quads=0, final_candidates=0)
    for pos, key1 in enumerate(keys):
        for key2 in keys[pos + 1:]:
            if angle_delta(key1 * profile["bin_deg"], key2 * profile["bin_deg"]) < profile["min_orientation_delta"]:
                continue
            for pair1 in pair_bins[key1]:
                for pair2 in pair_bins[key2]:
                    i, j = pair1[0], pair1[1]
                    k, m = pair2[0], pair2[1]
                    corners = [
                        intersection(lines[i], lines[k]),
                        intersection(lines[i], lines[m]),
                        intersection(lines[j], lines[m]),
                        intersection(lines[j], lines[k]),
                    ]
                    if any(point is None for point in corners):
                        continue
                    counts["valid_intersections"] += 1
                    q = order_quad(corners)
                    if not is_convex_quad(q):
                        continue
                    counts["convex_quads"] += 1
                    if not (np.all(q[:, 0] >= 0) and np.all(q[:, 0] <= width - 1)
                            and np.all(q[:, 1] >= 0) and np.all(q[:, 1] <= height - 1)):
                        continue
                    counts["in_frame_quads"] += 1
                    ratio = polygon_area(q) / (width * height)
                    if ratio < .03 or ratio > .995:
                        continue
                    counts["area_valid_quads"] += 1
                    if not quad_shape_ok(q, width, height):
                        continue
                    counts["shape_valid_quads"] += 1
                    candidates.append(q)
                    if len(candidates) >= max_candidates:
                        break
                if len(candidates) >= max_candidates:
                    break
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break
    counts["final_candidates"] = len(candidates)
    return edges, candidates, counts


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--documents", nargs="*", default=None)
    parser.add_argument("--max-candidates", type=int, default=5000)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    gt = read_gt(args.ground_truth)
    document_ids = args.documents or sorted(gt)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stage_rows, best_rows, edge_rows = [], [], []
    candidate_rows = []
    for doc_id in tqdm(document_ids, desc="Documents", unit="doc"):
        if doc_id not in gt:
            raise KeyError(f"Document {doc_id!r} not found in {args.ground_truth}")
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        height, width = gray.shape
        gt_polygon = [point_xy(p) for p in record["visible_ground_truth_polygon"]]

        for profile in tqdm(PROFILES, desc=doc_id, leave=False, unit="profile"):
            edges, candidates, counts = generate_candidates(gray, profile, args.max_candidates)
            stage_rows.append({
                "document_id": doc_id, "profile": profile["name"],
                "image_width": width, "image_height": height,
                "image_path": str(image_path), **profile, **counts,
            })
            supports = gt_edge_support(edges, gt_polygon, width, height)
            for item in supports:
                edge_rows.append({"document_id": doc_id, "profile": profile["name"], **item})

            ious = [polygon_iou(candidate, gt_polygon, width, height) for candidate in candidates]
            if ious:
                best_idx = int(np.argmax(ious))
                best_iou = float(ious[best_idx])
                best_quad = candidates[best_idx]
                candidate_rows.append({
                    "document_id": doc_id, "profile": profile["name"],
                    "candidate_index": best_idx + 1, "iou": best_iou,
                    "area_ratio": polygon_area(best_quad) / (width * height),
                    "corners_json": json.dumps(best_quad.tolist()),
                })
            else:
                best_iou = 0.0
            best_rows.append({
                "document_id": doc_id, "profile": profile["name"],
                "candidate_count": len(candidates), "best_iou": best_iou,
                "has_candidate_iou_ge_0_70": best_iou >= .70,
                "has_candidate_iou_ge_0_80": best_iou >= .80,
            })

            if profile["name"] in ("baseline_v1_2", "permissive_hough"):
                overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                gp = np.round(np.asarray(gt_polygon)).astype(np.int32)
                cv2.polylines(overlay, [gp], True, (0, 220, 0), 3)
                for q in candidates[:30]:
                    cv2.polylines(overlay, [np.round(q).astype(np.int32)], True, (0, 255, 255), 1)
                cv2.imwrite(str(args.output_dir / f"{doc_id}_{profile['name']}.png"), overlay)

    write_csv(args.output_dir / "stage_counts_v2_5.csv", stage_rows)
    write_csv(args.output_dir / "best_candidate_recall_v2_5.csv", best_rows)
    write_csv(args.output_dir / "gt_edge_support_v2_5.csv", edge_rows)
    write_csv(args.output_dir / "best_candidate_geometry_v2_5.csv", candidate_rows)

    summary = {
        "version": "boundary_geometry_v2_5",
        "documents": document_ids,
        "profiles": PROFILES,
        "max_candidates_per_document_profile": args.max_candidates,
        "ground_truth_role": "Evaluation only; GT polygons do not influence Hough generation or candidate filtering.",
        "outputs": [
            "stage_counts_v2_5.csv", "best_candidate_recall_v2_5.csv",
            "gt_edge_support_v2_5.csv", "best_candidate_geometry_v2_5.csv",
            "per-document overlays for baseline_v1_2 and permissive_hough",
        ],
        "caveats": [
            "This is an offline candidate-generation diagnostic, not production detection.",
            "A candidate IoU threshold measures candidate recall, not ranking quality.",
            "The profile sweep is diagnostic and does not exhaustively search all parameter combinations.",
            "HoughLinesP is stochastic/implementation-dependent; compare runs with the same OpenCV build.",
        ],
    }
    (args.output_dir / "metadata_v2_5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Documents: {len(document_ids)}")
    print(f"Profiles: {len(PROFILES)}")
    print(f"Stage rows: {len(stage_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
