#!/usr/bin/env python3
"""Boundary Geometry V2.10 — geometric scoring of directional edge paths.

Offline diagnostic only. Image processing and candidate scoring do not use GT.
Ground truth is used only after extraction for evaluation and visual overlays.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_geometry_v2_10")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
PERCENTILE = 90.0
MIN_MAGNITUDE = 8.0
ANGLE_TOLERANCE = 25.0
HOUGH_CONFIGS = [
    {"name": "hough_conservative", "threshold": 35, "min_length": 45, "max_gap": 8},
    {"name": "hough_sensitive", "threshold": 22, "min_length": 30, "max_gap": 12},
]
MAX_LINES = 1200
MAX_PAIRS = 5000
SAMPLE_STEP = 4.0


def read_gt(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[row["document_id"]] = row
    return records


def resolve_image(dataset_root, value):
    path = Path(value)
    candidates = [path] if path.is_absolute() else [dataset_root / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Image {value!r} not found. Tried: " +
        " | ".join(str(item.resolve()) for item in candidates)
    )


def point_xy(point):
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    return float(point[0]), float(point[1])


def safe_median(values):
    a = np.asarray(values, np.float32)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def safe_mean(values):
    a = np.asarray(values, np.float32)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else float("nan")


def angular_delta(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def gradient_fields(gray):
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.0
    return gx, gy, mag, angle


def nms(mag, angle):
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle)
    dx, dy = np.cos(rad), np.sin(rad)
    p = cv2.remap(mag, xx + dx, yy + dy, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m = cv2.remap(mag, xx - dx, yy - dy, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.where((mag >= p) & (mag >= m), mag, 0).astype(np.float32)


def make_edge_map(nms_map):
    positive = nms_map[nms_map > 0]
    if positive.size == 0:
        return np.zeros(nms_map.shape, np.uint8), float("inf")
    threshold = max(MIN_MAGNITUDE, float(np.percentile(positive, PERCENTILE)))
    edge = (nms_map >= threshold).astype(np.uint8) * 255
    return edge, threshold


def line_geometry(line):
    x1, y1, x2, y2 = map(float, line)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return np.array([x1, y1]), np.array([x2, y2]), length, angle


def sample_segment(p1, p2, step=SAMPLE_STEP):
    length = float(np.linalg.norm(p2 - p1))
    count = max(8, int(length / step))
    t = np.linspace(0.03, 0.97, count, dtype=np.float32)
    return p1[None, :] + t[:, None] * (p2 - p1)[None, :]


def sample_image(image, points):
    h, w = image.shape[:2]
    x = np.rint(points[:, 0]).astype(int)
    y = np.rint(points[:, 1]).astype(int)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    values = np.full(len(points), np.nan, np.float32)
    values[valid] = image[y[valid], x[valid]].astype(np.float32)
    return values


def score_line(line, gx, gy, mag, grad_angle, edge):
    p1, p2, length, line_angle = line_geometry(line)
    points = sample_segment(p1, p2)
    if len(points) < 2:
        return None

    sx, sy = sample_image(gx, points), sample_image(gy, points)
    sm = sample_image(mag, points)
    sa = sample_image(grad_angle, points)
    edge_hits = sample_image(edge, points) > 0

    # A line's gradient normal should be perpendicular to its tangent.
    expected_normal = (line_angle + 90.0) % 180.0
    orientation_errors = np.array([angular_delta(a, expected_normal) for a in sa if np.isfinite(a)])
    orientation_support = float(np.mean(orientation_errors <= ANGLE_TOLERANCE)) if len(orientation_errors) else 0.0

    normal = np.array([-math.sin(math.radians(line_angle)),
                       math.cos(math.radians(line_angle))], np.float32)
    normal_response = np.abs(sx * normal[0] + sy * normal[1])
    tangent = np.array([math.cos(math.radians(line_angle)),
                        math.sin(math.radians(line_angle))], np.float32)
    tangent_response = np.abs(sx * tangent[0] + sy * tangent[1])

    # Split the line into 12 bins; support is fraction of bins with >=1 edge hit.
    bin_ids = np.minimum(11, (np.arange(len(edge_hits)) * 12 / len(edge_hits)).astype(int))
    bin_support = [bool(np.any(edge_hits[bin_ids == idx])) for idx in range(12)]
    continuity = float(np.mean(bin_support))
    edge_support = float(np.mean(edge_hits))
    gradient_support = safe_median(normal_response)
    tangent_median = safe_median(tangent_response)
    median_mag = safe_median(sm)

    # Explicit, interpretable score; no GT-derived feature.
    length_score = min(1.0, length / 300.0)
    score = (
        0.30 * length_score
        + 0.25 * continuity
        + 0.20 * orientation_support
        + 0.15 * min(1.0, gradient_support / 80.0)
        + 0.10 * min(1.0, median_mag / 100.0)
    )
    return {
        "x1": float(p1[0]), "y1": float(p1[1]),
        "x2": float(p2[0]), "y2": float(p2[1]),
        "length_px": length,
        "angle_deg": line_angle,
        "score": float(score),
        "continuity_12_bins": continuity,
        "edge_sample_support": edge_support,
        "normal_orientation_support": orientation_support,
        "median_normal_gradient": gradient_support,
        "median_tangent_gradient": tangent_median,
        "median_gradient_magnitude": median_mag,
    }


def extract_scored_lines(edge, gx, gy, mag, grad_angle, config):
    raw = cv2.HoughLinesP(
        edge, 1, np.pi / 180.0, threshold=config["threshold"],
        minLineLength=config["min_length"], maxLineGap=config["max_gap"]
    )
    if raw is None:
        return []
    raw = np.asarray(raw).reshape(-1, 4)
    scored = []
    for line in raw:
        item = score_line(line, gx, gy, mag, grad_angle, edge)
        if item is not None:
            scored.append(item)
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:MAX_LINES]


def line_normal_form(item):
    x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return None
    # Unit normal n and signed offset c for n.x = c.
    nx, ny = -dy / length, dx / length
    c = nx * x1 + ny * y1
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return np.array([nx, ny], np.float64), float(c), angle


def pair_parallel_lines(lines, min_separation=35.0, max_angle_delta=12.0):
    pairs = []
    # Only use top-ranked segments to bound quadratic work.
    pool = lines[:min(250, len(lines))]
    for i in range(len(pool)):
        a = pool[i]
        fa = line_normal_form(a)
        if fa is None:
            continue
        na, ca, aa = fa
        for j in range(i + 1, len(pool)):
            b = pool[j]
            fb = line_normal_form(b)
            if fb is None:
                continue
            nb, cb, ab = fb
            angle_error = angular_delta(aa, ab)
            if angle_error > max_angle_delta:
                continue
            # Align normal signs before comparing offsets.
            if float(np.dot(na, nb)) < 0:
                nb, cb = -nb, -cb
            separation = abs(cb - ca)
            if separation < min_separation:
                continue
            overlap = projected_overlap(a, b)
            if overlap < 0.10:
                continue
            score = (
                0.40 * min(1.0, (a["score"] + b["score"]) / 1.5)
                + 0.25 * max(0.0, 1.0 - angle_error / max_angle_delta)
                + 0.20 * min(1.0, overlap)
                + 0.15 * min(1.0, separation / 250.0)
            )
            pairs.append({
                "line_a_rank": i + 1, "line_b_rank": j + 1,
                "angle_delta_deg": angle_error,
                "separation_px": separation,
                "projected_overlap": overlap,
                "pair_score": score,
                "line_a_score": a["score"], "line_b_score": b["score"],
                "line_a_length_px": a["length_px"], "line_b_length_px": b["length_px"],
                "angle_deg": aa,
            })
    pairs.sort(key=lambda item: item["pair_score"], reverse=True)
    return pairs[:MAX_PAIRS]


def projected_overlap(a, b):
    def interval(item):
        angle = math.radians(item["angle_deg"])
        direction = np.array([math.cos(angle), math.sin(angle)])
        p1 = np.array([item["x1"], item["y1"]])
        p2 = np.array([item["x2"], item["y2"]])
        return sorted([float(np.dot(p1, direction)), float(np.dot(p2, direction))])
    ia, ib = interval(a), interval(b)
    inter = max(0.0, min(ia[1], ib[1]) - max(ia[0], ib[0]))
    denom = max(1e-6, min(ia[1] - ia[0], ib[1] - ib[0]))
    return float(inter / denom)


def inside_polygon(point, polygon):
    return cv2.pointPolygonTest(np.asarray(polygon, np.float32),
                                (float(point[0]), float(point[1])), False) >= 0


def side_samples(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 2:
        return None
    tangent = v / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    n = max(20, int(length / 4))
    t = np.linspace(.05, .95, n, dtype=np.float32)
    return a[None, :] + t[:, None] * v[None, :], normal, length


def orient_inward(points, normal, polygon):
    p = points[len(points) // 2]
    plus = inside_polygon(p + normal * 5, polygon)
    minus = inside_polygon(p - normal * 5, polygon)
    if minus and not plus:
        normal = -normal
    return normal


def edge_coverage(edge, points, normal, half_width=6):
    h, w = edge.shape
    hits = np.zeros(len(points), bool)
    for offset in range(-half_width, half_width + 1):
        q = points + normal[None, :] * offset
        x, y = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        current = np.zeros(len(points), bool)
        current[valid] = edge[y[valid], x[valid]] > 0
        hits |= current
    return float(np.mean(hits))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--documents", nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    gt = read_gt(args.ground_truth)
    docs = args.documents or [doc for doc in PROBLEM_DOCS if doc in gt]
    missing = [doc for doc in docs if doc not in gt]
    if missing:
        raise KeyError(f"Missing GT documents: {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    line_rows, pair_rows, side_rows, doc_rows = [], [], [], []
    for doc_id in tqdm(docs, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        polygon = [point_xy(p) for p in record["visible_ground_truth_polygon"]]
        gx, gy, mag, grad_angle = gradient_fields(gray)
        edge, threshold = make_edge_map(nms(mag, grad_angle))

        doc_summary = {
            "document_id": doc_id, "image_width": w, "image_height": h,
            "nms_threshold": threshold, "edge_pixels": int(np.sum(edge > 0)),
        }
        overlays = {}
        for config in HOUGH_CONFIGS:
            name = config["name"]
            lines = extract_scored_lines(edge, gx, gy, mag, grad_angle, config)
            pairs = pair_parallel_lines(lines)
            doc_summary[f"{name}_line_count"] = len(lines)
            doc_summary[f"{name}_pair_count"] = len(pairs)
            doc_summary[f"{name}_top_line_score"] = lines[0]["score"] if lines else 0.0
            doc_summary[f"{name}_top_pair_score"] = pairs[0]["pair_score"] if pairs else 0.0
            for rank, line in enumerate(lines, 1):
                line_rows.append({"document_id": doc_id, "method": name,
                                  "line_rank": rank, **line})
            for rank, pair in enumerate(pairs, 1):
                pair_rows.append({"document_id": doc_id, "method": name,
                                  "pair_rank": rank, **pair})

            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for rank, line in enumerate(lines[:80], 1):
                p1 = (int(round(line["x1"])), int(round(line["y1"])))
                p2 = (int(round(line["x2"])), int(round(line["y2"])))
                color = (0, 0, 255) if rank <= 10 else (255, 180, 0)
                cv2.line(vis, p1, p2, color, 2 if rank <= 10 else 1)
            gt_pts = np.round(np.asarray(polygon)).astype(np.int32)
            cv2.polylines(vis, [gt_pts], True, (0, 255, 0), 3)
            cv2.imwrite(str(args.output_dir / f"{doc_id}_{name}_lines.png"), vis)

            # Evaluate edge-map support on GT and internal bands after image-only extraction.
            for side_idx, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
                generated = side_samples(a, b)
                if generated is None:
                    continue
                points, normal, length = generated
                normal = orient_inward(points, normal, polygon)
                side_rows.append({
                    "document_id": doc_id, "method": name, "side_index": side_idx,
                    "side_length_px": length,
                    "edge_coverage_within_6px": edge_coverage(edge, points, normal),
                })
        doc_rows.append(doc_summary)

    write_csv(args.output_dir / "scored_line_candidates_v2_10.csv", line_rows)
    write_csv(args.output_dir / "parallel_line_pairs_v2_10.csv", pair_rows)
    write_csv(args.output_dir / "gt_edge_support_v2_10.csv", side_rows)
    write_csv(args.output_dir / "document_geometry_summary_v2_10.csv", doc_rows)

    metadata = {
        "version": "boundary_geometry_v2_10",
        "documents": docs,
        "edge_source": "Sobel sigma=1.0, non-maximum suppression, global P90 threshold with minimum magnitude 8.",
        "hough_configs": HOUGH_CONFIGS,
        "line_score": {
            "length": 0.30, "continuity_12_bins": 0.25,
            "normal_orientation_support": 0.20,
            "median_normal_gradient": 0.15,
            "median_gradient_magnitude": 0.10,
        },
        "pair_score": {
            "line_quality": 0.40, "parallelism": 0.25,
            "projected_overlap": 0.20, "separation_prior": 0.15,
        },
        "ground_truth_role": "GT is used only for evaluation and overlays, never for image processing, line extraction or scoring.",
        "caveats": [
            "HoughLinesP segments are proposals, not necessarily unique physical boundaries.",
            "Line score is a heuristic and requires calibration against hard negatives.",
            "Parallel pairs can represent tables or text blocks; pair score is not a document probability.",
            "The separation prior is intentionally weak and should not be treated as a known page-size prior.",
            "This version ranks lines and parallel pairs; it does not yet construct quadrilaterals.",
        ],
    }
    (args.output_dir / "metadata_v2_10.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(docs)}")
    print(f"Scored line rows: {len(line_rows)}")
    print(f"Parallel pair rows: {len(pair_rows)}")
    print(f"GT side rows: {len(side_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
