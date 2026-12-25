#!/usr/bin/env python3
"""Boundary Geometry V2.12 — systematic quadrilateral candidate generation and ranking audit.

Offline experiment only. Ground truth is excluded from all image processing,
threshold selection, line/pair/quad scoring and ranking. It is used only after
ranking for evaluation metrics and overlays.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_geometry_v2_12")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
EDGE_CONFIGS = [
    {"name": "global_p90", "mode": "global", "percentile": 90.0, "floor": 8.0},
    {"name": "global_p85", "mode": "global", "percentile": 85.0, "floor": 8.0},
    {"name": "tile_p85", "mode": "tile", "percentile": 85.0, "floor": 8.0, "tile": 128},
    {"name": "tile_p90", "mode": "tile", "percentile": 90.0, "floor": 8.0, "tile": 128},
]
HOUGH_CONFIGS = [
    {"name": "conservative", "threshold": 35, "min_length": 45, "max_gap": 8},
    {"name": "sensitive", "threshold": 22, "min_length": 30, "max_gap": 12},
]
MAX_RAW_LINES = 3000
MAX_DEDUP_LINES = 350
MAX_PAIRS = 12000
MAX_PAIR_COMBINATIONS = 50000
MAX_QUADS_PER_RUN = 1200
ANGLE_TOLERANCE_DEG = 3.0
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


def non_maximum_suppression(mag, angle):
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle)
    dx, dy = np.cos(rad), np.sin(rad)
    plus = cv2.remap(mag, xx + dx, yy + dy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    minus = cv2.remap(mag, xx - dx, yy - dy, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.where((mag >= plus) & (mag >= minus), mag, 0).astype(np.float32)


def edge_map(nms, config):
    positive = nms[nms > 0]
    h, w = nms.shape
    thresholds = np.full((h, w), float(config["floor"]), np.float32)
    if positive.size == 0:
        return np.zeros((h, w), np.uint8), thresholds, float("inf")

    if config["mode"] == "global":
        threshold = max(config["floor"], float(np.percentile(positive, config["percentile"])))
        thresholds.fill(threshold)
    else:
        tile = int(config["tile"])
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                patch = nms[y:min(y + tile, h), x:min(x + tile, w)]
                values = patch[patch > 0]
                if values.size:
                    local = max(config["floor"], float(np.percentile(values, config["percentile"])))
                    thresholds[y:min(y + tile, h), x:min(x + tile, w)] = local

    edge = (nms >= thresholds).astype(np.uint8) * 255
    return edge, thresholds, float(np.median(thresholds))


def line_geometry(line):
    x1, y1, x2, y2 = map(float, line)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return np.array([x1, y1]), np.array([x2, y2]), length, angle


def sample_segment(p1, p2):
    length = float(np.linalg.norm(p2 - p1))
    count = max(8, int(length / SAMPLE_STEP))
    t = np.linspace(.03, .97, count, dtype=np.float32)
    return p1[None, :] + t[:, None] * (p2 - p1)[None, :]


def sample_image(image, points):
    h, w = image.shape[:2]
    x = np.rint(points[:, 0]).astype(int)
    y = np.rint(points[:, 1]).astype(int)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.full(len(points), np.nan, np.float32)
    out[valid] = image[y[valid], x[valid]].astype(np.float32)
    return out


def score_line(line, gx, gy, mag, grad_angle, edge, image_diag):
    p1, p2, length, line_angle = line_geometry(line)
    if length < 10:
        return None
    points = sample_segment(p1, p2)
    sx, sy = sample_image(gx, points), sample_image(gy, points)
    sm = sample_image(mag, points)
    sa = sample_image(grad_angle, points)
    hits = sample_image(edge, points) > 0

    expected_normal = (line_angle + 90.0) % 180.0
    orientation = [angular_delta(v, expected_normal) for v in sa if np.isfinite(v)]
    orientation_support = float(np.mean(np.asarray(orientation) <= 25.0)) if orientation else 0.0
    normal = np.array([-math.sin(math.radians(line_angle)),
                       math.cos(math.radians(line_angle))], np.float32)
    tangent = np.array([math.cos(math.radians(line_angle)),
                        math.sin(math.radians(line_angle))], np.float32)
    normal_response = np.abs(sx * normal[0] + sy * normal[1])
    tangent_response = np.abs(sx * tangent[0] + sy * tangent[1])

    # Coverage in 16 equal longitudinal bins: robust to a few missing samples.
    bins = np.minimum(15, (np.arange(len(hits)) * 16 / len(hits)).astype(int))
    bin_support = [np.mean(hits[bins == idx]) if np.any(bins == idx) else 0.0
                   for idx in range(16)]
    continuity = float(np.mean(np.asarray(bin_support) >= 0.20))
    edge_support = float(np.mean(hits))
    nr = safe_median(normal_response)
    tr = safe_median(tangent_response)
    gm = safe_median(sm)

    # Smooth bounded transforms avoid the early saturation in V2.10.
    length_score = math.log1p(length) / math.log1p(max(image_diag, 1.0))
    normal_score = nr / (nr + 35.0) if np.isfinite(nr) else 0.0
    magnitude_score = gm / (gm + 60.0) if np.isfinite(gm) else 0.0
    tangential_penalty = 1.0 - (tr / (tr + nr + 1e-6)) if np.isfinite(tr) and np.isfinite(nr) else 0.0
    score = (
        0.25 * length_score
        + 0.25 * continuity
        + 0.20 * orientation_support
        + 0.15 * normal_score
        + 0.10 * magnitude_score
        + 0.05 * tangential_penalty
    )
    return {
        "x1": float(p1[0]), "y1": float(p1[1]),
        "x2": float(p2[0]), "y2": float(p2[1]),
        "length_px": length, "angle_deg": line_angle,
        "line_score": float(score),
        "continuity_16_bins": continuity,
        "edge_sample_support": edge_support,
        "normal_orientation_support": orientation_support,
        "median_normal_gradient": nr,
        "median_tangent_gradient": tr,
        "median_gradient_magnitude": gm,
    }


def line_rho(item):
    angle = math.radians(item["angle_deg"])
    nx, ny = -math.sin(angle), math.cos(angle)
    return nx * item["x1"] + ny * item["y1"]


def projected_interval(item):
    angle = math.radians(item["angle_deg"])
    dx, dy = math.cos(angle), math.sin(angle)
    a = item["x1"] * dx + item["y1"] * dy
    b = item["x2"] * dx + item["y2"] * dy
    return min(a, b), max(a, b)


def overlap_ratio(a, b):
    ia, ib = projected_interval(a), projected_interval(b)
    inter = max(0.0, min(ia[1], ib[1]) - max(ia[0], ib[0]))
    denom = max(1e-6, min(ia[1] - ia[0], ib[1] - ib[0]))
    return inter / denom


def deduplicate_lines(lines, angle_tol=2.0, rho_tol=8.0, overlap_min=.70):
    """Greedy non-maximum suppression in line parameter space."""
    kept = []
    for item in sorted(lines, key=lambda x: x["line_score"], reverse=True):
        rho = line_rho(item)
        duplicate = False
        for other in kept:
            if angular_delta(item["angle_deg"], other["angle_deg"]) > angle_tol:
                continue
            if abs(rho - line_rho(other)) > rho_tol:
                continue
            if overlap_ratio(item, other) >= overlap_min:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def extract_lines(edge, gx, gy, mag, grad_angle, config, image_diag):
    raw = cv2.HoughLinesP(
        edge, 1, np.pi / 180.0, threshold=config["threshold"],
        minLineLength=config["min_length"], maxLineGap=config["max_gap"]
    )
    if raw is None:
        return [], 0
    raw = np.asarray(raw).reshape(-1, 4)
    scored = []
    for line in raw[:MAX_RAW_LINES]:
        item = score_line(line, gx, gy, mag, grad_angle, edge, image_diag)
        if item is not None:
            scored.append(item)
    scored.sort(key=lambda x: x["line_score"], reverse=True)
    deduped = deduplicate_lines(scored)[:MAX_DEDUP_LINES]
    return deduped, len(raw)


def make_line_pair(a, b, rank_a, rank_b, width, height):
    delta = angular_delta(a["angle_deg"], b["angle_deg"])
    if delta > ANGLE_TOLERANCE_DEG:
        return None
    # Align line normals to a common direction before comparing offsets.
    aa = math.radians(a["angle_deg"])
    na = np.array([-math.sin(aa), math.cos(aa)], np.float64)
    bb = math.radians(b["angle_deg"])
    nb = np.array([-math.sin(bb), math.cos(bb)], np.float64)
    if float(np.dot(na, nb)) < 0:
        nb = -nb
    ca = float(np.dot(na, [a["x1"], a["y1"]]))
    cb = float(np.dot(nb, [b["x1"], b["y1"]]))
    separation = abs(cb - ca)
    if separation < 30:
        return None
    overlap = overlap_ratio(a, b)
    if overlap < .15:
        return None

    # Continuous distance preference: weak log scaling, no hard saturation.
    diag = math.hypot(width, height)
    separation_score = math.log1p(separation) / math.log1p(diag)
    parallel_score = max(0.0, 1.0 - delta / ANGLE_TOLERANCE_DEG)
    pair_score = (
        .45 * (a["line_score"] + b["line_score"]) / 2.0
        + .25 * parallel_score
        + .20 * overlap
        + .10 * separation_score
    )
    return {
        "line_a_rank": rank_a, "line_b_rank": rank_b,
        "angle_delta_deg": delta, "separation_px": separation,
        "projected_overlap": overlap,
        "pair_score": float(pair_score),
        "line_a_score": a["line_score"], "line_b_score": b["line_score"],
        "line_a_length_px": a["length_px"], "line_b_length_px": b["length_px"],
        "angle_deg": a["angle_deg"],
        "normal_x": float(na[0]), "normal_y": float(na[1]),
    }


def generate_pairs(lines, width, height):
    pairs = []
    pool = lines[:MAX_DEDUP_LINES]
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            pair = make_line_pair(pool[i], pool[j], i + 1, j + 1, width, height)
            if pair is not None:
                pairs.append(pair)
    pairs.sort(key=lambda x: x["pair_score"], reverse=True)
    return pairs[:MAX_PAIRS], len(pairs)


def line_intersection(a, b):
    # Infinite line intersection for two Hough segments.
    p = np.array([a["x1"], a["y1"]], np.float64)
    r = np.array([a["x2"] - a["x1"], a["y2"] - a["y1"]], np.float64)
    q = np.array([b["x1"], b["y1"]], np.float64)
    s = np.array([b["x2"] - b["x1"], b["y2"] - b["y1"]], np.float64)
    cross = r[0] * s[1] - r[1] * s[0]
    if abs(cross) < 1e-8:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / cross
    return p + t * r


def order_quad(points):
    pts = np.asarray(points, np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    if cv2.contourArea(ordered.reshape(-1, 1, 2)) < 0:
        ordered = ordered[::-1]
    return ordered


def polygon_iou(a, b, width, height):
    mask_a = np.zeros((height, width), np.uint8)
    mask_b = np.zeros((height, width), np.uint8)
    pa = np.round(np.asarray(a)).astype(np.int32)
    pb = np.round(np.asarray(b)).astype(np.int32)
    cv2.fillPoly(mask_a, [pa], 1)
    cv2.fillPoly(mask_b, [pb], 1)
    inter = int(np.sum((mask_a > 0) & (mask_b > 0)))
    union = int(np.sum((mask_a > 0) | (mask_b > 0)))
    return inter / union if union else 0.0


def evaluate_quad(quad, gt_polygon, width, height):
    return polygon_iou(quad, gt_polygon, width, height)


def build_quad_hypotheses(pairs, lines, width, height):
    """Enumerate orientation-diverse pair combinations with bounded, stratified search.

    Pair orientation bins are sampled independently so a large number of
    near-horizontal or near-vertical pairs cannot monopolize the candidate pool.
    GT is not available to this function.
    """
    # Build orientation bins in [0, 180), 10 degrees each. Retain up to 100
    # best pairs per bin, then enumerate cross-bin combinations.
    bins = {idx: [] for idx in range(18)}
    for pair in pairs:
        idx = int(pair["angle_deg"] // 10) % 18
        bins[idx].append(pair)

    selected_bins = {}
    for idx, values in bins.items():
        values.sort(key=lambda item: item["pair_score"], reverse=True)
        if values:
            selected_bins[idx] = values[:100]

    hypotheses = []
    combinations_seen = 0
    bin_ids = sorted(selected_bins)

    for pos, bin_a in enumerate(bin_ids):
        for bin_b in bin_ids[pos + 1:]:
            # Pair directions must be sufficiently distinct to form a quad.
            bin_delta = min((bin_b - bin_a) * 10, 180 - (bin_b - bin_a) * 10)
            if not 55 <= bin_delta <= 125:
                continue
            list_a, list_b = selected_bins[bin_a], selected_bins[bin_b]
            for pa in list_a:
                for pb in list_b:
                    if combinations_seen >= MAX_PAIR_COMBINATIONS:
                        break
                    combinations_seen += 1
                    angle_delta = angular_delta(pa["angle_deg"], pb["angle_deg"])
                    if not 55.0 <= angle_delta <= 125.0:
                        continue

                    # Ranks are the original indices in the deduplicated line list.
                    la1 = lines[pa["line_a_rank"] - 1]
                    la2 = lines[pa["line_b_rank"] - 1]
                    lb1 = lines[pb["line_a_rank"] - 1]
                    lb2 = lines[pb["line_b_rank"] - 1]
                    corners = [
                        line_intersection(la1, lb1),
                        line_intersection(la1, lb2),
                        line_intersection(la2, lb2),
                        line_intersection(la2, lb1),
                    ]
                    if any(point is None for point in corners):
                        continue
                    quad = order_quad(corners)
                    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                        continue
                    area = abs(float(cv2.contourArea(quad.reshape(-1, 1, 2))))
                    area_ratio = area / float(width * height)
                    if not .025 <= area_ratio <= 1.05:
                        continue
                    if (np.any(quad[:, 0] < -width * .15)
                            or np.any(quad[:, 0] > width * 1.15)
                            or np.any(quad[:, 1] < -height * .15)
                            or np.any(quad[:, 1] > height * 1.15)):
                        continue
                    side_lengths = [
                        float(np.linalg.norm(quad[(k + 1) % 4] - quad[k]))
                        for k in range(4)
                    ]
                    if min(side_lengths) < min(width, height) * .025:
                        continue

                    # Penalize extreme side-length imbalance smoothly; avoid a
                    # hard preference for near-square candidates.
                    opposite_balance = min(
                        side_lengths[0], side_lengths[2]
                    ) / max(side_lengths[0], side_lengths[2], 1e-6)
                    other_balance = min(
                        side_lengths[1], side_lengths[3]
                    ) / max(side_lengths[1], side_lengths[3], 1e-6)
                    shape_balance = (opposite_balance + other_balance) / 2.0
                    area_score = math.log1p(area_ratio * 10.0) / math.log1p(10.0)
                    quad_score = (
                        .65 * (pa["pair_score"] + pb["pair_score"]) / 2.0
                        + .15 * shape_balance
                        + .10 * area_score
                        + .10 * max(0.0, 1.0 - abs(90.0 - angle_delta) / 35.0)
                    )
                    hypotheses.append({
                        "quad": quad,
                        "quad_score": float(quad_score),
                        "pair_a_rank": pa["line_a_rank"],
                        "pair_b_rank": pb["line_a_rank"],
                        "pair_a_line_b_rank": pa["line_b_rank"],
                        "pair_b_line_b_rank": pb["line_b_rank"],
                        "pair_a_score": pa["pair_score"],
                        "pair_b_score": pb["pair_score"],
                        "pair_angle_delta_deg": angle_delta,
                        "area_ratio": area_ratio,
                        "min_side_px": min(side_lengths),
                        "max_side_px": max(side_lengths),
                        "shape_balance": shape_balance,
                        "pair_a_orientation_bin": bin_a,
                        "pair_b_orientation_bin": bin_b,
                    })
                if combinations_seen >= MAX_PAIR_COMBINATIONS:
                    break
            if combinations_seen >= MAX_PAIR_COMBINATIONS:
                break
        if combinations_seen >= MAX_PAIR_COMBINATIONS:
            break

    hypotheses.sort(key=lambda item: item["quad_score"], reverse=True)

    # Keep ranked candidates without IoU-based suppression. Family IDs are
    # assigned separately for audit, so alternate hypotheses remain visible.
    retained = hypotheses[:MAX_QUADS_PER_RUN]
    return retained, len(hypotheses), combinations_seen


def assign_candidate_families(rows, width, height, threshold=0.90):
    """Group near-duplicate top-ranked quads using a small audit raster.

    Family assignment is diagnostic only. To keep runtime bounded, the first
    500 ranked candidates are compared; remaining candidates receive unique IDs.
    """
    families = []
    scale = 96.0 / max(width, height, 1)
    small_w = max(1, int(round(width * scale)))
    small_h = max(1, int(round(height * scale)))

    def small_iou(points_a, points_b):
        mask_a = np.zeros((small_h, small_w), np.uint8)
        mask_b = np.zeros((small_h, small_w), np.uint8)
        pa = np.round(np.asarray(points_a, np.float32) * scale).astype(np.int32)
        pb = np.round(np.asarray(points_b, np.float32) * scale).astype(np.int32)
        cv2.fillPoly(mask_a, [pa], 1)
        cv2.fillPoly(mask_b, [pb], 1)
        inter = int(np.sum((mask_a > 0) & (mask_b > 0)))
        union = int(np.sum((mask_a > 0) | (mask_b > 0)))
        return inter / union if union else 0.0

    for index, row in enumerate(rows):
        quad = np.asarray(json.loads(row["corners"]), np.float32)
        assigned = None
        if index < 500:
            for family_id, representative_quad in families:
                if small_iou(quad, representative_quad) >= threshold:
                    assigned = family_id
                    break
        if assigned is None:
            assigned = len(families) + 1
            if index < 500:
                families.append((assigned, quad))
        row["family_id"] = assigned
    return rows, len(families)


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

    line_rows, pair_rows, quad_rows, doc_rows = [], [], [], []
    for doc_id in tqdm(docs, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        height, width = gray.shape
        gt_polygon = [point_xy(p) for p in record["visible_ground_truth_polygon"]]
        gx, gy, mag, grad_angle = gradient_fields(gray)
        nms_map = non_maximum_suppression(mag, grad_angle)
        image_diag = math.hypot(width, height)

        doc_summary = {"document_id": doc_id, "image_width": width, "image_height": height}
        for edge_cfg in EDGE_CONFIGS:
            edge, threshold_map, threshold_median = edge_map(nms_map, edge_cfg)
            edge_name = edge_cfg["name"]
            doc_summary[f"{edge_name}_threshold_median"] = threshold_median
            doc_summary[f"{edge_name}_threshold_p95"] = float(np.percentile(threshold_map, 95))
            doc_summary[f"{edge_name}_edge_pixels"] = int(np.sum(edge > 0))

            for hough_cfg in HOUGH_CONFIGS:
                method = f"{edge_name}_{hough_cfg['name']}"
                lines, raw_count = extract_lines(
                    edge, gx, gy, mag, grad_angle, hough_cfg, image_diag
                )
                pairs, raw_pair_count = generate_pairs(lines, width, height)
                quads, raw_quad_count, combinations_seen = build_quad_hypotheses(pairs, lines, width, height)

                doc_summary[f"{method}_raw_hough_lines"] = raw_count
                doc_summary[f"{method}_deduplicated_lines"] = len(lines)
                doc_summary[f"{method}_raw_parallel_pairs"] = raw_pair_count
                doc_summary[f"{method}_retained_parallel_pairs"] = len(pairs)
                doc_summary[f"{method}_raw_quad_hypotheses"] = raw_quad_count
                doc_summary[f"{method}_pair_combinations_examined"] = combinations_seen
                doc_summary[f"{method}_retained_quad_hypotheses"] = len(quads)

                for rank, line in enumerate(lines, 1):
                    line_rows.append({
                        "document_id": doc_id, "method": method,
                        "line_rank": rank, **line,
                    })
                for rank, pair in enumerate(pairs, 1):
                    pair_rows.append({
                        "document_id": doc_id, "method": method,
                        "pair_rank": rank, **pair,
                    })

                # Ground-truth evaluation occurs only after candidates are generated and ranked.
                for rank, candidate in enumerate(quads, 1):
                    iou = evaluate_quad(candidate["quad"], gt_polygon, width, height)
                    quad_rows.append({
                        "document_id": doc_id, "method": method,
                        "quad_rank": rank, "quad_score": candidate["quad_score"],
                        "iou": iou, "area_ratio": candidate["area_ratio"],
                        "shape_balance": candidate["shape_balance"],
                        "pair_a_score": candidate["pair_a_score"],
                        "pair_b_score": candidate["pair_b_score"],
                        "corners": json.dumps(candidate["quad"].round(2).tolist()),
                    })

                # Candidate-family grouping is diagnostic only and does not alter ranking.
                method_rows = [
                    row for row in quad_rows
                    if row["document_id"] == doc_id and row["method"] == method
                ]
                method_rows, family_count = assign_candidate_families(
                    method_rows, width, height
                )
                doc_summary[f"{method}_candidate_family_count"] = family_count

                # Overlay: top lines and top-ranked quads; GT is drawn last.
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                for rank, line in enumerate(lines[:60], 1):
                    p1 = (int(round(line["x1"])), int(round(line["y1"])))
                    p2 = (int(round(line["x2"])), int(round(line["y2"])))
                    cv2.line(vis, p1, p2, (255, 170, 0) if rank > 10 else (0, 0, 255), 1 if rank > 10 else 2)
                for candidate in quads[:10]:
                    pts = np.round(candidate["quad"]).astype(np.int32)
                    cv2.polylines(vis, [pts], True, (255, 0, 255), 2)
                gt_pts = np.round(np.asarray(gt_polygon)).astype(np.int32)
                cv2.polylines(vis, [gt_pts], True, (0, 255, 0), 3)
                cv2.imwrite(str(args.output_dir / f"{doc_id}_{method}_overlay.png"), vis)

        doc_rows.append(doc_summary)

    write_csv(args.output_dir / "scored_lines_v2_12.csv", line_rows)
    write_csv(args.output_dir / "parallel_pairs_v2_12.csv", pair_rows)
    write_csv(args.output_dir / "quad_hypotheses_v2_12.csv", quad_rows)
    write_csv(args.output_dir / "document_summary_v2_12.csv", doc_rows)

    # Compact post-ranking audit: best score-ranked quad vs best-IoU quad per document/method.
    audit_rows = []
    grouped = {}
    for row in quad_rows:
        grouped.setdefault((row["document_id"], row["method"]), []).append(row)
    for (doc_id, method), rows in grouped.items():
        rows_by_score = sorted(rows, key=lambda x: x["quad_rank"])
        best_iou = max(rows, key=lambda x: x["iou"])
        audit_rows.append({
            "document_id": doc_id, "method": method,
            "candidate_count": len(rows),
            "top1_iou": rows_by_score[0]["iou"],
            "top5_best_iou": max(r["iou"] for r in rows_by_score[:5]),
            "top10_best_iou": max(r["iou"] for r in rows_by_score[:10]),
            "top20_best_iou": max(r["iou"] for r in rows_by_score[:20]),
            "best_possible_iou": best_iou["iou"],
            "best_iou_rank_by_score": best_iou["quad_rank"],
        })
    write_csv(args.output_dir / "ranking_audit_v2_12.csv", audit_rows)

    metadata = {
        "version": "boundary_geometry_v2_12",
        "documents": docs,
        "edge_configs": EDGE_CONFIGS,
        "hough_configs": HOUGH_CONFIGS,
        "limits": {
            "raw_hough_lines_per_run": MAX_RAW_LINES,
             "deduplicated_lines": MAX_DEDUP_LINES,
            "parallel_pairs": MAX_PAIRS,
            "pair_combinations": MAX_PAIR_COMBINATIONS,
            "retained_quadrilaterals_per_run": MAX_QUADS_PER_RUN,
            "family_comparison_limit": 500,
            "family_iou_raster_max_dimension": 96,
            "pair_orientation_bins": 18,
            "pairs_per_orientation_bin": 100,
        },
        "line_score": {
            "length_log_normalized": .25, "continuity_16_bins": .25,
            "normal_orientation_support": .20, "normal_gradient_bounded": .15,
            "gradient_magnitude_bounded": .10, "tangential_penalty": .05,
        },
        "pair_score": {
            "mean_line_quality": .45, "parallelism": .25,
            "projected_overlap": .20, "log_normalized_separation": .10,
        },
        "ground_truth_role": "GT is used only after extraction/ranking for IoU evaluation and overlays. It does not influence thresholds, line/pair/quad scores, or ranking.",
        "caveats": [
            "Tile-local thresholding is a diagnostic alternative; tile seams and local texture can affect results.",
            "Line deduplication is greedy and order-dependent.",
            "Pair and quadrilateral scores are heuristics, not calibrated probabilities.",
            "Pair combinations are sampled from 10-degree orientation bins with a fixed global cap.",
            "Candidate families are assigned after ranking and do not influence candidate scores.",
            "A candidate may be clipped or partly outside the image; IoU evaluation rasterizes to the image canvas.",
            "Hard-negative interpretation still requires inspection of overlays and internal line annotations.",
        ],
    }
    (args.output_dir / "metadata_v2_12.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(docs)}")
    print(f"Scored line rows: {len(line_rows)}")
    print(f"Parallel pair rows: {len(pair_rows)}")
    print(f"Quadrilateral hypotheses retained: {len(quad_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
