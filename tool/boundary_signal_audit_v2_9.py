#!/usr/bin/env python3
"""Boundary Signal Audit V2.9 — local directional boundary path tracing.

Offline diagnostic only. Ground truth is used strictly for evaluation, hard-negative
sampling and overlays; it does not influence image processing or segment extraction.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_signal_audit_v2_9")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
CONFIGS = [
    {"name": "p90_strict", "percentile": 90.0, "min_magnitude": 8.0,
     "angle_tolerance": 22.5, "tangent_tolerance": 35.0, "closing_radius": 0},
    {"name": "p90_gap1", "percentile": 90.0, "min_magnitude": 8.0,
     "angle_tolerance": 25.0, "tangent_tolerance": 40.0, "closing_radius": 1},
    {"name": "p92_gap1", "percentile": 92.0, "min_magnitude": 8.0,
     "angle_tolerance": 25.0, "tangent_tolerance": 40.0, "closing_radius": 1},
    {"name": "p88_strict", "percentile": 88.0, "min_magnitude": 8.0,
     "angle_tolerance": 20.0, "tangent_tolerance": 30.0, "closing_radius": 0},
]
INWARD_OFFSETS = (20, 40, 60, 80, 100)
SAMPLE_STEP = 3.0
MIN_COMPONENT_PIXELS = 12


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


def sample_map(image, points):
    h, w = image.shape[:2]
    x = np.rint(points[:, 0]).astype(np.int32)
    y = np.rint(points[:, 1]).astype(np.int32)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.full(len(points), np.nan, np.float32)
    out[valid] = image[y[valid], x[valid]].astype(np.float32)
    return out


def inside_polygon(point, polygon):
    return cv2.pointPolygonTest(
        np.asarray(polygon, np.float32), (float(point[0]), float(point[1])), False
    ) >= 0


def side_samples(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    vector = b - a
    length = float(np.linalg.norm(vector))
    if length < 2:
        return None
    tangent = vector / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    count = max(20, int(length / SAMPLE_STEP))
    t = np.linspace(.05, .95, count, dtype=np.float32)
    points = a[None, :] + t[:, None] * vector[None, :]
    return points, tangent, normal, length


def orient_inward(points, normal, polygon):
    probe = points[len(points) // 2]
    plus = inside_polygon(probe + normal * 5, polygon)
    minus = inside_polygon(probe - normal * 5, polygon)
    if minus and not plus:
        normal = -normal
    return normal, plus == minus


def gradient_fields(gray):
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.0
    return gx, gy, magnitude, angle


def non_maximum_suppression(magnitude, angle):
    h, w = magnitude.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radians = np.deg2rad(angle)
    dx, dy = np.cos(radians), np.sin(radians)
    plus = cv2.remap(magnitude, xx + dx, yy + dy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    minus = cv2.remap(magnitude, xx - dx, yy - dy, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.where((magnitude >= plus) & (magnitude >= minus), magnitude, 0).astype(np.float32)


def angular_delta(a, b):
    d = np.abs(a - b) % 180.0
    return np.minimum(d, 180.0 - d)


def directional_path_map(nms, angle, config):
    """Keep NMS pixels having a locally orientation-compatible tangent neighbor."""
    positive = nms[nms > 0]
    if positive.size == 0:
        zero = np.zeros(nms.shape, np.uint8)
        return zero, zero, float("inf"), 0

    threshold = max(config["min_magnitude"],
                    float(np.percentile(positive, config["percentile"])))
    candidate = (nms >= threshold).astype(np.uint8)
    linked = np.zeros_like(candidate)
    tangent_angle = (angle + 90.0) % 180.0
    angle_tol = config["angle_tolerance"]
    tangent_tol = config["tangent_tolerance"]

    h, w = candidate.shape
    # Symmetric 8-neighbour graph, evaluated with vectorized shifted arrays.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            ya, xa = slice(y0, y1), slice(x0, x1)
            yb, xb = slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx)
            both = (candidate[ya, xa] > 0) & (candidate[yb, xb] > 0)
            if not np.any(both):
                continue
            aa = angle[ya, xa]
            ab = angle[yb, xb]
            normal_ok = angular_delta(aa, ab) <= angle_tol
            displacement_angle = math.degrees(math.atan2(dy, dx)) % 180.0
            tangent_ok_a = angular_delta(tangent_angle[ya, xa], displacement_angle) <= tangent_tol
            tangent_ok_b = angular_delta(tangent_angle[yb, xb], displacement_angle) <= tangent_tol
            valid = both & normal_ok & tangent_ok_a & tangent_ok_b
            linked[ya, xa] |= valid.astype(np.uint8) * 255
            linked[yb, xb] |= valid.astype(np.uint8) * 255

    radius = int(config["closing_radius"])
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        linked = cv2.morphologyEx(linked, cv2.MORPH_CLOSE, kernel)
    return linked, (candidate * 255).astype(np.uint8), threshold, int(np.sum(linked > 0))


def extract_segments(edge, angle, min_component_pixels=MIN_COMPONENT_PIXELS):
    """Extract elongated components and fit a line segment to each component."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (edge > 0).astype(np.uint8), connectivity=8
    )
    segments = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_component_pixels:
            continue
        ys, xs = np.where(labels == label)
        points = np.column_stack((xs, ys)).astype(np.float32)
        center = points.mean(axis=0)
        centered = points - center
        covariance = centered.T @ centered / max(1, len(points))
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, int(np.argmax(values))]
        projections = centered @ direction
        lo, hi = float(projections.min()), float(projections.max())
        length = hi - lo
        width = area / max(length, 1.0)
        elongation = float(values.max() / max(values.min(), 1e-6))
        if length < 18:
            continue
        p1 = center + direction * lo
        p2 = center + direction * hi
        # Compare observed gradient normals with fitted line normal.
        line_normal_angle = (math.degrees(math.atan2(direction[1], direction[0])) + 90) % 180
        local_angles = angle[ys, xs]
        orientation_coherence = float(np.mean(angular_delta(local_angles, line_normal_angle) <= 30))
        segments.append({
            "x1": float(p1[0]), "y1": float(p1[1]),
            "x2": float(p2[0]), "y2": float(p2[1]),
            "length_px": float(length),
            "pixel_count": area,
            "estimated_width_px": float(width),
            "elongation": elongation,
            "orientation_coherence": orientation_coherence,
            "score": float(length * orientation_coherence * min(1.0, elongation / 10.0)),
        })
    segments.sort(key=lambda item: item["score"], reverse=True)
    return segments


def edge_distance(edge):
    return cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)


def corridor_metrics(edge, distance, points, normal, half_width=6):
    h, w = edge.shape
    samples = []
    for offset in range(-half_width, half_width + 1):
        xy = points + normal[None, :] * offset
        x = np.rint(xy[:, 0]).astype(int)
        y = np.rint(xy[:, 1]).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        hit = np.zeros(len(points), bool)
        hit[valid] = edge[y[valid], x[valid]] > 0
        samples.append(hit)
    band = np.stack(samples)
    hit_any = np.any(band, axis=0)
    return {
        "coverage_within_6px": float(np.mean(hit_any)),
        "exact_coverage": float(np.mean(band[half_width])),
        "median_distance_px": safe_median(sample_map(distance, points)),
        "longest_gap_samples": longest_gap(hit_any),
    }


def longest_gap(hits):
    best = current = 0
    for hit in hits:
        if hit:
            current = 0
        else:
            current += 1
            best = max(best, current)
    return int(best)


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
    parser.add_argument("--max-segments-per-document", type=int, default=2000)
    args = parser.parse_args()

    gt = read_gt(args.ground_truth)
    docs = args.documents or [doc for doc in PROBLEM_DOCS if doc in gt]
    missing = [doc for doc in docs if doc not in gt]
    if missing:
        raise KeyError(f"Missing GT documents: {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    side_rows, hard_rows, segment_rows, doc_rows = [], [], [], []
    for doc_id in tqdm(docs, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        polygon = [point_xy(point) for point in record["visible_ground_truth_polygon"]]
        gx, gy, magnitude, angle = gradient_fields(gray)
        nms = non_maximum_suppression(magnitude, angle)

        doc_stats = {"document_id": doc_id, "image_width": w, "image_height": h}
        edge_maps = {}
        distance_maps = {}
        for config in CONFIGS:
            name = config["name"]
            edge, candidates, threshold, linked_pixels = directional_path_map(nms, angle, config)
            segments = extract_segments(edge, angle)[:args.max_segments_per_document]
            edge_maps[name] = edge
            distance_maps[name] = edge_distance(edge)
            stats = {
                "threshold": threshold,
                "candidate_pixels": int(np.sum(candidates > 0)),
                "linked_pixels": linked_pixels,
                "segment_count": len(segments),
                "segments_ge_100px": sum(item["length_px"] >= 100 for item in segments),
                "segments_ge_250px": sum(item["length_px"] >= 250 for item in segments),
                "largest_segment_px": max((item["length_px"] for item in segments), default=0.0),
                "median_segment_coherence": safe_median([item["orientation_coherence"] for item in segments]),
            }
            for key, value in stats.items():
                doc_stats[f"{name}_{key}"] = value
            for index, segment in enumerate(segments, 1):
                segment_rows.append({
                    "document_id": doc_id, "method": name,
                    "segment_rank": index, **segment,
                })

        for side_idx, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
            generated = side_samples(a, b)
            if generated is None:
                continue
            points, tangent, normal, length = generated
            normal, ambiguous = orient_inward(points, normal, polygon)
            base = {
                "document_id": doc_id, "side_index": side_idx,
                "side_length_px": length, "sample_count": len(points),
                "normal_ambiguous": ambiguous,
            }
            for name, edge in edge_maps.items():
                metrics = corridor_metrics(edge, distance_maps[name], points, normal)
                for key, value in metrics.items():
                    base[f"{name}_{key}"] = value
            side_rows.append(base)

            for offset in INWARD_OFFSETS:
                shifted = points + normal[None, :] * offset
                keep = np.array([inside_polygon(point, polygon) for point in shifted])
                if not np.any(keep):
                    continue
                q = shifted[keep]
                for name, edge in edge_maps.items():
                    metrics = corridor_metrics(edge, distance_maps[name], q, normal)
                    hard_rows.append({
                        "document_id": doc_id, "side_index": side_idx,
                        "inward_offset_px": offset, "method": name, **metrics,
                    })

        # Diagnostic overlays; GT is drawn only after image-only extraction.
        gt_pts = np.round(np.asarray(polygon)).astype(np.int32)
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(overlay, [gt_pts], True, (0, 255, 0), 3)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_gt_overlay.png"), overlay)
        for name, edge in edge_maps.items():
            vis = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            cv2.polylines(vis, [gt_pts], True, (0, 255, 0), 2)
            cv2.imwrite(str(args.output_dir / f"{doc_id}_{name}.png"), vis)

        doc_rows.append(doc_stats)

    write_csv(args.output_dir / "side_path_metrics_v2_9.csv", side_rows)
    write_csv(args.output_dir / "hard_negative_path_metrics_v2_9.csv", hard_rows)
    write_csv(args.output_dir / "candidate_segments_v2_9.csv", segment_rows)
    write_csv(args.output_dir / "document_path_summary_v2_9.csv", doc_rows)

    metadata = {
        "version": "boundary_signal_audit_v2_9",
        "documents": docs,
        "configs": CONFIGS,
        "ground_truth_role": "GT is used only for evaluation, hard-negative sampling and overlays; extraction is image-only.",
        "outputs": [
            "side_path_metrics_v2_9.csv",
            "hard_negative_path_metrics_v2_9.csv",
            "candidate_segments_v2_9.csv",
            "document_path_summary_v2_9.csv",
            "per-document edge maps and GT overlays",
        ],
        "caveats": [
            "Directional linking is local 8-neighbour graph filtering, not a globally optimized path solver.",
            "Closing can connect nearby unrelated structures; compare strict and gap variants.",
            "PCA segment fitting summarizes connected components and can bridge bends or branches.",
            "Hard-negative bands can intersect legitimate printed content and are not exhaustive negative labels.",
            "The GT polygon never participates in edge extraction or segment ranking.",
        ],
    }
    (args.output_dir / "metadata_v2_9.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(docs)}")
    print(f"GT side rows: {len(side_rows)}")
    print(f"Hard-negative rows: {len(hard_rows)}")
    print(f"Candidate segments: {len(segment_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


def longest_gap(hits):
    best = current = 0
    for hit in hits:
        if hit:
            current = 0
        else:
            current += 1
            best = max(best, current)
    return int(best)


if __name__ == "__main__":
    main()
