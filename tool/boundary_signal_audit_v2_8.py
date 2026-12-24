#!/usr/bin/env python3
"""Boundary Signal Audit V2.8 — directional edge tracing diagnostic.

Offline experiment only. Ground truth is used only for evaluation/sampling and
visual overlays; it does not influence edge extraction or threshold selection.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_signal_audit_v2_8")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
CONFIGS = [
    {"name": "directional_p90", "percentile": 90.0, "min_magnitude": 8.0, "max_gap": 2, "angle_tolerance": 25.0},
    {"name": "directional_p95", "percentile": 95.0, "min_magnitude": 8.0, "max_gap": 2, "angle_tolerance": 25.0},
    {"name": "directional_p97", "percentile": 97.0, "min_magnitude": 10.0, "max_gap": 2, "angle_tolerance": 25.0},
    {"name": "directional_p95_gap4", "percentile": 95.0, "min_magnitude": 8.0, "max_gap": 4, "angle_tolerance": 30.0},
]
INWARD_OFFSETS = (20, 40, 60, 80, 100)
SAMPLE_STEP = 3.0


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
    raise FileNotFoundError(f"Image {value!r} not found. Tried: " +
                            " | ".join(str(item.resolve()) for item in candidates))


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


def sample_map(image, points, dx=0.0, dy=0.0):
    h, w = image.shape[:2]
    x = np.rint(points[:, 0] + dx).astype(np.int32)
    y = np.rint(points[:, 1] + dy).astype(np.int32)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.full(len(points), np.nan, np.float32)
    out[valid] = image[y[valid], x[valid]].astype(np.float32)
    return out


def inside_polygon(point, polygon):
    return cv2.pointPolygonTest(np.asarray(polygon, np.float32),
                                (float(point[0]), float(point[1])), False) >= 0


def side_samples(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 2:
        return None
    tangent = vec / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    count = max(20, int(length / SAMPLE_STEP))
    t = np.linspace(.05, .95, count, dtype=np.float32)
    points = a[None, :] + t[:, None] * vec[None, :]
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
    mag = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)
    return gx, gy, mag, angle


def non_maximum_suppression(mag, angle):
    """Bilinear NMS along the local gradient normal."""
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radians = np.deg2rad(angle)
    dx, dy = np.cos(radians), np.sin(radians)
    plus_x, plus_y = xx + dx, yy + dy
    minus_x, minus_y = xx - dx, yy - dy
    plus = cv2.remap(mag, plus_x, plus_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    minus = cv2.remap(mag, minus_x, minus_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    keep = (mag >= plus) & (mag >= minus)
    return np.where(keep, mag, 0).astype(np.float32)


def orientation_compatible(angle_a, angle_b, tolerance):
    delta = np.abs(angle_a - angle_b) % 180.0
    delta = np.minimum(delta, 180.0 - delta)
    return delta <= tolerance


def directional_link(nms, angle, config):
    """Threshold NMS and retain short connected paths with compatible orientation."""
    positive = nms[nms > 0]
    if positive.size == 0:
        zero = np.zeros(nms.shape, np.uint8)
        return zero, zero, 0.0

    threshold = max(config["min_magnitude"], float(np.percentile(positive, config["percentile"])))
    candidate = (nms >= threshold).astype(np.uint8)
    h, w = candidate.shape

    # Local directional continuation: keep a pixel if it has at least one
    # orientation-compatible neighbor in its 8-neighborhood.
    padded_c = np.pad(candidate, 1)
    padded_a = np.pad(angle, 1, mode="edge")
    linked = np.zeros_like(candidate)
    ys, xs = np.where(candidate > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        center_angle = angle[y, x] % 180.0
        found = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                ny, nx = y + dy, x + dx
                if padded_c[ny + 1, nx + 1] == 0:
                    continue
                neighbor_angle = padded_a[ny + 1, nx + 1] % 180.0
                if orientation_compatible(center_angle, neighbor_angle, config["angle_tolerance"]):
                    found = True
                    break
            if found:
                break
        if found:
            linked[y, x] = 255

    # Bridge only tiny gaps, and only with a short directional closing kernel.
    if config["max_gap"] > 0:
        k = 2 * config["max_gap"] + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        linked = cv2.morphologyEx(linked, cv2.MORPH_CLOSE, kernel)
    return linked, (candidate * 255).astype(np.uint8), threshold


def connected_stats(edge):
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (edge > 0).astype(np.uint8), connectivity=8
    )
    sizes = stats[1:, cv2.CC_STAT_AREA] if count > 1 else np.array([], dtype=int)
    return {
        "component_count": int(max(0, count - 1)),
        "largest_component_pixels": int(sizes.max()) if len(sizes) else 0,
        "components_ge_50px": int(np.sum(sizes >= 50)),
        "components_ge_200px": int(np.sum(sizes >= 200)),
    }


def edge_distance(edge):
    return cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)


def side_edge_metrics(edge, distance, points, normal):
    h, w = edge.shape
    offsets = range(-6, 7)
    band = []
    for offset in offsets:
        x = np.rint(points[:, 0] + normal[0] * offset).astype(int)
        y = np.rint(points[:, 1] + normal[1] * offset).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        vals = np.zeros(len(points), bool)
        vals[valid] = edge[y[valid], x[valid]] > 0
        band.append(vals)
    band = np.stack(band)
    hits = np.any(band, axis=0)
    d = sample_map(distance, points)
    return {
        "within_6px_ratio": float(np.mean(hits)),
        "exact_ratio": float(np.mean(band[6])),
        "median_distance_px": safe_median(d),
        "longest_gap_samples": longest_gap(hits),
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


def gradient_metrics(gx, gy, mag, points, normal, tangent):
    sx, sy, sm = sample_map(gx, points), sample_map(gy, points), sample_map(mag, points)
    nr = np.abs(sx * normal[0] + sy * normal[1])
    tr = np.abs(sx * tangent[0] + sy * tangent[1])
    align = nr / (np.sqrt(sx * sx + sy * sy) + 1e-6)
    return {
        "gradient_median": safe_median(sm),
        "normal_response_median": safe_median(nr),
        "tangent_response_median": safe_median(tr),
        "normal_alignment_median": safe_median(align),
    }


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

    side_rows, hard_rows, doc_rows = [], [], []
    for doc_id in tqdm(docs, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        polygon = [point_xy(point) for point in record["visible_ground_truth_polygon"]]
        gx, gy, mag, angle = gradient_fields(gray)
        nms = non_maximum_suppression(mag, angle)

        doc_variant_stats = {}
        edge_maps = {}
        for config in CONFIGS:
            edge, threshold_candidates, threshold = directional_link(nms, angle, config)
            name = config["name"]
            edge_maps[name] = edge
            doc_variant_stats[name] = {
                **connected_stats(edge),
                "threshold": threshold,
                "candidate_pixels_before_link": int(np.sum(threshold_candidates > 0)),
                "edge_pixels_after_link": int(np.sum(edge > 0)),
            }

        for side_idx, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
            generated = side_samples(a, b)
            if generated is None:
                continue
            points, tangent, normal, length = generated
            normal, ambiguous = orient_inward(points, normal, polygon)
            base = {
                "document_id": doc_id,
                "side_index": side_idx,
                "side_length_px": length,
                "sample_count": len(points),
                "normal_ambiguous": ambiguous,
            }
            base.update(gradient_metrics(gx, gy, mag, points, normal, tangent))
            for name, edge in edge_maps.items():
                metrics = side_edge_metrics(edge, edge_distance(edge), points, normal)
                for key, value in metrics.items():
                    base[f"{name}_{key}"] = value
            side_rows.append(base)

            # Hard-negative parallel samples, evaluated with the same extracted edge maps.
            for offset in INWARD_OFFSETS:
                shifted = points + normal[None, :] * offset
                keep = np.array([inside_polygon(point, polygon) for point in shifted])
                if not np.any(keep):
                    continue
                q = shifted[keep]
                for name, edge in edge_maps.items():
                    metrics = side_edge_metrics(edge, edge_distance(edge), q, normal)
                    hard_rows.append({
                        "document_id": doc_id, "side_index": side_idx,
                        "inward_offset_px": offset, "method": name, **metrics,
                    })

        # Visuals: GT overlay, NMS magnitude, and each directional map.
        gt_points = np.round(np.asarray(polygon)).astype(np.int32)
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(overlay, [gt_points], True, (0, 255, 0), 3)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_gt_overlay.png"), overlay)

        nms_vis = cv2.normalize(nms, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        nms_color = cv2.applyColorMap(nms_vis, cv2.COLORMAP_TURBO)
        cv2.polylines(nms_color, [gt_points], True, (255, 255, 255), 2)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_nms.png"), nms_color)

        for name, edge in edge_maps.items():
            vis = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            cv2.polylines(vis, [gt_points], True, (0, 255, 0), 2)
            cv2.imwrite(str(args.output_dir / f"{doc_id}_{name}.png"), vis)

        doc_row = {"document_id": doc_id, "image_width": w, "image_height": h}
        for name, stats in doc_variant_stats.items():
            for key, value in stats.items():
                doc_row[f"{name}_{key}"] = value
        doc_rows.append(doc_row)

    write_csv(args.output_dir / "side_directional_metrics_v2_8.csv", side_rows)
    write_csv(args.output_dir / "hard_negative_directional_metrics_v2_8.csv", hard_rows)
    write_csv(args.output_dir / "document_directional_summary_v2_8.csv", doc_rows)

    metadata = {
        "version": "boundary_signal_audit_v2_8",
        "documents": docs,
        "configs": CONFIGS,
        "ground_truth_role": "GT is used only for evaluation, side sampling, and overlays; edge extraction is image-only.",
        "outputs": [
            "side_directional_metrics_v2_8.csv",
            "hard_negative_directional_metrics_v2_8.csv",
            "document_directional_summary_v2_8.csv",
            "per-document NMS and directional edge maps",
        ],
        "caveats": [
            "This is an experimental NMS plus local orientation-compatible linking method, not a standard edge detector.",
            "Morphological closing can bridge small gaps but may also connect unrelated structures.",
            "Hard-negative bands are internal GT samples and may cross legitimate printed content.",
            "Per-side coverage is measured in a ±6px corridor; it does not prove a continuous single contour.",
        ],
    }
    (args.output_dir / "metadata_v2_8.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(docs)}")
    print(f"GT side rows: {len(side_rows)}")
    print(f"Hard-negative rows: {len(hard_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __python__ if False else False:
    pass


if __name__ == "__main__":
    main()
