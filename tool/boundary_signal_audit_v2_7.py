#!/usr/bin/env python3
"""Boundary Signal Audit V2.7 — adaptive edge and continuity experiment.

Offline diagnostic only; no production scanner code is changed.
Compares low-threshold Canny, local adaptive hysteresis, and geometry-guided
Sobel-normal support along GT sides against internal hard negatives.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_signal_audit_v2_7")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
CANNY_PAIRS = ((5, 15), (10, 25), (15, 40), (20, 60))
INWARD_OFFSETS = (20, 40, 60, 80, 100)
SAMPLE_STEP = 3.0


def read_gt(path):
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                result[item["document_id"]] = item
    return result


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


def inside_polygon(point, polygon):
    return cv2.pointPolygonTest(
        np.asarray(polygon, np.float32), (float(point[0]), float(point[1])), False
    ) >= 0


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
    values = np.full(len(points), np.nan, np.float32)
    values[valid] = image[y[valid], x[valid]].astype(np.float32)
    return values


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
    ambiguous = plus == minus
    if minus and not plus:
        normal = -normal
    return normal, ambiguous


def canny_edges(gray):
    return {
        f"canny_{low}_{high}": cv2.Canny(gray, low, high, L2gradient=True)
        for low, high in CANNY_PAIRS
    }


def adaptive_hysteresis(magnitude, low_ratio=.35, high_ratio=.70, tile=64):
    """Tile-local hysteresis approximation with global connected-component linking."""
    h, w = magnitude.shape
    low = np.zeros((h, w), np.uint8)
    strong = np.zeros((h, w), np.uint8)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            patch = magnitude[y0:min(y0 + tile, h), x0:min(x0 + tile, w)]
            positive = patch[patch > 0]
            if positive.size == 0:
                continue
            p90 = float(np.percentile(positive, 90))
            high_t = max(8.0, p90 * high_ratio)
            low_t = max(3.0, high_t * low_ratio)
            ys, xs = np.where(patch >= low_t)
            low[y0 + ys, x0 + xs] = 255
            ys, xs = np.where(patch >= high_t)
            strong[y0 + ys, x0 + xs] = 255

    count, labels = cv2.connectedComponents(low, connectivity=8)
    keep_labels = np.unique(labels[strong > 0])
    keep_labels = keep_labels[keep_labels != 0]
    linked = np.isin(labels, keep_labels).astype(np.uint8) * 255
    return linked, low, strong, int(count - 1), int(len(keep_labels))


def connected_stats(edge):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (edge > 0).astype(np.uint8), connectivity=8
    )
    lengths = stats[1:, cv2.CC_STAT_AREA] if count > 1 else np.array([], dtype=int)
    return {
        "component_count": int(max(0, count - 1)),
        "largest_component_pixels": int(lengths.max()) if len(lengths) else 0,
        "components_ge_50px": int(np.sum(lengths >= 50)),
        "components_ge_200px": int(np.sum(lengths >= 200)),
    }


def side_edge_metrics(edge, distance, points, tangent, normal):
    h, w = edge.shape
    values = []
    for offset in range(-6, 7):
        x = np.rint(points[:, 0] + normal[0] * offset).astype(int)
        y = np.rint(points[:, 1] + normal[1] * offset).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        vals = np.zeros(len(points), np.uint8)
        vals[valid] = edge[y[valid], x[valid]]
        values.append(vals > 0)
    band = np.stack(values, axis=0)
    hit = np.any(band, axis=0)
    continuity = float(np.mean(hit))
    d0 = sample_map(distance, points)
    return {
        "edge_within_6px_ratio": continuity,
        "edge_exact_ratio": float(np.mean(band[6])),
        "median_distance_px": safe_median(d0),
        "longest_gap_samples": longest_false_run(hit),
        "normal_alignment_proxy": continuity,
    }


def longest_false_run(mask):
    best = current = 0
    for value in mask:
        if not value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def gradient_normal_metrics(gx, gy, mag, points, normal, tangent):
    sx = sample_map(gx, points)
    sy = sample_map(gy, points)
    sm = sample_map(mag, points)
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

    side_rows, doc_rows, negative_rows = [], [], []
    for doc_id in tqdm(docs, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        polygon = [point_xy(point) for point in record["visible_ground_truth_polygon"]]

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        edges = canny_edges(gray)
        adaptive, adaptive_low, adaptive_strong, adaptive_components, adaptive_kept = adaptive_hysteresis(mag)

        edge_variants = {**edges, "adaptive_hysteresis": adaptive}
        edge_stats = {
            name: connected_stats(edge) for name, edge in edge_variants.items()
        }
        edge_distances = {
            name: cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
            for name, edge in edge_variants.items()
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
                "image_width": w,
                "image_height": h,
            }

            # Edge variants: distance and coverage in a ±6px normal corridor.
            for name, edge in edge_variants.items():
                metrics = side_edge_metrics(edge, edge_distances[name], points, tangent, normal)
                for key, value in metrics.items():
                    base[f"{name}_{key}"] = value
                for key, value in edge_stats[name].items():
                    base[f"{name}_{key}"] = value

            # Direct gradient geometry at the GT side.
            base.update(gradient_normal_metrics(gx, gy, mag, points, normal, tangent))

            # Hard negatives are sampled inward, only if still inside the visible GT polygon.
            for offset in INWARD_OFFSETS:
                shifted = points + normal[None, :] * offset
                keep = np.array([inside_polygon(point, polygon) for point in shifted])
                if not np.any(keep):
                    continue
                q = shifted[keep]
                neg = gradient_normal_metrics(gx, gy, mag, q, normal, tangent)
                negative_rows.append({
                    "document_id": doc_id, "side_index": side_idx,
                    "inward_offset_px": offset, **neg,
                })
            side_rows.append(base)

        # Visual diagnostics.
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        gt_pts = np.round(np.asarray(polygon)).astype(np.int32)
        cv2.polylines(overlay, [gt_pts], True, (0, 255, 0), 3)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_gt_overlay.png"), overlay)

        for name, edge in edge_variants.items():
            vis = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            cv2.polylines(vis, [gt_pts], True, (0, 255, 0), 2)
            cv2.imwrite(str(args.output_dir / f"{doc_id}_{name}.png"), vis)

        mag_vis = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat = cv2.applyColorMap(mag_vis, cv2.COLORMAP_TURBO)
        cv2.polylines(heat, [gt_pts], True, (255, 255, 255), 2)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_sobel_normal_reference.png"), heat)

        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "gt_sides": sum(1 for row in side_rows if row["document_id"] == doc_id),
            **{
                f"{name}_{key}": value
                for name, stats in edge_stats.items()
                for key, value in stats.items()
            },
            "adaptive_low_pixels": int(np.sum(adaptive_low > 0)),
            "adaptive_strong_pixels": int(np.sum(adaptive_strong > 0)),
            "adaptive_connected_components_before_link": adaptive_components,
            "adaptive_components_retained": adaptive_kept,
        })

    write_csv(args.output_dir / "side_edge_metrics_v2_7.csv", side_rows)
    write_csv(args.output_dir / "hard_negative_gradient_metrics_v2_7.csv", negative_rows)
    write_csv(args.output_dir / "document_edge_summary_v2_7.csv", doc_rows)

    metadata = {
        "version": "boundary_signal_audit_v2_7",
        "documents": docs,
        "canny_thresholds": CANNY_PAIRS,
        "adaptive_hysteresis": {
            "tile_size": 64, "low_ratio": .35, "high_ratio": .70,
            "minimum_low": 3.0, "minimum_high": 8.0,
        },
        "ground_truth_role": "GT is used only for evaluation, side sampling, and overlays; it does not affect edge maps.",
        "outputs": [
            "side_edge_metrics_v2_7.csv",
            "hard_negative_gradient_metrics_v2_7.csv",
            "document_edge_summary_v2_7.csv",
            "per-document edge maps and overlays",
        ],
        "caveats": [
            "Adaptive hysteresis is an experimental tile-local approximation, not canonical Canny hysteresis.",
            "The ±6px corridor measures proximity, not exact pixelwise edge localization.",
            "Hard negatives are sampled inside the visible GT polygon and may include legitimate internal document lines.",
            "Global connected-component statistics are not a measure of document-boundary correctness.",
        ],
    }
    (args.output_dir / "metadata_v2_7.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(docs)}")
    print(f"GT side rows: {len(side_rows)}")
    print(f"Hard-negative rows: {len(negative_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
