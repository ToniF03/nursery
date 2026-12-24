#!/usr/bin/env python3
"""Boundary Signal Audit V2.6 — multiscale boundary evidence diagnostics.

Offline experiment only. Does not modify Nursery production scanner code.
Measures image evidence along visible GT sides and compares it with nearby
parallel hard-negative bands. Ground truth is used only for evaluation.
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
DEFAULT_OUTPUT = Path("tool/output/boundary_signal_audit_v2_6_2")
PROBLEM_DOCS = [
    "nursing_0002", "nursing_0009", "nursing_0010", "nursing_0014",
    "nursing_0022", "short_fields_0013", "short_fields_0015",
    "short_fields_0025", "short_fields_0026", "short_fields_0029",
]
SIGMAS = (0.0, 1.5, 3.0, 5.0, 8.0, 12.0)
CANNY_THRESHOLDS = ((20, 60), (35, 110), (50, 150), (75, 200))
NEGATIVE_OFFSETS = (20, 40, 60, 80, 100)
SAMPLE_STEP = 4.0


def read_gt(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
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
        " | ".join(str(item.resolve()) for item in options)
    )


def point_xy(point):
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    return float(point[0]), float(point[1])


def point_in_polygon(x, y, polygon):
    return cv2.pointPolygonTest(
        np.asarray(polygon, np.float32), (float(x), float(y)), False
    ) >= 0


def make_samples(a, b, step=SAMPLE_STEP, trim_ratio=0.05):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 2:
        return None
    tangent = vec / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    n = max(12, int(length / step))
    t = np.linspace(trim_ratio, 1.0 - trim_ratio, n, dtype=np.float32)
    points = a[None, :] + t[:, None] * vec[None, :]
    return points, tangent, normal, length


def sample_map(image, points, dx, dy):
    h, w = image.shape[:2]
    x = np.rint(points[:, 0] + dx).astype(np.int32)
    y = np.rint(points[:, 1] + dy).astype(np.int32)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    values = np.full(len(points), np.nan, np.float32)
    values[valid] = image[y[valid], x[valid]].astype(np.float32)
    return values


def safe_median(values):
    values = np.asarray(values, np.float32)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else float("nan")


def safe_mean(values):
    values = np.asarray(values, np.float32)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def gradient_maps(gray, sigma):
    if sigma > 0:
        smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    else:
        smoothed = gray
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    return gx, gy, magnitude


def band_intensity(gray, points, normal, offsets):
    samples = []
    for offset in offsets:
        vals = sample_map(gray, points, normal[0] * offset, normal[1] * offset)
        samples.extend(vals[np.isfinite(vals)].tolist())
    return np.asarray(samples, np.float32)


def side_measurements(gray, edge_maps, canny_maps, polygon, doc_id):
    rows = []
    h, w = gray.shape
    for side_idx, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
        generated = make_samples(a, b)
        if generated is None:
            continue
        points, tangent, normal, length = generated

        # A normal has two possible signs. Keep the one pointing inside the GT polygon.
        normal_ambiguous = False
        probe = points[len(points) // 2]
        plus_inside = point_in_polygon(*(probe + normal * 5), polygon)
        minus_inside = point_in_polygon(*(probe - normal * 5), polygon)
        if minus_inside and not plus_inside:
            normal = -normal
        elif plus_inside == minus_inside:
            # Ambiguous (e.g. frame-coincident or degenerate polygon side).
            # Keep deterministic direction and flag it in the output.
            normal_ambiguous = True
        else:
            normal_ambiguous = False

        row_base = {
            "document_id": doc_id,
            "side_index": side_idx,
            "side_length_px": length,
            "sample_count": len(points),
            "normal_ambiguous": normal_ambiguous,
            "frame_coincident": bool(
                np.mean((points[:, 0] < 1) | (points[:, 0] > w - 2) |
                        (points[:, 1] < 1) | (points[:, 1] > h - 2)) >= 0.90
            ),
        }

        # Contrast: near-side bands straddling the boundary, plus wider context bands.
        inner_near = band_intensity(gray, points, normal, (3, 5, 7, 9))
        outer_near = band_intensity(gray, points, -normal, (3, 5, 7, 9))
        inner_far = band_intensity(gray, points, normal, (12, 16, 20))
        outer_far = band_intensity(gray, points, -normal, (12, 16, 20))
        row_base.update({
            "near_band_abs_contrast": abs(safe_median(inner_near) - safe_median(outer_near)),
            "far_band_abs_contrast": abs(safe_median(inner_far) - safe_median(outer_far)),
            "inner_near_median": safe_median(inner_near),
            "outer_near_median": safe_median(outer_near),
            "inner_far_median": safe_median(inner_far),
            "outer_far_median": safe_median(outer_far),
        })

        for sigma, (gx, gy, mag) in edge_maps.items():
            gx0 = sample_map(gx, points, 0, 0)
            gy0 = sample_map(gy, points, 0, 0)
            mag0 = sample_map(mag, points, 0, 0)
            normal_response = np.abs(gx0 * normal[0] + gy0 * normal[1])
            tangent_response = np.abs(gx0 * tangent[0] + gy0 * tangent[1])
            align = normal_response / (np.sqrt(gx0 * gx0 + gy0 * gy0) + 1e-6)

            nearby_mag, nearby_normal, nearby_offsets = [], [], []
            for offset in range(-30, 31, 2):
                gxs = sample_map(gx, points, normal[0] * offset, normal[1] * offset)
                gys = sample_map(gy, points, normal[0] * offset, normal[1] * offset)
                mgs = sample_map(mag, points, normal[0] * offset, normal[1] * offset)
                nearby_mag.append(mgs)
                nearby_normal.append(np.abs(gxs * normal[0] + gys * normal[1]))
                nearby_offsets.append(np.full(len(points), offset, np.float32))
            mag_stack = np.stack(nearby_mag, axis=0)
            normal_stack = np.stack(nearby_normal, axis=0)
            offset_stack = np.stack(nearby_offsets, axis=0)
            best_idx = np.nanargmax(np.where(np.isfinite(normal_stack), normal_stack, -1), axis=0)
            best_normal = np.take_along_axis(normal_stack, best_idx[None, :], axis=0)[0]
            best_offset = np.take_along_axis(offset_stack, best_idx[None, :], axis=0)[0]
            best_mag = np.take_along_axis(mag_stack, best_idx[None, :], axis=0)[0]

            prefix = f"sigma_{str(sigma).replace('.', '_')}"
            row_base.update({
                f"{prefix}_boundary_gradient_median": safe_median(mag0),
                f"{prefix}_normal_response_median": safe_median(normal_response),
                f"{prefix}_normal_alignment_median": safe_median(align),
                f"{prefix}_tangent_response_median": safe_median(tangent_response),
                f"{prefix}_nearby_max_normal_median": safe_median(best_normal),
                f"{prefix}_nearby_peak_offset_median": safe_median(best_offset),
                f"{prefix}_nearby_peak_gradient_median": safe_median(best_mag),
            })

        for low, high in CANNY_THRESHOLDS:
            edges = canny_maps[(low, high)]
            distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
            d = sample_map(distance, points, 0, 0)
            prefix = f"canny_{low}_{high}"
            row_base.update({
                f"{prefix}_within_2px_ratio": safe_mean(d <= 2),
                f"{prefix}_within_5px_ratio": safe_mean(d <= 5),
                f"{prefix}_median_distance_px": safe_median(d),
            })

        # Hard negatives: parallel bands inward, only where points remain inside GT polygon.
        for offset in NEGATIVE_OFFSETS:
            shifted = points + normal[None, :] * offset
            keep = np.array([point_in_polygon(x, y, polygon) for x, y in shifted])
            if not np.any(keep):
                continue
            shifted = shifted[keep]
            for sigma, (gx, gy, mag) in edge_maps.items():
                gxs = sample_map(gx, shifted, 0, 0)
                gys = sample_map(gy, shifted, 0, 0)
                mags = sample_map(mag, shifted, 0, 0)
                response = np.abs(gxs * normal[0] + gys * normal[1])
                prefix = f"inner_{offset}px_sigma_{str(sigma).replace('.', '_')}"
                row_base[f"{prefix}_gradient_median"] = safe_median(mags)
                row_base[f"{prefix}_normal_response_median"] = safe_median(response)
        rows.append(row_base)
    return rows


def make_visuals(gray, edge_maps, canny_maps, polygon, output_dir, doc_id):
    h, w = gray.shape
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pts = np.round(np.asarray(polygon)).astype(np.int32)
    cv2.polylines(overlay, [pts], True, (0, 255, 0), 3)
    cv2.imwrite(str(output_dir / f"{doc_id}_gt_overlay.png"), overlay)

    for sigma, (_, _, mag) in edge_maps.items():
        norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        cv2.polylines(heat, [pts], True, (255, 255, 255), 2)
        cv2.imwrite(str(output_dir / f"{doc_id}_gradient_sigma_{str(sigma).replace('.', '_')}.png"), heat)

    for (low, high), edges in canny_maps.items():
        vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        cv2.imwrite(str(output_dir / f"{doc_id}_canny_{low}_{high}.png"), vis)



def write_csv(path, rows):
    """Write dictionaries to UTF-8 CSV, preserving the union of row fields."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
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
    document_ids = args.documents or [doc for doc in PROBLEM_DOCS if doc in gt]
    missing = [doc for doc in document_ids if doc not in gt]
    if missing:
        raise KeyError(f"Documents not found in ground truth: {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    side_rows, doc_rows = [], []
    for doc_id in tqdm(document_ids, desc="Documents", unit="doc"):
        record = gt[doc_id]
        image_path = resolve_image(args.dataset_root, record["image"])
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        h, w = gray.shape
        polygon = [point_xy(point) for point in record["visible_ground_truth_polygon"]]

        edge_maps = {sigma: gradient_maps(gray, sigma) for sigma in SIGMAS}
        canny_maps = {
            thresholds: cv2.Canny(gray, thresholds[0], thresholds[1], L2gradient=True)
            for thresholds in CANNY_THRESHOLDS
        }
        rows = side_measurements(gray, edge_maps, canny_maps, polygon, doc_id)
        side_rows.extend(rows)
        for row in rows:
            row["image_width"] = w
            row["image_height"] = h
            row["image_path"] = str(image_path)

        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "visible_gt_sides": len(rows),
            "non_frame_sides": sum(not row["frame_coincident"] for row in rows),
            "median_near_band_abs_contrast": float(np.nanmedian([r["near_band_abs_contrast"] for r in rows])),
            "median_sigma_0_boundary_gradient": float(np.nanmedian([r["sigma_0_0_boundary_gradient_median"] for r in rows])),
            "median_sigma_3_boundary_gradient": float(np.nanmedian([r["sigma_3_0_boundary_gradient_median"] for r in rows])),
            "median_sigma_8_boundary_gradient": float(np.nanmedian([r["sigma_8_0_boundary_gradient_median"] for r in rows])),
        })
        make_visuals(gray, edge_maps, canny_maps, polygon, args.output_dir, doc_id)

    write_csv(args.output_dir / "side_signal_metrics_v2_6_2.csv", side_rows)
    write_csv(args.output_dir / "document_signal_summary_v2_6_2.csv", doc_rows)

    metadata = {
        "version": "boundary_signal_audit_v2_6_2",
        "documents": document_ids,
        "sigmas": SIGMAS,
        "canny_thresholds": CANNY_THRESHOLDS,
        "negative_offsets_px": NEGATIVE_OFFSETS,
        "ground_truth_role": "GT polygons are used only to sample/evaluate boundary signal and construct visual overlays.",
        "outputs": [
            "side_signal_metrics_v2_6_2.csv",
            "document_signal_summary_v2_6_2.csv",
            "per-document GT overlays, multiscale gradient maps, and Canny maps",
        ],
        "caveats": [
            "Sobel magnitudes are raw CV_32F derivative magnitudes, not display-scaled PNG values.",
            "Normal direction is inferred from polygon interior; frame-coincident/ambiguous sides are flagged.",
            "Hard-negative bands are sampled only where shifted points remain inside the GT polygon.",
            "This is a signal audit, not a document detector or production change.",
        ],
    }
    (args.output_dir / "metadata_v2_6_2.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents analyzed: {len(document_ids)}")
    print(f"GT side rows: {len(side_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
