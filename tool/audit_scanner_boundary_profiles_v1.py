#!/usr/bin/env python3
"""
Measure grayscale and RGB appearance profiles normal to visible physical
ground-truth document edges. Uses original source images, not the 8-bit
Sobel visualization.

Run from Nursery repository root:
python tool/audit_scanner_boundary_profiles_v1.py

Default source images are resolved from:
ml/ocr/dataset/real_world_synthetic_v2/<image field from GT JSONL>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_GT = Path(
    "ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/"
    "geometry_test_ground_truth.jsonl"
)
DEFAULT_DOCS = ["nursing_0002", "vitals_0017", "laboratory_0006"]


def load_jsonl(path):
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["document_id"]] = row
    return rows


def point_xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def bilinear(image, xs, ys):
    h, w = image.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=float)
    if np.any(valid):
        xv, yv = xs[valid], ys[valid]
        xa, ya = x0[valid], y0[valid]
        xb, yb = x1[valid], y1[valid]
        wx, wy = xv - xa, yv - ya
        out[valid] = (
            image[ya, xa] * (1-wx) * (1-wy)
            + image[ya, xb] * wx * (1-wy)
            + image[yb, xa] * (1-wx) * wy
            + image[yb, xb] * wx * wy
        )
    return out


def sample_edge(rgb, a, b, offsets, samples):
    h, w, _ = rgb.shape
    gray = (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    )
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    nx, ny = -dy / length, dx / length
    result = []
    for i, t in enumerate(np.linspace(0.03, 0.97, samples)):
        x, y = a[0] + t * dx, a[1] + t * dy
        px = x + offsets * nx
        py = y + offsets * ny
        vals = bilinear(gray, px, py)
        rgb_channels = [bilinear(rgb[:, :, c], px, py) for c in range(3)]
        for j, off in enumerate(offsets):
            if not np.isfinite(vals[j]):
                continue
            result.append({
                "sample_index": i,
                "t": float(t),
                "offset_px": int(off),
                "gray": float(vals[j]),
                "red": float(rgb_channels[0][j]),
                "green": float(rgb_channels[1][j]),
                "blue": float(rgb_channels[2][j]),
            })
    return result


def robust_median(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--image-root", type=Path,
                    default=Path("ml/ocr/dataset/real_world_synthetic_v2"))
    ap.add_argument("--documents", nargs="*", default=DEFAULT_DOCS)
    ap.add_argument("--radius", type=int, default=40,
                    help="Profile radius on each side of GT edge, in source-image pixels.")
    ap.add_argument("--samples-per-edge", type=int, default=220)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/scanner_boundary_profiles_v1"))
    args = ap.parse_args()

    gt = load_jsonl(args.ground_truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.arange(-args.radius, args.radius + 1, dtype=int)
    profile_rows, summary_rows = [], []

    for doc_id in args.documents:
        if doc_id not in gt:
            raise SystemExit(f"Ground-truth record missing: {doc_id}")
        row = gt[doc_id]
        image_path = args.image_root / row["image"]
        if not image_path.exists():
            raise SystemExit(
                f"Source image not found: {image_path}\n"
                "Use --image-root to point at the dataset root containing the image path."
            )
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=float)
        h, w = rgb.shape[:2]
        if w != int(row["image_width"]) or h != int(row["image_height"]):
            raise SystemExit(
                f"{doc_id}: image is {w}x{h}, GT says "
                f"{row['image_width']}x{row['image_height']}"
            )
        polygon = [point_xy(p) for p in row["visible_ground_truth_polygon"]]

        # In this clipped-polygon format, segments coincident with the image
        # frame are clipping boundaries, not independent physical page edges.
        for side_idx, a in enumerate(polygon):
            b = polygon[(side_idx + 1) % len(polygon)]
            eps = 1.5
            if ((abs(a[0]) < eps and abs(b[0]) < eps)
                or (abs(a[0] - (w-1)) < eps and abs(b[0] - (w-1)) < eps)
                or (abs(a[1]) < eps and abs(b[1]) < eps)
                or (abs(a[1] - (h-1)) < eps and abs(b[1] - (h-1)) < eps)):
                continue
            length = math.dist(a, b)
            samples = sample_edge(rgb, a, b, offsets, args.samples_per_edge)
            by_t = {}
            for s in samples:
                by_t.setdefault(s["sample_index"], []).append(s)
                profile_rows.append({
                    "document_id": doc_id,
                    "gt_side_index": side_idx,
                    "side_length_source_px": length,
                    **s,
                })

            # Per-position inside/outside contrast: robust medians of two
            # 12px bands, separated from the exact boundary by 3px.
            inside_d, outside_d = [], []
            for group in by_t.values():
                for s in group:
                    if 3 <= s["offset_px"] <= 15:
                        inside_d.append(s["gray"])
                    elif -15 <= s["offset_px"] <= -3:
                        outside_d.append(s["gray"])
            in_med, out_med = robust_median(inside_d), robust_median(outside_d)
            summary_rows.append({
                "document_id": doc_id,
                "gt_side_index": side_idx,
                "side_length_source_px": length,
                "inside_band_median_gray_offsets_3_to_15": in_med,
                "outside_band_median_gray_offsets_minus15_to_minus3": out_med,
                "absolute_inside_outside_contrast": abs(in_med - out_med),
                "profile_sample_count": len(samples),
                "image_path": str(image_path),
            })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "boundary_profile_samples.csv", profile_rows)
    write_csv(args.output_dir / "boundary_profile_summary.csv", summary_rows)
    metadata = {
        "documents": args.documents,
        "radius_source_px": args.radius,
        "samples_per_edge": args.samples_per_edge,
        "source_image_resolution": "native resolution from GT JSONL",
        "edge_selection": "only non-image-frame segments of visible GT polygon",
        "normal_sign": "positive offset follows the directed segment's left normal; "
                       "verify inside/outside orientation from the polygon winding",
        "contrast_bands": {
            "positive": "3..15 px",
            "negative": "-15..-3 px",
        },
        "caution": "Positive/negative side is orientation-dependent. Use absolute contrast "
                   "unless inside/outside orientation is independently verified."
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Documents: {len(args.documents)}")
    print(f"Physical GT sides measured: {len(summary_rows)}")
    print(f"Profile samples: {len(profile_rows)}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
