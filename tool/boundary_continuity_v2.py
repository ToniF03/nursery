#!/usr/bin/env python3
"""
Nursery Boundary Continuity Benchmark V2.

Measures gradient strength and normal alignment at fixed positions on visible
ground-truth document sides, then compares them with inward/outward offset
bands. Unlike V1, it does not select the strongest response in a +/- pixel
corridor and does not choose a threshold separately for each side.

Run from repository root:
  python tool/boundary_continuity_v2.py

Outputs:
  tool/output/boundary_continuity_v2/

The benchmark is diagnostic only; it does not modify production scanner code.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_DOCS = ["nursing_0002", "vitals_0017"]
SIGMAS = (1.5, 4.5)
# Fixed response thresholds in grayscale-intensity gradient units.
THRESHOLDS = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0)


def load_gt(path):
    records = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records[row["document_id"]] = row
    return records


def xy(point):
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    return float(point[0]), float(point[1])


def signed_area(poly):
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def is_frame_edge(a, b, w, h, eps=1.5):
    return (
        (abs(a[0]) <= eps and abs(b[0]) <= eps)
        or (abs(a[0] - (w - 1)) <= eps and abs(b[0] - (w - 1)) <= eps)
        or (abs(a[1]) <= eps and abs(b[1]) <= eps)
        or (abs(a[1] - (h - 1)) <= eps and abs(b[1] - (h - 1)) <= eps)
    )


def gaussian(gray, sigma):
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(
        im.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32
    )


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=float)
    if np.any(ok):
        xx, yy = xs[ok], ys[ok]
        xa, ya, xb, yb = x0[ok], y0[ok], x1[ok], y1[ok]
        wx, wy = xx - xa, yy - ya
        out[ok] = (
            arr[ya, xa] * (1 - wx) * (1 - wy)
            + arr[ya, xb] * wx * (1 - wy)
            + arr[yb, xa] * (1 - wx) * wy
            + arr[yb, xb] * wx * wy
        )
    return out


def make_maps(gray, sigma):
    smoothed = gaussian(gray, sigma)
    gy, gx = np.gradient(smoothed)
    magnitude = np.hypot(gx, gy)
    return gx, gy, magnitude


def longest_run_ratio(flags):
    flags = np.asarray(flags, dtype=bool)
    if not len(flags):
        return float("nan")
    longest = current = 0
    for value in flags:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest / len(flags)


def safe_stats(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {
            "valid_count": 0, "median": float("nan"),
            "p10": float("nan"), "p90": float("nan"),
            "mean": float("nan"),
        }
    return {
        "valid_count": int(len(v)),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
        "mean": float(np.mean(v)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=DEFAULT_DOCS)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_continuity_v2"))
    ap.add_argument("--samples-per-edge", type=int, default=180)
    ap.add_argument("--negative-near", type=int, default=20)
    ap.add_argument("--negative-far", type=int, default=80)
    ap.add_argument("--negative-step", type=int, default=2)
    args = ap.parse_args()

    if args.samples_per_edge < 10:
        raise SystemExit("--samples-per-edge must be at least 10")
    if args.negative_near <= 0 or args.negative_far < args.negative_near:
        raise SystemExit("Invalid negative band")
    if args.negative_step <= 0:
        raise SystemExit("--negative-step must be positive")

    gt = load_gt(args.ground_truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples, side_rows, doc_rows = [], [], []

    for doc_id in args.documents:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT document: {doc_id}")
        record = gt[doc_id]
        image_path = args.dataset_root / record["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing source image: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape
        polygon = [xy(p) for p in record["visible_ground_truth_polygon"]]
        area = signed_area(polygon)
        if abs(area) < 1e-6:
            raise SystemExit(f"{doc_id}: degenerate GT polygon")
        # In image coordinates (y grows downward), positive shoelace area
        # means clockwise winding; its left normal points into the polygon.
        inward_sign = 1.0 if area > 0 else -1.0

        physical_side_count = 0
        for side_idx, a in enumerate(polygon):
            b = polygon[(side_idx + 1) % len(polygon)]
            if is_frame_edge(a, b, w, h):
                continue
            physical_side_count += 1
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 1:
                continue
            nx, ny = -dy / length, dx / length
            in_nx, in_ny = inward_sign * nx, inward_sign * ny
            out_nx, out_ny = -in_nx, -in_ny
            ts = np.linspace(0.04, 0.96, args.samples_per_edge)
            xs = a[0] + ts * dx
            ys = a[1] + ts * dy

            inward_offsets = np.arange(
                args.negative_near, args.negative_far + 1, args.negative_step,
                dtype=float
            )
            outward_offsets = -inward_offsets

            for sigma in SIGMAS:
                gx, gy, mag = make_maps(gray, sigma)
                # Evaluate exactly at the GT boundary, not the max in a band.
                boundary_mag = bilinear(mag, xs, ys)
                boundary_gx = bilinear(gx, xs, ys)
                boundary_gy = bilinear(gy, xs, ys)
                norm = np.hypot(boundary_gx, boundary_gy)
                alignment = np.abs(
                    boundary_gx * nx + boundary_gy * ny
                ) / np.maximum(norm, 1e-8)

                # Fixed +/- 3 px boundary neighborhood, summarized by median.
                near_responses = []
                for off in (-3.0, 0.0, 3.0):
                    near_responses.append(
                        bilinear(mag, xs + off * nx, ys + off * ny)
                    )
                near_stack = np.vstack(near_responses)
                near_median = np.nanmedian(near_stack, axis=0)

                in_stack, out_stack = [], []
                for off in inward_offsets:
                    in_stack.append(
                        bilinear(mag, xs + off * in_nx, ys + off * in_ny)
                    )
                    out_stack.append(
                        bilinear(mag, xs + off * out_nx, ys + off * out_ny)
                    )
                in_stack = np.vstack(in_stack)
                out_stack = np.vstack(out_stack)
                in_median = np.nanmedian(in_stack, axis=0)
                out_median = np.nanmedian(out_stack, axis=0)
                in_valid_fraction = np.mean(np.isfinite(in_stack), axis=0)
                out_valid_fraction = np.mean(np.isfinite(out_stack), axis=0)

                # Preserve sample identity across all comparisons.
                for i, t in enumerate(ts):
                    samples.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "sample_index": i,
                        "t": float(t),
                        "boundary_magnitude": float(boundary_mag[i]),
                        "boundary_normal_alignment": float(alignment[i]),
                        "boundary_neighborhood_median": float(near_median[i]),
                        "inward_negative_median": float(in_median[i]),
                        "outward_negative_median": float(out_median[i]),
                        "inward_valid_fraction": float(in_valid_fraction[i]),
                        "outward_valid_fraction": float(out_valid_fraction[i]),
                    })

                # Per-side threshold sweep. Thresholds are fixed globally;
                # missing samples are excluded but remain visible in counts.
                for threshold in THRESHOLDS:
                    valid = np.isfinite(boundary_mag) & np.isfinite(alignment)
                    flags = (
                        (boundary_mag >= threshold) & (alignment >= 0.65)
                    )
                    flags_valid = flags[valid]
                    side_rows.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "threshold": threshold,
                        "sample_count": int(len(ts)),
                        "valid_boundary_samples": int(np.sum(valid)),
                        "joint_active_aligned_ratio": (
                            float(np.mean(flags_valid)) if np.any(valid)
                            else float("nan")
                        ),
                        "longest_joint_run_ratio": (
                            float(longest_run_ratio(flags_valid))
                            if np.any(valid) else float("nan")
                        ),
                        "median_boundary_magnitude": safe_stats(boundary_mag)["median"],
                        "median_boundary_alignment": safe_stats(alignment)["median"],
                        "inward_negative_valid_samples": int(np.sum(np.isfinite(in_median))),
                        "outward_negative_valid_samples": int(np.sum(np.isfinite(out_median))),
                    })

        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "polygon_signed_area": area,
            "polygon_winding": (
                "clockwise_image_coordinates" if area > 0
                else "counterclockwise_image_coordinates"
            ),
            "physical_gt_sides": physical_side_count,
            "image_path": str(image_path),
        })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "continuity_samples_v2.csv", samples)
    write_csv(args.output_dir / "continuity_threshold_sweep_v2.csv", side_rows)
    write_csv(args.output_dir / "document_summary_v2.csv", doc_rows)

    metadata = {
        "version": "boundary_continuity_v2",
        "documents": args.documents,
        "sigmas": list(SIGMAS),
        "samples_per_side": args.samples_per_edge,
        "fixed_gradient_thresholds": list(THRESHOLDS),
        "direction_alignment_threshold": 0.65,
        "boundary_measurement": (
            "gradient sampled exactly on the GT side; no strongest-response "
            "selection within a normal corridor"
        ),
        "boundary_neighborhood": "median magnitude at normal offsets -3, 0, +3 px",
        "negative_band_px": [args.negative_near, args.negative_far],
        "negative_step_px": args.negative_step,
        "missing_data": (
            "Out-of-image samples are NaN and excluded from statistics; "
            "valid counts are retained per sample and side."
        ),
        "caveats": [
            "GT sides are used only to define evaluation positions.",
            "Spatial samples along one side are correlated.",
            "Fixed thresholds are an exploratory sweep, not tuned operating points.",
            "Negative bands can contain paper texture, text, tables, or background; "
            "they are not automatically semantic hard negatives.",
            "The exact-boundary sample can be affected by GT rasterization error."
        ],
        "output_directory": str(args.output_dir),
    }
    (args.output_dir / "metadata_v2.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Documents: {len(doc_rows)}")
    print(f"Physical GT sides: {sum(r['physical_gt_sides'] for r in doc_rows)}")
    print(f"Sample rows: {len(samples)}")
    print(f"Threshold sweep rows: {len(side_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
