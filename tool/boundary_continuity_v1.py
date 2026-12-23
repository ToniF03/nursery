#!/usr/bin/env python3
"""
Nursery Boundary Continuity Benchmark V1.

Evaluates whether true document edges exhibit spatially continuous gradient
responses and direction consistency compared with hard-negative lines inside
and outside the paper.

Run from repository root:
  python tool/boundary_continuity_v1.py

All outputs go to tool/output/boundary_continuity_v1 by default.
This is a diagnostic benchmark only. Ground truth defines evaluation segments;
it is not used to construct feature maps or a production detector.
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
        poly[i][0] * poly[(i+1) % len(poly)][1]
        - poly[(i+1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def frame_edge(a, b, w, h, eps=1.5):
    return (
        (abs(a[0]) <= eps and abs(b[0]) <= eps)
        or (abs(a[0]-(w-1)) <= eps and abs(b[0]-(w-1)) <= eps)
        or (abs(a[1]) <= eps and abs(b[1]) <= eps)
        or (abs(a[1]-(h-1)) <= eps and abs(b[1]-(h-1)) <= eps)
    )


def gaussian(gray, sigma):
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=sigma)),
                      dtype=np.float32)


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = x0+1, y0+1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=float)
    if np.any(ok):
        xx, yy = xs[ok], ys[ok]
        xa, ya, xb, yb = x0[ok], y0[ok], x1[ok], y1[ok]
        wx, wy = xx-xa, yy-ya
        out[ok] = (
            arr[ya, xa]*(1-wx)*(1-wy) + arr[ya, xb]*wx*(1-wy)
            + arr[yb, xa]*(1-wx)*wy + arr[yb, xb]*wx*wy
        )
    return out


def feature_maps(gray, sigma):
    smooth = gaussian(gray, sigma)
    gy, gx = np.gradient(smooth)
    mag = np.hypot(gx, gy)
    return smooth, gx, gy, mag


def sample_side(gx, gy, mag, a, b, inward_sign, sample_count,
                positive_radius, negative_near, negative_far, negative_step):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    # Left normal; polygon winding decides which side is inward.
    nx, ny = -dy/length, dx/length
    inward_nx, inward_ny = inward_sign*nx, inward_sign*ny
    offsets_pos = np.arange(-positive_radius, positive_radius+1, dtype=float)
    offsets_in = np.arange(negative_near, negative_far+1, negative_step, dtype=float)
    offsets_out = -offsets_in
    rows = []
    for idx, t in enumerate(np.linspace(0.04, 0.96, sample_count)):
        x, y = a[0]+t*dx, a[1]+t*dy
        px = x + offsets_pos*nx
        py = y + offsets_pos*ny
        p_mag = bilinear(mag, px, py)
        p_gx = bilinear(gx, px, py)
        p_gy = bilinear(gy, px, py)
        valid = np.isfinite(p_mag) & np.isfinite(p_gx) & np.isfinite(p_gy)
        if not np.any(valid):
            continue
        # Boundary response: strongest magnitude in +/- positive_radius.
        k = int(np.nanargmax(p_mag))
        response = float(p_mag[k])
        gxv, gyv = float(p_gx[k]), float(p_gy[k])
        gnorm = math.hypot(gxv, gyv)
        # Gradient should be parallel to the side normal, sign-independent.
        alignment = abs(gxv*nx + gyv*ny) / max(gnorm, 1e-8)

        ix = x + offsets_in*inward_nx
        iy = y + offsets_in*inward_ny
        ox = x + offsets_out*inward_nx
        oy = y + offsets_out*inward_ny
        in_values = bilinear(mag, ix, iy)
        out_values = bilinear(mag, ox, oy)
        in_values = in_values[np.isfinite(in_values)]
        out_values = out_values[np.isfinite(out_values)]

        rows.append({
            "sample_index": idx,
            "t": float(t),
            "response": response,
            "direction_alignment": float(alignment),
            "inward_negative_median": float(np.median(in_values)) if len(in_values) else float("nan"),
            "outward_negative_median": float(np.median(out_values)) if len(out_values) else float("nan"),
        })
    return rows


def continuity_metrics(values, alignments, threshold):
    values = np.asarray(values, dtype=float)
    alignments = np.asarray(alignments, dtype=float)
    valid = np.isfinite(values) & np.isfinite(alignments)
    values, alignments = values[valid], alignments[valid]
    if not len(values):
        return {}
    active = values >= threshold
    aligned = alignments >= 0.65
    combined = active & aligned
    # Longest consecutive run, expressed as fraction of available samples.
    longest = current = 0
    for flag in combined:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return {
        "median_response": float(np.median(values)),
        "p10_response": float(np.percentile(values, 10)),
        "median_direction_alignment": float(np.median(alignments)),
        "response_active_ratio": float(np.mean(active)),
        "direction_aligned_ratio": float(np.mean(aligned)),
        "joint_active_aligned_ratio": float(np.mean(combined)),
        "longest_joint_run_ratio": float(longest/max(len(combined), 1)),
        "sample_count": int(len(values)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=DEFAULT_DOCS)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_continuity_v1"))
    ap.add_argument("--samples-per-edge", type=int, default=180)
    ap.add_argument("--positive-radius", type=int, default=3)
    ap.add_argument("--negative-near", type=int, default=20)
    ap.add_argument("--negative-far", type=int, default=80)
    ap.add_argument("--negative-step", type=int, default=2)
    ap.add_argument("--response-threshold-percentile", type=float, default=70.0)
    args = ap.parse_args()

    gt = load_gt(args.ground_truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows, side_rows, doc_rows = [], [], []

    for doc_id in args.documents:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT document: {doc_id}")
        row = gt[doc_id]
        image_path = args.dataset_root / row["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing source image: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape
        polygon = [xy(p) for p in row["visible_ground_truth_polygon"]]
        area = signed_area(polygon)
        if abs(area) < 1e-6:
            raise SystemExit(f"{doc_id}: degenerate GT polygon")
        inward_sign = 1.0 if area > 0 else -1.0

        physical_sides = 0
        for side_idx, a in enumerate(polygon):
            b = polygon[(side_idx+1) % len(polygon)]
            if frame_edge(a, b, w, h):
                continue
            physical_sides += 1
            for sigma in SIGMAS:
                smooth, gx, gy, mag = feature_maps(gray, sigma)
                samples = sample_side(
                    gx, gy, mag, a, b, inward_sign,
                    args.samples_per_edge, args.positive_radius,
                    args.negative_near, args.negative_far, args.negative_step,
                )
                if not samples:
                    continue

                responses = np.array([s["response"] for s in samples], dtype=float)
                alignments = np.array([s["direction_alignment"] for s in samples], dtype=float)
                threshold = float(np.percentile(responses, args.response_threshold_percentile))
                metrics = continuity_metrics(responses, alignments, threshold)
                if metrics:
                    side_rows.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "response_threshold": threshold,
                        **metrics,
                    })
                for s in samples:
                    sample_rows.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "response_threshold": threshold,
                        **s,
                        "joint_active_aligned": bool(
                            s["response"] >= threshold
                            and s["direction_alignment"] >= 0.65
                        ),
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
            "physical_gt_sides": physical_sides,
            "image_path": str(image_path),
        })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "continuity_samples_v1.csv", sample_rows)
    write_csv(args.output_dir / "continuity_side_metrics_v1.csv", side_rows)
    write_csv(args.output_dir / "document_summary_v1.csv", doc_rows)
    (args.output_dir / "metadata_v1.json").write_text(json.dumps({
        "version": "boundary_continuity_v1",
        "documents": args.documents,
        "sigmas": list(SIGMAS),
        "samples_per_side": args.samples_per_edge,
        "response_threshold_percentile": args.response_threshold_percentile,
        "direction_alignment_threshold": 0.65,
        "negative_band_px": [args.negative_near, args.negative_far],
        "note": (
            "The response threshold is set per side from that side's own response "
            "distribution. Therefore continuity ratios describe within-side "
            "consistency, not a classifier's ability to separate GT from negatives. "
            "Compare direction alignment and negative-band responses separately. "
            "Samples are spatially correlated; this is exploratory."
        ),
        "output_directory": str(args.output_dir),
    }, indent=2), encoding="utf-8")

    print(f"Documents: {len(doc_rows)}")
    print(f"Physical GT sides: {sum(r['physical_gt_sides'] for r in doc_rows)}")
    print(f"Side metric rows: {len(side_rows)}")
    print(f"Sample rows: {len(sample_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
