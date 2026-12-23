#!/usr/bin/env python3
"""
Nursery Boundary Hard-Negative Benchmark V1.

Compares true visible document sides with strong, straight internal image
structures (e.g. table rules, form borders, long text baselines) mined by
Canny + probabilistic Hough transform inside the GT document polygon.

Requirements:
  pip install numpy pillow opencv-python

Run from repository root:
  python tool/boundary_hard_negative_v1.py

Outputs:
  tool/output/boundary_hard_negative_v1/

This is a diagnostic benchmark only. It does not modify production scanner
code. Hough candidates are mined from the image and are not hand-labelled
semantic classes; inspect overlays before interpreting them as table/text
negatives.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
SIGMAS = (1.5, 4.5)


def load_gt(path):
    records = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                records[r["document_id"]] = r
    return records


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def signed_area(poly):
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def is_frame_side(a, b, w, h, eps=1.5):
    return (
        (abs(a[0]) <= eps and abs(b[0]) <= eps)
        or (abs(a[0] - (w - 1)) <= eps and abs(b[0] - (w - 1)) <= eps)
        or (abs(a[1]) <= eps and abs(b[1]) <= eps)
        or (abs(a[1] - (h - 1)) <= eps and abs(b[1] - (h - 1)) <= eps)
    )


def blur(gray, sigma):
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=sigma)),
                      dtype=np.float32)


def gradient_maps(gray, sigma):
    sm = blur(gray, sigma)
    gy, gx = np.gradient(sm)
    return gx, gy, np.hypot(gx, gy)


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(np.shape(xs), np.nan, dtype=float)
    if np.any(ok):
        xx, yy = xs[ok], ys[ok]
        xa, ya, xb, yb = x0[ok], y0[ok], x1[ok], y1[ok]
        wx, wy = xx - xa, yy - ya
        out[ok] = (
            arr[ya, xa] * (1-wx) * (1-wy)
            + arr[ya, xb] * wx * (1-wy)
            + arr[yb, xa] * (1-wx) * wy
            + arr[yb, xb] * wx * wy
        )
    return out


def point_in_polygon(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def segment_inside_polygon(a, b, poly, margin_samples=15):
    for t in np.linspace(0.05, 0.95, margin_samples):
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        if not point_in_polygon(x, y, poly):
            return False
    return True


def segment_distance_to_polygon_edges(a, b, poly):
    # Approximate minimum distance of candidate segment samples to GT edges.
    pts = [(a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1]))
           for t in np.linspace(0.05, 0.95, 25)]
    min_dist = float("inf")
    for p in pts:
        for i, q in enumerate(poly):
            r = poly[(i+1) % len(poly)]
            vx, vy = r[0]-q[0], r[1]-q[1]
            denom = vx*vx + vy*vy
            u = 0.0 if denom <= 1e-12 else max(
                0.0, min(1.0, ((p[0]-q[0])*vx + (p[1]-q[1])*vy)/denom)
            )
            proj = (q[0]+u*vx, q[1]+u*vy)
            min_dist = min(min_dist, math.hypot(p[0]-proj[0], p[1]-proj[1]))
    return min_dist


def sample_segment(gx, gy, mag, a, b, sample_count):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return None
    ts = np.linspace(0.04, 0.96, sample_count)
    xs, ys = a[0] + ts*dx, a[1] + ts*dy
    nx, ny = -dy/length, dx/length
    gxx, gyy = bilinear(gx, xs, ys), bilinear(gy, xs, ys)
    response = bilinear(mag, xs, ys)
    norm = np.hypot(gxx, gyy)
    alignment = np.abs(gxx*nx + gyy*ny) / np.maximum(norm, 1e-8)
    valid = np.isfinite(response) & np.isfinite(alignment)
    if np.sum(valid) < max(10, int(0.5*sample_count)):
        return None
    r, al = response[valid], alignment[valid]
    return {
        "length_px": length,
        "valid_samples": int(np.sum(valid)),
        "median_gradient": float(np.median(r)),
        "p90_gradient": float(np.percentile(r, 90)),
        "median_normal_alignment": float(np.median(al)),
        "alignment_ge_065_ratio": float(np.mean(al >= 0.65)),
        "joint_top30_alignment_ratio": float(np.mean(
            (r >= np.percentile(r, 70)) & (al >= 0.65)
        )),
    }


def mine_hough_lines(gray, polygon, min_length, max_lines, canny1, canny2,
                     hough_threshold, max_gap, edge_margin):
    image_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    edges = cv2.Canny(image_u8, canny1, canny2, L2gradient=True)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi/180,
        threshold=hough_threshold, minLineLength=min_length,
        maxLineGap=max_gap
    )
    candidates = []
    if lines is None:
        return edges, candidates
    h, w = gray.shape
    lines = np.asarray(lines).reshape(-1, 4)

    for raw in lines:
        x1, y1, x2, y2 = map(float, raw)
        a, b = (x1, y1), (x2, y2)
        length = math.hypot(x2-x1, y2-y1)
        if length < min_length:
            continue
        if not segment_inside_polygon(a, b, polygon):
            continue
        edge_dist = segment_distance_to_polygon_edges(a, b, polygon)
        if edge_dist < edge_margin:
            continue
        candidates.append({
            "a": a, "b": b, "length_px": length,
            "edge_distance_px": edge_dist,
            "angle_deg": math.degrees(math.atan2(y2-y1, x2-x1)) % 180.0,
        })
    # Deduplicate near-identical Hough segments.
    candidates.sort(key=lambda x: x["length_px"], reverse=True)
    kept = []
    for c in candidates:
        mid = ((c["a"][0]+c["b"][0])/2, (c["a"][1]+c["b"][1])/2)
        duplicate = False
        for k in kept:
            kmid = ((k["a"][0]+k["b"][0])/2, (k["a"][1]+k["b"][1])/2)
            angle_delta = abs(c["angle_deg"]-k["angle_deg"])
            angle_delta = min(angle_delta, 180-angle_delta)
            if angle_delta < 4 and math.hypot(mid[0]-kmid[0], mid[1]-kmid[1]) < 12:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)
        if len(kept) >= max_lines:
            break
    return edges, kept


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=None)
    ap.add_argument("--samples-per-segment", type=int, default=120)
    ap.add_argument("--min-line-length", type=int, default=55)
    ap.add_argument("--max-lines-per-document", type=int, default=250)
    ap.add_argument("--canny-low", type=int, default=35)
    ap.add_argument("--canny-high", type=int, default=110)
    ap.add_argument("--hough-threshold", type=int, default=35)
    ap.add_argument("--max-line-gap", type=int, default=12)
    ap.add_argument("--edge-margin", type=float, default=12.0)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_hard_negative_v1"))
    args = ap.parse_args()

    gt = load_gt(args.ground_truth)
    doc_ids = args.documents if args.documents else sorted(gt)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows, summary_rows, doc_rows = [], [], []

    for doc_id in doc_ids:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT document: {doc_id}")
        rec = gt[doc_id]
        image_path = args.dataset_root / rec["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing image: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape
        poly = [xy(p) for p in rec["visible_ground_truth_polygon"]]

        edge_map, negatives = mine_hough_lines(
            gray, poly, args.min_line_length, args.max_lines_per_document,
            args.canny_low, args.canny_high, args.hough_threshold,
            args.max_line_gap, args.edge_margin
        )

        positive_sides = []
        for side_idx, a in enumerate(poly):
            b = poly[(side_idx+1) % len(poly)]
            if is_frame_side(a, b, w, h):
                continue
            positive_sides.append((side_idx, a, b))

        for sigma in SIGMAS:
            gx, gy, mag = gradient_maps(gray, sigma)
            for side_idx, a, b in positive_sides:
                metrics = sample_segment(
                    gx, gy, mag, a, b, args.samples_per_segment
                )
                if metrics is None:
                    continue
                summary_rows.append({
                    "document_id": doc_id,
                    "segment_type": "gt_document_edge",
                    "segment_id": f"gt_side_{side_idx}",
                    "sigma": sigma,
                    "angle_deg": math.degrees(math.atan2(
                        b[1]-a[1], b[0]-a[0]
                    )) % 180.0,
                    "edge_distance_px": 0.0,
                    **metrics,
                })

            for line_idx, line in enumerate(negatives):
                metrics = sample_segment(
                    gx, gy, mag, line["a"], line["b"],
                    args.samples_per_segment
                )
                if metrics is None:
                    continue
                summary_rows.append({
                    "document_id": doc_id,
                    "segment_type": "internal_hough_candidate",
                    "segment_id": f"hough_{line_idx}",
                    "sigma": sigma,
                    "angle_deg": line["angle_deg"],
                    "edge_distance_px": line["edge_distance_px"],
                    **metrics,
                })

        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "gt_physical_side_count": len(positive_sides),
            "hough_candidate_count": len(negatives),
            "image_path": str(image_path),
        })

        # Save an overlay for manual validation of mined negatives.
        overlay = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8),
                               cv2.COLOR_GRAY2BGR)
        pts = np.array([[int(round(x)), int(round(y))] for x, y in poly],
                       dtype=np.int32)
        cv2.polylines(overlay, [pts], True, (0, 220, 0), 2)
        for line in negatives:
            cv2.line(overlay,
                     (int(round(line["a"][0])), int(round(line["a"][1]))),
                     (int(round(line["b"][0])), int(round(line["b"][1]))),
                     (0, 0, 255), 1)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_hard_negative_overlay.png"),
                    overlay)

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "hard_negative_segment_metrics_v1.csv",
              summary_rows)
    write_csv(args.output_dir / "document_summary_v1.csv", doc_rows)

    # Aggregate by segment class and sigma; report medians, not inferential CIs.
    agg_rows = []
    for sigma in SIGMAS:
        for seg_type in ("gt_document_edge", "internal_hough_candidate"):
            group = [r for r in summary_rows
                     if r["sigma"] == sigma and r["segment_type"] == seg_type]
            if not group:
                continue
            for field in ("median_gradient", "p90_gradient",
                          "median_normal_alignment",
                          "alignment_ge_065_ratio",
                          "joint_top30_alignment_ratio"):
                vals = np.asarray([r[field] for r in group], dtype=float)
                agg_rows.append({
                    "sigma": sigma,
                    "segment_type": seg_type,
                    "metric": field,
                    "segment_count": len(group),
                    "median_across_segments": float(np.nanmedian(vals)),
                    "p10_across_segments": float(np.nanpercentile(vals, 10)),
                    "p90_across_segments": float(np.nanpercentile(vals, 90)),
                })
    write_csv(args.output_dir / "aggregate_summary_v1.csv", agg_rows)

    metadata = {
        "version": "boundary_hard_negative_v1",
        "documents": doc_ids,
        "sigmas": list(SIGMAS),
        "negative_mining": "Canny + probabilistic Hough transform",
        "canny_thresholds": [args.canny_low, args.canny_high],
        "hough_threshold": args.hough_threshold,
        "minimum_line_length_px": args.min_line_length,
        "maximum_line_gap_px": args.max_line_gap,
        "minimum_distance_from_GT_edge_px": args.edge_margin,
        "maximum_candidates_per_document": args.max_lines_per_document,
        "positive_segments": "visible non-frame GT polygon sides",
        "negative_segments": (
            "long straight Hough segments whose sampled points lie inside the "
            "GT polygon and are at least edge_margin from GT sides"
        ),
        "limitations": [
            "Hough candidates are image-mined geometric negatives, not semantic labels.",
            "Some candidates may be text baselines, table rules, folds, or false detections.",
            "Canny/Hough mining selects relatively strong and continuous structures, "
            "making this a deliberately difficult negative set but also introducing selection bias.",
            "Inspect per-document overlay PNGs before interpreting candidate classes.",
            "Segment-level observations are correlated and are not independent samples.",
            "No score weights or decision thresholds are trained here."
        ],
        "output_directory": str(args.output_dir),
    }
    (args.output_dir / "metadata_v1.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Documents: {len(doc_rows)}")
    print(f"GT positive segments: {sum(r['gt_physical_side_count'] for r in doc_rows)}")
    print(f"Hough negative segments: {sum(r['hough_candidate_count'] for r in doc_rows)}")
    print(f"Metric rows: {len(summary_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
