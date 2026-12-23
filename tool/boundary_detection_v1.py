#!/usr/bin/env python3
"""
Nursery scanner: diagnostic benchmark for multi-scale document-boundary cues.

Run from repository root:
  python tool/boundary_detection_v1.py

All generated files go under tool/output/boundary_detection_v1 by default.
Nothing is written to the repository root.

The benchmark evaluates image cues at known GT boundaries (evaluation only).
It does NOT implement a production detector and does NOT use GT at runtime
outside this diagnostic script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageDraw

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_DOCS = ["nursing_0002", "vitals_0017", "laboratory_0006"]
SIGMAS = (1.5, 4.5, 10.5)


def load_gt(path):
    result = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                result[row["document_id"]] = row
    return result


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def gray_array(image):
    return np.asarray(image.convert("L"), dtype=np.float32)


def gaussian(gray, sigma):
    # Pillow's GaussianBlur radius is a close practical approximation to sigma.
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32)


def gradients(arr):
    gy, gx = np.gradient(arr)
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        xv, yv = xs[valid], ys[valid]
        xa, ya, xb, yb = x0[valid], y0[valid], x1[valid], y1[valid]
        wx, wy = xv - xa, yv - ya
        out[valid] = (
            arr[ya, xa] * (1-wx) * (1-wy)
            + arr[ya, xb] * wx * (1-wy)
            + arr[yb, xa] * (1-wx) * wy
            + arr[yb, xb] * wx * wy
        )
    return out


def local_contrast(gray, gx, gy, offsets=(3, 6, 9, 12, 15)):
    """
    Estimate two-sided local contrast across the local gradient normal.
    This cue is orientation-adaptive and independent of GT.
    """
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    norm = np.hypot(gx, gy)
    nx = np.divide(gx, norm, out=np.zeros_like(gx), where=norm > 1e-4)
    ny = np.divide(gy, norm, out=np.zeros_like(gy), where=norm > 1e-4)
    inside_like, outside_like = [], []
    for d in offsets:
        plus = bilinear(gray, xx + nx*d, yy + ny*d)
        minus = bilinear(gray, xx - nx*d, yy - ny*d)
        inside_like.append(plus)
        outside_like.append(minus)
    a = np.nanmean(np.stack(inside_like), axis=0)
    b = np.nanmean(np.stack(outside_like), axis=0)
    contrast = np.abs(a-b)
    contrast[~np.isfinite(contrast)] = 0
    return contrast


def frame_edge(a, b, w, h, eps=1.5):
    return (
        (abs(a[0]) < eps and abs(b[0]) < eps)
        or (abs(a[0]-(w-1)) < eps and abs(b[0]-(w-1)) < eps)
        or (abs(a[1]) < eps and abs(b[1]) < eps)
        or (abs(a[1]-(h-1)) < eps and abs(b[1]-(h-1)) < eps)
    )


def sample_map(arr, a, b, count=200, normal_offsets=(-3, -1, 0, 1, 3)):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    nx, ny = -dy/length, dx/length
    rows = []
    for i, t in enumerate(np.linspace(0.03, 0.97, count)):
        x, y = a[0]+t*dx, a[1]+t*dy
        vals = [bilinear(arr, np.array([x+o*nx]), np.array([y+o*ny]))[0]
                for o in normal_offsets]
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            rows.append((i, float(np.max(vals)), float(np.median(vals))))
    return rows


def percentile_scale(arr, p=99.5):
    hi = float(np.percentile(arr, p))
    if hi <= 1e-8:
        hi = 1.0
    return np.clip(arr / hi, 0, 1)


def save_heatmap(arr, path):
    norm = percentile_scale(arr)
    im = Image.fromarray((norm*255).astype(np.uint8), mode="L")
    im.save(path)


def save_overlay(image, polygon, path):
    im = image.convert("RGB")
    draw = ImageDraw.Draw(im)
    pts = [(int(round(x)), int(round(y))) for x, y in polygon]
    draw.line(pts + [pts[0]], fill=(255, 40, 40), width=max(2, im.width//350))
    for x, y in pts:
        r = max(3, im.width//180)
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(255, 40, 40))
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=DEFAULT_DOCS)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_detection_v1"))
    ap.add_argument("--samples-per-edge", type=int, default=200)
    args = ap.parse_args()

    gt = load_gt(args.ground_truth)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    detail, side_summary, doc_summary = [], [], []

    for doc_id in args.documents:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT document: {doc_id}")
        row = gt[doc_id]
        image_path = args.dataset_root / row["image"]
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        gray = gray_array(image)
        h, w = gray.shape
        if w != int(row["image_width"]) or h != int(row["image_height"]):
            raise SystemExit(f"{doc_id}: image/GT dimension mismatch")
        polygon = [xy(p) for p in row["visible_ground_truth_polygon"]]

        # Compute scale-specific gradient maps.
        gradient_maps = {}
        for sigma in SIGMAS:
            smooth = gaussian(gray, sigma)
            gx, gy, mag = gradients(smooth)
            gradient_maps[f"gradient_sigma_{sigma:g}"] = mag
            contrast = local_contrast(smooth, gx, gy)
            gradient_maps[f"contrast_sigma_{sigma:g}"] = contrast

        # Combined multi-scale cues: normalized maps, equal weighting.
        grad_norms = [percentile_scale(gradient_maps[f"gradient_sigma_{s:g}"])
                      for s in SIGMAS]
        con_norms = [percentile_scale(gradient_maps[f"contrast_sigma_{s:g}"])
                     for s in SIGMAS]
        gradient_maps["multiscale_gradient"] = np.mean(grad_norms, axis=0)
        gradient_maps["multiscale_contrast"] = np.mean(con_norms, axis=0)
        gradient_maps["combined_multiscale"] = (
            0.5*gradient_maps["multiscale_gradient"]
            + 0.5*gradient_maps["multiscale_contrast"]
        )

        doc_dir = out / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        save_overlay(image, polygon, doc_dir / "ground_truth_overlay.png")
        for name, arr in gradient_maps.items():
            save_heatmap(arr, doc_dir / f"{name}.png")

        physical_sides = 0
        for side_idx, a in enumerate(polygon):
            b = polygon[(side_idx+1) % len(polygon)]
            if frame_edge(a, b, w, h):
                continue
            physical_sides += 1
            cue_stats = {}
            for cue_name, cue_map in gradient_maps.items():
                samples = sample_map(cue_map, a, b, args.samples_per_edge)
                maxima = np.array([s[1] for s in samples], dtype=float)
                medians = np.array([s[2] for s in samples], dtype=float)
                if len(maxima) == 0:
                    continue
                cue_stats[cue_name] = {
                    "median_local_max": float(np.median(maxima)),
                    "p90_local_max": float(np.percentile(maxima, 90)),
                    "median_local_median": float(np.median(medians)),
                    "sample_count": len(maxima),
                }
                for sample_idx, max_value, median_value in samples:
                    detail.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "cue": cue_name,
                        "sample_index": sample_idx,
                        "local_max_response": max_value,
                        "local_median_response": median_value,
                    })
            for cue, values in cue_stats.items():
                side_summary.append({
                    "document_id": doc_id,
                    "gt_side_index": side_idx,
                    "side_length_px": math.dist(a, b),
                    "cue": cue,
                    **values,
                })
        doc_summary.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "gt_polygon_vertices": len(polygon),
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

    write_csv(out / "boundary_cue_samples.csv", detail)
    write_csv(out / "boundary_cue_side_summary.csv", side_summary)
    write_csv(out / "document_summary.csv", doc_summary)
    (out / "metadata.json").write_text(json.dumps({
        "documents": args.documents,
        "gaussian_scales": list(SIGMAS),
        "samples_per_physical_gt_side": args.samples_per_edge,
        "output_directory": str(out),
        "interpretation": (
            "Cue values are sampled around GT boundaries for evaluation only. "
            "They are not detection metrics and do not establish separation from "
            "non-boundary structures. Heatmaps are percentile-normalized for viewing."
        ),
        "frame_edges": "excluded from physical-side statistics because they are clipping boundaries",
    }, indent=2), encoding="utf-8")

    print(f"Documents: {len(doc_summary)}")
    print(f"Physical GT sides: {sum(x['physical_gt_sides'] for x in doc_summary)}")
    print(f"Side/cue rows: {len(side_summary)}")
    print(f"Sample rows: {len(detail)}")
    print(f"Results written to: {out.resolve()}")


if __name__ == "__main__":
    main()
