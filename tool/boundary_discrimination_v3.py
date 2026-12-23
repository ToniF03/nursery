#!/usr/bin/env python3
"""
Nursery Boundary Discrimination V3 (threshold-free, multi-document).

Evaluates visible GT polygon sides against inward/outward offset bands.
Default: all documents in the supplied GT JSONL. Frame-coincident sides are
excluded because they are image boundaries, not observable physical page edges.

Run from repository root:
  python tool/boundary_discrimination_v3.py

Outputs:
  tool/output/boundary_discrimination_v3/

This is an offline diagnostic benchmark. It does not modify production code.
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
SIGMAS = (1.5, 4.5)
NEGATIVE_BANDS = ((10, 30), (30, 60), (60, 100))


def load_gt(path):
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["document_id"]] = r
    return rows


def point_xy(p):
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
    smooth = blur(gray, sigma)
    gy, gx = np.gradient(smooth)
    return gx, gy, np.hypot(gx, gy)


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(np.shape(xs), np.nan, dtype=float)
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


def auc_rank(pos, neg):
    """Mann-Whitney AUC; NaNs removed. AUC=.5 means no separation."""
    p = np.asarray(pos, float)
    n = np.asarray(neg, float)
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if not len(p) or not len(n):
        return float("nan")
    combined = np.concatenate([p, n])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    sorted_vals = combined[order]
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rank_sum = float(np.sum(ranks[:len(p)]))
    return (rank_sum - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n))


def paired_metrics(boundary, negative):
    b = np.asarray(boundary, float)
    n = np.asarray(negative, float)
    valid = np.isfinite(b) & np.isfinite(n)
    if not np.any(valid):
        return {"paired_count": 0, "win_ratio": float("nan"),
                "median_margin": float("nan")}
    delta = b[valid] - n[valid]
    return {
        "paired_count": int(np.sum(valid)),
        "win_ratio": float(np.mean(delta > 0) + 0.5 * np.mean(delta == 0)),
        "median_margin": float(np.median(delta)),
    }


def direction_stats(alignment, valid_mask=None):
    a = np.asarray(alignment, float)
    valid = np.isfinite(a)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, bool)
    v = a[valid]
    if not len(v):
        return {"count": 0, "median": float("nan"),
                "p10": float("nan"), "mean": float("nan")}
    return {
        "count": int(len(v)),
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "mean": float(np.mean(v)),
    }


def longest_true_run_ratio(flags):
    flags = np.asarray(flags, bool)
    if not len(flags):
        return float("nan")
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best / len(flags)


def continuity_summary(boundary, negative, alignment, window=15):
    """Threshold-free local dominance and direction summaries."""
    b, n, a = map(lambda x: np.asarray(x, float),
                  (boundary, negative, alignment))
    valid = np.isfinite(b) & np.isfinite(n) & np.isfinite(a)
    wins = (b > n) & valid
    # A local window is positive if >= 2/3 of valid paired samples win and
    # median normal alignment in that window is >= .65.
    local_flags = []
    half = window // 2
    for i in range(len(b)):
        lo, hi = max(0, i-half), min(len(b), i+half+1)
        m = valid[lo:hi]
        if np.sum(m) < max(3, int(0.5 * (hi-lo))):
            local_flags.append(False)
            continue
        win_ratio = float(np.mean((b[lo:hi][m] > n[lo:hi][m])))
        align_med = float(np.median(a[lo:hi][m]))
        local_flags.append(win_ratio >= (2.0/3.0) and align_med >= 0.65)
    if np.any(valid):
        return {
            "paired_valid_ratio": float(np.mean(valid)),
            "paired_win_ratio": float(np.mean(wins[valid])),
            "median_boundary_alignment": float(np.median(a[valid])),
            "alignment_ge_065_ratio": float(np.mean(a[valid] >= 0.65)),
            "local_consistent_window_ratio": float(np.mean(local_flags)),
            "longest_local_consistent_run_ratio": longest_true_run_ratio(local_flags),
            "valid_sample_count": int(np.sum(valid)),
        }
    return {
        "paired_valid_ratio": 0.0, "paired_win_ratio": float("nan"),
        "median_boundary_alignment": float("nan"),
        "alignment_ge_065_ratio": float("nan"),
        "local_consistent_window_ratio": float("nan"),
        "longest_local_consistent_run_ratio": float("nan"),
        "valid_sample_count": 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=None,
                    help="Optional document IDs; default is every GT document.")
    ap.add_argument("--samples-per-edge", type=int, default=180)
    ap.add_argument("--negative-step", type=int, default=2)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_discrimination_v3"))
    args = ap.parse_args()

    if args.samples_per_edge < 20:
        raise SystemExit("--samples-per-edge must be at least 20")
    if args.negative_step < 1:
        raise SystemExit("--negative-step must be >= 1")

    gt = load_gt(args.ground_truth)
    doc_ids = args.documents if args.documents else sorted(gt)
    missing = [d for d in doc_ids if d not in gt]
    if missing:
        raise SystemExit(f"Missing document IDs in GT: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows, side_rows, doc_rows = [], [], []

    for doc_id in doc_ids:
        rec = gt[doc_id]
        image_path = args.dataset_root / rec["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing image for {doc_id}: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape
        poly = [point_xy(p) for p in rec["visible_ground_truth_polygon"]]
        area = signed_area(poly)
        if abs(area) < 1e-6:
            raise SystemExit(f"Degenerate polygon: {doc_id}")
        inward_sign = 1.0 if area > 0 else -1.0
        physical_sides = 0
        frame_sides = 0

        # Cache feature maps once per image/sigma.
        maps = {s: gradient_maps(gray, s) for s in SIGMAS}

        for side_idx, a0 in enumerate(poly):
            b0 = poly[(side_idx + 1) % len(poly)]
            if is_frame_side(a0, b0, w, h):
                frame_sides += 1
                continue
            physical_sides += 1
            dx, dy = b0[0]-a0[0], b0[1]-a0[1]
            length = math.hypot(dx, dy)
            if length < 2:
                continue
            nx, ny = -dy/length, dx/length
            in_nx, in_ny = inward_sign*nx, inward_sign*ny
            out_nx, out_ny = -in_nx, -in_ny
            ts = np.linspace(0.04, 0.96, args.samples_per_edge)
            xs, ys = a0[0] + ts*dx, a0[1] + ts*dy

            for sigma, (gx, gy, mag) in maps.items():
                bmag = bilinear(mag, xs, ys)
                bgx, bgy = bilinear(gx, xs, ys), bilinear(gy, xs, ys)
                gnorm = np.hypot(bgx, bgy)
                align = np.abs(bgx*nx + bgy*ny) / np.maximum(gnorm, 1e-8)

                # Keep each negative band separate and summarize per sample.
                neg = {}
                for lo, hi in NEGATIVE_BANDS:
                    offs = np.arange(lo, hi+1, args.negative_step, dtype=float)
                    in_stack = np.vstack([
                        bilinear(mag, xs + off*in_nx, ys + off*in_ny)
                        for off in offs
                    ])
                    out_stack = np.vstack([
                        bilinear(mag, xs + off*out_nx, ys + off*out_ny)
                        for off in offs
                    ])
                    neg[f"in_{lo}_{hi}"] = np.nanmedian(in_stack, axis=0)
                    neg[f"out_{lo}_{hi}"] = np.nanmedian(out_stack, axis=0)

                for i, t in enumerate(ts):
                    row = {
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "sample_index": i,
                        "t": float(t),
                        "boundary_magnitude": float(bmag[i]),
                        "boundary_normal_alignment": float(align[i]),
                    }
                    for key, vals in neg.items():
                        row[f"{key}_median"] = float(vals[i])
                    sample_rows.append(row)

                for band_name, neg_values in neg.items():
                    pair = paired_metrics(bmag, neg_values)
                    cont = continuity_summary(bmag, neg_values, align)
                    side_rows.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "sigma": sigma,
                        "negative_band": band_name,
                        "auc_boundary_vs_negative": auc_rank(bmag, neg_values),
                        **pair,
                        **direction_stats(align, np.isfinite(bmag) & np.isfinite(neg_values)),
                        **cont,
                    })

        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "polygon_signed_area": area,
            "polygon_winding": "clockwise_image_coordinates" if area > 0
                               else "counterclockwise_image_coordinates",
            "physical_gt_sides": physical_sides,
            "frame_coincident_sides_excluded": frame_sides,
            "image_path": str(image_path),
        })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "discrimination_samples_v3.csv", sample_rows)
    write_csv(args.output_dir / "discrimination_side_metrics_v3.csv", side_rows)
    write_csv(args.output_dir / "document_summary_v3.csv", doc_rows)

    metadata = {
        "version": "boundary_discrimination_v3",
        "documents": doc_ids,
        "document_count": len(doc_ids),
        "sigmas": list(SIGMAS),
        "negative_bands_px": [list(x) for x in NEGATIVE_BANDS],
        "negative_step_px": args.negative_step,
        "samples_per_physical_side": args.samples_per_edge,
        "auc_definition": "P(boundary magnitude > negative magnitude) with half credit for ties",
        "paired_win_definition": "same sample_index; boundary magnitude > that sample's negative-band median",
        "continuity_definition": (
            "15-sample sliding windows; a window passes when at least 2/3 of "
            "valid paired samples have boundary > negative median and median "
            "normal alignment >= 0.65"
        ),
        "frame_side_policy": (
            "Sides coincident with the image frame are excluded because they "
            "do not provide an observable physical page/background boundary."
        ),
        "limitations": [
            "GT sides define evaluation positions and are not a deployable detector.",
            "Samples along a side are spatially correlated; do not treat them as independent observations.",
            "Negative bands may contain paper texture, text, tables, or background.",
            "Out-of-image negative samples remain NaN and are excluded from paired metrics.",
            "AUC is distribution-level; paired win ratio and continuity preserve sample correspondence.",
            "No threshold or feature weights are tuned in this benchmark."
        ],
        "output_directory": str(args.output_dir),
    }
    (args.output_dir / "metadata_v3.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Documents: {len(doc_rows)}")
    print(f"Physical GT sides: {sum(r['physical_gt_sides'] for r in doc_rows)}")
    print(f"Frame-coincident sides excluded: {sum(r['frame_coincident_sides_excluded'] for r in doc_rows)}")
    print(f"Sample rows: {len(sample_rows)}")
    print(f"Side metric rows: {len(side_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
