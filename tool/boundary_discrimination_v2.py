"""
Nursery boundary discrimination benchmark V2.

Compares feature responses at true visible document edges against hard-negative
responses in parallel bands inside the paper and outside the paper.

Run from repository root:
  python tool/boundary_discrimination_v2.py

All outputs are written under tool/output/boundary_discrimination_v2.
Ground truth is used only to define evaluation locations, never as an input to
the feature maps. This is a diagnostic benchmark, not a production detector.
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
SIGMAS = (1.5, 4.5, 10.5)


def load_gt(path):
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = r
    return out


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def gaussian(gray, sigma):
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32)


def gradient(arr):
    gy, gx = np.gradient(arr)
    return np.hypot(gx, gy)


def bilinear(arr, xs, ys):
    h, w = arr.shape
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    ok = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    out = np.full(xs.shape, np.nan, dtype=float)
    if np.any(ok):
        xx, yy = xs[ok], ys[ok]
        xa, ya, xb, yb = x0[ok], y0[ok], x1[ok], y1[ok]
        wx, wy = xx-xa, yy-ya
        out[ok] = (arr[ya, xa]*(1-wx)*(1-wy) + arr[ya, xb]*wx*(1-wy)
                   + arr[yb, xa]*(1-wx)*wy + arr[yb, xb]*wx*wy)
    return out


def contrast_map(gray, gx, gy):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    norm = np.hypot(gx, gy)
    nx = np.divide(gx, norm, out=np.zeros_like(gx), where=norm > 1e-5)
    ny = np.divide(gy, norm, out=np.zeros_like(gy), where=norm > 1e-5)
    plus, minus = [], []
    for d in (3, 6, 9, 12, 15):
        plus.append(bilinear(gray, xx+nx*d, yy+ny*d))
        minus.append(bilinear(gray, xx-nx*d, yy-ny*d))
    plus_stack = np.stack(plus)
    minus_stack = np.stack(minus)

    # Avoid "Mean of empty slice" warnings near image borders, where every
    # shifted sample may fall outside the image.
    plus_count = np.sum(np.isfinite(plus_stack), axis=0)
    minus_count = np.sum(np.isfinite(minus_stack), axis=0)
    plus_sum = np.nansum(plus_stack, axis=0)
    minus_sum = np.nansum(minus_stack, axis=0)

    plus_mean = np.divide(
        plus_sum, plus_count,
        out=np.zeros_like(plus_sum), where=plus_count > 0
    )
    minus_mean = np.divide(
        minus_sum, minus_count,
        out=np.zeros_like(minus_sum), where=minus_count > 0
    )
    result = np.abs(plus_mean - minus_mean)
    result[(plus_count == 0) | (minus_count == 0)] = 0
    return result


def norm_map(a):
    scale = float(np.percentile(a, 99.5))
    return np.clip(a / max(scale, 1e-8), 0, 1)


def is_frame(a, b, w, h, eps=1.5):
    return ((abs(a[0]) < eps and abs(b[0]) < eps)
            or (abs(a[0]-(w-1)) < eps and abs(b[0]-(w-1)) < eps)
            or (abs(a[1]) < eps and abs(b[1]) < eps)
            or (abs(a[1]-(h-1)) < eps and abs(b[1]-(h-1)) < eps))


def line_samples(feature, a, b, offsets, n):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    nx, ny = -dy/length, dx/length
    rows = []
    for idx, t in enumerate(np.linspace(0.04, 0.96, n)):
        x, y = a[0]+t*dx, a[1]+t*dy
        xs = x + offsets*nx
        ys = y + offsets*ny
        vals = bilinear(feature, xs, ys)
        rows.append((idx, vals))
    return rows


def auc_rank(pos, neg):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    # Mann-Whitney rank statistic with average ranks for ties.
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and allv[order[j]] == allv[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rank_sum = ranks[:len(pos)].sum()
    return float((rank_sum - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg)))


def frame_metrics(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return {}
    thresholds = np.unique(np.quantile(np.concatenate([pos, neg]),
                                       [0.1, 0.25, 0.5, 0.75, 0.9]))
    best = None
    for th in thresholds:
        tp, fn = np.sum(pos >= th), np.sum(pos < th)
        fp, tn = np.sum(neg >= th), np.sum(neg < th)
        precision = tp / max(tp+fp, 1)
        recall = tp / max(tp+fn, 1)
        f1 = 2*precision*recall/max(precision+recall, 1e-12)
        if best is None or f1 > best["f1"]:
            best = {"threshold": float(th), "precision": float(precision),
                    "recall": float(recall), "f1": float(f1)}
    return {
        "auc": auc_rank(pos, neg),
        "positive_median": float(np.median(pos)),
        "negative_median": float(np.median(neg)),
        "median_margin": float(np.median(pos)-np.median(neg)),
        "paired_win_ratio": float(np.mean(pos > neg[:len(pos)]))
            if len(pos) == len(neg) else float("nan"),
        "best_threshold": best["threshold"],
        "best_precision": best["precision"],
        "best_recall": best["recall"],
        "best_f1": best["f1"],
        "positive_count": int(len(pos)),
        "negative_count": int(len(neg)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=DEFAULT_DOCS)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("tool/output/boundary_discrimination_v2"))
    ap.add_argument("--samples-per-edge", type=int, default=180)
    ap.add_argument("--positive-radius", type=int, default=3)
    ap.add_argument("--negative-inner", type=int, default=20)
    ap.add_argument("--negative-outer", type=int, default=80)
    ap.add_argument("--negative-step", type=int, default=2)
    args = ap.parse_args()

    gt = load_gt(args.ground_truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows, side_rows, doc_rows = [], [], []

    for doc_id in args.documents:
        if doc_id not in gt:
            raise SystemExit(f"Missing GT: {doc_id}")
        row = gt[doc_id]
        image_path = args.dataset_root / row["image"]
        if not image_path.exists():
            raise SystemExit(f"Missing image: {image_path}")
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        h, w = gray.shape
        polygon = [xy(p) for p in row["visible_ground_truth_polygon"]]

        cues = {}
        for sigma in SIGMAS:
            smooth = gaussian(gray, sigma)
            gy, gx = np.gradient(smooth)
            cues[f"gradient_sigma_{sigma:g}"] = gradient(smooth)
            cues[f"contrast_sigma_{sigma:g}"] = contrast_map(smooth, gx, gy)
        grad_stack = [norm_map(cues[f"gradient_sigma_{s:g}"]) for s in SIGMAS]
        cont_stack = [norm_map(cues[f"contrast_sigma_{s:g}"]) for s in SIGMAS]
        cues["multiscale_gradient"] = np.mean(grad_stack, axis=0)
        cues["multiscale_contrast"] = np.mean(cont_stack, axis=0)
        cues["combined_multiscale"] = (
            cues["multiscale_gradient"] + cues["multiscale_contrast"]) / 2

        doc_side_count = 0
        for side_idx, a in enumerate(polygon):
            b = polygon[(side_idx+1) % len(polygon)]
            if is_frame(a, b, w, h):
                continue
            doc_side_count += 1
            pos_offsets = np.arange(-args.positive_radius,
                                    args.positive_radius+1, 1, dtype=float)
            neg_offsets = np.concatenate([
                np.arange(args.negative_inner, args.negative_outer+1,
                          args.negative_step, dtype=float),
                -np.arange(args.negative_inner, args.negative_outer+1,
                           args.negative_step, dtype=float),
            ])
            for cue_name, cue in cues.items():
                pos_samples = line_samples(cue, a, b, pos_offsets,
                                           args.samples_per_edge)
                neg_samples = line_samples(cue, a, b, neg_offsets,
                                           args.samples_per_edge)
                pos_values, in_values, out_values = [], [], []
                for (idx, pv), (_, nv) in zip(pos_samples, neg_samples):
                    pv = pv[np.isfinite(pv)]
                    if not len(pv):
                        continue
                    positive = float(np.max(pv))

                    # Split by the original offset mask BEFORE removing NaNs.
                    # Filtering nv first shortens it and invalidates the mask.
                    inner = nv[neg_offsets > 0]
                    outer = nv[neg_offsets < 0]
                    inner = inner[np.isfinite(inner)]
                    outer = outer[np.isfinite(outer)]
                    hard_inner = float(np.max(inner)) if len(inner) else float("nan")
                    hard_outer = float(np.max(outer)) if len(outer) else float("nan")
                    pos_values.append(positive)
                    if np.isfinite(hard_inner):
                        in_values.append(hard_inner)
                    if np.isfinite(hard_outer):
                        out_values.append(hard_outer)
                    sample_rows.append({
                        "document_id": doc_id,
                        "gt_side_index": side_idx,
                        "cue": cue_name,
                        "sample_index": idx,
                        "positive_boundary_response": positive,
                        "hard_negative_inside_response": hard_inner,
                        "hard_negative_outside_response": hard_outer,
                    })
                for neg_name, neg_values in (
                    ("inside_paper_hard_negative", in_values),
                    ("outside_paper_hard_negative", out_values),
                ):
                    metrics = frame_metrics(pos_values, neg_values)
                    if metrics:
                        side_rows.append({
                            "document_id": doc_id,
                            "gt_side_index": side_idx,
                            "cue": cue_name,
                            "negative_type": neg_name,
                            **metrics,
                        })
        doc_rows.append({
            "document_id": doc_id,
            "image_width": w,
            "image_height": h,
            "physical_gt_sides": doc_side_count,
            "image_path": str(image_path),
        })

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "discrimination_samples.csv", sample_rows)
    write_csv(args.output_dir / "discrimination_side_metrics.csv", side_rows)
    write_csv(args.output_dir / "document_summary.csv", doc_rows)
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "documents": args.documents,
        "scales": list(SIGMAS),
        "positive_band_px": [-args.positive_radius, args.positive_radius],
        "negative_bands_px": {
            "inside_positive_normal": [args.negative_inner, args.negative_outer],
            "outside_negative_normal": [-args.negative_outer, -args.negative_inner],
        },
        "note": (
            "Normal sign depends on polygon winding. Inside/outside labels are provisional; "
            "the two negative bands are therefore reported separately and must be checked "
            "against the overlays. AUC is sample-level descriptive, not document-level "
            "generalization. Only two error documents are included by default."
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
