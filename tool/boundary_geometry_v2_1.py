#!/usr/bin/env python3
"""
Boundary Geometry V2.1 — ranking diagnostics (no production changes).

Reads V1.2 candidate quadrilaterals and the scanner geometry ground truth.
Ground truth is used only for evaluation. It never contributes to candidate
features, family grouping, or ranking.

Outputs:
  document_diagnostics_v2_1.csv
  candidate_diagnostics_v2_1.csv
  feature_correlations_v2_1.csv
  candidate_families_v2_1.csv
  best_candidate_side_errors_v2_1.csv
  *_diagnostic_overlay.png

Run from repository root:
  python tool/boundary_geometry_v2_1.py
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

DEFAULT_DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
DEFAULT_GT = DEFAULT_DATASET / "scanner_geometry_audit/geometry_test_ground_truth.jsonl"
DEFAULT_CANDIDATES = Path("tool/output/boundary_geometry_diagnostic_v1_2/candidate_quads_v1_2.csv")
FEATURES = ["edge_support", "gradient_support", "boundary_score",
            "contrast_score", "continuity_score", "area_score", "shape_score",
            "area_ratio"]


def load_jsonl(path):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = r
    return out


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def poly_area(p):
    return abs(float(cv2.contourArea(np.asarray(p, np.float32))))


def raster_mask(poly, w, h, scale=1.0):
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    m = np.zeros((sh, sw), np.uint8)
    q = np.round(np.asarray(poly, np.float32) * scale).astype(np.int32)
    cv2.fillPoly(m, [q], 1)
    return m


def iou_poly(a, b, w, h):
    ma, mb = raster_mask(a, w, h), raster_mask(b, w, h)
    inter = np.logical_and(ma != 0, mb != 0).sum()
    union = np.logical_or(ma != 0, mb != 0).sum()
    return float(inter / union) if union else 0.0


def sample_line(a, b, n=100):
    t = np.linspace(0.03, 0.97, n)
    return a[None] * (1 - t[:, None]) + b[None] * t[:, None]


def unit_normal(a, b):
    d = b - a
    z = np.linalg.norm(d)
    return np.array([-d[1], d[0]], np.float32) / max(float(z), 1e-8)


def safe_mean(x):
    a = np.asarray(x, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else 0.0


def candidate_features(gray, edges, grad, q, image_area):
    h, w = gray.shape
    per_edge, per_grad, per_cont, per_contrast = [], [], [], []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts = sample_line(a, b, 120)
        n = unit_normal(a, b)
        offsets = np.array([-8, -5, -3, 0, 3, 5, 8], np.float32)
        coords = pts[:, None, :] + offsets[None, :, None] * n[None, None, :]
        xs = np.clip(np.round(coords[:, :, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(coords[:, :, 1]).astype(int), 0, h - 1)
        e, g = edges[ys, xs], grad[ys, xs]
        hits = (e[:, 2:5].max(axis=1) > 0).astype(np.float32)
        per_edge.append(float(hits.mean()))
        per_grad.append(float(np.clip(g[:, 2:5].max(axis=1).mean() / 180.0, 0, 1)))
        sums = np.convolve(hits, np.ones(12), mode="valid")
        per_cont.append(float((sums >= 5).mean()))
        band_a = gray[ys[:, 0:2], xs[:, 0:2]].mean(axis=1)
        band_b = gray[ys[:, -2:], xs[:, -2:]].mean(axis=1)
        per_contrast.append(float(np.clip(np.median(np.abs(band_a - band_b)) / 55.0, 0, 1)))

    edge = safe_mean(per_edge)
    gradient = safe_mean(per_grad)
    contrast = safe_mean(per_contrast)
    continuity = safe_mean(per_cont)
    area_ratio = poly_area(q) / max(float(image_area), 1.0)
    area_score = float(np.clip((area_ratio - 0.08) / 0.42, 0, 1))
    if area_ratio > 0.97:
        area_score *= max(0.0, 1.0 - (area_ratio - 0.97) / 0.03)

    lengths = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    balance = safe_mean([min(lengths[0], lengths[2]) / max(lengths[0], lengths[2], 1e-6),
                         min(lengths[1], lengths[3]) / max(lengths[1], lengths[3], 1e-6)])
    angles = []
    for i in range(4):
        u, v = q[(i - 1) % 4] - q[i], q[(i + 1) % 4] - q[i]
        den = float(np.linalg.norm(u) * np.linalg.norm(v))
        if den > 1e-6:
            angles.append(math.degrees(math.acos(float(np.clip(np.dot(u, v) / den, -1, 1)))))
    angle_score = 1.0 if angles and min(angles) >= 35 and max(angles) <= 145 else 0.55
    shape = 0.65 * balance + 0.35 * angle_score
    boundary = 0.65 * edge + 0.35 * gradient
    score = 0.30 * boundary + 0.25 * contrast + 0.20 * continuity + 0.15 * area_score + 0.10 * shape
    return {"score": score, "edge_support": edge, "gradient_support": gradient,
            "boundary_score": boundary, "contrast_score": contrast,
            "continuity_score": continuity, "area_score": area_score,
            "shape_score": shape, "area_ratio": area_ratio}


def rankdata(x):
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def poly_iou_small(a, b, w, h, scale=0.25):
    ma, mb = raster_mask(a, w, h, scale), raster_mask(b, w, h, scale)
    inter = np.logical_and(ma != 0, mb != 0).sum()
    union = np.logical_or(ma != 0, mb != 0).sum()
    return float(inter / union) if union else 0.0


def candidate_families(rows, w, h, threshold=0.90):
    """
    Greedy representative clustering among score-ranked candidates.
    A candidate joins the first representative with low-res polygon IoU >=
    threshold. This is intentionally a diagnostic approximation.
    """
    ordered = sorted(rows, key=lambda r: r["score"], reverse=True)
    reps, members = [], []
    for row in ordered:
        q = np.asarray(json.loads(row["corners_json"]), np.float32)
        assigned = None
        for idx, rep_q in enumerate(reps):
            if poly_iou_small(q, rep_q, w, h) >= threshold:
                assigned = idx
                break
        if assigned is None:
            reps.append(q)
            members.append([row])
        else:
            members[assigned].append(row)
    result = []
    for i, group in enumerate(members):
        best = max(group, key=lambda r: r["score"])
        result.append({
            "family_id": i + 1, "member_count": len(group),
            "representative_candidate_index": best["candidate_index"],
            "representative_score": best["score"],
            "representative_iou": best["iou"],
            "family_best_iou": max(r["iou"] for r in group),
        })
    return result


def side_errors(q, gt):
    # Symmetric vertex-to-polyline distance; GT may have >4 vertices.
    def point_seg_dist(p, a, b):
        d = b - a
        den = float(np.dot(d, d))
        t = 0.0 if den < 1e-8 else float(np.clip(np.dot(p - a, d) / den, 0, 1))
        return float(np.linalg.norm(p - (a + t * d)))
    def polyline_dist(points, poly):
        out = []
        for p in points:
            out.append(min(point_seg_dist(p, poly[j], poly[(j + 1) % len(poly)])
                           for j in range(len(poly))))
        return out
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts = sample_line(a, b, 160)
        d = polyline_dist(pts, gt)
        out.append({"candidate_side": i, "mean_distance_px": safe_mean(d),
                    "median_distance_px": float(np.median(d)),
                    "p90_distance_px": float(np.percentile(d, 90))})
    # GT vertices to candidate boundary captures missing candidate edges too.
    gt_to_candidate = polyline_dist(gt, q)
    out.append({"candidate_side": "gt_to_candidate",
                "mean_distance_px": safe_mean(gt_to_candidate),
                "median_distance_px": float(np.median(gt_to_candidate)),
                "p90_distance_px": float(np.percentile(gt_to_candidate, 90))})
    return out


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    ap.add_argument("--documents", nargs="*", default=None)
    ap.add_argument("--family-iou", type=float, default=0.90)
    ap.add_argument("--output-dir", type=Path, default=Path("tool/output/boundary_geometry_v2_1"))
    args = ap.parse_args()

    gt_data = load_jsonl(args.ground_truth)
    with args.candidates.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    wanted = set(args.documents) if args.documents else set(gt_data)
    grouped = {}
    for r in source_rows:
        if r["document_id"] in wanted:
            grouped.setdefault(r["document_id"], []).append(r)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_out, doc_out, corr_out, family_out, side_out = [], [], [], [], []
    for doc_id in sorted(wanted):
        if doc_id not in gt_data:
            continue
        if not grouped.get(doc_id):
            doc_out.append({"document_id": doc_id, "candidate_count": 0,
                            "family_count": 0, "best_possible_iou": 0,
                            "top1_iou": 0, "best_candidate_rank": "",
                            "top5_best_iou": 0, "top10_best_iou": 0})
            continue
        rec = gt_data[doc_id]
        image_path = args.dataset_root / rec["image"]
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        edges = cv2.Canny(gray, 35, 110, L2gradient=True)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        gt_poly = np.asarray([xy(p) for p in rec["visible_ground_truth_polygon"]], np.float32)

        rows = []
        for src in grouped[doc_id]:
            q = np.asarray(json.loads(src["corners_json"]), np.float32)
            f = candidate_features(gray, edges, grad, q, w * h)
            iou = iou_poly(q, gt_poly, w, h)
            rows.append({"document_id": doc_id, "candidate_index": int(src["candidate_index"]),
                         **f, "iou": iou, "corners_json": src["corners_json"]})
        ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
        best_possible = max(rows, key=lambda r: r["iou"])
        best_rank = next(i + 1 for i, r in enumerate(ranked)
                         if r["candidate_index"] == best_possible["candidate_index"])
        family = candidate_families(rows, w, h, args.family_iou)
        family_out.extend([{"document_id": doc_id, **r} for r in family])

        doc_out.append({
            "document_id": doc_id, "candidate_count": len(rows),
            "family_count": len(family),
            "best_possible_iou": best_possible["iou"],
            "top1_iou": ranked[0]["iou"],
            "best_candidate_rank": best_rank,
            "top5_best_iou": max(r["iou"] for r in ranked[:5]),
            "top10_best_iou": max(r["iou"] for r in ranked[:10]),
            "top1_score": ranked[0]["score"],
            "top1_top2_score_margin": ranked[0]["score"] - ranked[1]["score"] if len(ranked) > 1 else "",
            "top1_family_size": next((x["member_count"] for x in family
                                      if x["representative_candidate_index"] == ranked[0]["candidate_index"]), ""),
        })
        for rank, r in enumerate(ranked, 1):
            candidate_out.append({"rank": rank, **r})
        for feat in FEATURES + ["score"]:
            corr_out.append({"document_id": doc_id, "feature": feat,
                             "spearman_vs_iou": spearman([r[feat] for r in rows],
                                                         [r["iou"] for r in rows])})
        best_q = np.asarray(json.loads(ranked[0]["corners_json"]), np.float32)
        for er in side_errors(best_q, gt_poly):
            side_out.append({"document_id": doc_id, **er})

        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(overlay, [np.round(gt_poly).astype(np.int32)], True, (0, 220, 0), 3)
        for rank, r in enumerate(ranked[:5], 1):
            q = np.asarray(json.loads(r["corners_json"]), np.int32)
            color = (0, 255, 255) if rank == 1 else (0, 165, 255)
            cv2.polylines(overlay, [q], True, color, 2)
            cv2.putText(overlay, f"#{rank} score={r['score']:.3f} IoU={r['iou']:.3f}",
                        tuple(q[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_diagnostic_overlay.png"), overlay)

    write_csv(args.output_dir / "document_diagnostics_v2_1.csv", doc_out)
    write_csv(args.output_dir / "candidate_diagnostics_v2_1.csv", candidate_out)
    write_csv(args.output_dir / "feature_correlations_v2_1.csv", corr_out)
    write_csv(args.output_dir / "candidate_families_v2_1.csv", family_out)
    write_csv(args.output_dir / "best_candidate_side_errors_v2_1.csv", side_out)
    metadata = {
        "version": "boundary_geometry_v2_1",
        "candidate_source": str(args.candidates),
        "family_iou_threshold": args.family_iou,
        "features": FEATURES,
        "ground_truth_usage": "Evaluation only; excluded from feature computation and ranking.",
        "family_clustering": "Greedy score-ordered clustering using low-resolution polygon IoU; diagnostic approximation.",
        "side_errors": "Best score-ranked candidate only; candidate side samples and GT vertices measured against opposite polygon boundary.",
        "caveats": [
            "Feature correlations are computed within each document, not pooled across documents.",
            "Spearman correlations are descriptive and do not establish causal value.",
            "Candidate family clustering is approximate and order-dependent.",
            "A four-sided candidate is compared with the full visible GT polygon, which may have more than four vertices."
        ]
    }
    (args.output_dir / "metadata_v2_1.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents: {len(doc_out)}")
    print(f"Candidates: {len(candidate_out)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
