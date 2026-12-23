#!/usr/bin/env python3
"""
Boundary Geometry V2
Candidate ranking + ground-truth evaluation for the Nursery document scanner.

Ground truth is used ONLY after candidate scores have been computed, for evaluation.
No GT coordinates or labels enter the ranking score.

Run from repository root:
    python tool/boundary_geometry_v2.py

Optional:
    python tool/boundary_geometry_v2.py --documents nursing_0002 vitals_0017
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


def load_jsonl(path: Path) -> dict:
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                result[row["document_id"]] = row
    return result


def point_xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def polygon_area(poly: np.ndarray) -> float:
    return abs(float(cv2.contourArea(poly.astype(np.float32))))


def raster_iou(a: np.ndarray, b: np.ndarray, width: int, height: int) -> float:
    ma = np.zeros((height, width), np.uint8)
    mb = np.zeros((height, width), np.uint8)
    cv2.fillPoly(ma, [np.round(a).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b).astype(np.int32)], 1)
    inter = int(np.logical_and(ma != 0, mb != 0).sum())
    union = int(np.logical_or(ma != 0, mb != 0).sum())
    return inter / union if union else 0.0


def sample_segment(a, b, count):
    t = np.linspace(0.04, 0.96, count)
    return a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]


def unit_normal(a, b):
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return np.array([0.0, 0.0])
    # Either normal direction works because both sides are sampled.
    return np.array([-d[1], d[0]]) / length


def safe_mean(x):
    x = np.asarray(x, np.float32)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else 0.0


def candidate_features(gray, edges, grad, quad, image_area):
    """
    Score is independent of GT:
      30% edge proximity, 25% inside/outside contrast,
      20% side continuity, 15% area plausibility, 10% shape plausibility.
    All feature scores are in [0,1].
    """
    h, w = gray.shape
    q = np.asarray(quad, np.float32)
    side_edge, side_grad, side_continuity, side_contrast = [], [], [], []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts = sample_segment(a, b, 120)
        n = unit_normal(a, b)
        # Sample both sides of the proposed boundary. This avoids assuming
        # which side is the page interior.
        offsets = np.array([-8, -5, -3, 0, 3, 5, 8], np.float32)
        coords = pts[:, None, :] + offsets[None, :, None] * n[None, None, :]
        xs = np.clip(np.round(coords[:, :, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(coords[:, :, 1]).astype(int), 0, h - 1)
        e = edges[ys, xs]
        g = grad[ys, xs]
        center_edge = (e[:, 2:5].max(axis=1) > 0).astype(np.float32)
        side_edge.append(float(center_edge.mean()))
        # Gradient magnitude is normalized per image, then clipped.
        side_grad.append(float(np.clip(g[:, 2:5].max(axis=1).mean() / 180.0, 0, 1)))
        # Continuity: proportion of 12-sample windows with at least 5 edge hits.
        hit = center_edge
        window = 12
        if len(hit) >= window:
            sums = np.convolve(hit, np.ones(window), mode="valid")
            side_continuity.append(float((sums >= 5).mean()))
        else:
            side_continuity.append(float(hit.mean()))

        # Contrast between two bands on opposite sides of the proposed edge.
        neg = gray[ys[:, 0:2], xs[:, 0:2]].mean(axis=1)
        pos = gray[ys[:, -2:], xs[:, -2:]].mean(axis=1)
        contrast = np.abs(pos - neg)
        side_contrast.append(float(np.clip(np.median(contrast) / 55.0, 0, 1)))

    edge_score = safe_mean(side_edge)
    gradient_score = safe_mean(side_grad)
    continuity_score = safe_mean(side_continuity)
    contrast_score = safe_mean(side_contrast)

    area_ratio = polygon_area(q) / max(float(image_area), 1.0)
    # Broad prior: tiny internal boxes are discouraged; full-frame quads are
    # not automatically rewarded. Peak around a plausible page-sized region.
    area_score = float(np.clip((area_ratio - 0.08) / 0.42, 0, 1))
    if area_ratio > 0.97:
        area_score *= max(0.0, 1.0 - (area_ratio - 0.97) / 0.03)

    lengths = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    opposite_balance = []
    for a, b in ((0, 2), (1, 3)):
        hi = max(lengths[a], lengths[b])
        lo = min(lengths[a], lengths[b])
        opposite_balance.append(lo / hi if hi > 1e-6 else 0.0)
    balance_score = safe_mean(opposite_balance)
    angles = []
    for i in range(4):
        u = q[(i - 1) % 4] - q[i]
        v = q[(i + 1) % 4] - q[i]
        den = float(np.linalg.norm(u) * np.linalg.norm(v))
        if den > 1e-6:
            angles.append(math.degrees(math.acos(float(np.clip(np.dot(u, v) / den, -1, 1)))))
    angle_score = 1.0 if angles and min(angles) >= 35 and max(angles) <= 145 else 0.55
    shape_score = 0.65 * balance_score + 0.35 * angle_score

    # Combine edge proximity and gradient as one boundary evidence term.
    boundary_score = 0.65 * edge_score + 0.35 * gradient_score
    total = (0.30 * boundary_score + 0.25 * contrast_score +
             0.20 * continuity_score + 0.15 * area_score +
             0.10 * shape_score)
    return {
        "score": total,
        "edge_support": edge_score,
        "gradient_support": gradient_score,
        "boundary_score": boundary_score,
        "contrast_score": contrast_score,
        "continuity_score": continuity_score,
        "area_score": area_score,
        "shape_score": shape_score,
        "area_ratio": area_ratio,
    }


def write_csv(path, rows):
    if not rows:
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
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, default=Path("tool/output/boundary_geometry_v2"))
    args = ap.parse_args()

    gt = load_jsonl(args.ground_truth)
    with args.candidates.open(encoding="utf-8-sig", newline="") as f:
        candidates = list(csv.DictReader(f))

    wanted = set(args.documents) if args.documents else set(gt)
    grouped = {}
    for row in candidates:
        if row["document_id"] in wanted:
            grouped.setdefault(row["document_id"], []).append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], []
    for doc_id in sorted(wanted):
        if doc_id not in gt:
            print(f"[WARN] No ground truth: {doc_id}")
            continue
        if doc_id not in grouped:
            summaries.append({
                "document_id": doc_id, "candidate_count": 0,
                "best_score_iou": "", "best_iou_any_candidate": "",
                "rank_of_best_iou": "", "top5_best_iou": "",
                "top10_best_iou": "", "score_rank_iou": "",
                "score_margin_top1_top2": "",
            })
            continue

        rec = gt[doc_id]
        image_path = args.dataset_root / rec["image"]
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        edges = cv2.Canny(gray, 35, 110, L2gradient=True)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)

        gt_poly = np.asarray([point_xy(p) for p in rec["visible_ground_truth_polygon"]], np.float32)
        doc_rows = []
        for source in grouped[doc_id]:
            quad = np.asarray(json.loads(source["corners_json"]), np.float32)
            features = candidate_features(gray, edges, grad, quad, w * h)
            iou = raster_iou(quad, gt_poly, w, h)
            row = {
                "document_id": doc_id,
                "candidate_index": int(source["candidate_index"]),
                **features,
                "iou": iou,
                "corners_json": source["corners_json"],
            }
            doc_rows.append(row)

        ranked = sorted(doc_rows, key=lambda x: x["score"], reverse=True)
        by_iou = sorted(doc_rows, key=lambda x: x["iou"], reverse=True)
        best_iou = by_iou[0]["iou"]
        best_score_iou = ranked[0]["iou"]
        rank_of_best = next(i + 1 for i, r in enumerate(ranked) if r is by_iou[0])
        top5 = max((r["iou"] for r in ranked[:5]), default=0.0)
        top10 = max((r["iou"] for r in ranked[:10]), default=0.0)
        score_margin = ranked[0]["score"] - ranked[1]["score"] if len(ranked) > 1 else ""
        summaries.append({
            "document_id": doc_id,
            "candidate_count": len(doc_rows),
            "best_score_iou": best_score_iou,
            "best_iou_any_candidate": best_iou,
            "rank_of_best_iou": rank_of_best,
            "top5_best_iou": top5,
            "top10_best_iou": top10,
            "score_rank_iou": ranked[0]["iou"],
            "score_margin_top1_top2": score_margin,
        })
        all_rows.extend(ranked)

        # Overlay: GT in green, top 5 scored candidates in yellow/orange.
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(overlay, [np.round(gt_poly).astype(np.int32)], True, (0, 220, 0), 3)
        for rank, row in enumerate(ranked[:5], start=1):
            q = np.asarray(json.loads(row["corners_json"]), np.int32)
            color = (0, 255, 255) if rank == 1 else (0, 165, 255)
            cv2.polylines(overlay, [q], True, color, 2)
            anchor = tuple(q[0].tolist())
            cv2.putText(overlay, f"#{rank} s={row['score']:.2f} IoU={row['iou']:.2f}",
                        anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output_dir / f"{doc_id}_top5_overlay.png"), overlay)

    all_rows.sort(key=lambda x: (x["document_id"], -x["score"]))
    write_csv(args.output_dir / "candidate_ranking_v2.csv", all_rows)
    write_csv(args.output_dir / "document_summary_v2.csv", summaries)
    metadata = {
        "version": "boundary_geometry_v2",
        "documents": sorted(wanted),
        "candidate_source": str(args.candidates),
        "ranking_score": {
            "edge_and_gradient_support": 0.30,
            "inside_outside_contrast": 0.25,
            "side_continuity": 0.20,
            "area_prior": 0.15,
            "shape_plausibility": 0.10,
        },
        "important": [
            "Ground truth is used only for IoU evaluation after ranking features are computed.",
            "The score weights are exploratory and are not trained or calibrated.",
            "The top-k best IoU values measure candidate recall, not ranking quality.",
            "Raster IoU is computed at the source image resolution.",
        ],
    }
    (args.output_dir / "metadata_v2.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents evaluated: {len(summaries)}")
    print(f"Candidates evaluated: {len(all_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
