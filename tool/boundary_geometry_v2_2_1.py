#!/usr/bin/env python3
"""
Boundary Geometry V2.2 — ranking strategy comparison.

Compares four ranking strategies on the exact same V1.2 candidate set:
  - baseline: previous combined score
  - area_only: area score
  - boundary_only: edge + gradient + continuity
  - contrast_geometry: contrast + shape

Also repeats the V2.1 greedy family grouping and evaluates family-level
ranking. Ground truth is used only for evaluation, never for ranking.

Run from repository root:
  python tool/boundary_geometry_v2_2.py

Optional:
  python tool/boundary_geometry_v2_2.py --documents medication_0011 laboratory_0012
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
DEFAULT_CANDIDATES = Path("tool/output/boundary_geometry_v2_1/candidate_diagnostics_v2_1.csv")

STRATEGIES = ["baseline", "area_only", "boundary_only", "contrast_geometry"]


def load_jsonl(path):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = r
    return out


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    return float(p[0]), float(p[1])


def polygon_area(p):
    return abs(float(cv2.contourArea(np.asarray(p, np.float32))))


def raster_iou(a, b, w, h):
    ma = np.zeros((h, w), np.uint8)
    mb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.round(a).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b).astype(np.int32)], 1)
    inter = np.logical_and(ma != 0, mb != 0).sum()
    union = np.logical_or(ma != 0, mb != 0).sum()
    return float(inter / union) if union else 0.0


def lowres_iou(a, b, w, h, scale=0.25):
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    ma, mb = np.zeros((sh, sw), np.uint8), np.zeros((sh, sw), np.uint8)
    cv2.fillPoly(ma, [np.round(a * scale).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b * scale).astype(np.int32)], 1)
    inter = np.logical_and(ma != 0, mb != 0).sum()
    union = np.logical_or(ma != 0, mb != 0).sum()
    return float(inter / union) if union else 0.0


def family_cluster(rows, w, h, threshold):
    """Greedy, score-ordered grouping; returns member rows for each family."""
    ordered = sorted(rows, key=lambda r: r["baseline"], reverse=True)
    representatives, families = [], []
    for row in ordered:
        q = np.asarray(json.loads(row["corners_json"]), np.float32)
        target = None
        for i, rep in enumerate(representatives):
            if lowres_iou(q, rep, w, h) >= threshold:
                target = i
                break
        if target is None:
            representatives.append(q)
            families.append([row])
        else:
            families[target].append(row)
    return families


def strategy_score(row, strategy):
    if strategy == "baseline":
        return row["baseline"]
    if strategy == "area_only":
        return row["area_score"]
    if strategy == "boundary_only":
        return 0.40 * row["edge_support"] + 0.30 * row["gradient_support"] + 0.30 * row["continuity_score"]
    if strategy == "contrast_geometry":
        return 0.50 * row["contrast_score"] + 0.50 * row["shape_score"]
    raise ValueError(strategy)


def rank_metrics(ranked):
    if not ranked:
        return {"top1_iou": 0.0, "top5_best_iou": 0.0, "top10_best_iou": 0.0,
                "best_possible_iou": 0.0, "best_candidate_rank": ""}
    best = max(ranked, key=lambda r: r["iou"])
    rank = next(i for i, r in enumerate(ranked, 1)
                if r["candidate_index"] == best["candidate_index"])
    return {
        "top1_iou": ranked[0]["iou"],
        "top5_best_iou": max(r["iou"] for r in ranked[:5]),
        "top10_best_iou": max(r["iou"] for r in ranked[:10]),
        "best_possible_iou": best["iou"],
        "best_candidate_rank": rank,
    }


def point_segment_distance(p, a, b):
    d = b - a
    den = float(np.dot(d, d))
    t = 0.0 if den < 1e-8 else float(np.clip(np.dot(p - a, d) / den, 0, 1))
    return float(np.linalg.norm(p - (a + t * d)))


def side_to_gt_mapping(q, gt):
    """
    Map each candidate side to the nearest GT polygon segment by mean
    point-to-segment distance. This does not depend on vertex ordering.
    """
    output = []
    for side in range(4):
        a, b = q[side], q[(side + 1) % 4]
        t = np.linspace(0.03, 0.97, 160)
        pts = a[None] * (1 - t[:, None]) + b[None] * t[:, None]
        distances = []
        for j in range(len(gt)):
            ga, gb = gt[j], gt[(j + 1) % len(gt)]
            distances.append(safe_mean([point_segment_distance(p, ga, gb) for p in pts]))
        best_segment = int(np.argmin(distances))
        output.append({
            "candidate_side": side,
            "matched_gt_segment": best_segment,
            "mean_distance_px": distances[best_segment],
            "median_distance_px": float(np.median([
                point_segment_distance(p, gt[best_segment], gt[(best_segment + 1) % len(gt)])
                for p in pts
            ])),
        })
    return output


def safe_mean(x):
    a = np.asarray(x, np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else 0.0


def aggregate(rows, key_fields):
    out = []
    for strategy in STRATEGIES:
        subset = [r for r in rows if r["strategy"] == strategy]
        for metric in ("top1_iou", "top5_best_iou", "top10_best_iou",
                       "best_possible_iou"):
            values = np.asarray([float(r[metric]) for r in subset], np.float64)
            out.append({
                "strategy": strategy,
                "level": key_fields,
                "metric": metric,
                "document_count": len(values),
                "mean": float(values.mean()) if len(values) else 0.0,
                "median": float(np.median(values)) if len(values) else 0.0,
                "min": float(values.min()) if len(values) else 0.0,
                "max": float(values.max()) if len(values) else 0.0,
            })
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--documents", nargs="*", default=None)
    parser.add_argument("--family-iou", type=float, default=0.90)
    parser.add_argument("--output-dir", type=Path, default=Path("tool/output/boundary_geometry_v2_2"))
    args = parser.parse_args()

    gt_data = load_jsonl(args.ground_truth)
    source = csv_rows(args.candidates)
    required_columns = {
        "document_id", "candidate_index", "corners_json", "score",
        "edge_support", "gradient_support", "boundary_score",
        "contrast_score", "continuity_score", "shape_score", "area_score",
    }
    available_columns = set(source[0].keys()) if source else set()
    missing_columns = sorted(required_columns - available_columns)
    if missing_columns:
        raise ValueError(
            "Candidate input is missing required V2.1 feature columns: "
            + ", ".join(missing_columns)
            + ". Run boundary_geometry_v2_1.py first and use "
              "tool/output/boundary_geometry_v2_1/candidate_diagnostics_v2_1.csv."
        )
    wanted = set(args.documents) if args.documents else set(gt_data)
    grouped = {}
    for r in source:
        if r["document_id"] in wanted:
            grouped.setdefault(r["document_id"], []).append(r)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc_rows, agg_rows, candidate_rows, family_rows, side_rows = [], [], [], [], []
    processed = 0

    for doc_id in tqdm(sorted(wanted), desc="Documents", unit="doc"):
        if doc_id not in gt_data:
            continue
        if not grouped.get(doc_id):
            for strategy in STRATEGIES:
                doc_rows.append({
                    "document_id": doc_id, "strategy": strategy, "candidate_count": 0,
                    "family_count": 0, "ranking_level": "candidate",
                    **rank_metrics([]),
                })
            continue

        record = gt_data[doc_id]
        image_path = args.dataset_root / record["image"]
        gray = np.asarray(Image.open(image_path).convert("L"), np.uint8)
        h, w = gray.shape
        gt_poly = np.asarray([xy(p) for p in record["visible_ground_truth_polygon"]], np.float32)

        rows = []
        for src in grouped[doc_id]:
            q = np.asarray(json.loads(src["corners_json"]), np.float32)
            area_ratio = float(src.get("area_ratio", polygon_area(q) / max(float(w * h), 1.0)))
            area_score = float(src["area_score"])
            edge = float(src.get("edge_support", 0))
            gradient = float(src.get("gradient_support", 0))
            boundary = float(src.get("boundary_score", 0))
            contrast = float(src.get("contrast_score", 0))
            continuity = float(src.get("continuity_score", 0))
            shape = float(src.get("shape_score", 0))
            baseline = float(src.get("score", 0))
            rows.append({
                "document_id": doc_id,
                "candidate_index": int(src["candidate_index"]),
                "corners_json": src["corners_json"],
                "iou": raster_iou(q, gt_poly, w, h),
                "area_ratio": area_ratio, "area_score": area_score,
                "edge_support": edge, "gradient_support": gradient,
                "boundary_score": boundary, "contrast_score": contrast,
                "continuity_score": continuity, "shape_score": shape,
                "baseline": baseline,
            })

        families = family_cluster(rows, w, h, args.family_iou)
        for family_id, family in enumerate(families, 1):
            for r in family:
                r["family_id"] = family_id
            family_rows.append({
                "document_id": doc_id, "family_id": family_id,
                "member_count": len(family),
                "best_member_iou": max(r["iou"] for r in family),
                "baseline_representative_iou": max(family, key=lambda r: r["baseline"])["iou"],
            })

        for strategy in STRATEGIES:
            # Candidate-level ranking
            ranked = sorted(rows, key=lambda r: strategy_score(r, strategy), reverse=True)
            metrics = rank_metrics(ranked)
            doc_rows.append({
                "document_id": doc_id, "strategy": strategy, "ranking_level": "candidate",
                "candidate_count": len(rows), "family_count": len(families),
                **metrics,
            })
            for rank, r in enumerate(ranked, 1):
                candidate_rows.append({
                    "document_id": doc_id, "strategy": strategy, "ranking_level": "candidate",
                    "rank": rank, "candidate_index": r["candidate_index"],
                    "family_id": r["family_id"], "strategy_score": strategy_score(r, strategy),
                    "iou": r["iou"],
                })

            # Family-level ranking: each family is represented by its best
            # member under the strategy being evaluated.
            family_reps = [max(fam, key=lambda r: strategy_score(r, strategy)) for fam in families]
            family_ranked = sorted(family_reps,
                                   key=lambda r: strategy_score(r, strategy), reverse=True)
            family_metrics = rank_metrics(family_ranked)
            doc_rows.append({
                "document_id": doc_id, "strategy": strategy, "ranking_level": "family",
                "candidate_count": len(rows), "family_count": len(families),
                **family_metrics,
            })
            for rank, r in enumerate(family_ranked, 1):
                candidate_rows.append({
                    "document_id": doc_id, "strategy": strategy, "ranking_level": "family",
                    "rank": rank, "candidate_index": r["candidate_index"],
                    "family_id": r["family_id"], "strategy_score": strategy_score(r, strategy),
                    "iou": r["iou"],
                })

            if strategy == "baseline":
                best_q = np.asarray(json.loads(ranked[0]["corners_json"]), np.float32)
                for side in side_to_gt_mapping(best_q, gt_poly):
                    side_rows.append({"document_id": doc_id, **side})

        processed += 1

    for level in ("candidate", "family"):
        agg_rows.extend(aggregate([r for r in doc_rows if r["ranking_level"] == level], level))

    write_csv(args.output_dir / "document_strategy_comparison_v2_2.csv", doc_rows)
    write_csv(args.output_dir / "aggregate_strategy_comparison_v2_2.csv", agg_rows)
    write_csv(args.output_dir / "candidate_strategy_ranks_v2_2.csv", candidate_rows)
    write_csv(args.output_dir / "candidate_family_summary_v2_2.csv", family_rows)
    write_csv(args.output_dir / "baseline_side_mapping_v2_2.csv", side_rows)

    metadata = {
        "version": "boundary_geometry_v2_2",
        "candidate_source": str(args.candidates),
        "family_iou_threshold": args.family_iou,
        "strategies": {
            "baseline": "Previous combined score from V2.1",
            "area_only": "Area score only",
            "boundary_only": "0.40 edge + 0.30 gradient + 0.30 continuity",
            "contrast_geometry": "0.50 contrast + 0.50 shape",
        },
        "family_level": "Greedy score-ordered grouping by low-resolution polygon IoU; each family is represented by its highest-scoring member for the strategy being evaluated.",
        "side_mapping": "Each baseline top-1 candidate side is mapped to the nearest GT polygon segment by mean point-to-segment distance; GT may have more than four vertices.",
        "ground_truth_usage": "Evaluation only. GT is excluded from all strategy scores and family grouping.",
        "caveats": [
            "The strategy weights are exploratory, not trained or calibrated.",
            "Area-only score is a prior and may favor large internal regions.",
            "Family grouping is greedy and order-dependent.",
            "Candidate-level and family-level top-k metrics have different candidate pool sizes.",
            "Documents with no V1.2 candidates remain explicit zero-candidate cases.",
        ],
    }
    (args.output_dir / "metadata_v2_2.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Processed documents: {processed}")
    print(f"Candidate rows: {len(candidate_rows)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
