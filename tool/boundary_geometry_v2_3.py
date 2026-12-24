#!/usr/bin/env python3
"""
Boundary Geometry V2.3.1 — CSV schema fix for mixed candidate/no-candidate rows.

Inputs:
  - V2.1 candidate diagnostics (features, candidate geometry, IoU)
  - V2.2.1 candidate strategy ranks (family IDs from the shared clustering)

Ground truth is used only for evaluation. It is not used by any area ranking.

Run from repository root:
  python tool/boundary_geometry_v2_3.py

Optional:
  python tool/boundary_geometry_v2_3.py --documents medication_0027 laboratory_0012

Outputs are written to tool/output/boundary_geometry_v2_3/.
"""
from __future__ import annotations

import argparse
import csv
import itertools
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
DEFAULT_RANKS = Path("tool/output/boundary_geometry_v2_2/candidate_strategy_ranks_v2_2.csv")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    # Rows may intentionally have different fields (e.g. documents with no
    # candidates versus documents with evaluated candidates). Build a stable
    # union of all keys instead of relying on the first row's schema.
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="raise",
            restval="",
        )
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path):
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


def poly_area(poly):
    return abs(float(cv2.contourArea(np.asarray(poly, np.float32))))


def point_segment_distance(p, a, b):
    d = b - a
    den = float(np.dot(d, d))
    t = 0.0 if den < 1e-10 else float(np.clip(np.dot(p - a, d) / den, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * d)))


def sample_segment(a, b, count=100):
    t = np.linspace(0.03, 0.97, count)
    return a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]


def side_segment_cost(candidate_side, gt_a, gt_b):
    pts = sample_segment(candidate_side[0], candidate_side[1], 100)
    return float(np.mean([point_segment_distance(p, gt_a, gt_b) for p in pts]))


def best_unique_side_assignment(quad, gt_poly):
    """
    Exhaustive one-to-one assignment of 4 candidate sides to 4 distinct
    visible GT polygon segments. GT polygons with >4 segments are supported.
    This is a geometric diagnostic, not a claim that every GT segment is a
    distinct physical page side (clipped polygons may contain frame segments).
    """
    n_gt = len(gt_poly)
    costs = np.zeros((4, n_gt), np.float64)
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        for j in range(n_gt):
            costs[i, j] = side_segment_cost((a, b), gt_poly[j], gt_poly[(j + 1) % n_gt])

    best = None
    for assignment in itertools.permutations(range(n_gt), 4):
        vals = [costs[i, assignment[i]] for i in range(4)]
        total = float(np.mean(vals))
        if best is None or total < best[0]:
            best = (total, assignment, vals)

    result = []
    for side_idx, gt_idx in enumerate(best[1]):
        result.append({
            "candidate_side": side_idx,
            "matched_gt_segment": gt_idx,
            "mean_distance_px": best[2][side_idx],
            "assignment_mean_distance_px": best[0],
        })
    return result


def shape_metrics(q):
    lengths = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    sorted_lengths = sorted(lengths)
    aspect = sorted_lengths[-1] / max(sorted_lengths[0], 1e-6)
    perimeter = sum(lengths)
    area = poly_area(q)
    compactness = (4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 1e-8 else 0.0
    opposite_balance = []
    for i, j in ((0, 2), (1, 3)):
        opposite_balance.append(min(lengths[i], lengths[j]) / max(lengths[i], lengths[j], 1e-6))
    return {
        "side_length_min_px": min(lengths),
        "side_length_max_px": max(lengths),
        "side_length_ratio": aspect,
        "perimeter_px": perimeter,
        "compactness": compactness,
        "opposite_side_balance": float(np.mean(opposite_balance)),
    }


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        out = np.empty(len(a), np.float64)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and a[order[j]] == a[order[i]]:
                j += 1
            out[order[i:j]] = (i + j - 1) / 2 + 1
            i = j
        return out
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def summarize(values):
    a = np.asarray(values, np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"mean": "", "median": "", "min": "", "max": ""}
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--family-ranks", type=Path, default=DEFAULT_RANKS)
    parser.add_argument("--documents", nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("tool/output/boundary_geometry_v2_3"))
    args = parser.parse_args()

    gt_data = load_jsonl(args.ground_truth)
    candidates = read_csv(args.candidates)
    family_ranks = read_csv(args.family_ranks)

    required = {"document_id", "candidate_index", "corners_json", "iou", "area_ratio", "area_score"}
    missing = required - set(candidates[0].keys() if candidates else [])
    if missing:
        raise ValueError(f"V2.1 candidate file missing columns: {sorted(missing)}")

    # Use the family IDs from the corrected V2.2.1 output, rather than
    # reclustering candidates with a second implementation.
    family_lookup = {}
    for row in family_ranks:
        if row.get("strategy") == "baseline" and row.get("ranking_level") == "candidate":
            family_lookup[(row["document_id"], row["candidate_index"])] = row.get("family_id", "")

    wanted = set(args.documents) if args.documents else set(gt_data)
    grouped = {}
    for row in candidates:
        if row["document_id"] in wanted:
            grouped.setdefault(row["document_id"], []).append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    area_rows, doc_rows, type_rows, family_rows, side_rows, correlation_rows = [], [], [], [], [], []

    for doc_id in tqdm(sorted(wanted), desc="Documents", unit="doc"):
        doc_candidates = grouped.get(doc_id, [])
        doc_type = doc_id.rsplit("_", 1)[0]
        if not doc_candidates:
            doc_rows.append({
                "document_id": doc_id, "document_type": doc_type, "candidate_count": 0,
                "best_possible_iou": 0.0, "area_only_top1_iou": 0.0,
                "family_count": 0, "largest_family_size": 0,
                "family_member_count": 0,
            })
            continue

        record = gt_data[doc_id]
        image_path = args.dataset_root / record["image"]
        with Image.open(image_path) as im:
            width, height = im.size
        image_area = float(width * height)
        gt_poly = np.asarray([point_xy(p) for p in record["visible_ground_truth_polygon"]], np.float32)

        local = []
        for src in doc_candidates:
            q = np.asarray(json.loads(src["corners_json"]), np.float32)
            absolute_area = poly_area(q)
            m = shape_metrics(q)
            area_ratio = absolute_area / image_area
            family_id = family_lookup.get((doc_id, src["candidate_index"]), "")
            row = {
                "document_id": doc_id,
                "document_type": doc_type,
                "candidate_index": src["candidate_index"],
                "family_id": family_id,
                "absolute_area_px2": absolute_area,
                "area_ratio": area_ratio,
                "area_score_v2_1": float(src["area_score"]),
                "iou": float(src["iou"]),
                **m,
                "corners_json": src["corners_json"],
            }
            local.append(row)
            area_rows.append(row)

        # Area hypotheses are compared without GT in the score.
        strategies = {
            "absolute_area": lambda r: r["absolute_area_px2"],
            "relative_area": lambda r: r["area_ratio"],
            "area_score_v2_1": lambda r: r["area_score_v2_1"],
        }
        best_possible = max(r["iou"] for r in local)
        family_ids = [r["family_id"] for r in local if r["family_id"] != ""]
        family_sizes = {}
        for fid in family_ids:
            family_sizes[fid] = family_sizes.get(fid, 0) + 1
        family_count = len(family_sizes)
        largest_family = max(family_sizes.values(), default=0)

        for name, score_fn in strategies.items():
            ranked = sorted(local, key=score_fn, reverse=True)
            metrics = {
                "top1_iou": ranked[0]["iou"],
                "top5_best_iou": max(r["iou"] for r in ranked[:5]),
                "top10_best_iou": max(r["iou"] for r in ranked[:10]),
                "best_possible_iou": best_possible,
            }
            doc_rows.append({
                "document_id": doc_id, "document_type": doc_type,
                "candidate_count": len(local), "family_count": family_count,
                "largest_family_size": largest_family,
                "strategy": name, **metrics,
            })
            for rank, r in enumerate(ranked[:10], 1):
                pass

        # Family distribution and best-IoU availability.
        family_groups = {}
        for r in local:
            if r["family_id"] != "":
                family_groups.setdefault(r["family_id"], []).append(r)
        for fid, members in family_groups.items():
            family_rows.append({
                "document_id": doc_id, "document_type": doc_type,
                "family_id": fid, "member_count": len(members),
                "best_member_iou": max(r["iou"] for r in members),
                "median_member_iou": float(np.median([r["iou"] for r in members])),
                "largest_member_area_ratio": max(r["area_ratio"] for r in members),
                "smallest_member_area_ratio": min(r["area_ratio"] for r in members),
            })

        # One-to-one mapping for the Area Only top-1 candidate and best possible
        # candidate. This helps separate ranking error from candidate coverage.
        area_top = max(local, key=lambda r: r["area_ratio"])
        best_iou_row = max(local, key=lambda r: r["iou"])
        for label, chosen in (("area_only_top1", area_top), ("best_possible", best_iou_row)):
            q = np.asarray(json.loads(chosen["corners_json"]), np.float32)
            for match in best_unique_side_assignment(q, gt_poly):
                side_rows.append({
                    "document_id": doc_id, "document_type": doc_type,
                    "candidate_role": label, "candidate_index": chosen["candidate_index"],
                    "candidate_iou": chosen["iou"], **match,
                })

        # Per-document rank correlations of area/shape descriptors vs IoU.
        for feature in ("absolute_area_px2", "area_ratio", "area_score_v2_1",
                        "side_length_ratio", "compactness", "opposite_side_balance"):
            correlation_rows.append({
                "document_id": doc_id, "document_type": doc_type,
                "feature": feature,
                "spearman_vs_iou": spearman([r[feature] for r in local],
                                            [r["iou"] for r in local]),
            })

    # Aggregate by document type, avoiding candidate-level pseudo-replication.
    for strategy in ("absolute_area", "relative_area", "area_score_v2_1"):
        subset = [r for r in doc_rows if r.get("strategy") == strategy]
        types = sorted(set(r["document_type"] for r in subset))
        for dtype in types:
            group = [r for r in subset if r["document_type"] == dtype]
            for metric in ("top1_iou", "top5_best_iou", "top10_best_iou", "best_possible_iou"):
                vals = [r[metric] for r in group]
                type_rows.append({
                    "document_type": dtype, "strategy": strategy, "metric": metric,
                    "document_count": len(vals), **summarize(vals),
                })

    write_csv(args.output_dir / "area_hypothesis_document_results_v2_3.csv", doc_rows)
    write_csv(args.output_dir / "candidate_area_shape_metrics_v2_3.csv", area_rows)
    write_csv(args.output_dir / "area_hypothesis_by_document_type_v2_3.csv", type_rows)
    write_csv(args.output_dir / "family_distribution_v2_3.csv", family_rows)
    write_csv(args.output_dir / "one_to_one_side_mapping_v2_3.csv", side_rows)
    write_csv(args.output_dir / "area_shape_correlations_v2_3.csv", correlation_rows)

    metadata = {
        "version": "boundary_geometry_v2_3_1",
        "candidate_input": str(args.candidates),
        "family_input": str(args.family_ranks),
        "area_strategies": ["absolute_area", "relative_area", "area_score_v2_1"],
        "family_ids": "Reused from corrected V2.2.1 baseline candidate-level ranks.",
        "side_assignment": "Exhaustive minimum-mean-distance one-to-one assignment of 4 candidate sides to 4 distinct visible GT polygon segments.",
        "ground_truth_usage": "IoU and side mapping only; no GT values contribute to area ranking or family membership.",
        "caveats": [
            "The best one-to-one GT segment assignment is geometric and may match image-frame clipping edges.",
            "Document-type summaries average document-level metrics, not all candidates pooled together.",
            "Family IDs must come from the corrected V2.2.1 output.",
            "Area-only scores are diagnostic baselines, not production recommendations.",
        ],
    }
    (args.output_dir / "metadata_v2_3.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Documents evaluated: {len(doc_rows)} document-strategy rows")
    print(f"Candidates evaluated: {len(area_rows)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
