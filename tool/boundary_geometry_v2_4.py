#!/usr/bin/env python3
"""
Boundary Geometry V2.4.2 — nested candidate and geometry audit.

Tests whether high-IoU / large-area candidates are explained by nested
quadrilaterals generated from the same Hough line families.

Inputs:
  - V1.2 candidate geometry
  - V2.1 diagnostics (IoU and feature fields)
  - V2.2.1 candidate-level family IDs

Ground truth is used only for evaluation. No GT values enter nesting,
containment, geometric displacement, or candidate-family calculations.

Run:
  python tool/boundary_geometry_v2_4.py

Optional:
  python tool/boundary_geometry_v2_4.py --documents medication_0027 laboratory_0022
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

DEFAULT_CANDIDATES = Path("tool/output/boundary_geometry_v2_1/candidate_diagnostics_v2_1.csv")
DEFAULT_RANKS = Path("tool/output/boundary_geometry_v2_2/candidate_strategy_ranks_v2_2.csv")
DEFAULT_GT = Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl")
DEFAULT_OUTPUT = Path("tool/output/boundary_geometry_v2_4_2")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = r
    return out


def parse_quad(text):
    return np.asarray(json.loads(text), np.float32).reshape(4, 2)


def area(poly):
    return abs(float(cv2.contourArea(np.asarray(poly, np.float32))))


def perimeter(poly):
    return float(sum(np.linalg.norm(poly[(i + 1) % len(poly)] - poly[i])
                     for i in range(len(poly))))


def parse_float(value, field_name):
    """Parse numeric CSV fields with a useful error if the source is malformed."""
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field_name}: {value!r}") from exc



def resolve_image_path(raw_path, gt_file):
    """Resolve GT image paths against common dataset/repository roots."""
    raw = Path(raw_path)
    gt_file = Path(gt_file)

    # First try the path exactly as recorded, relative to likely roots.
    roots = [
        Path.cwd(),
        gt_file.parent,
        gt_file.parent.parent,
        gt_file.parent.parent.parent,
    ]
    candidates = [raw] if raw.is_absolute() else [root / raw for root in roots]

    # The GT file often lives in a scanner audit directory while its image
    # paths are relative to the dataset's images/ directory.
    if not raw.is_absolute():
        for parent in [gt_file.parent, *gt_file.parents]:
            candidates.append(parent / raw)
            candidates.append(parent / "images" / raw.name)

    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved

    searched = "\\n".join(f"  - {item}" for item in candidates[:20])
    raise FileNotFoundError(
        f"Could not resolve source image {raw_path!r}. Searched likely locations:\\n"
        f"{searched}\\n"
        "Please check the image path in the GT JSONL or provide the dataset image root."
    )


def image_dimensions(record, gt_file):
    """Read true source dimensions instead of assuming preview dimensions."""
    raw_path = record.get("image")
    if not raw_path:
        raise ValueError(
            f"Ground-truth record {record.get('document_id')} has no 'image' field."
        )
    image_path = resolve_image_path(raw_path, gt_file)
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read source image: {image_path}")
    height, width = image.shape[:2]
    return width, height, image_path


def validate_candidate_coordinates(doc_id, parsed, width, height, tolerance=2.0):
    """Reject candidate/source dimension mismatches before computing masks."""
    if not parsed:
        return
    coords = np.concatenate([item["quad"] for item in parsed], axis=0)
    min_x, min_y = float(coords[:, 0].min()), float(coords[:, 1].min())
    max_x, max_y = float(coords[:, 0].max()), float(coords[:, 1].max())
    if (min_x < -tolerance or min_y < -tolerance or
            max_x > width - 1 + tolerance or max_y > height - 1 + tolerance):
        raise ValueError(
            f"{doc_id}: candidate coordinates do not fit source image dimensions "
            f"{width}x{height}. Coordinate range x=[{min_x:.1f},{max_x:.1f}], "
            f"y=[{min_y:.1f},{max_y:.1f}]. Candidate and source image likely use "
            "different coordinate systems. Do not interpret containment metrics "
            "until they are mapped consistently."
        )

def polygon_mask(poly, width, height, scale=0.25):
    sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
    mask = np.zeros((sh, sw), np.uint8)
    pts = np.round(np.asarray(poly, np.float32) * scale).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def containment_metrics(a, b, width, height):
    """Return intersection-over-smaller-area and directional containment."""
    ma = polygon_mask(a, width, height)
    mb = polygon_mask(b, width, height)
    inter = int(np.logical_and(ma != 0, mb != 0).sum())
    aa, ab = int((ma != 0).sum()), int((mb != 0).sum())
    union = int(np.logical_or(ma != 0, mb != 0).sum())
    smaller = min(aa, ab)
    return {
        "iou": inter / union if union else 0.0,
        "intersection_over_smaller": inter / smaller if smaller else 0.0,
        "a_inside_b": inter / aa if aa else 0.0,
        "b_inside_a": inter / ab if ab else 0.0,
    }


def point_segment_distance(p, a, b):
    d = b - a
    den = float(np.dot(d, d))
    t = 0.0 if den < 1e-10 else float(np.clip(np.dot(p - a, d) / den, 0, 1))
    return float(np.linalg.norm(p - (a + t * d)))


def sample_side(a, b, n=40):
    t = np.linspace(0.05, 0.95, n)
    return a[None] * (1 - t[:, None]) + b[None] * t[:, None]


def directed_boundary_distance(poly_a, poly_b):
    vals = []
    for i in range(4):
        pts = sample_side(poly_a[i], poly_a[(i + 1) % 4])
        for p in pts:
            vals.append(min(point_segment_distance(p, poly_b[j], poly_b[(j + 1) % 4])
                            for j in range(4)))
    return float(np.mean(vals)), float(np.percentile(vals, 90))


def quad_shape(q):
    lengths = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    angles = []
    for i in range(4):
        u, v = q[(i - 1) % 4] - q[i], q[(i + 1) % 4] - q[i]
        den = float(np.linalg.norm(u) * np.linalg.norm(v))
        if den > 1e-8:
            angles.append(math.degrees(math.acos(float(np.clip(np.dot(u, v) / den, -1, 1)))))
    return {
        "side_0_length": lengths[0], "side_1_length": lengths[1],
        "side_2_length": lengths[2], "side_3_length": lengths[3],
        "min_side_length": min(lengths), "max_side_length": max(lengths),
        "min_angle": min(angles) if angles else 0.0,
        "max_angle": max(angles) if angles else 0.0,
    }


def pairwise_document_audit(doc_id, rows, width, height, family_lookup,
                             max_pairs_per_candidate=20):
    parsed = []
    for r in rows:
        q = parse_quad(r["corners_json"])
        parsed.append({
            **r,
            # csv.DictReader returns every field as text. Convert IoU once here
            # so all later comparisons and arithmetic use numeric values.
            "iou": parse_float(r["iou"], f"{doc_id}/{r.get('candidate_index')}/iou"),
            "quad": q,
            "area_px2": area(q),
            "perimeter_px": perimeter(q),
            "shape": quad_shape(q),
            "family_id": family_lookup.get((doc_id, str(r["candidate_index"])), ""),
        })

    # Sort by descending area; compare adjacent scales as well as family members.
    ordered = sorted(parsed, key=lambda x: x["area_px2"], reverse=True)
    pair_rows = []
    # For each candidate, compare with a bounded set of larger candidates:
    # same family first, then nearest area-ratio candidates.
    for idx, small in enumerate(tqdm(ordered, desc=f"{doc_id}: pairs", leave=False, unit="cand")):
        larger = [x for x in ordered[:idx] if x["area_px2"] > small["area_px2"]]
        if not larger:
            continue
        same_family = [x for x in larger if small["family_id"] and x["family_id"] == small["family_id"]]
        pool = (same_family if same_family else larger)[:max_pairs_per_candidate]
        for big in pool:
            cm = containment_metrics(small["quad"], big["quad"], width, height)
            dmean, dp90 = directed_boundary_distance(small["quad"], big["quad"])
            pair_rows.append({
                "document_id": doc_id,
                "small_candidate_index": small["candidate_index"],
                "large_candidate_index": big["candidate_index"],
                "same_family": bool(small["family_id"] and small["family_id"] == big["family_id"]),
                "small_area_px2": small["area_px2"],
                "large_area_px2": big["area_px2"],
                "area_ratio_small_to_large": small["area_px2"] / max(big["area_px2"], 1e-8),
                "small_iou": small["iou"],
                "large_iou": big["iou"],
                "iou_delta_large_minus_small": big["iou"] - small["iou"],
                **cm,
                "small_to_large_boundary_mean_px": dmean,
                "small_to_large_boundary_p90_px": dp90,
            })
    return parsed, pair_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    ap.add_argument("--family-ranks", type=Path, default=DEFAULT_RANKS)
    ap.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--documents", nargs="*", default=None)
    ap.add_argument("--max-pairs-per-candidate", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    candidates = read_csv(args.candidates)
    ranks = read_csv(args.family_ranks)
    gt_data = load_jsonl(args.ground_truth)

    required = {"document_id", "candidate_index", "corners_json", "iou"}
    missing = required - set(candidates[0].keys() if candidates else [])
    if missing:
        raise ValueError(f"Candidate diagnostics missing columns: {sorted(missing)}")

    family_lookup = {}
    for r in ranks:
        if r.get("strategy") == "baseline" and r.get("ranking_level") == "candidate":
            family_lookup[(r["document_id"], str(r["candidate_index"]))] = r.get("family_id", "")

    wanted = set(args.documents) if args.documents else set(gt_data)
    grouped = {}
    for r in candidates:
        if r["document_id"] in wanted:
            grouped.setdefault(r["document_id"], []).append(r)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_out, pair_out, doc_out, family_out, gt_out = [], [], [], [], []

    for doc_id in tqdm(sorted(wanted), desc="Documents", unit="doc"):
        rows = grouped.get(doc_id, [])
        if not rows:
            doc_out.append({"document_id": doc_id, "candidate_count": 0,
                            "family_count": 0, "nested_pair_count": 0})
            continue
        rec = gt_data[doc_id]
        # Use the actual source image dimensions. Never assume a fixed preview size:
        # containment masks must share the candidates' coordinate system.
        width, height, image_path = image_dimensions(rec, args.ground_truth)

        parsed, pairs = pairwise_document_audit(
            doc_id, rows, width, height, family_lookup,
            max_pairs_per_candidate=max(1, args.max_pairs_per_candidate),
        )
        validate_candidate_coordinates(doc_id, parsed, width, height)
        pair_out.extend(pairs)
        for item in parsed:
            candidate_out.append({
                "document_id": doc_id, "candidate_index": item["candidate_index"],
                "family_id": item["family_id"], "iou": item["iou"],
                "area_px2": item["area_px2"], "perimeter_px": item["perimeter_px"],
                **item["shape"],
            })

        nested = [p for p in pairs if p["intersection_over_smaller"] >= 0.90]
        family_sizes = {}
        for item in parsed:
            fid = item["family_id"]
            if fid:
                family_sizes[fid] = family_sizes.get(fid, 0) + 1
        doc_out.append({
            "document_id": doc_id,
            "image_width": width,
            "image_height": height,
            "image_path": str(image_path),
            "candidate_count": len(parsed),
            "family_count": len(family_sizes),
            "largest_family_size": max(family_sizes.values(), default=0),
            "pair_comparisons": len(pairs),
            "nested_pair_count": len(nested),
            "nested_pair_ratio": len(nested) / max(len(pairs), 1),
            "nested_pairs_where_larger_has_higher_iou": sum(p["iou_delta_large_minus_small"] > 0 for p in nested),
            "nested_pairs_where_larger_has_lower_iou": sum(p["iou_delta_large_minus_small"] < 0 for p in nested),
        })

        # Family summaries: area spread and IoU spread.
        families = {}
        for item in parsed:
            if item["family_id"]:
                families.setdefault(item["family_id"], []).append(item)
        for fid, members in families.items():
            areas = [m["area_px2"] for m in members]
            ious = [m["iou"] for m in members]
            family_out.append({
                "document_id": doc_id, "family_id": fid, "member_count": len(members),
                "area_min": min(areas), "area_max": max(areas),
                "area_ratio_max_min": max(areas) / max(min(areas), 1e-8),
                "iou_min": min(ious), "iou_max": max(ious),
                "iou_spread": max(ious) - min(ious),
                "largest_area_member_iou": max(members, key=lambda x: x["area_px2"])["iou"],
                "best_iou_member_area": max(members, key=lambda x: x["iou"])["area_px2"],
            })

        # Best IoU and largest-area candidate comparison (evaluation only).
        largest = max(parsed, key=lambda x: x["area_px2"])
        best_iou = max(parsed, key=lambda x: x["iou"])
        gt_out.append({
            "document_id": doc_id,
            "largest_area_candidate_index": largest["candidate_index"],
            "largest_area_iou": largest["iou"],
            "best_iou_candidate_index": best_iou["candidate_index"],
            "best_iou": best_iou["iou"],
            "same_candidate": largest["candidate_index"] == best_iou["candidate_index"],
        })

    write_csv(args.output_dir / "candidate_geometry_v2_4_2.csv", candidate_out)
    write_csv(args.output_dir / "nested_candidate_pairs_v2_4_2.csv", pair_out)
    write_csv(args.output_dir / "document_nested_summary_v2_4_2.csv", doc_out)
    write_csv(args.output_dir / "family_geometry_summary_v2_4_2.csv", family_out)
    write_csv(args.output_dir / "largest_vs_best_iou_v2_4_2.csv", gt_out)

    metadata = {
        "version": "boundary_geometry_v2_4_2",
        "candidate_input": str(args.candidates),
        "family_input": str(args.family_ranks),
        "ground_truth_usage": "IoU comparison only; no GT values contribute to nesting or geometry.",
        "nested_definition": "intersection_over_smaller >= 0.90 on low-resolution raster masks.",
        "family_ids": "Reused from V2.2.1 baseline candidate-level ranks.",
        "caveats": [
            "Mask dimensions are read from the actual source image referenced by each GT record.",
            "Candidate coordinate ranges are validated against the source image dimensions; the run aborts on mismatch.",
            "Pair comparisons are bounded per candidate; same-family larger candidates are preferred.",
            "Nestedness is approximate and depends on raster resolution and threshold.",
        ],
    }
    (args.output_dir / "metadata_v2_4_2.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Candidates: {len(candidate_out)}")
    print(f"Pair comparisons: {len(pair_out)}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
