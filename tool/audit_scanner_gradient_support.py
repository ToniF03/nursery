from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_edge(mag, a, b, radius=20, samples=160):
    h, w = mag.shape
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = float(np.hypot(dx, dy))
    if length < 1:
        return None

    # Unit normal to the edge.
    nx, ny = -dy / length, dx / length
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    peaks, center_values, offsets_at_peak = [], [], []

    for t in np.linspace(0.03, 0.97, samples):
        x = ax + t * dx
        y = ay + t * dy
        xs = np.rint(x + offsets * nx).astype(int)
        ys = np.rint(y + offsets * ny).astype(int)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(valid):
            continue
        vals = mag[ys[valid], xs[valid]].astype(np.float32)
        offs = offsets[valid]
        idx = int(np.argmax(vals))
        peaks.append(float(vals[idx]))
        offsets_at_peak.append(float(offs[idx]))
        cx, cy = int(round(x)), int(round(y))
        if 0 <= cx < w and 0 <= cy < h:
            center_values.append(float(mag[cy, cx]))

    if not peaks:
        return None
    p = np.asarray(peaks)
    o = np.asarray(offsets_at_peak)
    return {
        "median_peak_gradient": float(np.median(p)),
        "p90_peak_gradient": float(np.percentile(p, 90)),
        "strong_sample_ratio_80": float(np.mean(p >= 80)),
        "strong_sample_ratio_120": float(np.mean(p >= 120)),
        "median_abs_peak_offset_px": float(np.median(np.abs(o))),
        "median_peak_offset_px": float(np.median(o)),
        "median_gradient_on_line": float(np.median(center_values)) if center_values else 0.0,
        "valid_samples": int(len(peaks)),
    }


def scale_poly(points, sw, sh, dw, dh):
    sx = (dw - 1) / (sw - 1) if sw > 1 else 1
    sy = (dh - 1) / (sh - 1) if sh > 1 else 1
    return [(float(x) * sx, float(y) * sy) for x, y in points]


def main():
    ap = argparse.ArgumentParser(
        description="Compare Sobel support around GT and initial detected page edges."
    )
    ap.add_argument("--dataset", type=Path,
        default=Path("ml/ocr/dataset/real_world_synthetic_v2"))
    ap.add_argument("--report", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"))
    ap.add_argument("--ground-truth", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl"))
    ap.add_argument("--sobel-dir", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test"),
        help="Folder containing one subfolder per document, each with sobel_magnitude.png.")
    ap.add_argument("--output", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_support_audit.csv"))
    ap.add_argument("--documents", nargs="*", default=[
        "nursing_0002", "vitals_0017", "medication_0027"])
    ap.add_argument("--radius", type=int, default=20)
    args = ap.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    report_by_id = {r["document_id"]: r for r in report["results"]}
    gt_by_id = {r["document_id"]: r for r in read_jsonl(args.ground_truth)}

    rows = []
    for doc_id in args.documents:
        if doc_id not in report_by_id:
            raise KeyError(f"{doc_id}: not found in report: {args.report}")
        if doc_id not in gt_by_id:
            raise KeyError(f"{doc_id}: not found in ground truth: {args.ground_truth}")

        r = report_by_id[doc_id]
        gt = gt_by_id[doc_id]

        # The ZIP is only a transport format. At runtime, read the extracted
        # original PNG directly from its document folder.
        sobel_path = args.sobel_dir / doc_id / "sobel_magnitude.png"
        if not sobel_path.is_file():
            raise FileNotFoundError(
                f"Missing Sobel image for {doc_id}: {sobel_path}"
            )

        with Image.open(sobel_path) as source:
            mag = np.asarray(source.convert("L"), dtype=np.uint8)

        dw, dh = int(r["image_width"]), int(r["image_height"])
        if mag.shape != (dh, dw):
            raise ValueError(
                f"{doc_id}: Sobel image has dimensions {mag.shape[1]}x{mag.shape[0]}, "
                f"but report expects {dw}x{dh}: {sobel_path}"
            )

        gt_poly = scale_poly(
            gt["visible_ground_truth_polygon"],
            gt["image_width"], gt["image_height"], dw, dh)

        c = r["initial_corners"]
        detected = [(float(c[k]["x"]), float(c[k]["y"])) for k in
            ("top_left", "top_right", "bottom_right", "bottom_left")]

        for kind, poly in (("ground_truth", gt_poly), ("initial_detection", detected)):
            for side_idx in range(len(poly)):
                a, b = poly[side_idx], poly[(side_idx + 1) % len(poly)]
                metrics = sample_edge(mag, a, b, radius=args.radius)
                if metrics is None:
                    continue
                rows.append({
                    "document_id": doc_id,
                    "iou": r.get("initial_ground_truth_iou"),
                    "boundary": kind,
                    "side_index": side_idx,
                    "radius_px": args.radius,
                    "edge_length_px": round(float(np.hypot(b[0]-a[0], b[1]-a[1])), 2),
                    **metrics,
                })

    if not rows:
        raise RuntimeError("No edge measurements were produced; check the document IDs.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {args.output}")
    print("Interpretation: GT support high + detected support low suggests wrong boundary.")
    print("GT support low suggests the true page edge is weak/occluded in the Sobel image.")
    print("Peak offsets show how far the strongest nearby gradient lies from each tested edge.")


if __name__ == "__main__":
    main()
