#!/usr/bin/env python3
"""
Create visual diagnostics for the weakest V7.2 test-split detections.

Run from the Nursery repository root after extracting the V7.2 ZIP:
  python tool/visualize_scanner_outliers.py

Optional:
  python tool/visualize_scanner_outliers.py \
    --report ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json \
    --ground-truth ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl \
    --dataset ml/ocr/dataset/real_world_synthetic_v2

Outputs:
  scanner_gradient_refinement_v7_2_test/outlier_diagnostics/
    overlays/*.png
    outlier_summary.csv
    contact_sheet.jpg

Green = reconstructed visible page ground truth.
Red = initial line-fitting quadrilateral.
The report's image dimensions are used so both polygons are drawn in the
same coordinate system as the scanner's actual downscaled input.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def scale_point(point, src_w, src_h, dst_w, dst_h):
    # Map the first and last pixel centers exactly between resolutions.
    sx = (dst_w - 1) / (src_w - 1) if src_w > 1 else 1.0
    sy = (dst_h - 1) / (src_h - 1) if src_h > 1 else 1.0
    return (float(point[0]) * sx, float(point[1]) * sy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path,
                    default=Path("ml/ocr/dataset/real_world_synthetic_v2"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--ground-truth", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=10,
                    help="Number of lowest-IoU documents to visualize.")
    args = ap.parse_args()

    report_path = args.report or (
        args.dataset / "scanner_gradient_refinement_v7_2_test"
        / "gradient_refinement_report.json"
    )
    gt_path = args.ground_truth or (
        args.dataset / "scanner_geometry_audit"
        / "geometry_test_ground_truth.jsonl"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    gt_by_id = {r["document_id"]: r for r in load_jsonl(gt_path)}

    rows = [r for r in report["results"]
            if r.get("initial_ground_truth_iou") is not None]
    rows.sort(key=lambda r: r["initial_ground_truth_iou"])
    selected = rows[:args.limit]

    output_dir = report_path.parent / "outlier_diagnostics"
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    thumbs = []
    for row in selected:
        doc_id = row["document_id"]
        gt = gt_by_id.get(doc_id)
        if gt is None:
            print(f"SKIP {doc_id}: no ground-truth row")
            continue

        source_path = args.dataset / gt["image"]
        if not source_path.exists():
            print(f"SKIP {doc_id}: image missing: {source_path}")
            continue

        image = Image.open(source_path).convert("RGB")
        dst_w = int(row["image_width"])
        dst_h = int(row["image_height"])
        image = image.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)

        gt_points = [
            scale_point(p, gt["image_width"], gt["image_height"], dst_w, dst_h)
            for p in gt["visible_ground_truth_polygon"]
        ]
        initial = row["initial_corners"]
        det_points = [
            (float(initial[k]["x"]), float(initial[k]["y"]))
            for k in ("top_left", "top_right", "bottom_right", "bottom_left")
        ]

        draw.line(gt_points + [gt_points[0]], fill=(0, 235, 80),
                  width=3, joint="curve")
        for i, (x, y) in enumerate(gt_points):
            draw.ellipse((x-3, y-3, x+3, y+3), fill=(0, 235, 80))

        draw.line(det_points + [det_points[0]], fill=(255, 45, 45),
                  width=3, joint="curve")
        for label, (x, y) in zip(("TL", "TR", "BR", "BL"), det_points):
            draw.ellipse((x-5, y-5, x+5, y+5), fill=(255, 45, 45))
            draw.text((x+6, y+4), label, fill=(255, 45, 45))

        iou = float(row["initial_ground_truth_iou"])
        title = f"{doc_id} | IoU {iou:.4f} | rotation {gt['rotation_deg']:.3f} deg"
        draw.rectangle((0, 0, dst_w, 24), fill=(20, 24, 30))
        draw.text((6, 6), title, fill=(255, 255, 255))

        out_image = overlay_dir / f"{doc_id}_overlay.png"
        image.save(out_image)

        refinement = row.get("refinement") or {}
        side_reports = refinement.get("side_reports") or []
        side_text = []
        for side in side_reports:
            side_text.append(
                f"side{side.get('side_index')}: "
                f"support={side.get('support_point_count')}, "
                f"coverage={side.get('longitudinal_coverage')}, "
                f"rms={side.get('robust_rms_px')}, "
                f"inlier={side.get('robust_inlier_ratio_3px')}, "
                f"accepted={side.get('confidence_accepted')}"
            )
        csv_rows.append({
            "document_id": doc_id,
            "iou": iou,
            "rotation_deg": gt["rotation_deg"],
            "line_fit_rms_px": row.get("initial_line_fit", {}).get("rms_error"),
            "line_fit_quality": row.get("initial_line_fit", {}).get("quality_score"),
            "status": row.get("status"),
            "corners": json.dumps(initial),
            "side_diagnostics": " | ".join(side_text),
            "overlay": str(out_image),
        })

        thumb = image.copy()
        thumb.thumbnail((240, 340))
        thumbs.append((doc_id, thumb, iou))

    csv_path = output_dir / "outlier_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    cols, cell_w, cell_h = 4, 270, 385
    sheet = Image.new(
        "RGB",
        (cols * cell_w, ((len(thumbs) + cols - 1) // cols) * cell_h),
        (235, 238, 242),
    )
    sd = ImageDraw.Draw(sheet)
    for i, (name, thumb, iou) in enumerate(thumbs):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        sheet.paste(thumb, (x + (cell_w-thumb.width)//2, y + 30))
        sd.text((x + 8, y + 8), f"{name} | IoU {iou:.3f}", fill=(20, 25, 30))

    contact_path = output_dir / "contact_sheet.jpg"
    sheet.save(contact_path, quality=92)

    print(f"Visualized: {len(thumbs)} documents")
    print(f"Contact sheet: {contact_path}")
    print(f"CSV: {csv_path}")
    print(f"Individual overlays: {overlay_dir}")


if __name__ == "__main__":
    main()
