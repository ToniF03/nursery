#!/usr/bin/env python3
"""
Audit Nursery synthetic scanner detections against the actual rotated page boundary.

Run from the Nursery repository root:
  python tool/audit_synthetic_scanner_geometry.py \
    --dataset ml/ocr/dataset/real_world_synthetic_v2 \
    --split validation

Requires: Pillow
Outputs: <dataset>/scanner_geometry_audit/
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def rotate_point(x: float, y: float, width: int, height: int, angle_deg: float):
    cx, cy = width / 2.0, height / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    # Same convention as the dataset generator's transform_bbox_rotation().
    return (cx + c * dx + s * dy, cy - s * dx + c * dy)


def clip_polygon(poly, width, height):
    """Sutherland-Hodgman clipping against the visible image rectangle."""
    boundaries = [
        (lambda p: p[0] >= 0, lambda a, b: intersect_x(a, b, 0)),
        (lambda p: p[0] <= width - 1, lambda a, b: intersect_x(a, b, width - 1)),
        (lambda p: p[1] >= 0, lambda a, b: intersect_y(a, b, 0)),
        (lambda p: p[1] <= height - 1, lambda a, b: intersect_y(a, b, height - 1)),
    ]
    output = list(poly)
    for inside, intersection in boundaries:
        source, output = output, []
        if not source:
            break
        prev = source[-1]
        prev_in = inside(prev)
        for cur in source:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    output.append(intersection(prev, cur))
                output.append(cur)
            elif prev_in:
                output.append(intersection(prev, cur))
            prev, prev_in = cur, cur_in
    return output


def intersect_x(a, b, x):
    t = 0.0 if b[0] == a[0] else (x - a[0]) / (b[0] - a[0])
    return (x, a[1] + t * (b[1] - a[1]))


def intersect_y(a, b, y):
    t = 0.0 if b[1] == a[1] else (y - a[1]) / (b[1] - a[1])
    return (a[0] + t * (b[0] - a[0]), y)


def polygon_mask(size, points):
    mask = Image.new("1", size, 0)
    if len(points) >= 3:
        ImageDraw.Draw(mask).polygon(points, fill=1)
    return mask


def mask_iou(size, a, b):
    ma, mb = polygon_mask(size, a), polygon_mask(size, b)
    pa, pb = ma.load(), mb.load()
    inter = union = 0
    for y in range(size[1]):
        for x in range(size[0]):
            va, vb = bool(pa[x, y]), bool(pb[x, y])
            inter += va and vb
            union += va or vb
    return inter / union if union else 0.0


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("ml/ocr/dataset/real_world_synthetic_v2"))
    ap.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    ap.add_argument("--results", type=Path, default=None,
                    help="Scanner JSONL; defaults to DATASET/scanner_results/scanner_SPLIT.jsonl")
    args = ap.parse_args()

    dataset = args.dataset
    docs_path = dataset / f"documents_{args.split}.jsonl"
    results_path = args.results or dataset / "scanner_results" / f"scanner_{args.split}.jsonl"
    docs = {d["document_id"]: d for d in load_jsonl(docs_path)}
    results = load_jsonl(results_path)
    out_dir = dataset / "scanner_geometry_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, thumbs = [], []
    for result in results:
        doc_id = result["document_id"]
        doc = docs.get(doc_id)
        if doc is None:
            print(f"SKIP {doc_id}: missing document metadata")
            continue

        image_path = dataset / doc["image"]
        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        angle = float((doc.get("transform") or {}).get("rotation_deg", 0.0))

        # The original page rectangle is rotated exactly as in degrade(), then
        # clipped to the visible image. This is the actual visible page boundary.
        original = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
        rotated = [rotate_point(x, y, w, h, angle) for x, y in original]
        visible_gt = clip_polygon(rotated, w, h)

        detected = result.get("detected_corners")
        det_points = [(float(p[0]), float(p[1])) for p in detected] if detected else []
        iou = mask_iou((w, h), visible_gt, det_points) if len(det_points) >= 3 else None

        # Overlay at original resolution.
        draw = ImageDraw.Draw(image)
        gt_int = [(round(x), round(y)) for x, y in visible_gt]
        if len(gt_int) >= 2:
            draw.line(gt_int + [gt_int[0]], fill=(0, 220, 70), width=7, joint="curve")
            for x, y in gt_int:
                draw.ellipse((x-8, y-8, x+8, y+8), fill=(0, 220, 70))
        if len(det_points) >= 2:
            det_int = [(round(x), round(y)) for x, y in det_points]
            draw.line(det_int + [det_int[0]], fill=(255, 40, 40), width=5, joint="curve")
            for x, y in det_int:
                draw.ellipse((x-6, y-6, x+6, y+6), fill=(255, 40, 40))

        label = f"{doc_id} | rot={angle:.3f} deg | detected={bool(detected)}"
        if iou is not None:
            label += f" | visible-page IoU={iou:.4f}"
        draw.rectangle((0, 0, w, 42), fill=(20, 25, 30))
        draw.text((12, 12), label, fill="white")
        output_image = out_dir / f"{doc_id}_geometry.png"
        image.save(output_image)

        rows.append({
            "document_id": doc_id,
            "document_type": doc["document_type"],
            "degradation_profile": doc["degradation_profile"],
            "rotation_deg": angle,
            "detected": bool(detected),
            "visible_ground_truth_polygon": [[round(x, 3), round(y, 3)] for x, y in visible_gt],
            "detected_corners": detected,
            "visible_page_iou": iou,
            "overlay": str(output_image),
        })

        thumb = image.copy()
        thumb.thumbnail((255, 360))
        thumbs.append((doc_id, thumb))

    metrics_path = out_dir / f"geometry_{args.split}.jsonl"
    metrics_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    cols = 4
    cell_w, cell_h = 275, 395
    sheet = Image.new("RGB", (cols * cell_w, math.ceil(len(thumbs) / cols) * cell_h), (238, 241, 244))
    sd = ImageDraw.Draw(sheet)
    for i, (name, thumb) in enumerate(thumbs):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        sheet.paste(thumb, (x + (cell_w-thumb.width)//2, y + 24))
        sd.text((x + 8, y + 6), name, fill=(20, 25, 30))
    contact = out_dir / f"contact_sheet_{args.split}.jpg"
    sheet.save(contact, quality=92)

    valid = [r["visible_page_iou"] for r in rows if r["visible_page_iou"] is not None]
    summary = {
        "split": args.split,
        "documents": len(rows),
        "detected": sum(r["detected"] for r in rows),
        "mean_visible_page_iou": sum(valid) / len(valid) if valid else None,
        "median_visible_page_iou": sorted(valid)[len(valid)//2] if valid else None,
        "note": "IoU compares detector quadrilaterals with the rotated page rectangle clipped to the visible image. Corner error is not reported because clipping can produce polygons with more than four vertices.",
        "metrics_file": str(metrics_path),
        "contact_sheet": str(contact),
    }
    summary_path = out_dir / f"summary_{args.split}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
