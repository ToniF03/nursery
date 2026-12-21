#!/usr/bin/env python3
"""
Create rotated visible-page ground-truth polygons for Nursery Synthetic
Document Benchmark V2.

Run from the Nursery repository root:
  python tool/create_scanner_ground_truth.py

Output:
  ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/
    geometry_test_ground_truth.jsonl

This script does not run the scanner and does not modify dataset images.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DATASET = Path("ml/ocr/dataset/real_world_synthetic_v2")
SPLIT = "test"
OUTPUT_DIR = DATASET / "scanner_geometry_audit"


def rotate_point(x: float, y: float, width: int, height: int,
                 angle_deg: float) -> tuple[float, float]:
    cx, cy = width / 2.0, height / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    return (cx + c * dx + s * dy, cy - s * dx + c * dy)


def intersect_x(a, b, x):
    dx = b[0] - a[0]
    t = 0.0 if abs(dx) < 1e-12 else (x - a[0]) / dx
    return (x, a[1] + t * (b[1] - a[1]))


def intersect_y(a, b, y):
    dy = b[1] - a[1]
    t = 0.0 if abs(dy) < 1e-12 else (y - a[1]) / dy
    return (a[0] + t * (b[0] - a[0]), y)


def clip_polygon(poly, width, height):
    """Sutherland-Hodgman clipping against [0,w-1] x [0,h-1]."""
    boundaries = [
        (lambda p: p[0] >= 0.0, lambda a, b: intersect_x(a, b, 0.0)),
        (lambda p: p[0] <= width - 1.0,
         lambda a, b: intersect_x(a, b, width - 1.0)),
        (lambda p: p[1] >= 0.0, lambda a, b: intersect_y(a, b, 0.0)),
        (lambda p: p[1] <= height - 1.0,
         lambda a, b: intersect_y(a, b, height - 1.0)),
    ]
    output = list(poly)
    for inside, intersection in boundaries:
        source, output = output, []
        if not source:
            break
        previous = source[-1]
        previous_inside = inside(previous)
        for current in source:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(intersection(previous, current))
                output.append(current)
            elif previous_inside:
                output.append(intersection(previous, current))
            previous, previous_inside = current, current_inside
    return output


def main():
    manifest = DATASET / f"documents_{SPLIT}.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest}")

    docs = [json.loads(line) for line in manifest.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"geometry_{SPLIT}_ground_truth.jsonl"

    rows = []
    for doc in docs:
        width = int(doc["width"])
        height = int(doc["height"])
        angle = float((doc.get("transform") or {}).get("rotation_deg", 0.0))

        # Original page boundary, using the generator's pixel-coordinate
        # convention (last valid pixel is width-1 / height-1).
        original = [
            (0.0, 0.0),
            (width - 1.0, 0.0),
            (width - 1.0, height - 1.0),
            (0.0, height - 1.0),
        ]
        rotated = [
            rotate_point(x, y, width, height, angle)
            for x, y in original
        ]
        visible = clip_polygon(rotated, width, height)

        if len(visible) < 3:
            raise ValueError(
                f"{doc['document_id']}: clipped page polygon has "
                f"only {len(visible)} vertices"
            )

        rows.append({
            "document_id": doc["document_id"],
            "image": doc["image"],
            "image_width": width,
            "image_height": height,
            "rotation_deg": angle,
            "visible_ground_truth_polygon": [
                [round(x, 6), round(y, 6)] for x, y in visible
            ],
            "ground_truth_source": (
                "reconstructed from generator page rectangle and "
                "transform_bbox_rotation convention"
            ),
        })

    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"Split: {SPLIT}")
    print(f"Documents: {len(rows)}")
    print(f"Output: {output}")
    print("Ground-truth polygons generated successfully.")


if __name__ == "__main__":
    main()
