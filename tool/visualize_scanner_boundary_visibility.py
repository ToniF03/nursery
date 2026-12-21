#!/usr/bin/env python3
"""Inspect whether document boundaries are visible in source grayscale images.

Reads source document images referenced by geometry_test_ground_truth.jsonl,
resizes them to the Sobel diagnostic dimensions, and overlays GT and initial
detection polygons. This is diagnostic only; it does not modify scanner code.

Run from Nursery repository root:
  python tool/visualize_scanner_boundary_visibility.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


DOC_IDS = ("nursing_0002", "vitals_0017", "medication_0027")


def point_xy(p):
    if isinstance(p, dict):
        return float(p["x"]), float(p["y"])
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return float(p[0]), float(p[1])
    raise ValueError(f"Unsupported point: {p!r}")


def polygon_points(value):
    if isinstance(value, dict):
        for key in ("points", "corners", "polygon", "vertices",
                    "visible_ground_truth_polygon"):
            if key in value:
                return polygon_points(value[key])
        for keys in (("topLeft", "topRight", "bottomRight", "bottomLeft"),
                     ("top_left", "top_right", "bottom_right", "bottom_left")):
            if all(k in value for k in keys):
                return [point_xy(value[k]) for k in keys]
    if isinstance(value, list):
        return [point_xy(p) for p in value]
    raise ValueError(f"Unsupported polygon: {value!r}")


def load_jsonl(path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            key = row.get("document_id", row.get("id", row.get("sample_id")))
            if key is not None:
                out[str(key)] = row
    return out


def load_report(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get(
        "documents", data.get("results", []))
    if isinstance(rows, dict):
        return {str(k): v for k, v in rows.items()}
    result = {}
    for row in rows:
        key = row.get("document_id", row.get("id", row.get("sample_id")))
        if key is not None:
            result[str(key)] = row
    return result


def gt_polygon(row):
    return polygon_points(row["visible_ground_truth_polygon"])


def detection_polygon(row):
    return polygon_points(row["initial_corners"])


def scaled_polygon(poly, sx, sy):
    return [(x * sx, y * sy) for x, y in poly]


def draw_poly(ax, poly, color, label, width=2):
    pts = np.asarray(poly, dtype=float)
    pts = np.vstack([pts, pts[0]])
    ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=width,
            label=label, zorder=5)
    ax.scatter(pts[:-1, 0], pts[:-1, 1], color=color, s=18,
               edgecolors="white", linewidths=0.4, zorder=6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path,
        default=Path("ml/ocr/dataset/real_world_synthetic_v2"),
        help="Dataset root containing images/ and scanner diagnostics.")
    parser.add_argument("--sobel-dir", type=Path,
        default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test"))
    parser.add_argument("--report", type=Path,
        default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"))
    parser.add_argument("--ground-truth", type=Path,
        default=Path("ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--documents", nargs="*", default=list(DOC_IDS))
    args = parser.parse_args()

    out_dir = args.output_dir or (args.sobel_dir / "boundary_visibility_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_map = load_jsonl(args.ground_truth)
    report_map = load_report(args.report)

    contact, contact_axes = plt.subplots(
        len(args.documents), 3,
        figsize=(17, 5.2 * len(args.documents)), squeeze=False)

    for idx, doc_id in enumerate(args.documents):
        if doc_id not in gt_map or doc_id not in report_map:
            raise SystemExit(f"Missing GT/report record for {doc_id}")

        gt_row = gt_map[doc_id]
        relative_image = Path(gt_row["image"])
        source_path = args.dataset_dir / relative_image
        if not source_path.exists():
            # Some manifests store a path rooted one directory higher.
            alternate = args.dataset_dir.parent / relative_image
            if alternate.exists():
                source_path = alternate
            else:
                raise SystemExit(
                    f"Source image not found: {source_path}\n"
                    f"Also checked: {alternate}")

        sobel_path = args.sobel_dir / doc_id / "sobel_magnitude.png"
        if not sobel_path.exists():
            raise SystemExit(f"Missing Sobel image: {sobel_path}")

        source = Image.open(source_path).convert("RGB")
        sobel = Image.open(sobel_path).convert("L")
        target_size = sobel.size
        source_resized = source.resize(target_size, Image.Resampling.LANCZOS)
        gray = ImageOps.grayscale(source_resized)
        gray_array = np.asarray(gray, dtype=np.uint8)
        sobel_array = np.asarray(sobel, dtype=np.uint8)

        sx = target_size[0] / float(gt_row["image_width"] - 1)
        sy = target_size[1] / float(gt_row["image_height"] - 1)
        gt = scaled_polygon(gt_polygon(gt_row), sx, sy)
        det = detection_polygon(report_map[doc_id])

        # Report corners are already in the diagnostic/Sobel image coordinate space.
        panels = [
            ("Source image + boundaries", np.asarray(source_resized), "rgb"),
            ("Grayscale + boundaries", gray_array, "gray"),
            ("Sobel magnitude + boundaries", sobel_array, "sobel"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(19, 7))
        for ax, (title, pixels, kind) in zip(axes, panels):
            if kind == "rgb":
                ax.imshow(pixels, origin="upper")
            elif kind == "gray":
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, origin="upper")
            else:
                vmax = max(80, float(np.percentile(pixels, 99.5)))
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=vmax, origin="upper")
            ax.set_title(f"{doc_id} — {title}", fontsize=10)
            ax.set_aspect("equal")
            ax.set_xlim(0, target_size[0] - 1)
            ax.set_ylim(target_size[1] - 1, 0)
            draw_poly(ax, gt, "#00e676", "ground truth")
            draw_poly(ax, det, "#ff5252", "initial detection")
            ax.legend(loc="lower right", fontsize=8)
            ax.set_xlabel("x (px)")
            ax.set_ylabel("y (px)")

        fig.suptitle(
            f"{doc_id} | source: {relative_image.as_posix()} | "
            f"resized to {target_size[0]}×{target_size[1]}")
        fig.tight_layout()
        output = out_dir / f"{doc_id}_boundary_visibility.png"
        fig.savefig(output, dpi=170)
        plt.close(fig)
        print(f"Saved: {output}")

        # Contact sheet: same three panels at compact size.
        for col, (title, pixels, kind) in enumerate(panels):
            ax = contact_axes[idx, col]
            if kind == "rgb":
                ax.imshow(pixels, origin="upper")
            elif kind == "gray":
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, origin="upper")
            else:
                vmax = max(80, float(np.percentile(pixels, 99.5)))
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=vmax, origin="upper")
            ax.set_title(f"{doc_id} — {title}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(0, target_size[0] - 1)
            ax.set_ylim(target_size[1] - 1, 0)
            draw_poly(ax, gt, "#00e676", "GT")
            draw_poly(ax, det, "#ff5252", "Detection")
            ax.legend(loc="lower right", fontsize=6)
            ax.set_xticks([])
            ax.set_yticks([])

    contact.tight_layout()
    contact_path = out_dir / "boundary_visibility_contact_sheet.png"
    contact.savefig(contact_path, dpi=150)
    plt.close(contact)
    print(f"Saved: {contact_path}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
