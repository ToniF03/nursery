#!/usr/bin/env python3
"""
Extended gradient-support audit for Nursery scanner diagnostics.

Reads the extracted Sobel PNGs directly (not a ZIP), samples the strongest
gradient within +/- radius pixels along each polygon edge, and writes:
  - gradient_support_radius30.csv: per-edge summary
  - gradient_peak_offsets_radius30.csv: per-sample peak offsets
  - gradient_peak_offsets_radius30.png: distribution plots

Run from the Nursery repository root:
  python tool/audit_scanner_gradient_support_v2.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


DOC_IDS = ("nursing_0002", "vitals_0017", "medication_0027")


def point_xy(p: Any) -> tuple[float, float]:
    if isinstance(p, dict):
        if "x" in p and "y" in p:
            return float(p["x"]), float(p["y"])
        if "X" in p and "Y" in p:
            return float(p["X"]), float(p["Y"])
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return float(p[0]), float(p[1])
    raise ValueError(f"Unsupported point format: {p!r}")


def polygon_points(value: Any) -> list[tuple[float, float]]:
    if isinstance(value, dict):
        for key in ("points", "corners", "polygon", "vertices"):
            if key in value:
                return polygon_points(value[key])
        # Common named corner representation.
        keys = ("topLeft", "topRight", "bottomRight", "bottomLeft")
        if all(k in value for k in keys):
            return [point_xy(value[k]) for k in keys]
        snake_keys = ("top_left", "top_right", "bottom_right", "bottom_left")
        if all(k in value for k in snake_keys):
            return [point_xy(value[k]) for k in snake_keys]
    if isinstance(value, list):
        return [point_xy(p) for p in value]
    raise ValueError(f"Unsupported polygon format: {value!r}")


def extract_gt(record: dict[str, Any]) -> list[tuple[float, float]]:
    for key in ("corners", "points", "polygon", "vertices", "ground_truth",
                "visible_ground_truth_polygon"):
        if key in record:
            try:
                return polygon_points(record[key])
            except (TypeError, ValueError):
                pass
    # Ground-truth JSONL variants may nest geometry.
    for key in ("geometry", "document", "annotation"):
        if isinstance(record.get(key), dict):
            try:
                return polygon_points(record[key])
            except (TypeError, ValueError):
                pass
    raise ValueError(f"Could not locate polygon in GT record keys: {list(record)}")


def extract_detection(doc: dict[str, Any]) -> list[tuple[float, float]]:
    for key in ("initial_corners", "initialCorners", "corners", "initial_detection"):
        if key in doc:
            try:
                return polygon_points(doc[key])
            except (TypeError, ValueError):
                pass
    # Reports sometimes store the polygon as a nested object.
    for key in ("initial", "detection", "initial_result"):
        if isinstance(doc.get(key), dict):
            try:
                return polygon_points(doc[key])
            except (TypeError, ValueError):
                pass
    raise ValueError(f"Could not locate initial detection in report keys: {list(doc)}")


def load_gt(path: Path) -> dict[str, list[tuple[float, float]]]:
    result = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row.get("document_id", row.get("id", row.get("sample_id")))
            if doc_id:
                result[str(doc_id)] = extract_gt(row)
    return result


def load_report(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("documents", data.get("results", []))
    if isinstance(rows, dict):
        return {str(k): v for k, v in rows.items()}
    out = {}
    for row in rows:
        doc_id = row.get("document_id", row.get("id", row.get("sample_id")))
        if doc_id:
            out[str(doc_id)] = row
    return out


def sample_edge(mag: np.ndarray, a: tuple[float, float], b: tuple[float, float],
                radius: int, samples: int = 160) -> list[dict[str, float]]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return []
    # Unit normal. Sign is local to the ordered polygon, so retain it per side.
    nx, ny = -dy / length, dx / length
    h, w = mag.shape
    offsets = np.arange(-radius, radius + 1, dtype=int)
    rows = []
    for i, t in enumerate(np.linspace(0.02, 0.98, samples)):
        x, y = a[0] + t * dx, a[1] + t * dy
        xs = np.rint(x + offsets * nx).astype(int)
        ys = np.rint(y + offsets * ny).astype(int)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(valid):
            continue
        vals = mag[ys[valid], xs[valid]].astype(float)
        valid_offsets = offsets[valid]
        best = int(np.argmax(vals))
        rows.append({
            "sample_index": i,
            "t": float(t),
            "peak_gradient": float(vals[best]),
            "peak_offset_px": float(valid_offsets[best]),
            "gradient_on_line": float(mag[
                min(max(int(round(y)), 0), h - 1),
                min(max(int(round(x)), 0), w - 1)
            ]),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sobel-dir", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test"))
    ap.add_argument("--report", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement_v7_2_test/gradient_refinement_report.json"))
    ap.add_argument("--ground-truth", type=Path, default=Path(
        "ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_test_ground_truth.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--radius", type=int, default=30)
    ap.add_argument("--documents", nargs="*", default=list(DOC_IDS))
    args = ap.parse_args()

    out_dir = args.output_dir or args.sobel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_map = load_gt(args.ground_truth)
    report_map = load_report(args.report)

    summary_rows, sample_rows = [], []
    for doc_id in args.documents:
        if doc_id not in gt_map or doc_id not in report_map:
            raise SystemExit(f"Missing GT/report entry for {doc_id}")
        image_path = args.sobel_dir / doc_id / "sobel_magnitude.png"
        if not image_path.exists():
            raise SystemExit(f"Missing Sobel image: {image_path}")
        mag = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        gt = gt_map[doc_id]
        det = extract_detection(report_map[doc_id])

        for boundary, points in (("ground_truth", gt), ("initial_detection", det)):
            for side_idx, a in enumerate(points):
                b = points[(side_idx + 1) % len(points)]
                samples = sample_edge(mag, a, b, args.radius)
                if not samples:
                    continue
                peaks = np.array([r["peak_gradient"] for r in samples])
                offsets = np.array([r["peak_offset_px"] for r in samples])
                on_line = np.array([r["gradient_on_line"] for r in samples])
                summary_rows.append({
                    "document_id": doc_id, "boundary": boundary, "side_index": side_idx,
                    "radius_px": args.radius, "edge_length_px": math.dist(a, b),
                    "median_peak_gradient": float(np.median(peaks)),
                    "p90_peak_gradient": float(np.percentile(peaks, 90)),
                    "strong_sample_ratio_80": float(np.mean(peaks >= 80)),
                    "strong_sample_ratio_120": float(np.mean(peaks >= 120)),
                    "median_abs_peak_offset_px": float(np.median(np.abs(offsets))),
                    "median_peak_offset_px": float(np.median(offsets)),
                    "median_gradient_on_line": float(np.median(on_line)),
                    "valid_samples": len(samples),
                })
                for row in samples:
                    sample_rows.append({
                        "document_id": doc_id, "boundary": boundary,
                        "side_index": side_idx, **row
                    })

    summary_path = out_dir / f"gradient_support_radius{args.radius}.csv"
    samples_path = out_dir / f"gradient_peak_offsets_radius{args.radius}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    with samples_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0]))
        writer.writeheader(); writer.writerows(sample_rows)

    # Plot signed offset distributions per document and boundary, split by side.
    fig, axes = plt.subplots(len(args.documents), 2, figsize=(13, 3.8 * len(args.documents)),
                             squeeze=False)
    for r, doc_id in enumerate(args.documents):
        for c, boundary in enumerate(("ground_truth", "initial_detection")):
            ax = axes[r][c]
            subset = [x for x in sample_rows
                      if x["document_id"] == doc_id and x["boundary"] == boundary]
            for side in sorted({x["side_index"] for x in subset}):
                vals = [x["peak_offset_px"] for x in subset if x["side_index"] == side]
                ax.hist(vals, bins=np.arange(-args.radius - 0.5, args.radius + 1.5, 1),
                        histtype="step", linewidth=1.4, label=f"side {side}")
            ax.axvline(0, linewidth=1, linestyle="--")
            ax.set_title(f"{doc_id} — {boundary.replace('_', ' ')}")
            ax.set_xlabel("Signed offset of strongest gradient (px)")
            ax.set_ylabel("Sample count")
            ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.2)
    fig.tight_layout()
    plot_path = out_dir / f"gradient_peak_offsets_radius{args.radius}.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    print(f"Saved: {summary_path}")
    print(f"Saved: {samples_path}")
    print(f"Saved: {plot_path}")
    print(f"Radius: +/- {args.radius}px; documents: {', '.join(args.documents)}")


if __name__ == "__main__":
    main()
