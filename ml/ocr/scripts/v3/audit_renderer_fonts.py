"""
Renderer audit for the synthetic medication_v2 dataset.

Re-renders each selected source document once per available font and compares
the result pixel-by-pixel with the stored page image. This can recover which
font file was used for an existing document, even though the current
annotation JSONL does not store font_path.

Run from repository root:
    python -m ml.ocr.scripts.real_world.medication.audit_renderer_fonts

Optional:
    --all-documents
    --max-fonts 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont

from ml.ocr.scripts.real_world.medication.renderer import MedicationRenderer


ROOT = Path(__file__).resolve().parents[4]
FONT_DIR = ROOT / "ml" / "ocr" / "dataset" / "fonts"
IMAGE_DIR = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "images" / "medication_v2"
SOURCE_ANNOTATIONS = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "annotations" / "medication_v2.jsonl"
TEST_LINES = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "annotations" / "medication_v2_lines" / "test.jsonl"
OUTPUT_DIR = ROOT / "ml" / "ocr" / "results" / "renderer_audit"


def font_name(path: Path) -> str:
    """Return a human-readable family/style label from font metadata."""
    try:
        font = TTFont(path)
        names = font["name"].names
        values = {}
        for record in names:
            if record.nameID in (1, 2, 4, 6):
                try:
                    value = record.toUnicode()
                except Exception:
                    continue
                values.setdefault(record.nameID, value)
        font.close()
        family = values.get(1, path.stem)
        style = values.get(2, "")
        full_name = values.get(4, "")
        return f"{family} | {style} | {full_name}".strip(" |")
    except Exception:
        return path.stem


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_no}") from exc
    return rows


def get_fonts():
    fonts = sorted(FONT_DIR.glob("*.ttf")) + sorted(FONT_DIR.glob("*.otf"))
    if not fonts:
        raise FileNotFoundError(f"No .ttf/.otf fonts found in {FONT_DIR}")
    return fonts


def compare_images(reference: Image.Image, candidate: Image.Image):
    ref = np.asarray(reference.convert("RGB"), dtype=np.int16)
    pred = np.asarray(candidate.convert("RGB"), dtype=np.int16)
    if ref.shape != pred.shape:
        return {
            "shape_match": False,
            "exact_pixel_match": False,
            "mae": None,
            "changed_pixel_fraction": 1.0,
        }
    diff = np.abs(ref - pred)
    changed = np.any(diff != 0, axis=2)
    return {
        "shape_match": True,
        "exact_pixel_match": bool(np.array_equal(ref, pred)),
        "mae": float(diff.mean()),
        "changed_pixel_fraction": float(changed.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-documents", action="store_true",
                        help="Audit every source document, not only test-split documents.")
    parser.add_argument("--max-fonts", type=int, default=0,
                        help="Optional limit for a quick smoke test; 0 means all fonts.")
    args = parser.parse_args()

    for required in (SOURCE_ANNOTATIONS, IMAGE_DIR, FONT_DIR):
        if not required.exists():
            raise FileNotFoundError(required)

    source_docs = load_jsonl(SOURCE_ANNOTATIONS)
    if args.all_documents or not TEST_LINES.exists():
        target_ids = {row["document_id"] for row in source_docs}
        selection = "all documents"
    else:
        test_rows = load_jsonl(TEST_LINES)
        target_ids = {row["document_id"] for row in test_rows}
        selection = "test split documents"

    docs = [doc for doc in source_docs if doc.get("document_id") in target_ids]
    if not docs:
        raise RuntimeError("No matching source documents found.")

    fonts = get_fonts()
    if args.max_fonts > 0:
        fonts = fonts[:args.max_fonts]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    print("=" * 72)
    print("NURSERY OCR - MEDICATION RENDERER FONT AUDIT")
    print("=" * 72)
    print(f"Selection: {selection}")
    print(f"Documents: {len(docs)}")
    print(f"Fonts tested: {len(fonts)}")
    print("Method: deterministic re-render + pixel comparison")
    print("No dataset images, annotations, or checkpoints will be modified.\n")

    for doc_index, doc in enumerate(docs, 1):
        document_id = doc["document_id"]
        image_name = doc["image"]
        source_path = IMAGE_DIR / image_name
        if not source_path.exists():
            print(f"[WARN] Missing source image: {source_path}")
            continue

        source_data = doc.get("source_data")
        if not isinstance(source_data, dict):
            print(f"[WARN] No source_data for {document_id}; cannot re-render.")
            continue

        with Image.open(source_path) as image:
            reference = image.convert("RGB")

        candidates = []
        for font_path in fonts:
            try:
                renderer = MedicationRenderer([font_path])
                rendered, _ = renderer.render(source_data, image_name=image_name)
                metrics = compare_images(reference, rendered)
                candidates.append({
                    "font_file": font_path.name,
                    "font_metadata": font_name(font_path),
                    **metrics,
                })
            except Exception as exc:
                candidates.append({
                    "font_file": font_path.name,
                    "font_metadata": font_name(font_path),
                    "error": f"{type(exc).__name__}: {exc}",
                })

        valid = [item for item in candidates if item.get("mae") is not None]
        valid.sort(key=lambda item: (
            not item["exact_pixel_match"],
            item["mae"],
            item["changed_pixel_fraction"],
        ))
        best = valid[0] if valid else None

        result = {
            "document_id": document_id,
            "image": image_name,
            "layout": doc.get("layout"),
            "source_dimensions": list(reference.size),
            "best_font_match": best,
            "font_candidates": valid,
            "errors": [item for item in candidates if "error" in item],
        }
        results.append(result)

        if best:
            status = "EXACT" if best["exact_pixel_match"] else "closest"
            print(
                f"[{doc_index:02d}/{len(docs):02d}] {image_name} | "
                f"{doc.get('layout')} | {status}: {best['font_file']} | "
                f"MAE={best['mae']:.6f} | "
                f"changed={best['changed_pixel_fraction']:.6%}"
            )
        else:
            print(f"[{doc_index:02d}/{len(docs):02d}] {image_name} | no valid font match")

    output = {
        "method": "Re-render source_data with each candidate font and compare to stored page image",
        "selection": selection,
        "documents_audited": len(results),
        "fonts_tested": len(fonts),
        "results": results,
    }

    json_path = OUTPUT_DIR / "renderer_font_audit.json"
    csv_path = OUTPUT_DIR / "renderer_font_audit.csv"

    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    import csv
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "document_id", "image", "layout", "font_file", "font_metadata",
            "exact_pixel_match", "mae", "changed_pixel_fraction"
        ])
        writer.writeheader()
        for result in results:
            best = result.get("best_font_match") or {}
            writer.writerow({
                "document_id": result["document_id"],
                "image": result["image"],
                "layout": result.get("layout"),
                "font_file": best.get("font_file"),
                "font_metadata": best.get("font_metadata"),
                "exact_pixel_match": best.get("exact_pixel_match"),
                "mae": best.get("mae"),
                "changed_pixel_fraction": best.get("changed_pixel_fraction"),
            })

    print("\n" + "=" * 72)
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("Audit complete.")


if __name__ == "__main__":
    main()
