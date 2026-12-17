from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import (
    BLANK_ID, CHARACTERS, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text,
)
from ml.ocr.data_loader import GUARD_PADDING_PIXELS
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.scripts.real_world.medication.renderer import MedicationRenderer


ROOT = Path(__file__).resolve().parents[3]
FONT_DIR = ROOT / "ml" / "ocr" / "dataset" / "fonts"
ANNOTATIONS = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "annotations" / "medication_v2.jsonl"
TEST_LINES = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "annotations" / "medication_v2_lines" / "test.jsonl"
CHECKPOINT = ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_3" / "final_training" / "best_model.pt"
OUTPUT = ROOT / "ml" / "ocr" / "results" / "v3_3_3" / "full_document_weight_ablation"

CANVAS_HEIGHT = 64
TARGET_HEIGHT = 32
BATCH_SIZE = 16
PAD_X = 5
PAD_Y = 4

# The same four font/weight variants tested in the fixed-line experiment.
VARIANTS = [
    ("Quicksand-VariableFont_wght.ttf", 300, "Quicksand 300"),
    ("Quicksand-VariableFont_wght.ttf", 400, "Quicksand 400"),
    ("Quicksand-VariableFont_wght.ttf", 500, "Quicksand 500"),
    ("OpenSans-VariableFont_wdth,wght.ttf", 400, "Open Sans 400"),
]


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def word_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def load_docs() -> list[dict[str, Any]]:
    if not ANNOTATIONS.is_file():
        raise FileNotFoundError(ANNOTATIONS)
    if not TEST_LINES.is_file():
        raise FileNotFoundError(TEST_LINES)
    test_ids = set()
    with TEST_LINES.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_ids.add(str(json.loads(line)["document_id"]))

    docs = []
    with ANNOTATIONS.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_data") and str(row.get("document_id")) in test_ids:
                docs.append(row)
    if not docs:
        raise RuntimeError("No source_data documents matched medication_v2_lines/test.jsonl")
    return docs


def font_axes(path: Path) -> list[dict]:
    font = TTFont(path, lazy=True)
    try:
        if "fvar" not in font:
            raise RuntimeError(f"{path.name} is not a variable font.")
        return [
            {"tag": axis.axisTag, "min": float(axis.minValue),
             "default": float(axis.defaultValue), "max": float(axis.maxValue)}
            for axis in font["fvar"].axes
        ]
    finally:
        font.close()


def make_weighted_truetype(original_truetype, font_path: Path, weight: int):
    axes = font_axes(font_path)
    wght = next((a for a in axes if a["tag"] == "wght"), None)
    if wght is None or not wght["min"] <= weight <= wght["max"]:
        raise ValueError(f"Weight {weight} is unsupported by {font_path.name}")
    defaults = [a["default"] for a in axes]

    def wrapped(font, size, *args, **kwargs):
        loaded = original_truetype(font, size, *args, **kwargs)
        try:
            if Path(str(font)).resolve() == font_path.resolve():
                values = list(defaults)
                for i, axis in enumerate(axes):
                    if axis["tag"] == "wght":
                        values[i] = float(weight)
                loaded.set_variation_by_axes(values)
        except (TypeError, OSError):
            pass
        return loaded
    return wrapped


def iter_lines(annotation: dict):
    for block in annotation.get("blocks", []):
        for line in block.get("lines", []):
            text = normalize_ocr_text(line.get("text", ""))
            if text.strip():
                yield block, line, text


def crop_line(page: Image.Image, bbox: list[float]) -> Image.Image:
    w, h = page.size
    x1, y1, x2, y2 = bbox
    left = max(0, int(x1 * w) - PAD_X)
    top = max(0, int(y1 * h) - PAD_Y)
    right = min(w, int(x2 * w + 0.999999) + PAD_X)
    bottom = min(h, int(y2 * h + 0.999999) + PAD_Y)
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop box {(left, top, right, bottom)}")
    return page.crop((left, top, right, bottom)).convert("L")


def make_h32(crop: Image.Image) -> tuple[torch.Tensor, int]:
    width, height = crop.size
    new_width = max(1, round(width * TARGET_HEIGHT / height))
    resized = crop.resize((new_width, TARGET_HEIGHT), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (new_width, CANVAS_HEIGHT), 255)
    canvas.paste(resized, (0, (CANVAS_HEIGHT - TARGET_HEIGHT) // 2))
    arr = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).unsqueeze(0), new_width


def load_model(device: torch.device):
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError("Checkpoint missing model_state_dict")
    saved_chars = ckpt.get("characters")
    if saved_chars is not None and list(saved_chars) != CHARACTERS:
        raise ValueError("Checkpoint charset order differs from current charset")
    saved_classes = ckpt.get("num_classes")
    if saved_classes is not None and int(saved_classes) != NUM_CLASSES:
        raise ValueError("Checkpoint class count differs from current charset")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def decode(log_probs: torch.Tensor, widths: torch.Tensor) -> list[str]:
    ids = log_probs.argmax(dim=2)
    decoded = []
    for b in range(ids.size(1)):
        prev = None
        chars = []
        steps = int((widths[b] // 4).item())
        for token in ids[:steps, b].tolist():
            if token != prev and token != BLANK_ID:
                chars.append(ID_TO_CHAR[token])
            prev = token
        decoded.append(normalize_ocr_text("".join(chars)))
    return decoded


def metric(rows: list[dict]) -> dict:
    char_err = sum(r["char_errors"] for r in rows)
    ref_chars = sum(len(r["reference"]) for r in rows)
    word_err = sum(r["word_errors"] for r in rows)
    ref_words = sum(len(r["reference"].split()) for r in rows)
    return {
        "samples": len(rows),
        "cer": char_err / ref_chars if ref_chars else 0.0,
        "wer": word_err / ref_words if ref_words else 0.0,
        "exact_matches": sum(r["exact"] for r in rows),
        "exact_match_rate": sum(r["exact"] for r in rows) / len(rows) if rows else 0.0,
        "character_errors": char_err,
        "reference_characters": ref_chars,
        "word_errors": word_err,
        "reference_words": ref_words,
    }


@torch.inference_mode()
def evaluate_samples(model, device, samples):
    rows = []
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        max_width = max(x["width"] for x in batch) + GUARD_PADDING_PIXELS
        images = torch.ones((len(batch), 1, CANVAS_HEIGHT, max_width), dtype=torch.float32)
        widths = torch.tensor([x["width"] for x in batch], dtype=torch.long)
        for bi, item in enumerate(batch):
            images[bi, :, :, :item["width"]] = item["tensor"]
        with torch.no_grad():
            log_probs = model(images.to(device), widths=widths.to(device))
        predictions = decode(log_probs.cpu(), widths)
        for item, prediction in zip(batch, predictions):
            reference = item["reference"]
            rows.append({
                "document_id": item["document_id"],
                "variant": item["variant"],
                "role": item["role"],
                "block_type": item["block_type"],
                "reference": reference,
                "prediction": prediction,
                "char_errors": levenshtein(reference, prediction),
                "word_errors": word_distance(reference.split(), prediction.split()),
                "exact": reference == prediction,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Full-document variable-font weight ablation (H32)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    print("=" * 76)
    print("NURSERY OCR - FULL DOCUMENT FONT WEIGHT ABLATION (H32)")
    print("=" * 76)
    docs = load_docs()
    model, ckpt = load_model(device)
    print(f"Documents: {len(docs)} | Variants: {len(VARIANTS)} | Device: {device}")
    print(f"Checkpoint step: {ckpt.get('step', 'unknown')} | Classes: {NUM_CLASSES}")
    print("Variants: Quicksand 300/400/500; Open Sans 400")
    print("Same source documents, renderer/layout logic, H32 preprocessing and checkpoint.")
    print("No text strings are written to output files.")

    all_rows = []
    skipped = []
    original_truetype = ImageFont.truetype

    for vi, (filename, weight, label) in enumerate(VARIANTS, 1):
        font_path = FONT_DIR / filename
        if not font_path.is_file():
            raise FileNotFoundError(font_path)
        patched = make_weighted_truetype(original_truetype, font_path, weight)
        variant_rows = []
        print(f"\n[{vi}/{len(VARIANTS)}] {label}")

        for di, source_row in enumerate(docs, 1):
            source_doc = source_row["source_data"]
            doc_id = str(source_row["document_id"])
            layout = str(source_row["layout"])
            try:
                random.seed(42)
                renderer = MedicationRenderer([font_path])
                # Apply the requested variable-font wght axis to every font instance
                # created by MedicationRenderer, including its font-selection probe.
                with patch.object(ImageFont, "truetype", side_effect=patched):
                    page, annotation = renderer.render(
                        source_doc, image_name=f"{doc_id}_{label.replace(' ', '_')}.png"
                    )

                samples = []
                for block, line, reference in iter_lines(annotation.to_dict()):
                    crop = crop_line(page, line["bbox"])
                    tensor, width = make_h32(crop)
                    samples.append({
                        "tensor": tensor,
                        "width": width,
                        "reference": reference,
                        "document_id": doc_id,
                        "layout": layout,
                        "variant": label,
                        "role": str(line.get("role", "unknown")),
                        "block_type": str(block.get("type", "unknown")),
                    })
                if not samples:
                    raise RuntimeError("Renderer produced no annotated line crops.")
                rows = evaluate_samples(model, device, samples)
                variant_rows.extend(rows)
                m = metric(rows)
                print(f"  doc {di}/{len(docs)} ({layout}): n={m['samples']} "
                      f"CER={m['cer']:.3%} WER={m['wer']:.3%} "
                      f"exact={m['exact_match_rate']:.1%}")
            except Exception as exc:
                skipped.append({
                    "document_index": di,
                    "variant": label,
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                print(f"  doc {di}/{len(docs)}: SKIPPED ({type(exc).__name__}: {exc})")

        all_rows.extend(variant_rows)
        m = metric(variant_rows)
        print(f"  VARIANT TOTAL: n={m['samples']} CER={m['cer']:.3%} "
              f"WER={m['wer']:.3%} exact={m['exact_match_rate']:.1%}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    by_variant = defaultdict(list)
    by_doc_variant = defaultdict(list)
    by_role_variant = defaultdict(list)
    for row in all_rows:
        by_variant[row["variant"]].append(row)
        by_doc_variant[(row["document_id"], row["variant"])].append(row)
        by_role_variant[(row["role"], row["variant"])].append(row)

    payload = {
        "experiment": "full_document_font_weight_ablation_h32",
        "target_height": TARGET_HEIGHT,
        "canvas_height": CANVAS_HEIGHT,
        "documents": len(docs),
        "variants": [{"font_file": f, "weight": w, "label": l} for f, w, l in VARIANTS],
        "checkpoint_step": ckpt.get("step"),
        "results_by_variant": {k: metric(v) for k, v in sorted(by_variant.items())},
        "results_by_document_and_variant": [
            {"document_id": d, "variant": v, **metric(rows)}
            for (d, v), rows in sorted(by_doc_variant.items())
        ],
        "results_by_role_and_variant": [
            {"role": r, "variant": v, **metric(rows)}
            for (r, v), rows in sorted(by_role_variant.items())
        ],
        "skipped": skipped,
        "methodology_note": (
            "Font weight is applied through the variable-font wght axis. "
            "Full-page rendering can change line geometry, wrapping, and crop counts; "
            "therefore this is a document-pipeline comparison, not a pure glyph-only test. "
            "The four source documents are the existing synthetic medication test documents."
        ),
        "privacy": "Reference and prediction strings are not written to output.",
    }
    json_path = OUTPUT / "full_document_weight_ablation.json"
    csv_path = OUTPUT / "full_document_weight_ablation.csv"
    doc_csv_path = OUTPUT / "full_document_weight_ablation_by_document.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["variant", "samples", "cer", "wer", "exact_matches", "exact_match_rate",
                  "character_errors", "reference_characters", "word_errors", "reference_words"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant, m in sorted(payload["results_by_variant"].items()):
            writer.writerow({"variant": variant, **m})

    with doc_csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["document_id", "variant", "samples", "cer", "wer", "exact_matches", "exact_match_rate"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in payload["results_by_document_and_variant"]:
            writer.writerow({k: row[k] for k in fields})

    print("\n" + "=" * 76)
    print("FULL DOCUMENT WEIGHT ABLATION COMPLETE")
    print(f"Evaluated document/variant combinations: {len(by_doc_variant)}")
    print(f"Skipped combinations: {len(skipped)}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"CSV:  {doc_csv_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
