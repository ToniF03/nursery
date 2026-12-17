from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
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
CHECKPOINT = ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_3" / "final_training" / "best_model.pt"
OUTPUT = ROOT / "ml" / "ocr" / "results" / "v3_3_3" / "font_ablation"
CANVAS_HEIGHT = 64
TARGET_HEIGHT = 32
BATCH_SIZE = 16
PAD_X = 5
PAD_Y = 4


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
    docs = []
    with ANNOTATIONS.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_data") and row.get("layout"):
                docs.append(row)
    if not docs:
        raise RuntimeError("No source_data documents found in medication_v2.jsonl")
    # Use the same four held-out document IDs as the medication_v2_lines test split.
    test_ids = set()
    test_jsonl = ROOT / "ml" / "ocr" / "dataset" / "real_world" / "annotations" / "medication_v2_lines" / "test.jsonl"
    if test_jsonl.is_file():
        with test_jsonl.open(encoding="utf-8") as f:
            test_ids = {json.loads(line)["document_id"] for line in f if line.strip()}
    if test_ids:
        docs = [d for d in docs if d["document_id"] in test_ids]
    return docs


def list_fonts() -> list[Path]:
    fonts = sorted(list(FONT_DIR.glob("*.ttf")) + list(FONT_DIR.glob("*.otf")))
    if not fonts:
        raise FileNotFoundError(f"No .ttf/.otf fonts in {FONT_DIR}")
    return fonts


def supports_document(font_path: Path, document: dict) -> bool:
    # Renderer._select_font checks the complete collected text via Pillow.
    from PIL import ImageFont
    renderer = MedicationRenderer([font_path])
    text = renderer._collect_text(document)
    try:
        font = ImageFont.truetype(str(font_path), 20)
        return font.getmask(text).getbbox() is not None
    except Exception:
        return False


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


def main():
    parser = argparse.ArgumentParser(description="Controlled medication renderer font ablation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    print("=" * 72)
    print("NURSERY OCR - CONTROLLED FONT ABLATION (H32)")
    print("=" * 72)
    docs = load_docs()
    fonts = list_fonts()
    model, ckpt = load_model(device)
    print(f"Documents: {len(docs)} | Fonts: {len(fonts)} | Device: {device}")
    print(f"Checkpoint step: {ckpt.get('step', 'unknown')} | Classes: {NUM_CLASSES}")
    print("Only rendering font changes; model/checkpoint/training data remain untouched.")

    results: list[dict] = []
    skipped: list[dict] = []

    for di, source_row in enumerate(docs, 1):
        source_doc = source_row["source_data"]
        doc_id = str(source_row["document_id"])
        layout = str(source_row["layout"])
        print(f"\n[{di}/{len(docs)}] {doc_id} ({layout})")

        for fi, font_path in enumerate(fonts, 1):
            if not supports_document(font_path, source_doc):
                skipped.append({"document_id": doc_id, "font": font_path.name,
                                "reason": "font does not render full document text"})
                continue

            # A single-font renderer forces this exact font. Seed is fixed for reproducibility.
            random.seed(42)
            renderer = MedicationRenderer([font_path])
            image_name = f"{doc_id}_{font_path.stem}.png"
            try:
                page, annotation = renderer.render(source_doc, image_name=image_name)
                samples = []
                for block, line, reference in iter_lines(annotation.to_dict()):
                    crop = crop_line(page, line["bbox"])
                    tensor, width = make_h32(crop)
                    samples.append({
                        "tensor": tensor,
                        "width": width,
                        "reference": reference,
                        "role": str(line.get("role", "unknown")),
                        "block_type": str(block.get("type", "unknown")),
                    })
            except Exception as exc:
                skipped.append({"document_id": doc_id, "font": font_path.name,
                                "reason": f"render/crop error: {type(exc).__name__}: {exc}"})
                continue

            font_rows = []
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
                    font_rows.append({
                        "document_id": doc_id,
                        "layout": layout,
                        "font": font_path.name,
                        "role": item["role"],
                        "block_type": item["block_type"],
                        "reference": reference,
                        "prediction": prediction,
                        "char_errors": levenshtein(reference, prediction),
                        "word_errors": word_distance(reference.split(), prediction.split()),
                        "exact": reference == prediction,
                    })

            results.extend(font_rows)
            m = metric(font_rows)
            print(f"  {fi:02d}/{len(fonts)} {font_path.name}: "
                  f"n={m['samples']} CER={m['cer']:.3%} "
                  f"WER={m['wer']:.3%} exact={m['exact_match_rate']:.1%}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    by_font = defaultdict(list)
    by_doc_font = defaultdict(list)
    by_role_font = defaultdict(list)
    for row in results:
        by_font[row["font"]].append(row)
        by_doc_font[(row["document_id"], row["font"])].append(row)
        by_role_font[(row["role"], row["font"])].append(row)

    summary = {
        "experiment": "controlled_font_ablation_h32",
        "target_height": TARGET_HEIGHT,
        "canvas_height": CANVAS_HEIGHT,
        "documents": len(docs),
        "font_files": [p.name for p in fonts],
        "checkpoint_step": ckpt.get("step"),
        "results_by_font": {
            font: metric(rows) for font, rows in sorted(by_font.items())
        },
        "results_by_document_and_font": [
            {"document_id": doc, "font": font, **metric(rows)}
            for (doc, font), rows in sorted(by_doc_font.items())
        ],
        "results_by_role_and_font": [
            {"role": role, "font": font, **metric(rows)}
            for (role, font), rows in sorted(by_role_font.items())
        ],
        "skipped_combinations": skipped,
        "privacy": "No reference or prediction strings are written to output.",
    }
    json_path = OUTPUT / "font_ablation.json"
    csv_path = OUTPUT / "font_ablation_by_font.csv"
    doc_csv_path = OUTPUT / "font_ablation_by_document.csv"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["font", "samples", "cer", "wer", "exact_matches", "exact_match_rate",
                  "character_errors", "reference_characters", "word_errors", "reference_words"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for font, m in sorted(summary["results_by_font"].items()):
            writer.writerow({"font": font, **m})

    with doc_csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["document_id", "font", "samples", "cer", "wer", "exact_matches", "exact_match_rate"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary["results_by_document_and_font"]:
            writer.writerow({k: row[k] for k in fields})

    print("\n" + "=" * 72)
    print("FONT ABLATION COMPLETE")
    print(f"Evaluated combinations: {len(by_doc_font)}")
    print(f"Skipped combinations: {len(skipped)}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"CSV:  {doc_csv_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
