from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import BLANK_ID, CHARACTERS, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text
from ml.ocr.data_loader import GUARD_PADDING_PIXELS
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.scripts.real_world.medication.generator import generate_document
from ml.ocr.scripts.real_world.medication.renderer import MedicationRenderer


ROOT = Path(__file__).resolve().parents[4]
FONT_DIR = ROOT / "ml" / "ocr" / "dataset" / "fonts"
CHECKPOINT = ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_3" / "final_training" / "best_model.pt"
OUTPUT = ROOT / "ml" / "ocr" / "results" / "v3_3_3" / "independent_font_benchmark"

PAGE_WIDTH, PAGE_HEIGHT = 1240, 1754
TARGET_HEIGHT, CANVAS_HEIGHT = 32, 64
PAD_X, PAD_Y = 5, 4
BATCH_SIZE = 16
SEED = 20261217
DOCUMENTS_PER_LAYOUT = 5
LAYOUTS = ["classic", "administration", "overview", "structured_medication_plan"]
VARIANTS = [
    ("OpenSans-VariableFont_wdth,wght.ttf", 400, "Open Sans 400"),
    ("Quicksand-VariableFont_wght.ttf", 500, "Quicksand 500"),
]


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def weighted_truetype(original, font_path: Path, weight: int):
    tt = TTFont(font_path, lazy=True)
    try:
        if "fvar" not in tt:
            raise RuntimeError(f"Not a variable font: {font_path.name}")
        axes = [
            {"tag": a.axisTag, "default": float(a.defaultValue),
             "min": float(a.minValue), "max": float(a.maxValue)}
            for a in tt["fvar"].axes
        ]
    finally:
        tt.close()
    axis_index = next((i for i, a in enumerate(axes) if a["tag"] == "wght"), None)
    if axis_index is None or not axes[axis_index]["min"] <= weight <= axes[axis_index]["max"]:
        raise ValueError(f"Unsupported wght={weight} for {font_path.name}")

    def wrapped(font, size, *args, **kwargs):
        loaded = original(font, size, *args, **kwargs)
        try:
            if Path(str(font)).resolve() == font_path.resolve():
                values = [a["default"] for a in axes]
                values[axis_index] = float(weight)
                loaded.set_variation_by_axes(values)
        except (TypeError, OSError):
            pass
        return loaded
    return wrapped


def build_documents():
    random.seed(SEED)
    docs = []
    for layout in LAYOUTS:
        for i in range(DOCUMENTS_PER_LAYOUT):
            doc = generate_document()
            doc["layout"] = layout
            # Keep document IDs stable between font variants, unique from existing corpus.
            doc["document_id"] = f"independent_{SEED}_{layout}_{i:02d}_{uuid4().hex[:8]}"
            docs.append(doc)
    return docs


def crop_line(page: Image.Image, bbox: list[float]) -> Image.Image:
    x1, y1, x2, y2 = bbox
    left = max(0, int(x1 * PAGE_WIDTH) - PAD_X)
    top = max(0, int(y1 * PAGE_HEIGHT) - PAD_Y)
    right = min(PAGE_WIDTH, int(x2 * PAGE_WIDTH + 0.999999) + PAD_X)
    bottom = min(PAGE_HEIGHT, int(y2 * PAGE_HEIGHT + 0.999999) + PAD_Y)
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop box {(left, top, right, bottom)}")
    return page.crop((left, top, right, bottom)).convert("L")


def preprocess(crop: Image.Image):
    width, height = crop.size
    new_width = max(1, round(width * TARGET_HEIGHT / height))
    resized = crop.resize((new_width, TARGET_HEIGHT), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (new_width, CANVAS_HEIGHT), 255)
    canvas.paste(resized, (0, (CANVAS_HEIGHT - TARGET_HEIGHT) // 2))
    arr = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).unsqueeze(0), new_width


def load_model(device):
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    if list(ckpt.get("characters", CHARACTERS)) != CHARACTERS:
        raise ValueError("Checkpoint charset differs from current charset.")
    if int(ckpt.get("num_classes", NUM_CLASSES)) != NUM_CLASSES:
        raise ValueError("Checkpoint class count differs from current charset.")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def decode(log_probs, widths):
    ids = log_probs.argmax(dim=2)
    result = []
    for b in range(ids.size(1)):
        previous = None
        chars = []
        steps = int((widths[b] // 4).item())
        for token in ids[:steps, b].tolist():
            if token != previous and token != BLANK_ID:
                chars.append(ID_TO_CHAR[token])
            previous = token
        result.append(normalize_ocr_text("".join(chars)))
    return result


@torch.inference_mode()
def evaluate(model, device, samples):
    rows = []
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        max_width = max(s["width"] for s in batch) + GUARD_PADDING_PIXELS
        images = torch.ones((len(batch), 1, CANVAS_HEIGHT, max_width), dtype=torch.float32)
        widths = torch.tensor([s["width"] for s in batch], dtype=torch.long)
        for i, sample in enumerate(batch):
            images[i, :, :, :sample["width"]] = sample["tensor"]
        probs = model(images.to(device), widths=widths.to(device))
        predictions = decode(probs.cpu(), widths)
        for sample, prediction in zip(batch, predictions):
            ref = sample["reference"]
            rows.append({
                "document_id": sample["document_id"],
                "layout": sample["layout"],
                "variant": sample["variant"],
                "role": sample["role"],
                "reference": ref,
                "char_errors": edit_distance(ref, prediction),
                "word_errors": word_distance(ref.split(), prediction.split()),
                "exact": ref == prediction,
            })
    return rows


def metrics(rows):
    chars = sum(len(r["reference"]) for r in rows)
    words = sum(len(r["reference"].split()) for r in rows)
    ce = sum(r["char_errors"] for r in rows)
    we = sum(r["word_errors"] for r in rows)
    return {
        "samples": len(rows),
        "cer": ce / chars if chars else 0.0,
        "wer": we / words if words else 0.0,
        "exact_matches": sum(r["exact"] for r in rows),
        "exact_match_rate": sum(r["exact"] for r in rows) / len(rows) if rows else 0.0,
        "character_errors": ce,
        "reference_characters": chars,
        "word_errors": we,
        "reference_words": words,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Independent medication font benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    print("=" * 76)
    print("NURSERY OCR - INDEPENDENT FONT BENCHMARK (H32)")
    print("=" * 76)
    docs = build_documents()
    model, ckpt = load_model(device)
    print(f"New source documents: {len(docs)} ({DOCUMENTS_PER_LAYOUT} per layout)")
    print(f"Rendered variants: {len(VARIANTS)} | Device: {device}")
    print(f"Checkpoint step: {ckpt.get('step', 'unknown')} | Classes: {NUM_CLASSES}")
    print("Variants: Open Sans 400 and Quicksand 500")
    print("No labels or predictions will be written to output files.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    manifest = []

    for di, doc in enumerate(docs, 1):
        print(f"\nDocument {di:02d}/{len(docs)} | {doc['layout']} | {doc['document_id']}")
        # Keep each document's exact source_data fixed across both fonts.
        source_fingerprint = json.dumps(doc, sort_keys=True, ensure_ascii=False)
        import hashlib
        fingerprint = hashlib.sha256(source_fingerprint.encode("utf-8")).hexdigest()
        manifest.append({
            "document_id": doc["document_id"],
            "layout": doc["layout"],
            "source_sha256": fingerprint,
        })

        for filename, weight, label in VARIANTS:
            font_path = FONT_DIR / filename
            if not font_path.is_file():
                raise FileNotFoundError(font_path)
            patched = weighted_truetype(ImageFont.truetype, font_path, weight)
            renderer = MedicationRenderer([font_path])
            with patch.object(ImageFont, "truetype", side_effect=patched):
                page, annotation = renderer.render(
                    doc, image_name=f"{doc['document_id']}_{label.replace(' ', '_')}.png"
                )
            annotation_dict = annotation.to_dict()
            samples = []
            for block in annotation_dict.get("blocks", []):
                for line in block.get("lines", []):
                    reference = normalize_ocr_text(line.get("text", ""))
                    if not reference.strip():
                        continue
                    crop = crop_line(page, line["bbox"])
                    tensor, width = preprocess(crop)
                    samples.append({
                        "tensor": tensor,
                        "width": width,
                        "reference": reference,
                        "document_id": doc["document_id"],
                        "layout": doc["layout"],
                        "variant": label,
                        "role": line.get("role", "unknown"),
                    })
            if not samples:
                raise RuntimeError(f"No line crops generated for {doc['document_id']} / {label}")
            rows = evaluate(model, device, samples)
            all_rows.extend(rows)
            m = metrics(rows)
            print(f"  {label:15} n={m['samples']:3d} CER={m['cer']:.3%} "
                  f"WER={m['wer']:.3%} exact={m['exact_match_rate']:.1%}")

    by_variant = defaultdict(list)
    by_layout_variant = defaultdict(list)
    by_doc_variant = defaultdict(list)
    by_role_variant = defaultdict(list)
    for row in all_rows:
        by_variant[row["variant"]].append(row)
        by_layout_variant[(row["layout"], row["variant"])].append(row)
        by_doc_variant[(row["document_id"], row["layout"], row["variant"])].append(row)
        by_role_variant[(row["role"], row["variant"])].append(row)

    payload = {
        "experiment": "independent_medication_font_benchmark_h32",
        "seed": SEED,
        "documents_per_layout": DOCUMENTS_PER_LAYOUT,
        "layouts": LAYOUTS,
        "target_height": TARGET_HEIGHT,
        "canvas_height": CANVAS_HEIGHT,
        "checkpoint_step": ckpt.get("step"),
        "variants": [{"font_file": f, "weight": w, "label": l} for f, w, l in VARIANTS],
        "source_document_manifest": manifest,
        "results_by_variant": {k: metrics(v) for k, v in sorted(by_variant.items())},
        "results_by_layout_and_variant": [
            {"layout": layout, "variant": variant, **metrics(rows)}
            for (layout, variant), rows in sorted(by_layout_variant.items())
        ],
        "results_by_document_and_variant": [
            {"document_id": doc, "layout": layout, "variant": variant, **metrics(rows)}
            for (doc, layout, variant), rows in sorted(by_doc_variant.items())
        ],
        "results_by_role_and_variant": [
            {"role": role, "variant": variant, **metrics(rows)}
            for (role, variant), rows in sorted(by_role_variant.items())
        ],
        "methodology": (
            "Twenty newly generated source documents, five per layout. Each exact source "
            "document is rendered once with each font variant. H32 preprocessing and the "
            "existing frozen checkpoint are used. This is a synthetic generalization "
            "benchmark, not a real clinical-document benchmark. Full-page font changes can "
            "alter crop geometry and count; paired document-level comparisons are included."
        ),
        "privacy": "No reference text or OCR prediction strings are stored.",
    }

    json_path = OUTPUT / "independent_font_benchmark.json"
    csv_path = OUTPUT / "independent_font_benchmark.csv"
    layout_csv = OUTPUT / "independent_font_benchmark_by_layout.csv"
    doc_csv = OUTPUT / "independent_font_benchmark_by_document.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["variant", "samples", "cer", "wer", "exact_matches", "exact_match_rate",
              "character_errors", "reference_characters", "word_errors", "reference_words"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant, result in sorted(payload["results_by_variant"].items()):
            writer.writerow({"variant": variant, **result})

    with layout_csv.open("w", newline="", encoding="utf-8") as f:
        fields2 = ["layout", "variant", "samples", "cer", "wer", "exact_matches", "exact_match_rate"]
        writer = csv.DictWriter(f, fieldnames=fields2)
        writer.writeheader()
        for row in payload["results_by_layout_and_variant"]:
            writer.writerow({k: row[k] for k in fields2})

    with doc_csv.open("w", newline="", encoding="utf-8") as f:
        fields3 = ["document_id", "layout", "variant", "samples", "cer", "wer", "exact_matches", "exact_match_rate"]
        writer = csv.DictWriter(f, fieldnames=fields3)
        writer.writeheader()
        for row in payload["results_by_document_and_variant"]:
            writer.writerow({k: row[k] for k in fields3})

    print("\n" + "=" * 76)
    print("INDEPENDENT FONT BENCHMARK COMPLETE")
    print(f"Source documents: {len(docs)} | Renderings: {len(docs) * len(VARIANTS)}")
    print(f"Total OCR crops: {len(all_rows)}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"CSV:  {layout_csv}")
    print(f"CSV:  {doc_csv}")
    print("=" * 76)


if __name__ == "__main__":
    main()
