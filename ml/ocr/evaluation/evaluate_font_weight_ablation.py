from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


ROOT_DIR = Path(__file__).resolve().parents[3]
FONT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "fonts"
LABELS_PATH = (
    ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"
    / "annotations" / "medication_v2_lines" / "test.jsonl"
)
CHECKPOINT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_3"
    / "final_training" / "best_model.pt"
)
OUTPUT_DIR = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_3"
    / "font_weight_ablation"
)

FONT_SIZE = 24
IMAGE_HEIGHT = 64
TARGET_HEIGHT = 32
PADDING_X = 10
PADDING_Y = 6
INK = 25
BACKGROUND = 255
RIGHT_GUARD = 8
BATCH_SIZE = 16
MAX_TEXTS = 60
SEED = 42

# The variable-font weights are requested explicitly.
VARIABLE_TESTS = [
    ("Quicksand-VariableFont_wght.ttf", [300, 400, 500, 600, 700]),
    ("OpenSans-VariableFont_wdth,wght.ttf", [400, 700]),
    ("GoogleSans-VariableFont_GRAD,opsz,wght.ttf", [400, 700]),
]


def font_axes(path: Path) -> list[dict]:
    font = TTFont(path, lazy=True)
    try:
        if "fvar" not in font:
            return []
        return [
            {
                "tag": axis.axisTag,
                "min": float(axis.minValue),
                "default": float(axis.defaultValue),
                "max": float(axis.maxValue),
            }
            for axis in font["fvar"].axes
        ]
    finally:
        font.close()


def font_coverage(path: Path) -> set[str]:
    font = TTFont(path, lazy=True)
    try:
        chars: set[str] = set()
        for table in font["cmap"].tables:
            if table.isUnicode():
                chars.update(chr(cp) for cp in table.cmap)
        return chars
    finally:
        font.close()


def locate_font(filename: str) -> Path:
    path = FONT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Expected font file not found: {path}. "
            "Check the filename in VARIABLE_TESTS against ml/ocr/dataset/fonts."
        )
    return path


def load_texts() -> list[str]:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)
    unique: dict[str, None] = {}
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = normalize_ocr_text(record.get("text", "")).strip()
            if text and len(text) <= 80:
                encode_text(text)
                unique.setdefault(text, None)

    values = list(unique)
    rng = random.Random(SEED)
    buckets = {
        "short": [t for t in values if len(t) <= 8],
        "medium": [t for t in values if 9 <= len(t) <= 24],
        "long": [t for t in values if len(t) >= 25],
    }
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    for key in ("short", "medium", "long"):
        selected.extend(buckets[key][:20])

    seen = set(selected)
    remaining = [t for t in values if t not in seen]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, MAX_TEXTS - len(selected))])
    return selected[:MAX_TEXTS]


def build_variants():
    variants = []
    for filename, weights in VARIABLE_TESTS:
        path = locate_font(filename)
        axes = font_axes(path)
        weight_axis = next((a for a in axes if a["tag"] == "wght"), None)
        if weight_axis is None:
            raise RuntimeError(f"{filename} has no wght axis.")
        for weight in weights:
            if not weight_axis["min"] <= weight <= weight_axis["max"]:
                raise ValueError(
                    f"{filename}: requested weight {weight} outside "
                    f"{weight_axis['min']}..{weight_axis['max']}"
                )
            variants.append({
                "name": f"{path.stem}__wght_{weight}",
                "path": path,
                "weight": weight,
                "axes": axes,
                "kind": "variable",
            })
    return variants


def select_common_texts(variants):
    coverages = {}
    for variant in variants:
        key = variant["path"].name
        if key not in coverages:
            coverages[key] = font_coverage(variant["path"])
    common = set.intersection(*coverages.values())
    texts = load_texts()
    selected = [text for text in texts if all(ch in common for ch in text)]
    if not selected:
        raise RuntimeError("No common supported text strings across tested fonts.")
    return selected, {
        "candidate_unique_texts": len(texts),
        "common_supported_texts": len(selected),
        "dropped_for_font_coverage": len(texts) - len(selected),
        "font_files": len(coverages),
    }


def create_font(variant):
    font = ImageFont.truetype(str(variant["path"]), FONT_SIZE)
    axes = variant["axes"]
    if axes:
        values = [axis["default"] for axis in axes]
        for i, axis in enumerate(axes):
            if axis["tag"] == "wght":
                values[i] = float(variant["weight"])
        font.set_variation_by_axes(values)
    return font


def render_line(text: str, variant) -> Image.Image:
    font = create_font(variant)
    probe = Image.new("L", (1, 1), BACKGROUND)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    width = max(1, bbox[2] - bbox[0]) + 2 * PADDING_X
    height = max(1, bbox[3] - bbox[1]) + 2 * PADDING_Y
    image = Image.new("L", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text(
        (PADDING_X - bbox[0], PADDING_Y - bbox[1]),
        text,
        font=font,
        fill=INK,
    )
    return image


def preprocess(image: Image.Image):
    original_w, original_h = image.size
    new_w = max(1, round(original_w * TARGET_HEIGHT / original_h))
    resized = image.resize((new_w, TARGET_HEIGHT), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (new_w, IMAGE_HEIGHT), BACKGROUND)
    canvas.paste(resized, (0, (IMAGE_HEIGHT - TARGET_HEIGHT) // 2))
    array = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0), new_w


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def decode_batch(log_probs, lengths, characters):
    best = log_probs.argmax(dim=2).transpose(0, 1)
    predictions = []
    for row, length in zip(best, lengths.tolist()):
        output = []
        previous = None
        for token in row[:length].tolist():
            if token != 0 and token != previous:
                output.append(characters[token - 1])
            previous = token
        predictions.append(normalize_ocr_text("".join(output)))
    return predictions


def load_model(device):
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=device, weights_only=False
    )
    characters = checkpoint.get("characters")
    if not characters:
        raise KeyError("Checkpoint is missing its character list.")
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise KeyError("Checkpoint is missing model_state_dict.")
    model = CRNNLayerNorm(num_classes=len(characters) + 1)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, characters, checkpoint


@torch.inference_mode()
def evaluate_variant(model, characters, variant, texts, device):
    tensors, widths = [], []
    for text in texts:
        tensor, width = preprocess(render_line(text, variant))
        tensors.append(tensor)
        widths.append(width)

    predictions = []
    for start in range(0, len(tensors), BATCH_SIZE):
        chunk = tensors[start:start + BATCH_SIZE]
        chunk_widths = widths[start:start + BATCH_SIZE]
        max_width = max(chunk_widths) + RIGHT_GUARD
        batch = torch.ones(
            (len(chunk), 1, IMAGE_HEIGHT, max_width), dtype=torch.float32
        )
        for i, (tensor, width) in enumerate(zip(chunk, chunk_widths)):
            batch[i, :, :, :width] = tensor
        width_tensor = torch.tensor(chunk_widths, dtype=torch.long, device=device)
        output = model(batch.to(device), widths=width_tensor)
        lengths = model.output_lengths(width_tensor)
        predictions.extend(
            decode_batch(output.cpu(), lengths.cpu(), characters)
        )

    char_errors = ref_chars = word_errors = ref_words = exact = 0
    for reference, prediction in zip(texts, predictions):
        char_errors += levenshtein(reference, prediction)
        ref_chars += len(reference)
        ref_words += len(reference.split())
        word_errors += levenshtein(reference.split(), prediction.split())
        exact += reference == prediction

    return {
        "samples": len(texts),
        "cer": char_errors / max(1, ref_chars),
        "wer": word_errors / max(1, ref_words),
        "exact_matches": exact,
        "exact_match_rate": exact / max(1, len(texts)),
    }


def main():
    print("=" * 72)
    print("NURSERY OCR - FONT WEIGHT ABLATION")
    print("=" * 72)
    variants = build_variants()
    texts, text_stats = select_common_texts(variants)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, characters, checkpoint = load_model(device)

    print(f"Variants: {len(variants)} | Shared text samples: {len(texts)}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')} | Device: {device}")
    print("Quicksand: 300/400/500/600/700")
    print("Open Sans and Google Sans: 400/700 controls")
    print("Same font size, ink, background, H32 preprocessing and checkpoint.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for index, variant in enumerate(variants, 1):
        metrics = evaluate_variant(
            model, characters, variant, texts, device
        )
        row = {
            "variant": variant["name"],
            "font_file": variant["path"].name,
            "weight": variant["weight"],
            "font_size": FONT_SIZE,
            **metrics,
        }
        results.append(row)
        print(
            f"[{index:02d}/{len(variants):02d}] {variant['name']:<62} "
            f"CER={metrics['cer'] * 100:7.3f}% "
            f"WER={metrics['wer'] * 100:7.3f}% "
            f"Exact={metrics['exact_matches']}/{metrics['samples']} "
            f"({metrics['exact_match_rate'] * 100:6.2f}%)"
        )

    results.sort(key=lambda r: (r["cer"], r["wer"], -r["exact_match_rate"]))
    payload = {
        "experiment": "font_weight_ablation",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step"),
        "device": str(device),
        "font_size": FONT_SIZE,
        "target_height": TARGET_HEIGHT,
        "image_height": IMAGE_HEIGHT,
        "ink": INK,
        "background": BACKGROUND,
        "text_selection": text_stats,
        "text_samples": len(texts),
        "variants_tested": len(variants),
        "results": results,
        "privacy": "No reference or prediction strings are stored.",
    }
    json_path = OUTPUT_DIR / "font_weight_ablation.json"
    csv_path = OUTPUT_DIR / "font_weight_ablation.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nBEST RESULTS")
    for row in results[:5]:
        print(
            f"{row['variant']}: CER={row['cer'] * 100:.3f}% | "
            f"WER={row['wer'] * 100:.3f}% | "
            f"Exact={row['exact_match_rate'] * 100:.2f}%"
        )
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("No dataset, annotations, or checkpoints were modified.")


if __name__ == "__main__":
    main()
