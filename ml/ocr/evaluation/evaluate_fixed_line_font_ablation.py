from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ---------------------------------------------------------------------
# Paths and experiment settings
# ---------------------------------------------------------------------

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
    / "fixed_line_font_ablation"
)

# One fixed rendering configuration for every font.
FONT_SIZE = 24
IMAGE_HEIGHT = 64
TARGET_GLYPH_HEIGHT = 32
PADDING_X = 10
PADDING_Y = 6
INK = 25                 # Same dark-gray ink used by MedicationRenderer.
BACKGROUND = 255
RIGHT_GUARD = 8
MAX_TEXTS = 60
SEED = 42
BATCH_SIZE = 16


def load_font_paths() -> list[Path]:
    paths = sorted(
        list(FONT_DIR.glob("*.ttf")) + list(FONT_DIR.glob("*.otf"))
    )
    if not paths:
        raise FileNotFoundError(f"No .ttf/.otf fonts found in {FONT_DIR}")
    return paths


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


def load_candidate_texts() -> list[str]:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    texts: dict[str, None] = {}
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = normalize_ocr_text(record.get("text", "")).strip()
            if not text:
                continue
            encode_text(text)
            # Ignore pathological long page-level strings; this is a line OCR test.
            if len(text) <= 80:
                texts.setdefault(text, None)

    values = list(texts)
    if not values:
        raise RuntimeError("No usable text labels found in test.jsonl.")

    # Deterministic, length-stratified selection to avoid choosing only short cells.
    rng = random.Random(SEED)
    buckets = {
        "short": [t for t in values if len(t) <= 8],
        "medium": [t for t in values if 9 <= len(t) <= 24],
        "long": [t for t in values if len(t) >= 25],
    }
    for key in buckets:
        rng.shuffle(buckets[key])

    selected: list[str] = []
    # Roughly balance the three length ranges.
    quotas = {"short": 20, "medium": 20, "long": 20}
    for key in ("short", "medium", "long"):
        selected.extend(buckets[key][:quotas[key]])

    # If a bucket is sparse, fill from remaining texts in deterministic order.
    seen = set(selected)
    remaining = [t for t in values if t not in seen]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, MAX_TEXTS - len(selected))])
    return selected[:MAX_TEXTS]


def select_common_texts(font_paths: list[Path]) -> tuple[list[str], dict[str, int]]:
    texts = load_candidate_texts()
    coverage = {p.name: font_coverage(p) for p in font_paths}
    common_chars = set.intersection(*(coverage[p.name] for p in font_paths))

    selected = [
        text for text in texts
        if all(char in common_chars for char in text)
    ]
    dropped = len(texts) - len(selected)
    if not selected:
        raise RuntimeError(
            "No test strings are supported by every font. "
            "Do not compare fonts on different text subsets."
        )
    return selected, {
        "candidate_unique_texts": len(texts),
        "common_supported_texts": len(selected),
        "dropped_for_font_coverage": dropped,
        "fonts": len(font_paths),
    }


def render_fixed_line(text: str, font_path: Path) -> Image.Image:
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    probe = Image.new("L", (1, 1), BACKGROUND)
    draw = ImageDraw.Draw(probe)
    bbox = draw.textbbox((0, 0), text, font=font)

    width = max(1, bbox[2] - bbox[0]) + 2 * PADDING_X
    height = max(1, bbox[3] - bbox[1]) + 2 * PADDING_Y
    image = Image.new("L", (width, height), BACKGROUND)
    canvas = ImageDraw.Draw(image)
    origin = (PADDING_X - bbox[0], PADDING_Y - bbox[1])
    canvas.text(origin, text, font=font, fill=INK)
    return image


def preprocess_h32(image: Image.Image) -> tuple[torch.Tensor, int]:
    original_w, original_h = image.size
    scale = TARGET_GLYPH_HEIGHT / original_h
    new_w = max(1, round(original_w * scale))
    resized = image.resize((new_w, TARGET_GLYPH_HEIGHT), Image.Resampling.LANCZOS)

    # Center the 32px-high line in a 64px white canvas, matching the
    # best-performing H32 preprocessing candidate from the prior sweep.
    canvas = Image.new("L", (new_w, IMAGE_HEIGHT), BACKGROUND)
    y = (IMAGE_HEIGHT - TARGET_GLYPH_HEIGHT) // 2
    canvas.paste(resized, (0, y))

    pixels = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(pixels).unsqueeze(0), new_w


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor,
                  characters: list[str]) -> list[str]:
    # log_probs: [T, B, C]
    best = log_probs.argmax(dim=2).transpose(0, 1)
    decoded: list[str] = []
    for row, length in zip(best, lengths.tolist()):
        tokens = row[:length].tolist()
        output = []
        previous = None
        for token in tokens:
            if token != 0 and token != previous:
                output.append(characters[token - 1])
            previous = token
        decoded.append(normalize_ocr_text("".join(output)))
    return decoded


def levenshtein(a: str, b: str) -> int:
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


def load_model(device: torch.device):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    characters = checkpoint.get("characters")
    if not characters:
        raise KeyError("Checkpoint does not contain 'characters'.")
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    model = CRNNLayerNorm(num_classes=len(characters) + 1)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, characters, checkpoint


@torch.inference_mode()
def evaluate_font(model, characters, font_path, texts, device):
    images = []
    widths = []
    for text in texts:
        image = render_fixed_line(text, font_path)
        tensor, width = preprocess_h32(image)
        images.append(tensor)
        widths.append(width)

    predictions = []
    for start in range(0, len(images), BATCH_SIZE):
        batch_images = images[start:start + BATCH_SIZE]
        batch_widths = widths[start:start + BATCH_SIZE]
        max_width = max(batch_widths) + RIGHT_GUARD
        batch = torch.ones(
            (len(batch_images), 1, IMAGE_HEIGHT, max_width),
            dtype=torch.float32,
        )
        for i, (image, width) in enumerate(zip(batch_images, batch_widths)):
            batch[i, :, :, :width] = image

        width_tensor = torch.tensor(batch_widths, dtype=torch.long, device=device)
        log_probs = model(batch.to(device), widths=width_tensor)
        lengths = model.output_lengths(width_tensor)
        predictions.extend(greedy_decode(log_probs.cpu(), lengths.cpu(), characters))

    char_errors = 0
    ref_chars = 0
    word_errors = 0
    ref_words = 0
    exact = 0
    total_edit = 0
    for reference, prediction in zip(texts, predictions):
        distance = levenshtein(reference, prediction)
        char_errors += distance
        ref_chars += len(reference)
        ref_words += len(reference.split())
        word_errors += levenshtein(reference.split(), prediction.split())
        exact += reference == prediction
        total_edit += distance

    return {
        "samples": len(texts),
        "cer": char_errors / max(1, ref_chars),
        "wer": word_errors / max(1, ref_words),
        "exact_matches": exact,
        "exact_match_rate": exact / max(1, len(texts)),
        "mean_edit_distance": total_edit / max(1, len(texts)),
    }


def main():
    print("=" * 72)
    print("NURSERY OCR - FIXED-LINE FONT ABLATION")
    print("=" * 72)
    print("Fixed strings, fixed size, fixed ink/background, no page reflow.")
    print("Only the font file changes. Model/checkpoint remain unchanged.")
    print("Text labels are not written to the result files.")

    font_paths = load_font_paths()
    texts, text_stats = select_common_texts(font_paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, characters, checkpoint = load_model(device)

    print(f"Fonts: {len(font_paths)}")
    print(f"Common text samples: {len(texts)}")
    print(f"Font size: {FONT_SIZE}px | H32 preprocessing | device: {device}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Classes: {len(characters) + 1}")
    print("Font coverage check: every selected string is supported by all fonts.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for index, font_path in enumerate(font_paths, 1):
        metrics = evaluate_font(
            model, characters, font_path, texts, device
        )
        row = {
            "font_file": font_path.name,
            "font_size": FONT_SIZE,
            **metrics,
        }
        results.append(row)
        print(
            f"[{index:02d}/{len(font_paths):02d}] {font_path.name:<48} "
            f"CER={metrics['cer'] * 100:7.3f}% "
            f"WER={metrics['wer'] * 100:7.3f}% "
            f"Exact={metrics['exact_matches']}/{metrics['samples']} "
            f"({metrics['exact_match_rate'] * 100:6.2f}%)"
        )

    results.sort(key=lambda r: (r["cer"], r["wer"], -r["exact_match_rate"]))
    payload = {
        "experiment": "fixed_line_font_ablation",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step"),
        "device": str(device),
        "font_size": FONT_SIZE,
        "target_glyph_height": TARGET_GLYPH_HEIGHT,
        "image_height": IMAGE_HEIGHT,
        "ink_rgb": [INK, INK, INK],
        "background": BACKGROUND,
        "text_selection": text_stats,
        "text_samples": len(texts),
        "fonts_tested": len(font_paths),
        "results": results,
        "privacy": "No reference or prediction strings are stored.",
    }

    json_path = OUTPUT_DIR / "fixed_line_font_ablation.json"
    csv_path = OUTPUT_DIR / "fixed_line_font_ablation.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 72)
    print("BEST RESULTS (sorted by CER)")
    print("=" * 72)
    for row in results[:5]:
        print(
            f"{row['font_file']}: CER={row['cer'] * 100:.3f}% | "
            f"WER={row['wer'] * 100:.3f}% | "
            f"Exact={row['exact_match_rate'] * 100:.2f}%"
        )
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("No dataset, annotation, or checkpoint files were modified.")


if __name__ == "__main__":
    main()
