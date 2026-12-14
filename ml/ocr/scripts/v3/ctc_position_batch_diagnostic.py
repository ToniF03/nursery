"""
Nursery OCR - Constant-width positional batch diagnostic.

Runs the same validation image at horizontal offsets 0, 4, 8 and 16 pixels.
Every variant is placed on an identical white canvas, and the model receives
the same input width. This is inference-only: no gradients or weight updates.

Run from the repository root:
    python -m ml.ocr.ctc_position_batch_diagnostic

Outputs:
    ml/ocr/results/v3_3_2/ctc_position_batch_diagnostic/
        ctc_position_batch_diagnostic.json
        ctc_position_summary.csv
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
DATASET_DIR = PROJECT_ROOT / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab/seed_456/"
      "layer_norm/best_model.pt"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml/ocr/results/v3_3_2/ctc_position_batch_diagnostic"
)

IMAGE_HEIGHT = 64
BATCH_SIZE = 8
NUM_WORKERS = 0
OFFSETS = (0, 4, 8, 16)
MAX_SAMPLES = 100
RANDOM_SEED = 456
TOP_K = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The five categories are intentionally based on the first non-whitespace
# character, except punctuation which may occur in the first three chars.
CATEGORY_QUOTAS = {
    "umlaut_initial": 20,
    "uppercase_initial": 20,
    "lowercase_initial": 20,
    "digit_initial": 20,
    "punctuation_near_start": 20,
}
PUNCTUATION = set(".,:;!?-–—()[]{}\"'„“”")


# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

def import_project_components():
    """
    Import the project's own OCR implementation.

    These are the module names used by the Nursery OCR training/evaluation
    pipeline. If your local files use different module names, adjust only
    this block.
    """
    from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
    from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
    from ml.ocr.models.decoder import ctc_greedy_decode
    from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES

    return OCRDataset, collate_ocr_batch, CRNNLayerNorm, ctc_greedy_decode, CHARACTERS, NUM_CLASSES


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def normalize_for_category(text: str) -> str:
    return text.lstrip()


def classify_sample(text: str) -> str | None:
    stripped = normalize_for_category(text)
    if not stripped:
        return None

    # Punctuation is allowed anywhere in the first three visible characters.
    if any(ch in PUNCTUATION for ch in stripped[:3]):
        return "punctuation_near_start"

    first = stripped[0]
    if first in "ÄÖÜäöü":
        return "umlaut_initial"
    if first.isdigit():
        return "digit_initial"
    if first.isupper():
        return "uppercase_initial"
    if first.islower():
        return "lowercase_initial"
    return None


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def levenshtein_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def word_error_count(reference: str, prediction: str) -> int:
    return levenshtein_distance(reference.split(), prediction.split())


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()
    value = float(value)
    return value if math.isfinite(value) else None


def decode_batch(greedy_decode, log_probs: torch.Tensor, lengths: torch.Tensor):
    """
    Supports common greedy_decode signatures used in OCR projects.
    Expected result: list[str] or a tuple whose first element is list[str].
    """
    try:
        decoded = greedy_decode(log_probs, lengths)
    except TypeError:
        decoded = greedy_decode(log_probs)
    if isinstance(decoded, tuple):
        decoded = decoded[0]
    if isinstance(decoded, str):
        return [decoded]
    return list(decoded)


def load_checkpoint(model: torch.nn.Module, path: Path):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    state = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state = checkpoint[key]
                break
    model.load_state_dict(state)
    return checkpoint


def build_model(CRNNLayerNorm, num_classes: int):
    # The current Nursery CRNNLayerNorm implementation uses num_classes.
    try:
        return CRNNLayerNorm(num_classes=num_classes)
    except TypeError:
        try:
            return CRNNLayerNorm(NUM_CLASSES=num_classes)
        except TypeError:
            return CRNNLayerNorm(num_classes)


def select_balanced_indices(manifest: list[dict[str, Any]]) -> tuple[list[int], dict[str, int]]:
    rng = random.Random(RANDOM_SEED)
    candidates: dict[str, list[int]] = defaultdict(list)

    for index, row in enumerate(manifest):
        category = classify_sample(str(row.get("text", "")))
        if category:
            candidates[category].append(index)

    selected: list[int] = []
    selected_counts: dict[str, int] = {}
    for category, quota in CATEGORY_QUOTAS.items():
        pool = candidates.get(category, [])
        rng.shuffle(pool)
        take = min(quota, len(pool))
        selected.extend(pool[:take])
        selected_counts[category] = take

    # If some category has fewer samples than requested, fill remaining slots
    # from the remaining validation rows, preserving deterministic selection.
    if len(selected) < MAX_SAMPLES:
        already = set(selected)
        remaining = [i for i in range(len(manifest)) if i not in already]
        rng.shuffle(remaining)
        selected.extend(remaining[: MAX_SAMPLES - len(selected)])

    return selected[:MAX_SAMPLES], selected_counts


def make_constant_width_variants(images: torch.Tensor, widths: torch.Tensor):
    """
    images: [B,1,H,Wbatch], right-padded by collate_ocr_batch.
    Returns [B*len(OFFSETS),1,H,Wcanvas] and fixed widths for every variant.
    Each sample is cropped to its true width before being shifted.
    """
    batch_size, channels, height, batch_canvas_width = images.shape
    true_widths = [int(w) for w in widths.detach().cpu().tolist()]
    max_true_width = max(true_widths)
    canvas_width = max_true_width + max(OFFSETS)

    variants = []
    metadata = []
    for batch_index, true_width in enumerate(true_widths):
        original = images[batch_index:batch_index + 1, :, :, :true_width]
        for offset in OFFSETS:
            right_padding = canvas_width - true_width - offset
            if right_padding < 0:
                raise ValueError("Constant canvas is too narrow for selected offset.")
            shifted = F.pad(original, (offset, right_padding, 0, 0), value=1.0)
            variants.append(shifted)
            metadata.append({
                "batch_index": batch_index,
                "offset": offset,
                "true_width": true_width,
                "canvas_width": canvas_width,
            })

    return torch.cat(variants, dim=0), torch.full(
        (len(variants),), canvas_width, dtype=torch.long
    ), metadata, canvas_width


def summarize_probs(log_probs: torch.Tensor, charset: list[str], top_k: int):
    """
    log_probs: [T,B,C] or [B,T,C]. This script normalizes to [B,T,C].
    """
    if log_probs.ndim != 3:
        raise ValueError(f"Expected 3D model output, got {tuple(log_probs.shape)}")

    # CRNN in this project emits [T,B,C].
    probs = log_probs.detach().float().exp()
    probs_btc = probs.permute(1, 0, 2).contiguous()
    batch_size, time_steps, classes = probs_btc.shape

    summaries = []
    for b in range(batch_size):
        sample = probs_btc[b]
        top_values, top_indices = torch.topk(sample, k=min(top_k, classes), dim=-1)
        argmax_ids = sample.argmax(dim=-1)
        blank_ratio = (argmax_ids == 0).float().mean().item()

        first_nonblank = next(
            (int(t) for t, token in enumerate(argmax_ids.tolist()) if token != 0),
            None,
        )
        first_nonblank_token = (
            int(argmax_ids[first_nonblank].item()) if first_nonblank is not None else None
        )

        first_steps = []
        for t in range(min(16, time_steps)):
            entries = []
            for value, token_id in zip(top_values[t].tolist(), top_indices[t].tolist()):
                token_id = int(token_id)
                char = "" if token_id == 0 else (
                    charset[token_id - 1] if token_id - 1 < len(charset) else f"<{token_id}>"
                )
                entries.append({
                    "token_id": token_id,
                    "character": "<BLANK>" if token_id == 0 else char,
                    "probability": float(value),
                })
            first_steps.append({
                "timestep": t,
                "argmax_id": int(argmax_ids[t].item()),
                "argmax_character": (
                    "<BLANK>" if int(argmax_ids[t].item()) == 0
                    else charset[int(argmax_ids[t].item()) - 1]
                ),
                "top_k": entries,
            })

        summaries.append({
            "blank_argmax_ratio": float(blank_ratio),
            "first_nonblank_timestep": first_nonblank,
            "first_nonblank_token_id": first_nonblank_token,
            "first_nonblank_character": (
                None if first_nonblank_token is None
                else charset[first_nonblank_token - 1]
            ),
            "first_16_timesteps": first_steps,
        })
    return summaries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        OCRDataset,
        collate_ocr_batch,
        CRNNLayerNorm,
        greedy_decode,
        CHARACTERS,
        NUM_CLASSES,
    ) = import_project_components()

    if not VALIDATION_LABELS.exists():
        raise FileNotFoundError(f"Validation manifest not found: {VALIDATION_LABELS}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    manifest = read_manifest(VALIDATION_LABELS)
    selected_indices, selected_counts = select_balanced_indices(manifest)

    print("\nNURSERY OCR - CONSTANT-WIDTH POSITION BATCH DIAGNOSTIC")
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Validation samples: {len(manifest)}")
    print(f"Selected samples: {len(selected_indices)}")
    print(f"Category selection: {selected_counts}")
    print(f"Offsets: {list(OFFSETS)}")
    print("Inference only: model weights will not be modified.")

    dataset = OCRDataset(
        labels_path=str(VALIDATION_LABELS),
        images_dir=str(DATASET_DIR),
        image_height=IMAGE_HEIGHT,
    )
    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_ocr_batch,
    )

    model = build_model(CRNNLayerNorm, NUM_CLASSES).to(DEVICE)
    checkpoint = load_checkpoint(model, CHECKPOINT_PATH)
    model.eval()

    checkpoint_epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    checkpoint_seed = checkpoint.get("seed") if isinstance(checkpoint, dict) else None
    print(f"Checkpoint epoch: {checkpoint_epoch}")
    print(f"Checkpoint seed: {checkpoint_seed}")

    all_results: list[dict[str, Any]] = []
    sample_cursor = 0

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            # Current collate_ocr_batch returns a dict.
            if isinstance(batch, dict):
                images = batch["images"]
                widths = batch["widths"]
                texts = batch["texts"]
                raw_texts = batch.get("raw_texts", texts)
            else:
                raise TypeError("Expected collate_ocr_batch to return a dictionary.")

            images = images.to(DEVICE)
            widths = widths.to(DEVICE)

            variants, variant_widths, variant_meta, canvas_width = make_constant_width_variants(
                images, widths
            )
            variants = variants.to(DEVICE)
            variant_widths = variant_widths.to(DEVICE)

            # Run all four offsets in one forward pass. The model sees identical
            # sequence lengths for every offset in this batch.
            outputs = model(variants, variant_widths)
            if isinstance(outputs, tuple):
                log_probs = outputs[0]
                output_lengths = outputs[1] if len(outputs) > 1 else None
            else:
                log_probs = outputs
                output_lengths = None

            if output_lengths is None:
                output_lengths = torch.full(
                    (variants.shape[0],),
                    log_probs.shape[0],
                    dtype=torch.long,
                    device=DEVICE,
                )
            elif not isinstance(output_lengths, torch.Tensor):
                output_lengths = torch.as_tensor(output_lengths, device=DEVICE)

            predictions = decode_batch(greedy_decode, log_probs, output_lengths)
            probability_summaries = summarize_probs(log_probs, CHARACTERS, TOP_K)

            per_batch = len(texts)
            for variant_index, meta in enumerate(variant_meta):
                local_index = meta["batch_index"]
                global_index = sample_cursor + local_index
                manifest_index = selected_indices[global_index]
                reference = str(texts[local_index])
                prediction = str(predictions[variant_index])
                category = classify_sample(reference)

                char_errors = levenshtein_distance(reference, prediction)
                word_errors = word_error_count(reference, prediction)
                ref_len = max(1, len(reference))
                ref_words = max(1, len(reference.split()))

                # Probability at the first non-space reference character,
                # sampled from the first 16 output steps as a compact signal.
                first_visible = reference.lstrip()[:1]
                prob_info = probability_summaries[variant_index]

                all_results.append({
                    "manifest_index": manifest_index,
                    "sample_id": manifest[manifest_index].get("id"),
                    "group_id": manifest[manifest_index].get("group_id"),
                    "template_family_id": manifest[manifest_index].get("template_family_id"),
                    "font": manifest[manifest_index].get("font"),
                    "font_size": manifest[manifest_index].get("font_size"),
                    "category": category,
                    "reference": reference,
                    "raw_reference": str(raw_texts[local_index]) if local_index < len(raw_texts) else reference,
                    "offset_px": meta["offset"],
                    "true_width": meta["true_width"],
                    "canvas_width": canvas_width,
                    "output_timesteps": int(log_probs.shape[0]),
                    "prediction": prediction,
                    "char_errors": char_errors,
                    "cer": char_errors / ref_len,
                    "word_errors": word_errors,
                    "wer": word_errors / ref_words,
                    "exact_match": prediction == reference,
                    "leading_whitespace": len(prediction) - len(prediction.lstrip()),
                    "first_reference_character": first_visible,
                    "blank_argmax_ratio": prob_info["blank_argmax_ratio"],
                    "first_nonblank_timestep": prob_info["first_nonblank_timestep"],
                    "first_nonblank_character": prob_info["first_nonblank_character"],
                    "first_16_timesteps": prob_info["first_16_timesteps"],
                })

            sample_cursor += per_batch
            print(f"Processed {sample_cursor}/{len(selected_indices)} samples", end="\r")

    # Aggregate by offset and category.
    aggregate: dict[str, Any] = {}
    categories = list(CATEGORY_QUOTAS.keys())
    for offset in OFFSETS:
        offset_rows = [r for r in all_results if r["offset_px"] == offset]
        ref_chars = sum(len(r["reference"]) for r in offset_rows)
        char_errors = sum(r["char_errors"] for r in offset_rows)
        ref_words = sum(len(r["reference"].split()) for r in offset_rows)
        word_errors = sum(r["word_errors"] for r in offset_rows)
        aggregate[str(offset)] = {
            "samples": len(offset_rows),
            "cer": char_errors / max(1, ref_chars),
            "char_errors": char_errors,
            "reference_characters": ref_chars,
            "wer": word_errors / max(1, ref_words),
            "word_errors": word_errors,
            "reference_words": ref_words,
            "exact_matches": sum(r["exact_match"] for r in offset_rows),
            "exact_match_rate": sum(r["exact_match"] for r in offset_rows) / max(1, len(offset_rows)),
            "first_character_errors": sum(
                bool(r["prediction"]) and r["prediction"].lstrip()[:1] != r["first_reference_character"]
                for r in offset_rows
            ),
            "leading_whitespace_samples": sum(r["leading_whitespace"] > 0 for r in offset_rows),
            "mean_blank_argmax_ratio": sum(r["blank_argmax_ratio"] for r in offset_rows) / max(1, len(offset_rows)),
            "by_category": {},
        }

        for category in categories:
            rows = [r for r in offset_rows if r["category"] == category]
            cat_chars = sum(len(r["reference"]) for r in rows)
            cat_errors = sum(r["char_errors"] for r in rows)
            aggregate[str(offset)]["by_category"][category] = {
                "samples": len(rows),
                "cer": cat_errors / max(1, cat_chars),
                "exact_matches": sum(r["exact_match"] for r in rows),
                "exact_match_rate": sum(r["exact_match"] for r in rows) / max(1, len(rows)),
                "first_character_errors": sum(
                    bool(r["prediction"]) and r["prediction"].lstrip()[:1] != r["first_reference_character"]
                    for r in rows
                ),
                "leading_whitespace_samples": sum(r["leading_whitespace"] > 0 for r in rows),
            }

    # Per-sample offset comparison (same sample across conditions).
    by_sample: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in all_results:
        by_sample[row["manifest_index"]][row["offset_px"]] = row

    comparisons = []
    for manifest_index, variants in by_sample.items():
        comparisons.append({
            "manifest_index": manifest_index,
            "category": next(iter(variants.values()))["category"],
            "reference": next(iter(variants.values()))["reference"],
            "cer_by_offset": {str(o): variants[o]["cer"] for o in OFFSETS if o in variants},
            "prediction_by_offset": {str(o): variants[o]["prediction"] for o in OFFSETS if o in variants},
        })

    output = {
        "config": {
            "dataset_dir": str(DATASET_DIR),
            "validation_labels": str(VALIDATION_LABELS),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_seed": checkpoint_seed,
            "device": str(DEVICE),
            "image_height": IMAGE_HEIGHT,
            "offsets": list(OFFSETS),
            "max_samples": MAX_SAMPLES,
            "selected_samples": len(selected_indices),
            "category_quotas": CATEGORY_QUOTAS,
            "category_selected": selected_counts,
            "random_seed": RANDOM_SEED,
            "top_k": TOP_K,
        },
        "aggregate": aggregate,
        "sample_comparisons": comparisons,
        "results": all_results,
    }

    json_path = OUTPUT_DIR / "ctc_position_batch_diagnostic.json"
    csv_path = OUTPUT_DIR / "ctc_position_summary.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    csv_fields = [
        "manifest_index", "sample_id", "category", "offset_px",
        "reference", "prediction", "cer", "char_errors", "wer",
        "word_errors", "exact_match", "leading_whitespace",
        "first_reference_character", "first_nonblank_character",
        "first_nonblank_timestep", "blank_argmax_ratio",
        "true_width", "canvas_width", "output_timesteps",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in all_results:
            writer.writerow({key: row.get(key) for key in csv_fields})

    print("\n\nSUMMARY")
    print("-" * 72)
    for offset in OFFSETS:
        stats = aggregate[str(offset)]
        print(
            f"{offset:>2}px | CER {stats['cer'] * 100:.4f}% | "
            f"WER {stats['wer'] * 100:.4f}% | "
            f"Exact {stats['exact_matches']}/{stats['samples']} "
            f"({stats['exact_match_rate'] * 100:.2f}%) | "
            f"First-char errors {stats['first_character_errors']} | "
            f"Leading spaces {stats['leading_whitespace_samples']} | "
            f"Blank {stats['mean_blank_argmax_ratio'] * 100:.2f}%"
        )
    print("\nBy category:")
    for category in categories:
        print(f"\n{category}")
        for offset in OFFSETS:
            stats = aggregate[str(offset)]["by_category"][category]
            print(
                f"  {offset:>2}px | n={stats['samples']:>2} | "
                f"CER={stats['cer'] * 100:.4f}% | "
                f"Exact={stats['exact_matches']}/{stats['samples']} | "
                f"First-char errors={stats['first_character_errors']} | "
                f"Leading spaces={stats['leading_whitespace_samples']}"
            )

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    print("\nDone. No model parameters were changed.")


if __name__ == "__main__":
    main()
