from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# Run from the repository root, or keep this file under ml/ocr/scripts/v3/.
ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab/"
    "seed_456/layer_norm/best_model.pt"
)
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/position_translation_test"

BATCH_SIZE = 8
IMAGE_HEIGHT = 64
# Multiples of four align the shift with the CNN's horizontal downsampling.
SHIFTS = (0, 4, 8, 12)


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def load_model(device: torch.device) -> CRNNLayerNorm:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Adjust CHECKPOINT_PATH if your best checkpoint is stored elsewhere."
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError("Checkpoint does not contain model_state_dict.")

    saved_characters = checkpoint.get("characters")
    if saved_characters is not None and list(saved_characters) != CHARACTERS:
        raise ValueError("Checkpoint charset differs from current CHARACTERS.")

    model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    print(
        f"Loaded checkpoint: {CHECKPOINT_PATH}\n"
        f"Step/epoch: {checkpoint.get('step', checkpoint.get('epoch', 'unknown'))}"
    )
    return model


def main() -> None:
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    model = load_model(device)

    # Per-shift aggregate and per-group statistics.
    stats = {
        shift: {
            "samples": 0,
            "char_errors": 0,
            "reference_chars": 0,
            "first_char_total": 0,
            "first_char_correct": 0,
            "ue_first_total": 0,
            "ue_first_correct": 0,
            "controls_total": 0,
            "controls_correct": 0,
            "by_template": defaultdict(lambda: {
                "samples": 0, "char_errors": 0, "reference_chars": 0,
                "first_char_total": 0, "first_char_correct": 0,
            }),
        }
        for shift in SHIFTS
    }
    rows: list[dict] = []
    cursor = 0

    with torch.inference_mode():
        for batch in loader:
            original_images = batch["images"].to(device)
            original_widths = batch["widths"]
            references = batch["texts"]
            batch_size = len(references)

            for shift in SHIFTS:
                # Translate the entire image to the right on a white canvas.
                # Widths are increased by the same amount so no text is cropped.
                if shift:
                    images = F.pad(
                        original_images, (shift, 0, 0, 0),
                        mode="constant", value=1.0,
                    )
                    widths = original_widths + shift
                else:
                    images = original_images
                    widths = original_widths

                log_probs = model(images, widths)
                input_lengths = model.output_lengths(widths)
                predictions = ctc_greedy_decode(log_probs, input_lengths)

                for batch_i, prediction in enumerate(predictions):
                    reference = references[batch_i]
                    sample = dataset.samples[cursor + batch_i]
                    template = sample.get("template_family_id", "unknown")
                    ref_first = first_non_whitespace(reference)
                    pred_first = first_non_whitespace(prediction)
                    first_correct = bool(ref_first) and ref_first == pred_first
                    errors = edit_distance(reference, prediction)

                    item = stats[shift]
                    item["samples"] += 1
                    item["char_errors"] += errors
                    item["reference_chars"] += len(reference)
                    item["first_char_total"] += int(bool(ref_first))
                    item["first_char_correct"] += int(first_correct)

                    if ref_first == "Ü":
                        item["ue_first_total"] += 1
                        item["ue_first_correct"] += int(first_correct)
                    if ref_first in {"D", "V", "R", "I"}:
                        item["controls_total"] += 1
                        item["controls_correct"] += int(first_correct)

                    group = item["by_template"][template]
                    group["samples"] += 1
                    group["char_errors"] += errors
                    group["reference_chars"] += len(reference)
                    group["first_char_total"] += int(bool(ref_first))
                    group["first_char_correct"] += int(first_correct)

                    rows.append({
                        "dataset_index": cursor + batch_i,
                        "shift_px": shift,
                        "template_family_id": template,
                        "font": sample.get("font", ""),
                        "font_size": sample.get("font_size", ""),
                        "reference": reference,
                        "prediction": prediction,
                        "character_errors": errors,
                        "cer": errors / max(len(reference), 1),
                        "reference_first_char": ref_first,
                        "prediction_first_char": pred_first,
                        "first_char_correct": first_correct,
                    })

            cursor += batch_size

    if cursor != len(dataset):
        raise RuntimeError(f"Processed {cursor} samples, expected {len(dataset)}.")

    summary = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),
        "samples": len(dataset),
        "shifts_px": list(SHIFTS),
        "note": (
            "Rightward translation on a white canvas; image widths are increased "
            "by the same shift. Shifts are multiples of four to align with the "
            "CNN's horizontal stride. This is a diagnostic on the validation set."
        ),
        "results": {},
    }

    for shift in SHIFTS:
        item = stats[shift]
        summary["results"][str(shift)] = {
            "samples": item["samples"],
            "cer": item["char_errors"] / max(item["reference_chars"], 1),
            "character_errors": item["char_errors"],
            "reference_characters": item["reference_chars"],
            "first_character_accuracy": (
                item["first_char_correct"] / max(item["first_char_total"], 1)
            ),
            "ue_first_accuracy": (
                item["ue_first_correct"] / max(item["ue_first_total"], 1)
            ),
            "ue_first_samples": item["ue_first_total"],
            "control_first_accuracy": (
                item["controls_correct"] / max(item["controls_total"], 1)
            ),
            "control_first_samples": item["controls_total"],
            "by_template": {},
        }

        for template, group in sorted(item["by_template"].items()):
            summary["results"][str(shift)]["by_template"][template] = {
                "samples": group["samples"],
                "cer": group["char_errors"] / max(group["reference_chars"], 1),
                "first_character_accuracy": (
                    group["first_char_correct"]
                    / max(group["first_char_total"], 1)
                ),
            }

    json_path = OUTPUT_DIR / "translation_summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "translation_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nHORIZONTAL TRANSLATION TEST")
    print("=" * 78)
    print("Shift | CER      | First-char | Ü first-char       | Controls D/V/R/I")
    print("-" * 78)
    for shift in SHIFTS:
        result = summary["results"][str(shift)]
        ue = (
            f"{result['ue_first_accuracy']:.2%} "
            f"(n={result['ue_first_samples']})"
        )
        controls = (
            f"{result['control_first_accuracy']:.2%} "
            f"(n={result['control_first_samples']})"
        )
        print(
            f"{shift:>5}px | {result['cer']:.4%} | "
            f"{result['first_character_accuracy']:.2%} | "
            f"{ue:<18} | {controls}"
        )

    print(f"\nJSON summary: {json_path}")
    print(f"Per-sample CSV: {csv_path}")


if __name__ == "__main__":
    main()
