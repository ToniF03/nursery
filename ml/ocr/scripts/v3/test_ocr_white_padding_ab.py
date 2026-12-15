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


ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab/"
    "seed_456/layer_norm/best_model.pt"
)
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/white_padding_ab"

IMAGE_HEIGHT = 64
BATCH_SIZE = 8
TARGET_TEMPLATE = "nursing_20"
PROGRESS_EVERY = 25

# The three conditions differ only in the first CNN convolution's boundary padding.
CONDITIONS = ("zero", "white_left", "white_all")


def levenshtein(a, b) -> int:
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


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def decode_greedy(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    # log_probs: [T, B, C], CTC blank index is 0.
    paths = log_probs.argmax(dim=2).transpose(0, 1).detach().cpu()
    decoded = []
    for batch_index, path in enumerate(paths):
        limit = int(lengths[batch_index].item())
        output = []
        previous = None
        for token in path[:limit].tolist():
            if token != 0 and token != previous:
                if token - 1 < 0 or token - 1 >= len(CHARACTERS):
                    raise IndexError(f"Token {token} outside charset.")
                output.append(CHARACTERS[token - 1])
            previous = token
        decoded.append("".join(output))
    return decoded


def load_model(device: torch.device) -> CRNNLayerNorm:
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

    # CRNNLayerNorm.cnn is an OcrCnn wrapper; its Sequential is .features.
    if not hasattr(model, "cnn") or not hasattr(model.cnn, "features"):
        raise AttributeError(
            "Expected model.cnn to be OcrCnn with a .features Sequential."
        )
    if len(model.cnn.features) == 0:
        raise AttributeError("model.cnn.features is empty.")
    first_conv = model.cnn.features[0]
    if not isinstance(first_conv, torch.nn.Conv2d):
        raise TypeError(
            f"Expected model.cnn.features[0] to be Conv2d, got {type(first_conv).__name__}."
        )
    if tuple(first_conv.padding) != (1, 1):
        raise ValueError(
            f"Expected first convolution padding=(1, 1), got {first_conv.padding}."
        )
    return model


def make_padding_hook(mode: str):
    def hook(_module, inputs):
        x = inputs[0]
        if mode == "white_all":
            padded = F.pad(x, (1, 1, 1, 1), mode="constant", value=1.0)
        elif mode == "white_left":
            # Preserve zero padding on top, right and bottom. Only the missing
            # column immediately left of the image is treated as white.
            padded = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
            padded[..., 1:-1, 0] = 1.0
        else:
            raise ValueError(mode)
        return (padded,)
    return hook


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
    first_conv = model.cnn.features[0]
    original_padding = first_conv.padding

    rows = []
    summary = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),
        "samples": len(dataset),
        "batch_size": BATCH_SIZE,
        "conditions": list(CONDITIONS),
        "padding_definition": {
            "zero": "Original Conv2d padding=1 (PyTorch zero padding).",
            "white_left": (
                "Only the one-pixel column immediately left of the image "
                "is white; top, right and bottom padding remain zero."
            ),
            "white_all": "All four one-pixel borders are white.",
        },
        "metrics": {},
        "per_template": {},
    }

    try:
        for condition in CONDITIONS:
            print(f"\nEvaluating condition: {condition}")
            if condition == "zero":
                first_conv.padding = original_padding
                hook_handle = None
            else:
                first_conv.padding = (0, 0)
                hook_handle = first_conv.register_forward_pre_hook(
                    make_padding_hook(condition)
                )

            aggregate = {
                "char_errors": 0,
                "reference_characters": 0,
                "word_errors": 0,
                "reference_words": 0,
                "exact_matches": 0,
                "samples": 0,
                "first_char_correct": 0,
                "first_char_samples": 0,
            }
            template_aggregate = defaultdict(lambda: {
                "char_errors": 0,
                "reference_characters": 0,
                "word_errors": 0,
                "reference_words": 0,
                "exact_matches": 0,
                "samples": 0,
            })

            with torch.inference_mode():
                for batch_index, batch in enumerate(loader):
                    images = batch["images"].to(device)
                    widths = batch["widths"]
                    references = batch["texts"]

                    log_probs = model(images, widths)
                    output_lengths = model.output_lengths(widths)
                    predictions = decode_greedy(log_probs, output_lengths)

                    for local_index, (reference, prediction) in enumerate(
                        zip(references, predictions)
                    ):
                        dataset_index = batch_index * BATCH_SIZE + local_index
                        metadata = dataset.samples[dataset_index]
                        template = metadata.get("template_family_id", "unknown")

                        char_errors = levenshtein(reference, prediction)
                        reference_characters = len(reference)
                        reference_words = reference.split()
                        predicted_words = prediction.split()
                        word_errors = levenshtein(reference_words, predicted_words)
                        exact = reference == prediction

                        ref_first = first_non_whitespace(reference)
                        pred_first = first_non_whitespace(prediction)
                        first_correct = ref_first == pred_first

                        row = {
                            "condition": condition,
                            "dataset_index": dataset_index,
                            "template_family_id": template,
                            "font": metadata.get("font", ""),
                            "font_size": metadata.get("font_size", ""),
                            "reference": reference,
                            "prediction": prediction,
                            "character_errors": char_errors,
                            "reference_characters": reference_characters,
                            "cer": (
                                char_errors / reference_characters
                                if reference_characters else 0.0
                            ),
                            "word_errors": word_errors,
                            "reference_words": len(reference_words),
                            "wer": (
                                word_errors / len(reference_words)
                                if reference_words else 0.0
                            ),
                            "exact_match": exact,
                            "reference_first_char": ref_first,
                            "prediction_first_char": pred_first,
                            "first_char_correct": first_correct,
                        }
                        rows.append(row)

                        for target in (aggregate, template_aggregate[template]):
                            target["char_errors"] += char_errors
                            target["reference_characters"] += reference_characters
                            target["word_errors"] += word_errors
                            target["reference_words"] += len(reference_words)
                            target["exact_matches"] += int(exact)
                            target["samples"] += 1

                        aggregate["first_char_correct"] += int(first_correct)
                        aggregate["first_char_samples"] += 1

                    if (batch_index + 1) % PROGRESS_EVERY == 0:
                        print(
                            f"  batches: {batch_index + 1}/{len(loader)}"
                        )

            if hook_handle is not None:
                hook_handle.remove()
            first_conv.padding = original_padding

            summary["metrics"][condition] = {
                "samples": aggregate["samples"],
                "cer": (
                    aggregate["char_errors"]
                    / max(1, aggregate["reference_characters"])
                ),
                "wer": (
                    aggregate["word_errors"]
                    / max(1, aggregate["reference_words"])
                ),
                "exact_match_accuracy": (
                    aggregate["exact_matches"] / max(1, aggregate["samples"])
                ),
                "first_character_accuracy": (
                    aggregate["first_char_correct"]
                    / max(1, aggregate["first_char_samples"])
                ),
                "character_errors": aggregate["char_errors"],
                "reference_characters": aggregate["reference_characters"],
                "word_errors": aggregate["word_errors"],
                "reference_words": aggregate["reference_words"],
            }

            summary["per_template"][condition] = {}
            for template, values in sorted(template_aggregate.items()):
                summary["per_template"][condition][template] = {
                    "samples": values["samples"],
                    "cer": (
                        values["char_errors"]
                        / max(1, values["reference_characters"])
                    ),
                    "wer": (
                        values["word_errors"]
                        / max(1, values["reference_words"])
                    ),
                    "exact_match_accuracy": (
                        values["exact_matches"] / max(1, values["samples"])
                    ),
                    "character_errors": values["char_errors"],
                    "reference_characters": values["reference_characters"],
                }

            print(
                f"  CER={summary['metrics'][condition]['cer']:.4%} | "
                f"WER={summary['metrics'][condition]['wer']:.4%} | "
                f"Exact={summary['metrics'][condition]['exact_match_accuracy']:.2%}"
            )

    finally:
        first_conv.padding = original_padding

    csv_path = OUTPUT_DIR / "white_padding_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = OUTPUT_DIR / "white_padding_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Focused comparison for the template that contains all initial-Ü cases.
    target_rows = [
        row for row in rows
        if row["template_family_id"] == TARGET_TEMPLATE
    ]
    target_summary = {}
    for condition in CONDITIONS:
        selected = [r for r in target_rows if r["condition"] == condition]
        target_summary[condition] = {
            "samples": len(selected),
            "first_character_accuracy": (
                sum(r["first_char_correct"] for r in selected) / len(selected)
                if selected else None
            ),
            "cer": (
                sum(r["character_errors"] for r in selected)
                / max(1, sum(r["reference_characters"] for r in selected))
            ),
            "exact_match_accuracy": (
                sum(r["exact_match"] for r in selected) / len(selected)
                if selected else None
            ),
            "initial_UE_samples": sum(
                r["reference_first_char"] == "Ü" for r in selected
            ),
            "initial_UE_correct": sum(
                r["reference_first_char"] == "Ü"
                and r["prediction_first_char"] == "Ü"
                for r in selected
            ),
        }
    summary["target_template_detail"] = target_summary
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nFINAL COMPARISON")
    print("=" * 72)
    for condition in CONDITIONS:
        metrics = summary["metrics"][condition]
        print(
            f"{condition:12s} | CER {metrics['cer']:.4%} | "
            f"WER {metrics['wer']:.4%} | "
            f"Exact {metrics['exact_match_accuracy']:.2%} | "
            f"First char {metrics['first_character_accuracy']:.2%}"
        )

    print(f"\nSummary: {json_path}")
    print(f"Predictions: {csv_path}")


if __name__ == "__main__":
    main()
