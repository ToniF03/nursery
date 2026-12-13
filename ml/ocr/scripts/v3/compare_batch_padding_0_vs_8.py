from __future__ import annotations

import json
import sys
from pathlib import Path

# Add repository root to Python import path
ROOT_DIR = Path(__file__).resolve().parents[4]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# Run from the repository root or execute this file directly.
ROOT_DIR = Path(__file__).resolve().parents[4]
RENDERED_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = RENDERED_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"
    / "normalization_ab" / "layer_norm" / "best_model.pt"
)
OUTPUT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "batch_padding_ab_0_vs_8.json"
)

BATCH_SIZE = 16
GUARD_VALUES = (0, 8)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collate_with_global_guard(samples: list[dict], guard_pixels: int) -> dict:
    """Pad every image to the batch maximum width plus one global guard."""
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    widths = [int(sample["width"]) for sample in samples]
    height = int(samples[0]["image"].shape[-2])
    max_width = max(widths) + guard_pixels

    images = torch.ones(
        (len(samples), 1, height, max_width),
        dtype=torch.float32,
    )

    for index, sample in enumerate(samples):
        image = sample["image"]
        width = int(sample["width"])
        if image.shape[-1] != width:
            raise ValueError(
                f"Sample image width mismatch: tensor={image.shape[-1]}, "
                f"metadata={width}"
            )
        images[index, :, :, :width] = image

    return {
        "images": images,
        "widths": torch.tensor(widths, dtype=torch.long),
        "texts": [sample["text"] for sample in samples],
    }


def decode_one(log_probs: torch.Tensor, length: int) -> str:
    """Greedy CTC decode for one sample; log_probs is [T, C]."""
    tokens = log_probs[:length].argmax(dim=-1).tolist()
    chars = []
    previous = None

    for token in tokens:
        if token != previous and token != BLANK_ID:
            chars.append(ID_TO_CHAR[token])
        previous = token

    return "".join(chars)


def edit_distance(reference: str, hypothesis: str) -> int:
    """Levenshtein distance using two rows of memory."""
    previous = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            cost = 0 if ref_char == hyp_char else 1
            current.append(
                min(
                    previous[j] + 1,       # deletion
                    current[j - 1] + 1,    # insertion
                    previous[j - 1] + cost # match/substitution
                )
            )
        previous = current

    return previous[-1]


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Device:", DEVICE)
    return model, checkpoint


def evaluate_condition(model, batches, guard_pixels: int):
    result = {
        "guard_pixels": guard_pixels,
        "samples": 0,
        "exact_matches": 0,
        "reference_characters": 0,
        "character_errors": 0,
        "blank_steps": 0,
        "total_steps": 0,
        "predictions": [],
    }

    with torch.inference_mode():
        for batch_number, samples in enumerate(batches, start=1):
            batch = collate_with_global_guard(samples, guard_pixels)
            images = batch["images"].to(DEVICE)
            widths_cpu = batch["widths"]
            widths_device = widths_cpu.to(DEVICE)

            log_probs = model(images, widths_device)
            input_lengths = model.output_lengths(widths_device)

            for index, reference in enumerate(batch["texts"]):
                valid_length = int(input_lengths[index].item())
                valid_log_probs = log_probs[:valid_length, index, :]
                prediction = decode_one(valid_log_probs, valid_length)

                errors = edit_distance(reference, prediction)
                argmax_tokens = valid_log_probs.argmax(dim=-1)
                blank_steps = int((argmax_tokens == BLANK_ID).sum().item())

                result["samples"] += 1
                result["exact_matches"] += int(reference == prediction)
                result["reference_characters"] += len(reference)
                result["character_errors"] += errors
                result["blank_steps"] += blank_steps
                result["total_steps"] += valid_length

                result["predictions"].append({
                    "reference": reference,
                    "prediction": prediction,
                    "exact_match": reference == prediction,
                    "edit_distance": errors,
                    "valid_length": valid_length,
                    "blank_steps": blank_steps,
                })

            if batch_number % 10 == 0 or batch_number == len(batches):
                print(
                    f"  guard={guard_pixels}px: "
                    f"batch {batch_number}/{len(batches)}"
                )

    result["cer"] = (
        result["character_errors"] / result["reference_characters"]
        if result["reference_characters"] else 0.0
    )
    result["exact_match_accuracy"] = (
        result["exact_matches"] / result["samples"]
        if result["samples"] else 0.0
    )
    result["blank_ratio"] = (
        result["blank_steps"] / result["total_steps"]
        if result["total_steps"] else 0.0
    )
    return result


def main():
    print("=" * 76)
    print("NURSERY OCR - BATCH PADDING A/B: 0px vs 8px")
    print("=" * 76)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
        image_height=64,
    )
    model, checkpoint = load_model()

    # Fixed order and fixed batch membership in both conditions.
    # No shuffling, dropping, or re-sampling between A and B.
    batches = [
        [dataset[index] for index in range(start, min(start + BATCH_SIZE, len(dataset)))]
        for start in range(0, len(dataset), BATCH_SIZE)
    ]

    print("Dataset:", LABELS_PATH)
    print("Validation samples:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Batches:", len(batches))
    print("Conditions:", GUARD_VALUES)
    print("Padding value: 1.0 (white)")
    print("LSTM widths: original, unpadded image widths")
    print()

    results = {}
    for guard in GUARD_VALUES:
        print(f"Evaluating global batch guard: {guard}px")
        results[str(guard)] = evaluate_condition(model, batches, guard)

    baseline = results["0"]
    guarded = results["8"]

    changed_predictions = []
    changed_argmax_steps = 0
    total_argmax_steps = 0
    total_abs_diff = 0.0
    total_logit_values = 0
    max_abs_diff = 0.0

    # Re-run both conditions batch-by-batch only to collect tensor-level
    # differences. The same model, sample order and batch membership are used.
    global_sample_index = 0
    with torch.inference_mode():
        for samples in batches:
            batch0 = collate_with_global_guard(samples, 0)
            batch8 = collate_with_global_guard(samples, 8)

            widths0 = batch0["widths"].to(DEVICE)
            widths8 = batch8["widths"].to(DEVICE)

            output0 = model(batch0["images"].to(DEVICE), widths0)
            output8 = model(batch8["images"].to(DEVICE), widths8)

            lengths = model.output_lengths(widths0)

            for index, sample in enumerate(samples):
                length = int(lengths[index].item())
                lp0 = output0[:length, index, :]
                lp8 = output8[:length, index, :]

                diff = (lp0 - lp8).abs()
                total_abs_diff += float(diff.sum().item())
                total_logit_values += diff.numel()
                max_abs_diff = max(max_abs_diff, float(diff.max().item()))

                tokens0 = lp0.argmax(dim=-1)
                tokens8 = lp8.argmax(dim=-1)
                changed = int((tokens0 != tokens8).sum().item())
                changed_argmax_steps += changed
                total_argmax_steps += length

                pred0 = baseline["predictions"][global_sample_index]["prediction"]
                pred8 = guarded["predictions"][global_sample_index]["prediction"]
                if pred0 != pred8 or changed:
                    changed_predictions.append({
                        "dataset_index": global_sample_index,
                        "reference": sample["text"],
                        "prediction_0px": pred0,
                        "prediction_8px": pred8,
                        "decoded_prediction_changed": pred0 != pred8,
                        "changed_argmax_steps": changed,
                    })
                global_sample_index += 1

    comparison = {
        "decoded_predictions_changed": sum(
            item["decoded_prediction_changed"] for item in changed_predictions
        ),
        "samples_with_any_argmax_change": sum(
            item["changed_argmax_steps"] > 0 for item in changed_predictions
        ),
        "changed_argmax_steps": changed_argmax_steps,
        "total_valid_argmax_steps": total_argmax_steps,
        "changed_argmax_ratio": (
            changed_argmax_steps / total_argmax_steps
            if total_argmax_steps else 0.0
        ),
        "mean_absolute_log_probability_difference": (
            total_abs_diff / total_logit_values
            if total_logit_values else 0.0
        ),
        "max_absolute_log_probability_difference": max_abs_diff,
        "changed_samples": changed_predictions,
    }

    output = {
        "experiment": "batch_global_padding_ab_0_vs_8",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step", "unknown"),
        "dataset": str(LABELS_PATH),
        "num_validation_samples": len(dataset),
        "batch_size": BATCH_SIZE,
        "batch_order": "sequential, identical in both conditions",
        "guard_values": list(GUARD_VALUES),
        "padding_value": 1.0,
        "padding_definition": (
            "Batch tensor width = maximum original image width in that batch "
            "+ guard_pixels. The same guard is added once to the whole batch."
        ),
        "widths_passed_to_model": "original_unpadded_widths",
        "metrics": results,
        "comparison_0px_vs_8px": comparison,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("RESULTS")
    print("=" * 76)
    for guard in GUARD_VALUES:
        item = results[str(guard)]
        print(
            f"{guard}px: CER={item['cer']:.4%} | "
            f"exact={item['exact_matches']}/{item['samples']} | "
            f"blank={item['blank_ratio']:.2%}"
        )

    print("\n0px vs 8px:")
    print(
        "Decoded predictions changed:",
        comparison["decoded_predictions_changed"],
        "/",
        len(dataset),
    )
    print(
        "Samples with argmax changes:",
        comparison["samples_with_any_argmax_change"],
        "/",
        len(dataset),
    )
    print(
        "Changed argmax steps:",
        f"{changed_argmax_steps}/{total_argmax_steps}",
        f"({comparison['changed_argmax_ratio']:.4%})",
    )
    print(
        "Mean |Δ log-prob|:",
        f"{comparison['mean_absolute_log_probability_difference']:.10f}",
    )
    print("Max |Δ log-prob|:", f"{max_abs_diff:.10f}")
    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
