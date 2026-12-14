"""
Nursery OCR - Full validation batch-invariance diagnostic.

Compares the same 1,570 validation samples when inferred:
  - individually (reference),
  - in batches of 1, 4, 8, and 16,
  - with random, similar-width, and mixed-width batch composition.

All conditions use a fixed right-side white guard of 8 pixels.
Each sample's ORIGINAL resized width is passed to the model, so the valid
CTC sequence length is unchanged. The batch canvas is max(batch widths) + 8.

Run from repository root:
    python -m ml.ocr.diagnose_batch_invariance_full

Inference only: no gradients, optimizer steps, or checkpoint writes.

Outputs:
    ml/ocr/results/v3_3_2/batch_invariance_full/
        batch_invariance_full.json
        batch_invariance_full_summary.csv
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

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
OUTPUT_DIR = PROJECT_ROOT / "ml/ocr/results/v3_3_2/batch_invariance_full"

IMAGE_HEIGHT = 64
GUARD_PIXELS = 8
BATCH_SIZES = (1, 4, 8, 16)
RANDOM_SEED = 456
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Project imports and checkpoint loading
# ---------------------------------------------------------------------------

def import_components():
    from ml.ocr.data_loader import OCRDataset
    from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
    from ml.ocr.config.charset import ID_TO_CHAR, BLANK_ID

    return OCRDataset, CRNNLayerNorm, ID_TO_CHAR, BLANK_ID


def load_checkpoint(model: torch.nn.Module, path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            state_dict = candidate
            break

    if state_dict is None and checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        state_dict = checkpoint

    if state_dict is None:
        raise KeyError(
            "Could not find weights under model_state_dict, state_dict, model, "
            "or as a plain state dictionary."
        )

    model.load_state_dict(state_dict, strict=True)
    return checkpoint


# ---------------------------------------------------------------------------
# Metrics and decoding
# ---------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def decode_greedy(
    log_probs: torch.Tensor,
    valid_length: int,
    id_to_char: dict,
    blank_id: int,
) -> str:
    path = log_probs[:valid_length].argmax(dim=-1).tolist()
    output: list[str] = []
    previous = None
    for token in path:
        token = int(token)
        if token != blank_id and token != previous:
            if token not in id_to_char:
                raise KeyError(f"Unknown character ID: {token}")
            output.append(id_to_char[token])
        previous = token
    return "".join(output)


def corpus_metrics(references: list[str], predictions: list[str]) -> dict:
    char_errors = sum(levenshtein(ref, pred)
                      for ref, pred in zip(references, predictions))
    word_errors = sum(
        levenshtein(ref.split(), pred.split())
        for ref, pred in zip(references, predictions)
    )
    reference_chars = sum(len(ref) for ref in references)
    reference_words = sum(len(ref.split()) for ref in references)
    exact = sum(ref == pred for ref, pred in zip(references, predictions))
    count = len(references)
    return {
        "samples": count,
        "character_errors": char_errors,
        "reference_characters": reference_chars,
        "cer": char_errors / max(1, reference_chars),
        "word_errors": word_errors,
        "reference_words": reference_words,
        "wer": word_errors / max(1, reference_words),
        "exact_matches": exact,
        "exact_match_rate": exact / max(1, count),
    }


# ---------------------------------------------------------------------------
# Batching and inference
# ---------------------------------------------------------------------------

def pad_sample(sample: dict, canvas_width: int) -> torch.Tensor:
    image = sample["image"]  # [1, H, W], white background = 1.0
    width = int(sample["width"])
    if canvas_width < width:
        raise ValueError(f"Canvas width {canvas_width} < image width {width}.")
    return F.pad(image, (0, canvas_width - width, 0, 0), value=1.0)


def make_batch(samples: list[dict], indices: list[int]):
    selected = [samples[index] for index in indices]
    widths = torch.tensor(
        [int(sample["width"]) for sample in selected],
        dtype=torch.long,
    )
    canvas_width = int(widths.max().item()) + GUARD_PIXELS
    images = torch.stack(
        [pad_sample(sample, canvas_width) for sample in selected],
        dim=0,
    )
    return images, widths, canvas_width


@torch.inference_mode()
def infer_one(model, sample, id_to_char, blank_id):
    width = int(sample["width"])
    image = pad_sample(sample, width + GUARD_PIXELS).unsqueeze(0).to(DEVICE)
    widths = torch.tensor([width], dtype=torch.long)
    output = model(image, widths)
    valid_length = int(model.output_lengths(widths).item())
    valid_log_probs = output[:valid_length, 0, :].detach().float().cpu()
    prediction = decode_greedy(
        valid_log_probs, valid_length, id_to_char, blank_id
    )
    return {"prediction": prediction, "log_probs": valid_log_probs}


@torch.inference_mode()
def infer_batch(model, samples, indices, id_to_char, blank_id):
    images, widths, canvas_width = make_batch(samples, indices)
    output = model(images.to(DEVICE), widths)
    lengths = model.output_lengths(widths)

    results = {}
    for batch_position, sample_index in enumerate(indices):
        valid_length = int(lengths[batch_position].item())
        valid_log_probs = (
            output[:valid_length, batch_position, :]
            .detach()
            .float()
            .cpu()
        )
        prediction = decode_greedy(
            valid_log_probs, valid_length, id_to_char, blank_id
        )
        results[sample_index] = {
            "prediction": prediction,
            "log_probs": valid_log_probs,
            "canvas_width": canvas_width,
            "valid_length": valid_length,
        }
    return results


# ---------------------------------------------------------------------------
# Batch composition
# ---------------------------------------------------------------------------

def make_groupings(samples: list[dict], batch_size: int, seed: int):
    indices = list(range(len(samples)))
    rng = random.Random(seed + batch_size)

    random_indices = indices.copy()
    rng.shuffle(random_indices)

    width_sorted = sorted(indices, key=lambda i: int(samples[i]["width"]))

    # Alternating narrowest and widest images creates deliberately mixed batches.
    mixed_indices = []
    left, right = 0, len(width_sorted) - 1
    while left <= right:
        mixed_indices.append(width_sorted[left])
        left += 1
        if left <= right:
            mixed_indices.append(width_sorted[right])
            right -= 1

    def chunks(values):
        return [
            values[start:start + batch_size]
            for start in range(0, len(values), batch_size)
        ]

    return {
        "random": chunks(random_indices),
        "similar_width": chunks(width_sorted),
        "mixed_width": chunks(mixed_indices),
    }


def compare_log_probs(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    if reference.shape != candidate.shape:
        return {
            "same_shape": False,
            "mean_abs_diff": None,
            "max_abs_diff": None,
            "changed_argmax_steps": None,
            "valid_timesteps": min(reference.shape[0], candidate.shape[0]),
        }

    difference = (reference - candidate).abs()
    changed = int(
        (reference.argmax(dim=-1) != candidate.argmax(dim=-1)).sum().item()
    )
    return {
        "same_shape": True,
        "mean_abs_diff": float(difference.mean().item()),
        "max_abs_diff": float(difference.max().item()),
        "changed_argmax_steps": changed,
        "valid_timesteps": int(reference.shape[0]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OCRDataset, CRNNLayerNorm, ID_TO_CHAR, BLANK_ID = import_components()

    if not VALIDATION_LABELS.is_file():
        raise FileNotFoundError(VALIDATION_LABELS)
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )
    samples = [dataset[index] for index in range(len(dataset))]
    count = len(samples)
    if count == 0:
        raise RuntimeError("Validation dataset is empty.")

    model = CRNNLayerNorm().to(DEVICE)
    checkpoint = load_checkpoint(model, CHECKPOINT_PATH)
    model.eval()

    print("\nNURSERY OCR - FULL VALIDATION BATCH-INVARIANCE TEST")
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"Checkpoint seed: {checkpoint.get('seed')}")
    print(f"Validation samples: {count}")
    print(f"Batch sizes: {list(BATCH_SIZES)}")
    print(f"Fixed right guard: {GUARD_PIXELS}px")
    print("Groupings: random, similar_width, mixed_width")
    print("Inference only: no gradients or parameter updates.")

    # Reference: each image inferred alone with exactly width + 8 canvas.
    print("\nComputing single-image reference predictions...")
    reference_results = []
    for index, sample in enumerate(samples):
        reference_results.append(
            infer_one(model, sample, ID_TO_CHAR, BLANK_ID)
        )
        if (index + 1) % 100 == 0 or index + 1 == count:
            print(f"  Reference: {index + 1}/{count}")

    references = [sample["text"] for sample in samples]
    reference_predictions = [
        result["prediction"] for result in reference_results
    ]
    reference_metrics = corpus_metrics(references, reference_predictions)

    all_rows = []
    summaries = {}

    for batch_size in BATCH_SIZES:
        summaries[str(batch_size)] = {}

        # Batch size 1 has no meaningful composition differences. Run it once.
        grouping_names = (
            ["random"] if batch_size == 1
            else ["random", "similar_width", "mixed_width"]
        )

        for grouping_name in grouping_names:
            groups = make_groupings(
                samples, batch_size, RANDOM_SEED
            )[grouping_name]

            batch_predictions: list[str | None] = [None] * count
            sample_comparisons = []
            processed = 0

            for group_number, group in enumerate(groups, start=1):
                batch_results = infer_batch(
                    model, samples, group, ID_TO_CHAR, BLANK_ID
                )

                for sample_index in group:
                    batch_result = batch_results[sample_index]
                    reference_result = reference_results[sample_index]
                    prediction = batch_result["prediction"]
                    batch_predictions[sample_index] = prediction

                    comparison = compare_log_probs(
                        reference_result["log_probs"],
                        batch_result["log_probs"],
                    )
                    reference_prediction = reference_result["prediction"]
                    reference = references[sample_index]
                    char_errors = levenshtein(reference, prediction)

                    row = {
                        "dataset_index": sample_index,
                        "batch_size": batch_size,
                        "grouping": grouping_name,
                        "guard_px": GUARD_PIXELS,
                        "image_width": int(samples[sample_index]["width"]),
                        "batch_canvas_width": batch_result["canvas_width"],
                        "valid_timesteps": batch_result["valid_length"],
                        "reference": reference,
                        "single_prediction": reference_prediction,
                        "batch_prediction": prediction,
                        "single_equals_batch_prediction": (
                            reference_prediction == prediction
                        ),
                        "batch_exact_match": prediction == reference,
                        "batch_char_errors": char_errors,
                        "logits_same_shape": comparison["same_shape"],
                        "logits_mean_abs_diff": comparison["mean_abs_diff"],
                        "logits_max_abs_diff": comparison["max_abs_diff"],
                        "changed_argmax_steps": comparison[
                            "changed_argmax_steps"
                        ],
                    }
                    all_rows.append(row)
                    sample_comparisons.append(row)
                    processed += 1

                if group_number % 25 == 0 or group_number == len(groups):
                    print(
                        f"  batch={batch_size:>2}, {grouping_name}: "
                        f"{processed}/{count}"
                    )

            if any(prediction is None for prediction in batch_predictions):
                raise RuntimeError(
                    f"Grouping {grouping_name} at batch size {batch_size} "
                    "did not process every validation sample."
                )

            predictions = [str(value) for value in batch_predictions]
            metrics = corpus_metrics(references, predictions)

            valid_comparisons = [
                row for row in sample_comparisons
                if row["logits_same_shape"]
                and row["logits_mean_abs_diff"] is not None
            ]
            summaries[str(batch_size)][grouping_name] = {
                **metrics,
                "prediction_matches_single": sum(
                    row["single_equals_batch_prediction"]
                    for row in sample_comparisons
                ),
                "prediction_match_rate": sum(
                    row["single_equals_batch_prediction"]
                    for row in sample_comparisons
                ) / count,
                "samples_with_changed_argmax": sum(
                    (row["changed_argmax_steps"] or 0) > 0
                    for row in valid_comparisons
                ),
                "mean_logits_abs_diff": (
                    sum(row["logits_mean_abs_diff"]
                        for row in valid_comparisons)
                    / max(1, len(valid_comparisons))
                ),
                "max_logits_abs_diff": max(
                    (row["logits_max_abs_diff"]
                     for row in valid_comparisons),
                    default=0.0,
                ),
            }

    output = {
        "config": {
            "dataset_dir": str(DATASET_DIR),
            "validation_labels": str(VALIDATION_LABELS),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_seed": checkpoint.get("seed"),
            "device": str(DEVICE),
            "image_height": IMAGE_HEIGHT,
            "validation_samples": count,
            "batch_sizes": list(BATCH_SIZES),
            "guard_pixels": GUARD_PIXELS,
            "random_seed": RANDOM_SEED,
        },
        "single_image_reference": reference_metrics,
        "batch_summaries": summaries,
        "results": all_rows,
        "notes": [
            "All validation samples are evaluated; no subset sampling is used.",
            "Every condition uses a fixed right-side white guard of 8 pixels.",
            "Each sample's original resized width is passed to model.forward.",
            "Batch canvas width is max(original widths in batch) + 8 pixels.",
            "Log probabilities are compared only over each sample's valid CTC timesteps.",
            "Small floating-point differences may occur across batch shapes.",
            "The model is in eval mode and torch.inference_mode is used.",
            "No model parameters or checkpoint files are modified.",
        ],
    }

    json_path = OUTPUT_DIR / "batch_invariance_full.json"
    csv_path = OUTPUT_DIR / "batch_invariance_full_summary.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    summary_rows = []
    for batch_size, groupings in summaries.items():
        for grouping_name, values in groupings.items():
            summary_rows.append({
                "batch_size": int(batch_size),
                "grouping": grouping_name,
                **values,
            })

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        if summary_rows:
            writer = csv.DictWriter(
                handle, fieldnames=list(summary_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\nSINGLE-IMAGE REFERENCE")
    print(
        f"CER={reference_metrics['cer'] * 100:.4f}% | "
        f"WER={reference_metrics['wer'] * 100:.4f}% | "
        f"Exact={reference_metrics['exact_matches']}/{count} "
        f"({reference_metrics['exact_match_rate'] * 100:.2f}%)"
    )

    print("\nFULL VALIDATION BATCH-INVARIANCE SUMMARY")
    print("-" * 115)
    for batch_size, groupings in summaries.items():
        for grouping_name, values in groupings.items():
            print(
                f"batch={int(batch_size):>2} | {grouping_name:<13} | "
                f"same prediction={values['prediction_matches_single']}/{count} "
                f"({values['prediction_match_rate'] * 100:.2f}%) | "
                f"changed-argmax samples="
                f"{values['samples_with_changed_argmax']} | "
                f"mean |Δlogp|={values['mean_logits_abs_diff']:.8f} | "
                f"CER={values['cer'] * 100:.4f}% | "
                f"WER={values['wer'] * 100:.4f}% | "
                f"exact={values['exact_matches']}/{count}"
            )

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved summary CSV: {csv_path}")
    print("Done. No model parameters were changed.")


if __name__ == "__main__":
    main()
