"""
Nursery OCR - Batch invariance and right-padding diagnostic.

Purpose
-------
For the same validation images, compare inference:
  1. one image at a time,
  2. in batches with similarly sized images,
  3. in batches mixing short and wide images.

For each setup, sweep right-side white guard padding: 0, 4, 8, 16 px.

The model always receives each sample's ORIGINAL image width for
pack_padded_sequence / CTC output lengths. Only the image tensor canvas changes.

Run from repository root:
    python -m ml.ocr.diagnose_batch_invariance

Inference only. No gradients, optimizer, or checkpoint writes.

Outputs:
    ml/ocr/results/v3_3_2/batch_invariance/
        batch_invariance.json
        batch_invariance_samples.csv
        batch_invariance_summary.csv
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
OUTPUT_DIR = PROJECT_ROOT / "ml/ocr/results/v3_3_2/batch_invariance"

IMAGE_HEIGHT = 64
NUM_SAMPLES = 100
BATCH_SIZE = 8
RANDOM_SEED = 456
GUARD_PIXELS = (0, 4, 8, 16)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

def import_components():
    # These imports match the current project layout used by the OCR model.
    from ml.ocr.data_loader import OCRDataset
    from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
    from ml.ocr.config.charset import ID_TO_CHAR, BLANK_ID

    return OCRDataset, CRNNLayerNorm, ID_TO_CHAR, BLANK_ID


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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

    if state_dict is None:
        # Some checkpoints are plain state dictionaries.
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            state_dict = checkpoint

    if state_dict is None:
        raise KeyError(
            "Could not find model weights. Expected model_state_dict, "
            "state_dict, model, or a plain state dictionary."
        )

    model.load_state_dict(state_dict, strict=True)
    return checkpoint


def levenshtein(a: str, b: str) -> int:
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


def decode_greedy(log_probs: torch.Tensor, valid_length: int, id_to_char: dict, blank_id: int) -> str:
    """
    Decode one sample from [T, C] log probabilities using standard CTC
    greedy collapse: argmax, merge consecutive repeats, remove blanks.
    """
    path = log_probs[:valid_length].argmax(dim=-1).tolist()
    output = []
    previous = None

    for token in path:
        token = int(token)
        if token != blank_id and token != previous:
            if token not in id_to_char:
                raise KeyError(f"Unknown character ID in decoder: {token}")
            output.append(id_to_char[token])
        previous = token

    return "".join(output)


def pad_sample(sample: dict, canvas_width: int) -> torch.Tensor:
    image = sample["image"]  # [1, H, W]
    width = int(sample["width"])
    if canvas_width < width:
        raise ValueError(f"Canvas {canvas_width} is narrower than image {width}.")
    return F.pad(image, (0, canvas_width - width, 0, 0), value=1.0)


def make_batch(samples: list[dict], guard: int):
    max_width = max(int(sample["width"]) for sample in samples)
    canvas_width = max_width + guard

    images = torch.stack(
        [pad_sample(sample, canvas_width) for sample in samples],
        dim=0,
    )
    widths = torch.tensor(
        [int(sample["width"]) for sample in samples],
        dtype=torch.long,
    )
    return images, widths, canvas_width


def make_groupings(samples: list[dict], seed: int):
    """
    Every selected sample appears exactly once in each grouping:
      random: shuffled chunks,
      similar_width: neighboring widths,
      mixed_width: short and wide samples deliberately mixed.
    """
    count = len(samples)
    indices = list(range(count))

    rng = random.Random(seed)
    random_indices = indices.copy()
    rng.shuffle(random_indices)

    width_sorted = sorted(indices, key=lambda i: int(samples[i]["width"]))
    similar_groups = [
        width_sorted[i:i + BATCH_SIZE]
        for i in range(0, count, BATCH_SIZE)
    ]

    # Interleave low and high widths, then form batches.
    low_high = []
    left, right = 0, len(width_sorted) - 1
    while left <= right:
        low_high.append(width_sorted[left])
        left += 1
        if left <= right:
            low_high.append(width_sorted[right])
            right -= 1
    mixed_groups = [
        low_high[i:i + BATCH_SIZE]
        for i in range(0, count, BATCH_SIZE)
    ]

    random_groups = [
        random_indices[i:i + BATCH_SIZE]
        for i in range(0, count, BATCH_SIZE)
    ]

    return {
        "random_batch": random_groups,
        "similar_width_batch": similar_groups,
        "mixed_width_batch": mixed_groups,
    }


def run_single(model, sample, guard, id_to_char, blank_id):
    width = int(sample["width"])
    canvas_width = width + guard
    image = pad_sample(sample, canvas_width).unsqueeze(0).to(DEVICE)
    widths = torch.tensor([width], dtype=torch.long)

    output = model(image, widths)
    valid_length = int(model.output_lengths(widths).item())
    valid_output = output[:valid_length, 0, :].detach().float().cpu()

    prediction = decode_greedy(valid_output, valid_length, id_to_char, blank_id)
    return valid_output, prediction, valid_length, canvas_width


def run_group(model, samples, indices, guard, id_to_char, blank_id):
    group_samples = [samples[i] for i in indices]
    images, widths, canvas_width = make_batch(group_samples, guard)

    images = images.to(DEVICE)
    output = model(images, widths)
    lengths = model.output_lengths(widths)

    result = {}
    for batch_position, sample_index in enumerate(indices):
        valid_length = int(lengths[batch_position].item())
        valid_output = (
            output[:valid_length, batch_position, :]
            .detach()
            .float()
            .cpu()
        )
        prediction = decode_greedy(
            valid_output,
            valid_length,
            id_to_char,
            blank_id,
        )
        result[sample_index] = {
            "log_probs": valid_output,
            "prediction": prediction,
            "valid_length": valid_length,
            "canvas_width": canvas_width,
        }
    return result


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    if reference.shape != candidate.shape:
        return {
            "same_shape": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "mean_abs_diff": None,
            "max_abs_diff": None,
            "changed_argmax_steps": None,
            "changed_argmax_ratio": None,
        }

    difference = (reference - candidate).abs()
    ref_argmax = reference.argmax(dim=-1)
    candidate_argmax = candidate.argmax(dim=-1)
    changed = int((ref_argmax != candidate_argmax).sum().item())
    total = int(ref_argmax.numel())

    return {
        "same_shape": True,
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "mean_abs_diff": float(difference.mean().item()),
        "max_abs_diff": float(difference.max().item()),
        "changed_argmax_steps": changed,
        "changed_argmax_ratio": changed / max(1, total),
    }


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

    count = min(NUM_SAMPLES, len(dataset))
    rng = random.Random(RANDOM_SEED)
    selected_indices = sorted(rng.sample(range(len(dataset)), count))
    samples = [dataset[index] for index in selected_indices]

    model = CRNNLayerNorm().to(DEVICE)
    checkpoint = load_checkpoint(model, CHECKPOINT_PATH)
    model.eval()

    checkpoint_epoch = checkpoint.get("epoch")
    checkpoint_seed = checkpoint.get("seed")

    print("\nNURSERY OCR - BATCH INVARIANCE DIAGNOSTIC")
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint epoch: {checkpoint_epoch}")
    print(f"Checkpoint seed: {checkpoint_seed}")
    print(f"Validation samples: {len(dataset)}")
    print(f"Selected samples: {count}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Right guard sweep: {list(GUARD_PIXELS)}")
    print("Comparisons: single vs random / similar-width / mixed-width batches")
    print("Inference only: no model parameters will be modified.")

    groupings = make_groupings(samples, RANDOM_SEED)

    # Cache single-image reference outputs for every sample and guard.
    single_cache = {}
    for guard in GUARD_PIXELS:
        for local_index, sample in enumerate(samples):
            output, prediction, valid_length, canvas_width = run_single(
                model, sample, guard, ID_TO_CHAR, BLANK_ID
            )
            single_cache[(guard, local_index)] = {
                "log_probs": output,
                "prediction": prediction,
                "valid_length": valid_length,
                "canvas_width": canvas_width,
            }
        print(f"Completed single-image inference with guard={guard}px")

    rows = []
    # Each context is evaluated for every guard.
    for grouping_name, groups in groupings.items():
        for guard in GUARD_PIXELS:
            batch_results = {}
            for group in groups:
                group_results = run_group(
                    model,
                    samples,
                    group,
                    guard,
                    ID_TO_CHAR,
                    BLANK_ID,
                )
                batch_results.update(group_results)

            if len(batch_results) != count:
                raise RuntimeError(
                    f"{grouping_name} covered {len(batch_results)} samples, "
                    f"expected {count}."
                )

            for local_index, sample in enumerate(samples):
                single = single_cache[(guard, local_index)]
                batched = batch_results[local_index]

                reference = sample["text"]
                prediction = batched["prediction"]
                single_prediction = single["prediction"]

                logit_comparison = compare_logits(
                    single["log_probs"],
                    batched["log_probs"],
                )

                char_errors = levenshtein(reference, prediction)
                rows.append({
                    "dataset_index": selected_indices[local_index],
                    "grouping": grouping_name,
                    "guard_px": guard,
                    "image_width": int(sample["width"]),
                    "batch_canvas_width": batched["canvas_width"],
                    "valid_timesteps": batched["valid_length"],
                    "reference": reference,
                    "single_prediction": single_prediction,
                    "batch_prediction": prediction,
                    "single_exact_match": single_prediction == reference,
                    "batch_exact_match": prediction == reference,
                    "single_equals_batch_prediction": (
                        single_prediction == prediction
                    ),
                    "batch_cer": char_errors / max(1, len(reference)),
                    "batch_char_errors": char_errors,
                    "logits_same_shape": logit_comparison["same_shape"],
                    "logits_mean_abs_diff": logit_comparison["mean_abs_diff"],
                    "logits_max_abs_diff": logit_comparison["max_abs_diff"],
                    "changed_argmax_steps": logit_comparison["changed_argmax_steps"],
                    "changed_argmax_ratio": logit_comparison["changed_argmax_ratio"],
                })

            print(
                f"Completed {grouping_name}, guard={guard}px "
                f"({count} samples)"
            )

    # Guard effect in single-image inference, compared with guard=8.
    guard_effects = []
    for local_index, sample in enumerate(samples):
        reference = single_cache[(8, local_index)]
        for guard in GUARD_PIXELS:
            candidate = single_cache[(guard, local_index)]
            comparison = compare_logits(
                reference["log_probs"],
                candidate["log_probs"],
            )
            guard_effects.append({
                "dataset_index": selected_indices[local_index],
                "guard_px": guard,
                "reference_guard_px": 8,
                "prediction": candidate["prediction"],
                "reference_prediction": reference["prediction"],
                "prediction_matches_guard8": (
                    candidate["prediction"] == reference["prediction"]
                ),
                **comparison,
            })

    summary = {}
    for grouping_name in groupings:
        summary[grouping_name] = {}
        for guard in GUARD_PIXELS:
            subset = [
                row for row in rows
                if row["grouping"] == grouping_name
                and row["guard_px"] == guard
            ]
            valid_logit_rows = [
                row for row in subset
                if row["logits_same_shape"]
                and row["logits_mean_abs_diff"] is not None
            ]
            summary[grouping_name][str(guard)] = {
                "samples": len(subset),
                "prediction_matches_single": sum(
                    row["single_equals_batch_prediction"] for row in subset
                ),
                "prediction_match_rate": sum(
                    row["single_equals_batch_prediction"] for row in subset
                ) / max(1, len(subset)),
                "batch_exact_matches": sum(
                    row["batch_exact_match"] for row in subset
                ),
                "batch_exact_match_rate": sum(
                    row["batch_exact_match"] for row in subset
                ) / max(1, len(subset)),
                "mean_batch_cer": sum(
                    row["batch_cer"] for row in subset
                ) / max(1, len(subset)),
                "samples_with_changed_argmax": sum(
                    (row["changed_argmax_steps"] or 0) > 0
                    for row in subset
                ),
                "mean_changed_argmax_ratio": sum(
                    row["changed_argmax_ratio"] or 0.0
                    for row in valid_logit_rows
                ) / max(1, len(valid_logit_rows)),
                "mean_logits_abs_diff": sum(
                    row["logits_mean_abs_diff"] or 0.0
                    for row in valid_logit_rows
                ) / max(1, len(valid_logit_rows)),
                "max_logits_abs_diff": max(
                    (row["logits_max_abs_diff"] or 0.0 for row in valid_logit_rows),
                    default=0.0,
                ),
            }

    guard_summary = {}
    for guard in GUARD_PIXELS:
        subset = [row for row in guard_effects if row["guard_px"] == guard]
        guard_summary[str(guard)] = {
            "samples": len(subset),
            "prediction_matches_guard8": sum(
                row["prediction_matches_guard8"] for row in subset
            ),
            "prediction_match_rate": sum(
                row["prediction_matches_guard8"] for row in subset
            ) / max(1, len(subset)),
            "samples_with_changed_argmax": sum(
                (row["changed_argmax_steps"] or 0) > 0 for row in subset
            ),
            "mean_changed_argmax_ratio": sum(
                row["changed_argmax_ratio"] or 0.0 for row in subset
            ) / max(1, len(subset)),
            "mean_logits_abs_diff": sum(
                row["mean_abs_diff"] or 0.0 for row in subset
            ) / max(1, len(subset)),
            "max_logits_abs_diff": max(
                (row["max_abs_diff"] or 0.0 for row in subset),
                default=0.0,
            ),
        }

    output = {
        "config": {
            "dataset_dir": str(DATASET_DIR),
            "validation_labels": str(VALIDATION_LABELS),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_seed": checkpoint_seed,
            "device": str(DEVICE),
            "image_height": IMAGE_HEIGHT,
            "selected_samples": count,
            "selected_dataset_indices": selected_indices,
            "batch_size": BATCH_SIZE,
            "guard_pixels": list(GUARD_PIXELS),
            "random_seed": RANDOM_SEED,
            "comparison": (
                "single-image inference vs batch inference with same "
                "sample width and original sequence length"
            ),
        },
        "batch_summary": summary,
        "guard_summary_vs_8px": guard_summary,
        "guard_effects": guard_effects,
        "results": rows,
        "notes": [
            "The original image width is passed to the model in every condition.",
            "Only right-side white canvas padding changes.",
            "Every sample is evaluated individually and in three deterministic batch groupings.",
            "The model is in eval mode; no gradients or parameter updates occur.",
            "Log probabilities are compared only over each sample's valid CTC timesteps.",
            "Small floating-point differences may occur between single and batched kernels; argmax and decoded-text changes are reported separately.",
        ],
    }

    json_path = OUTPUT_DIR / "batch_invariance.json"
    sample_csv_path = OUTPUT_DIR / "batch_invariance_samples.csv"
    summary_csv_path = OUTPUT_DIR / "batch_invariance_summary.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    sample_fields = list(rows[0].keys()) if rows else []
    with sample_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sample_fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for grouping_name, guards in summary.items():
        for guard, values in guards.items():
            summary_rows.append({
                "grouping": grouping_name,
                "guard_px": guard,
                **values,
            })

    with summary_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()) if summary_rows else [],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSUMMARY: BATCH COMPOSITION")
    print("-" * 100)
    for grouping_name, guards in summary.items():
        print(f"\n{grouping_name}")
        for guard, values in guards.items():
            print(
                f" guard={int(guard):>2}px | "
                f"same prediction={values['prediction_matches_single']}/{values['samples']} "
                f"({values['prediction_match_rate'] * 100:.2f}%) | "
                f"changed argmax samples={values['samples_with_changed_argmax']} | "
                f"mean |Δlogp|={values['mean_logits_abs_diff']:.8f} | "
                f"batch CER={values['mean_batch_cer'] * 100:.4f}%"
            )

    print("\nSUMMARY: GUARD EFFECT IN SINGLE-IMAGE INFERENCE (reference=8px)")
    print("-" * 100)
    for guard, values in guard_summary.items():
        print(
            f" guard={int(guard):>2}px | "
            f"same prediction as 8px={values['prediction_matches_guard8']}/"
            f"{values['samples']} ({values['prediction_match_rate'] * 100:.2f}%) | "
            f"changed argmax samples={values['samples_with_changed_argmax']} | "
            f"mean |Δlogp|={values['mean_logits_abs_diff']:.8f}"
        )

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved sample CSV: {sample_csv_path}")
    print(f"Saved summary CSV: {summary_csv_path}")
    print("\nDone. No model parameters were changed.")


if __name__ == "__main__":
    main()
