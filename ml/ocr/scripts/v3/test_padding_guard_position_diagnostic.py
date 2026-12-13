from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

RENDERED_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = RENDERED_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml" / "ocr" / "checkpoints" / "v3_3_2"
    / "normalization_ab" / "layer_norm" / "best_model.pt"
)

OUTPUT_PATH = (
    ROOT_DIR
    / "ml" / "ocr" / "results" / "v3_3_2"
    / "padding_guard_sweep.json"
)

NUM_SAMPLES = 100
RANDOM_SEED = 42

# All guard values are multiples of 4. This preserves the horizontal
# max-pooling phase and avoids mixing padding amount with pooling alignment.
GUARD_PIXELS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
REFERENCE_GUARD = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Helpers
# ============================================================

def load_model() -> CRNNLayerNorm:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Device:", DEVICE)
    return model


def pad_right(image: torch.Tensor, pixels: int) -> torch.Tensor:
    if pixels < 0:
        raise ValueError(f"Padding must be non-negative, got {pixels}")
    if pixels == 0:
        return image
    return F.pad(image, (0, pixels, 0, 0), mode="constant", value=1.0)


def compare_tensors(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Tensor shape mismatch: {reference.shape} vs {candidate.shape}"
        )

    diff = (reference - candidate).abs()
    ref_classes = reference.argmax(dim=-1)
    candidate_classes = candidate.argmax(dim=-1)
    changed_steps = int((ref_classes != candidate_classes).sum().item())
    total_steps = int(ref_classes.numel())

    return {
        "mean_absolute_difference": float(diff.mean().item()),
        "max_absolute_difference": float(diff.max().item()),
        "changed_argmax_steps": changed_steps,
        "total_steps": total_steps,
        "changed_argmax_ratio": changed_steps / total_steps if total_steps else 0.0,
        "exact_tensor_match": bool(torch.equal(reference, candidate)),
    }


def predict(model, image: torch.Tensor, original_width: int):
    # Crucial: pass the ORIGINAL width, not the padded width.
    # This keeps the valid packed-LSTM sequence length identical.
    widths = torch.tensor([original_width], dtype=torch.long, device="cpu")
    output = model(image.unsqueeze(0).to(DEVICE), widths)
    valid_length = int(model.output_lengths(widths).item())

    valid_output = output[:valid_length, 0, :].detach().cpu()
    prediction = ctc_greedy_decode(
        output,
        torch.tensor([valid_length], dtype=torch.long),
    )[0]
    return valid_output, prediction, valid_length


def choose_indices(dataset_size: int) -> list[int]:
    count = min(NUM_SAMPLES, dataset_size)
    rng = random.Random(RANDOM_SEED)
    return sorted(rng.sample(range(dataset_size), count))


# ============================================================
# Experiment
# ============================================================

def main() -> None:
    print("=" * 78)
    print("NURSERY OCR - RIGHT PADDING GUARD SWEEP")
    print("=" * 78)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
        image_height=64,
    )
    model = load_model()
    selected_indices = choose_indices(len(dataset))

    print(f"Validation samples: {len(dataset)}")
    print(f"Selected samples:   {len(selected_indices)}")
    print(f"Guard values:       {GUARD_PIXELS}")
    print(f"Reference guard:    {REFERENCE_GUARD}px")
    print("Padding value:      1.0 (white)")
    print("LSTM width:         original, unpadded image width")
    print()

    sample_results = []

    with torch.inference_mode():
        for sample_number, sample_index in enumerate(selected_indices, start=1):
            sample = dataset[sample_index]
            image = sample["image"].to(DEVICE)
            original_width = int(sample["width"])

            outputs = {}
            predictions = {}
            valid_lengths = {}

            for guard in GUARD_PIXELS:
                padded = pad_right(image, guard)
                log_probs, prediction, valid_length = predict(
                    model,
                    padded,
                    original_width,
                )
                outputs[guard] = log_probs
                predictions[guard] = prediction
                valid_lengths[guard] = valid_length

            if len(set(valid_lengths.values())) != 1:
                raise AssertionError(
                    f"Valid sequence length changed for sample {sample_index}: "
                    f"{valid_lengths}"
                )

            reference_output = outputs[REFERENCE_GUARD]
            reference_prediction = predictions[REFERENCE_GUARD]
            no_guard_output = outputs[0]
            no_guard_prediction = predictions[0]

            # Detailed per-timestep comparison for the key 0px vs 8px case.
            # The sequence length is identical because the original image width
            # is passed to the model for every padded variant.
            zero_classes = outputs[0].argmax(dim=-1)
            eight_classes = outputs[8].argmax(dim=-1)
            changed_positions = torch.nonzero(
                zero_classes != eight_classes, as_tuple=False
            ).flatten().tolist()

            timestep_changes_vs_8px = []
            valid_length = valid_lengths[0]
            for timestep in changed_positions:
                timestep_changes_vs_8px.append({
                    "timestep": int(timestep),
                    "normalized_position": (
                        float(timestep / max(valid_length - 1, 1))
                    ),
                    # Approximate horizontal distance from the right edge
                    # in input-image pixels. CNN stride is 4.
                    "approx_pixels_from_right_edge": int(
                        max(valid_length - 1 - timestep, 0) * 4
                    ),
                    "class_id_without_guard": int(zero_classes[timestep].item()),
                    "class_id_with_8px_guard": int(eight_classes[timestep].item()),
                })

            conditions = []
            for guard in GUARD_PIXELS:
                metrics_vs_no_guard = compare_tensors(
                    no_guard_output,
                    outputs[guard],
                )
                metrics_vs_reference = compare_tensors(
                    reference_output,
                    outputs[guard],
                )

                conditions.append({
                    "guard_pixels": guard,
                    "cnn_input_width": original_width + guard,
                    "prediction": predictions[guard],
                    "prediction_changed_vs_no_guard": (
                        predictions[guard] != no_guard_prediction
                    ),
                    "prediction_changed_vs_32px_reference": (
                        predictions[guard] != reference_prediction
                    ),
                    "vs_no_guard": metrics_vs_no_guard,
                    "vs_32px_reference": metrics_vs_reference,
                })

            sample_results.append({
                "dataset_index": sample_index,
                "original_width": original_width,
                "valid_sequence_length": valid_lengths[0],
                "reference_text": sample["text"],
                "no_guard_prediction": no_guard_prediction,
                "reference_32px_prediction": reference_prediction,
                "argmax_changes_0px_vs_8px": timestep_changes_vs_8px,
                "num_argmax_changes_0px_vs_8px": len(timestep_changes_vs_8px),
                "conditions": conditions,
            })

            changed_vs_none = sum(
                c["vs_no_guard"]["changed_argmax_steps"] > 0
                for c in conditions
            )
            print(
                f"[{sample_number:03d}/{len(selected_indices):03d}] "
                f"sample={sample_index:4d} width={original_width:4d} "
                f"changed_conditions_vs_0px={changed_vs_none}/{len(GUARD_PIXELS)}"
            )

    # ------------------------------------------------------------
    # Aggregate metrics by guard size
    # ------------------------------------------------------------

    summary = {}
    for guard in GUARD_PIXELS:
        entries = [
            condition
            for sample in sample_results
            for condition in sample["conditions"]
            if condition["guard_pixels"] == guard
        ]

        no_guard_metrics = [entry["vs_no_guard"] for entry in entries]
        reference_metrics = [entry["vs_32px_reference"] for entry in entries]

        total_steps = sum(m["total_steps"] for m in no_guard_metrics)
        changed_steps = sum(m["changed_argmax_steps"] for m in no_guard_metrics)

        summary[str(guard)] = {
            "samples": len(entries),
            "samples_with_prediction_change_vs_no_guard": sum(
                entry["prediction_changed_vs_no_guard"] for entry in entries
            ),
            "samples_with_any_argmax_change_vs_no_guard": sum(
                m["changed_argmax_steps"] > 0 for m in no_guard_metrics
            ),
            "mean_absolute_difference_vs_no_guard": (
                sum(m["mean_absolute_difference"] for m in no_guard_metrics)
                / max(len(no_guard_metrics), 1)
            ),
            "max_absolute_difference_vs_no_guard": max(
                (m["max_absolute_difference"] for m in no_guard_metrics),
                default=0.0,
            ),
            "changed_argmax_steps_vs_no_guard": changed_steps,
            "total_argmax_steps": total_steps,
            "changed_argmax_ratio_vs_no_guard": (
                changed_steps / total_steps if total_steps else 0.0
            ),
            "all_tensors_exactly_equal_to_no_guard": all(
                m["exact_tensor_match"] for m in no_guard_metrics
            ),
            "samples_with_prediction_change_vs_32px": sum(
                entry["prediction_changed_vs_32px_reference"] for entry in entries
            ),
            "samples_with_any_argmax_change_vs_32px": sum(
                m["changed_argmax_steps"] > 0 for m in reference_metrics
            ),
            "mean_absolute_difference_vs_32px": (
                sum(m["mean_absolute_difference"] for m in reference_metrics)
                / max(len(reference_metrics), 1)
            ),
            "max_absolute_difference_vs_32px": max(
                (m["max_absolute_difference"] for m in reference_metrics),
                default=0.0,
            ),
            "all_tensors_exactly_equal_to_32px": all(
                m["exact_tensor_match"] for m in reference_metrics
            ),
        }

    output = {
        "experiment": "right_padding_guard_sweep",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": 2950,
        "dataset": str(LABELS_PATH),
        "num_validation_samples": len(dataset),
        "num_selected_samples": len(selected_indices),
        "random_seed": RANDOM_SEED,
        "guard_pixels": GUARD_PIXELS,
        "reference_guard_pixels": REFERENCE_GUARD,
        "padding_value": 1.0,
        "width_passed_to_model": "original_unpadded_width",
        "note": (
            "All guard sizes are multiples of 4 to preserve the horizontal "
            "max-pooling phase. Each sample is evaluated individually. "
            "Only valid output timesteps are compared. For each sample, "
            "the script also records every timestep where the argmax class "
            "differs between 0px and 8px guard padding. The distance from "
            "the right edge is approximate (4 input pixels per output step)."
        ),
        "summary": summary,
        "samples": sample_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(
        "Guard | Pred. changes vs 0px | Argmax steps changed | "
        "Mean abs diff vs 0px | Pred. changes vs 32px"
    )
    for guard in GUARD_PIXELS:
        item = summary[str(guard)]
        print(
            f"{guard:>5}px | "
            f"{item['samples_with_prediction_change_vs_no_guard']:>3}/{len(selected_indices):<3} "
            f"| {item['changed_argmax_steps_vs_no_guard']:>6}/"
            f"{item['total_argmax_steps']:<6} | "
            f"{item['mean_absolute_difference_vs_no_guard']:.8f} "
            f"| {item['samples_with_prediction_change_vs_32px']:>3}/"
            f"{len(selected_indices):<3}"
        )

    changed_samples = [
        sample for sample in sample_results
        if sample["num_argmax_changes_0px_vs_8px"] > 0
    ]
    all_changes = [
        change
        for sample in sample_results
        for change in sample["argmax_changes_0px_vs_8px"]
    ]

    print("\n0px vs 8px positional diagnostic")
    print("Samples with changed argmax:", len(changed_samples))
    print("Total changed timesteps:", len(all_changes))
    if all_changes:
        distances = [
            item["approx_pixels_from_right_edge"] for item in all_changes
        ]
        print(
            "Approx. distance from right edge (input px): "
            f"min={min(distances)}, median={sorted(distances)[len(distances)//2]}, "
            f"max={max(distances)}"
        )
        print("First 20 changes:")
        printed = 0
        for sample in sample_results:
            for change in sample["argmax_changes_0px_vs_8px"]:
                print(
                    f"  sample={sample['dataset_index']} "
                    f"t={change['timestep']}/"
                    f"{sample['valid_sequence_length'] - 1} "
                    f"right_edge~{change['approx_pixels_from_right_edge']}px "
                    f"class={change['class_id_without_guard']}->"
                    f"{change['class_id_with_8px_guard']}"
                )
                printed += 1
                if printed >= 20:
                    break
            if printed >= 20:
                break

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
