from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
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
    / "padding_guard_validation.json"
)

NUM_SAMPLES = 100
RANDOM_SEED = 42

# The guard is present in every condition. Extra padding simulates
# different amounts of right-side batch padding.
BASE_GUARD_PIXELS = 32
EXTRA_PADDING_DELTAS = [0, 32, 64, 128, 256, 512]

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

    return F.pad(
        image,
        (0, pixels, 0, 0),
        mode="constant",
        value=1.0,
    )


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
        "changed_argmax_ratio": (
            changed_steps / total_steps if total_steps else 0.0
        ),
        "exact_tensor_match": bool(torch.equal(reference, candidate)),
    }


def predict(model, image: torch.Tensor, width: int) -> tuple[torch.Tensor, str, int]:
    widths = torch.tensor([width], dtype=torch.long, device="cpu")
    output = model(image.unsqueeze(0).to(DEVICE), widths)
    valid_length = int(model.output_lengths(widths).item())

    valid_output = output[:valid_length, 0, :]
    prediction = ctc_greedy_decode(
        output,
        torch.tensor([valid_length], dtype=torch.long),
    )[0]

    return valid_output.detach().cpu(), prediction, valid_length


def choose_indices(dataset_size: int) -> list[int]:
    count = min(NUM_SAMPLES, dataset_size)
    rng = random.Random(RANDOM_SEED)
    indices = sorted(rng.sample(range(dataset_size), count))
    return indices


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    print("=" * 76)
    print("NURSERY OCR - 32 PX GUARD VALIDATION")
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

    model = load_model()

    selected_indices = choose_indices(len(dataset))

    # Determine the widest sample without keeping every decoded image
    # in RAM. OCRDataset returns a freshly loaded tensor on each access.
    dataset_widths = [
        int(dataset[index]["width"])
        for index in range(len(dataset))
    ]
    widest_index = max(
        range(len(dataset_widths)),
        key=dataset_widths.__getitem__,
    )
    widest_sample = dataset[widest_index]

    print(f"Validation samples: {len(dataset)}")
    print(f"Samples selected:   {len(selected_indices)}")
    print(f"Widest sample:      {widest_index} ({widest_sample['width']} px)")
    print(f"Base guard:         {BASE_GUARD_PIXELS} px")
    print(f"Extra padding:      {EXTRA_PADDING_DELTAS}")
    print()

    results = []
    batch_results = []

    # Track actual widths received by the CNN. This helps detect accidental
    # cropping or a diagnostic path that ignores the requested padding.
    cnn_input_widths: list[int] = []

    def cnn_pre_hook(_module, inputs):
        cnn_input_widths.append(int(inputs[0].shape[-1]))

    hook = model.cnn.register_forward_pre_hook(cnn_pre_hook)

    try:
        with torch.inference_mode():
            for sample_number, sample_index in enumerate(selected_indices, start=1):
                sample = dataset[sample_index]
                image = sample["image"].to(DEVICE)
                width = int(sample["width"])

                # Every condition starts with the same 32 px guard.
                guarded_image = pad_right(image, BASE_GUARD_PIXELS)

                baseline, baseline_prediction, valid_length = predict(
                    model,
                    guarded_image,
                    width,
                )

                condition_records = []

                for extra_pixels in EXTRA_PADDING_DELTAS:
                    condition_image = pad_right(
                        guarded_image,
                        extra_pixels,
                    )

                    candidate, prediction, candidate_length = predict(
                        model,
                        condition_image,
                        width,
                    )

                    if candidate_length != valid_length:
                        raise AssertionError(
                            f"Valid length changed for sample {sample_index}: "
                            f"{valid_length} -> {candidate_length}"
                        )

                    metrics = compare_tensors(baseline, candidate)

                    condition_records.append({
                        "extra_padding_pixels": extra_pixels,
                        "cnn_input_width": int(condition_image.shape[-1]),
                        "prediction": prediction,
                        "prediction_changed": prediction != baseline_prediction,
                        **metrics,
                    })

                sample_record = {
                    "dataset_index": sample_index,
                    "original_width": width,
                    "valid_sequence_length": valid_length,
                    "reference": sample["text"],
                    "baseline_prediction": baseline_prediction,
                    "conditions": condition_records,
                }
                results.append(sample_record)

                changed_conditions = sum(
                    item["changed_argmax_steps"] > 0
                    for item in condition_records
                )
                print(
                    f"[{sample_number:03d}/{len(selected_indices):03d}] "
                    f"sample={sample_index:4d} width={width:4d} "
                    f"valid_T={valid_length:3d} "
                    f"conditions_with_argmax_changes={changed_conditions}/"
                    f"{len(condition_records)}"
                )

            # ----------------------------------------------------
            # Real batch-padding check:
            # process each selected sample alone and paired with
            # the widest validation image. The same 32 px guard
            # is appended to both tensors.
            # ----------------------------------------------------
            print("\nRunning real batch-padding comparison...")

            for sample_number, sample_index in enumerate(selected_indices, start=1):
                sample = dataset[sample_index]
                width = int(sample["width"])

                single_batch = collate_ocr_batch([sample])
                single_images = single_batch["images"].to(DEVICE)
                single_images = pad_right(single_images, BASE_GUARD_PIXELS)

                single_widths = single_batch["widths"]
                single_output = model(single_images, single_widths)
                valid_length = int(model.output_lengths(single_widths).item())
                single_valid = single_output[:valid_length, 0, :].detach().cpu()
                single_prediction = ctc_greedy_decode(
                    single_output,
                    torch.tensor([valid_length], dtype=torch.long),
                )[0]

                if sample_index == widest_index:
                    partner_index = 0 if widest_index != 0 else 1
                    partner = dataset[partner_index]
                else:
                    partner = widest_sample

                paired_batch = collate_ocr_batch([sample, partner])
                paired_images = paired_batch["images"].to(DEVICE)
                paired_images = pad_right(paired_images, BASE_GUARD_PIXELS)
                paired_widths = paired_batch["widths"]

                paired_output = model(paired_images, paired_widths)
                paired_valid = paired_output[:valid_length, 0, :].detach().cpu()
                paired_prediction = ctc_greedy_decode(
                    paired_output[:, :1, :],
                    torch.tensor([valid_length], dtype=torch.long),
                )[0]

                metrics = compare_tensors(single_valid, paired_valid)

                batch_results.append({
                    "dataset_index": sample_index,
                    "original_width": width,
                    "partner_width": int(partner["width"]),
                    "single_cnn_input_width": int(single_images.shape[-1]),
                    "paired_cnn_input_width": int(paired_images.shape[-1]),
                    "single_prediction": single_prediction,
                    "paired_prediction": paired_prediction,
                    "prediction_changed": single_prediction != paired_prediction,
                    **metrics,
                })

                print(
                    f"[BATCH {sample_number:03d}/{len(selected_indices):03d}] "
                    f"sample={sample_index:4d} "
                    f"Δargmax={metrics['changed_argmax_steps']:3d}/"
                    f"{valid_length:3d} "
                    f"prediction_changed="
                    f"{single_prediction != paired_prediction}"
                )

    finally:
        hook.remove()

    # ------------------------------------------------------------
    # Aggregate results
    # ------------------------------------------------------------

    padding_condition_summary = {}

    for extra_pixels in EXTRA_PADDING_DELTAS:
        entries = [
            condition
            for sample in results
            for condition in sample["conditions"]
            if condition["extra_padding_pixels"] == extra_pixels
        ]

        total_steps = sum(item["total_steps"] for item in entries)
        changed_steps = sum(item["changed_argmax_steps"] for item in entries)

        padding_condition_summary[str(extra_pixels)] = {
            "samples": len(entries),
            "samples_with_any_argmax_change": sum(
                item["changed_argmax_steps"] > 0 for item in entries
            ),
            "samples_with_prediction_change": sum(
                item["prediction_changed"] for item in entries
            ),
            "mean_absolute_difference": (
                sum(item["mean_absolute_difference"] for item in entries)
                / max(len(entries), 1)
            ),
            "max_absolute_difference": max(
                (item["max_absolute_difference"] for item in entries),
                default=0.0,
            ),
            "changed_argmax_steps": changed_steps,
            "total_argmax_steps": total_steps,
            "changed_argmax_ratio": (
                changed_steps / total_steps if total_steps else 0.0
            ),
            "all_tensors_exactly_equal": all(
                item["exact_tensor_match"] for item in entries
            ),
        }

    batch_total_steps = sum(item["total_steps"] for item in batch_results)
    batch_changed_steps = sum(
        item["changed_argmax_steps"] for item in batch_results
    )

    batch_summary = {
        "samples": len(batch_results),
        "samples_with_argmax_changes": sum(
            item["changed_argmax_steps"] > 0 for item in batch_results
        ),
        "samples_with_prediction_changes": sum(
            item["prediction_changed"] for item in batch_results
        ),
        "mean_absolute_difference": (
            sum(item["mean_absolute_difference"] for item in batch_results)
            / max(len(batch_results), 1)
        ),
        "max_absolute_difference": max(
            (item["max_absolute_difference"] for item in batch_results),
            default=0.0,
        ),
        "changed_argmax_steps": batch_changed_steps,
        "total_argmax_steps": batch_total_steps,
        "changed_argmax_ratio": (
            batch_changed_steps / batch_total_steps
            if batch_total_steps else 0.0
        ),
        "all_tensors_exactly_equal": all(
            item["exact_tensor_match"] for item in batch_results
        ),
    }

    report = {
        "experiment": "padding_guard_validation",
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(LABELS_PATH),
        "device": str(DEVICE),
        "random_seed": RANDOM_SEED,
        "samples_tested": len(results),
        "base_guard_pixels": BASE_GUARD_PIXELS,
        "extra_padding_deltas": EXTRA_PADDING_DELTAS,
        "widest_sample_index": widest_index,
        "widest_sample_width": int(widest_sample["width"]),
        "cnn_input_widths_observed": {
            "minimum": min(cnn_input_widths) if cnn_input_widths else None,
            "maximum": max(cnn_input_widths) if cnn_input_widths else None,
            "forward_calls": len(cnn_input_widths),
        },
        "padding_condition_summary": padding_condition_summary,
        "real_batch_padding_summary": batch_summary,
        "samples": results,
        "real_batch_padding": batch_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print("SUMMARY: FIXED GUARD + ADDITIONAL RIGHT PADDING")
    print("=" * 76)

    for extra_pixels, summary in padding_condition_summary.items():
        print(
            f"+{extra_pixels:>3} px | "
            f"changed samples={summary['samples_with_any_argmax_change']:3d}/"
            f"{summary['samples']:3d} | "
            f"mean Δ={summary['mean_absolute_difference']:.8e} | "
            f"max Δ={summary['max_absolute_difference']:.8e} | "
            f"argmax changes={summary['changed_argmax_steps']}/"
            f"{summary['total_argmax_steps']} | "
            f"exact={summary['all_tensors_exactly_equal']}"
        )

    print("\n" + "=" * 76)
    print("SUMMARY: REAL BATCH PADDING (SINGLE VS PAIRED WITH WIDEST)")
    print("=" * 76)
    print(json.dumps(batch_summary, indent=2))

    print("\nCNN input width range:", report["cnn_input_widths_observed"])
    print("Report saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
