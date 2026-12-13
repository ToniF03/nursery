
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

RENDERED_DIR = (
    ROOT_DIR
    / "ml/ocr/dataset/v3_3_2/rendered"
)

LABELS_PATH = RENDERED_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2"
    / "normalization_ab/layer_norm/best_model.pt"
)

OUTPUT_PATH = (
    ROOT_DIR
    / "ml/ocr/results/v3_3_2"
    / "padding_isolation.json"
)

SAMPLE_COUNT = 30

# Absolute target widths are supplemented by relative widths.
MAX_TEST_WIDTH = 1599

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Helpers
# ============================================================

def round_up_to_multiple(value: int, multiple: int = 4) -> int:
    return math.ceil(value / multiple) * multiple


def load_model() -> CRNNLayerNorm:

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded.")
    print("Device:", DEVICE)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))

    return model


def get_test_widths(original_width: int) -> list[int]:

    widths = [
        original_width,
        round_up_to_multiple(
            original_width * 1.25
        ),
        round_up_to_multiple(
            original_width * 1.50
        ),
        round_up_to_multiple(
            max(original_width, MAX_TEST_WIDTH)
        ),
    ]

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(widths))


def pad_image(
    image: torch.Tensor,
    target_width: int,
) -> torch.Tensor:

    current_width = image.shape[-1]

    if target_width < current_width:
        raise ValueError(
            f"Target width {target_width} "
            f"is smaller than image width {current_width}."
        )

    padding = target_width - current_width

    return F.pad(
        image,
        (0, padding, 0, 0),
        mode="constant",
        value=1.0,
    )


# ============================================================
# Main experiment
# ============================================================

def run_experiment():

    print("=" * 70)
    print("NURSERY OCR - PURE PADDING ISOLATION TEST")
    print("=" * 70)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
    )

    model = load_model()

    sample_indices = [
        round(i * (len(dataset) - 1) / (SAMPLE_COUNT - 1))
        for i in range(SAMPLE_COUNT)
    ]

    results = []

    with torch.inference_mode():

        for sample_number, sample_index in enumerate(
            sample_indices,
            start=1,
        ):

            sample = dataset[sample_index]

            image = sample["image"].unsqueeze(0).to(DEVICE)

            original_width = sample["width"]
            reference_text = sample["text"]

            valid_length = int(
                model.output_lengths(
                    torch.tensor(
                        [original_width],
                        device=DEVICE,
                    )
                )[0].item()
            )

            test_widths = get_test_widths(
                original_width
            )

            baseline_log_probs = None
            baseline_prediction = None

            sample_results = []

            print(
                f"\n[{sample_number}/{SAMPLE_COUNT}] "
                f"Sample {sample_index}"
            )

            print("Reference:", repr(reference_text))
            print("Original width:", original_width)
            print("Valid sequence length:", valid_length)

            for target_width in test_widths:

                padded_image = pad_image(
                    image,
                    target_width,
                )

                widths = torch.tensor(
                    [original_width],
                    dtype=torch.long,
                    device=DEVICE,
                )

                log_probs = model(
                    padded_image,
                    widths,
                )

                # Only compare the valid sequence positions.
                valid_log_probs = (
                    log_probs[:valid_length, 0, :]
                    .detach()
                    .cpu()
                )

                prediction = ctc_greedy_decode(
                    log_probs,
                    torch.tensor(
                        [valid_length],
                        dtype=torch.long,
                    ),
                )[0]

                if baseline_log_probs is None:

                    baseline_log_probs = valid_log_probs.clone()
                    baseline_prediction = prediction

                    mean_difference = 0.0
                    max_difference = 0.0
                    changed_argmax_steps = 0

                else:

                    difference = (
                        valid_log_probs - baseline_log_probs
                    ).abs()

                    mean_difference = difference.mean().item()
                    max_difference = difference.max().item()

                    baseline_argmax = baseline_log_probs.argmax(dim=1)
                    current_argmax = valid_log_probs.argmax(dim=1)

                    changed_argmax_steps = int(
                        (baseline_argmax != current_argmax)
                        .sum()
                        .item()
                    )

                changed_prediction = (
                    prediction != baseline_prediction
                )

                result = {
                    "target_width": target_width,
                    "padding_pixels": target_width - original_width,
                    "prediction": prediction,
                    "prediction_changed": changed_prediction,
                    "mean_absolute_difference": mean_difference,
                    "max_absolute_difference": max_difference,
                    "changed_argmax_steps": changed_argmax_steps,
                    "valid_sequence_length": valid_length,
                }

                sample_results.append(result)

                print(
                    f"  Width {target_width:4d} | "
                    f"Padding {target_width - original_width:4d} | "
                    f"Mean diff {mean_difference:.8f} | "
                    f"Max diff {max_difference:.8f} | "
                    f"Changed steps {changed_argmax_steps:3d} | "
                    f"Prediction changed: {changed_prediction}"
                )

            results.append({
                "sample_index": sample_index,
                "reference": reference_text,
                "original_width": original_width,
                "baseline_prediction": baseline_prediction,
                "conditions": sample_results,
            })

    # ========================================================
    # Aggregation
    # ========================================================

    summary = []

    number_of_conditions = max(
        len(item["conditions"])
        for item in results
    )

    for condition_index in range(number_of_conditions):

        conditions = [
            item["conditions"][condition_index]
            for item in results
            if condition_index < len(item["conditions"])
        ]

        summary.append({
            "condition_index": condition_index,
            "samples": len(conditions),
            "mean_padding_pixels": sum(
                item["padding_pixels"]
                for item in conditions
            ) / len(conditions),
            "changed_predictions": sum(
                item["prediction_changed"]
                for item in conditions
            ),
            "mean_absolute_difference": sum(
                item["mean_absolute_difference"]
                for item in conditions
            ) / len(conditions),
            "mean_max_absolute_difference": sum(
                item["max_absolute_difference"]
                for item in conditions
            ) / len(conditions),
            "total_changed_argmax_steps": sum(
                item["changed_argmax_steps"]
                for item in conditions
            ),
        })

    # ========================================================
    # Save
    # ========================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "experiment": "pure_padding_isolation",
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(LABELS_PATH),
        "sample_count": len(results),
        "summary": summary,
        "samples": results,
    }

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # Report
    # ========================================================

    print("\n")
    print("=" * 70)
    print("PADDING ISOLATION RESULTS")
    print("=" * 70)

    for condition in summary:

        print(
            f"\nCondition {condition['condition_index']}"
        )

        print(
            "Mean padding:",
            round(condition["mean_padding_pixels"], 2),
        )

        print(
            "Changed predictions:",
            condition["changed_predictions"],
            "/",
            condition["samples"],
        )

        print(
            "Mean absolute difference:",
            f"{condition['mean_absolute_difference']:.10f}",
        )

        print(
            "Mean max difference:",
            f"{condition['mean_max_absolute_difference']:.10f}",
        )

        print(
            "Changed argmax steps:",
            condition["total_changed_argmax_steps"],
        )

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    run_experiment()
