
from __future__ import annotations

import json
from pathlib import Path

import torch

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = DATASET_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT
    / "checkpoints"
    / "v3_3_2"
    / "normalization_ab"
    / "layer_norm"
    / "best_model.pt"
)

OUTPUT_PATH = (
    ROOT
    / "results"
    / "v3_3_2"
    / "batch_padding_systematic.json"
)

NUM_SAMPLES = 30

# Relative target widths for the batch partners.
PADDING_LEVELS = {
    "similar": 1.05,
    "moderate": 1.50,
    "widest": None,
}


def load_model(device):
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model = CRNNLayerNorm()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def make_batch(samples):
    return collate_ocr_batch(samples)


def select_partner(sample_index, samples, target_width):
    """
    Select a different sample whose width is at least the
    width of the reference sample and closest to target_width.
    """

    reference_width = samples[sample_index]["width"]

    candidates = [
        index
        for index, sample in enumerate(samples)
        if index != sample_index
        and sample["width"] >= reference_width
    ]

    if not candidates:
        candidates = [
            index
            for index in range(len(samples))
            if index != sample_index
        ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda index: abs(
            samples[index]["width"] - target_width
        ),
    )


def compare_outputs(single, batched, valid_length):
    single_valid = single[:valid_length, 0]
    batch_valid = batched[:valid_length, 0]

    difference = (single_valid - batch_valid).abs()

    single_classes = single_valid.argmax(dim=1)
    batch_classes = batch_valid.argmax(dim=1)

    changed_steps = (
        single_classes != batch_classes
    ).sum().item()

    return {
        "mean_absolute_difference": difference.mean().item(),
        "max_absolute_difference": difference.max().item(),
        "changed_argmax_steps": changed_steps,
        "changed_argmax_ratio": (
            changed_steps / max(valid_length, 1)
        ),
    }


def run_single(model, sample, device):
    batch = make_batch([sample])

    images = batch["images"].to(device)
    widths = batch["widths"]

    output = model(images, widths)

    valid_length = model.output_lengths(widths).item()

    prediction = ctc_greedy_decode(
        output,
        torch.tensor([valid_length]),
    )[0]

    return output, prediction, valid_length


def run_paired(model, sample, partner, device):
    batch = make_batch([sample, partner])

    images = batch["images"].to(device)
    widths = batch["widths"]

    output = model(images, widths)

    valid_length = model.output_lengths(
        torch.tensor([sample["width"]])
    ).item()

    # The reference sample is always batch position 0.
    reference_output = output[:, :1, :]

    prediction = ctc_greedy_decode(
        reference_output,
        torch.tensor([valid_length]),
    )[0]

    return reference_output, prediction, batch["images"].shape[-1]


def evaluate_condition(
    model,
    sample,
    partner,
    single_output,
    single_prediction,
    valid_length,
    device,
):
    paired_output, paired_prediction, padded_width = run_paired(
        model,
        sample,
        partner,
        device,
    )

    metrics = compare_outputs(
        single_output,
        paired_output,
        valid_length,
    )

    original_width = sample["width"]

    return {
        "partner_width": partner["width"],
        "padded_width": padded_width,
        "padding_pixels": padded_width - original_width,
        "padding_ratio": (
            (padded_width - original_width)
            / max(original_width, 1)
        ),
        "prediction_changed": (
            single_prediction != paired_prediction
        ),
        "single_prediction": single_prediction,
        "batched_prediction": paired_prediction,
        **metrics,
    }


def summarize_condition(results, condition):
    entries = [
        item["conditions"][condition]
        for item in results
        if condition in item["conditions"]
    ]

    if not entries:
        return {}

    count = len(entries)

    return {
        "samples": count,
        "changed_predictions": sum(
            item["prediction_changed"]
            for item in entries
        ),
        "prediction_change_rate": (
            sum(item["prediction_changed"] for item in entries)
            / count
        ),
        "mean_absolute_difference": (
            sum(
                item["mean_absolute_difference"]
                for item in entries
            )
            / count
        ),
        "mean_changed_argmax_ratio": (
            sum(
                item["changed_argmax_ratio"]
                for item in entries
            )
            / count
        ),
        "mean_padding_pixels": (
            sum(
                item["padding_pixels"]
                for item in entries
            )
            / count
        ),
        "mean_padding_ratio": (
            sum(
                item["padding_ratio"]
                for item in entries
            )
            / count
        ),
    }


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    samples = [
        dataset[index]
        for index in range(len(dataset))
    ]

    model = load_model(device)

    widest_index = max(
        range(len(samples)),
        key=lambda index: samples[index]["width"],
    )

    widest_sample = samples[widest_index]
    widest_width = widest_sample["width"]

    selected_indices = torch.linspace(
        0,
        len(samples) - 1,
        min(NUM_SAMPLES, len(samples)),
    ).long().tolist()

    print("\nDataset samples:", len(samples))
    print("Selected samples:", len(selected_indices))
    print("Widest image:", widest_width)

    results = []

    with torch.inference_mode():

        for position, index in enumerate(selected_indices):

            sample = samples[index]
            width = sample["width"]

            print(
                f"\n[{position + 1}/{len(selected_indices)}] "
                f"Sample {index} | Width {width}"
            )

            # Reference: individual processing.
            single_output, single_prediction, valid_length = (
                run_single(model, sample, device)
            )

            record = {
                "dataset_index": index,
                "width": width,
                "reference": sample["text"],
                "single_prediction": single_prediction,
                "conditions": {},
            }

            # Evaluate all padding conditions.
            for condition, multiplier in PADDING_LEVELS.items():

                if condition == "widest":
                    partner_index = widest_index

                    if partner_index == index:
                        print("  widest: skipped (same sample)")
                        continue

                else:
                    target_width = int(width * multiplier)

                    partner_index = select_partner(
                        index,
                        samples,
                        target_width,
                    )

                if partner_index is None:
                    continue

                partner = samples[partner_index]

                condition_result = evaluate_condition(
                    model=model,
                    sample=sample,
                    partner=partner,
                    single_output=single_output,
                    single_prediction=single_prediction,
                    valid_length=valid_length,
                    device=device,
                )

                record["conditions"][condition] = {
                    "partner_index": partner_index,
                    **condition_result,
                }

                print(
                    f"  {condition:8s} | "
                    f"Partner: {partner['width']:4d} | "
                    f"Padding: "
                    f"{condition_result['padding_pixels']:4d} px | "
                    f"Changed steps: "
                    f"{condition_result['changed_argmax_steps']:3d} | "
                    f"Text changed: "
                    f"{condition_result['prediction_changed']}"
                )

            results.append(record)

    summaries = {
        condition: summarize_condition(results, condition)
        for condition in PADDING_LEVELS
    }

    report = {
        "samples_tested": len(results),
        "widest_image_width": widest_width,
        "conditions": summaries,
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("SYSTEMATIC BATCH PADDING RESULTS")
    print("=" * 65)

    for condition, summary in summaries.items():

        if not summary:
            continue

        print(f"\n{condition.upper()}")

        print(
            "  Changed predictions:",
            f"{summary['changed_predictions']}/"
            f"{summary['samples']}",
        )

        print(
            "  Prediction change rate:",
            f"{summary['prediction_change_rate']:.2%}",
        )

        print(
            "  Mean logit difference:",
            f"{summary['mean_absolute_difference']:.6f}",
        )

        print(
            "  Changed argmax steps:",
            f"{summary['mean_changed_argmax_ratio']:.2%}",
        )

        print(
            "  Mean padding:",
            f"{summary['mean_padding_pixels']:.1f} px",
        )

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
