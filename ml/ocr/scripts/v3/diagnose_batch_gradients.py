
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ml.ocr.config.charset import BLANK_ID, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN


# ==================================================
# Configuration
# ==================================================

SEED = 42

SAMPLE_INDICES = [
    0, 2, 3, 4,
    6, 12, 5274, 2085,
    5660, 3222, 2991, 4822,
    791, 3620, 6707, 3387,
]

BATCH_SIZES = [1, 4, 8, 16]

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "v3_3_2"
    / "rendered"
)

LABELS_PATH = DATASET_DIR / "train.jsonl"

OUTPUT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_2"
    / "batch_gradient_diagnostic"
)

DEVICE = torch.device("cpu")


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================================================
# Gradient diagnostics
# ==================================================

def get_gradient_norm(module: nn.Module) -> float:
    squared_norm = 0.0

    for parameter in module.parameters():
        if parameter.grad is not None:
            squared_norm += parameter.grad.detach().norm(2).item() ** 2

    return squared_norm ** 0.5


def get_gradient_statistics(model: CRNN) -> dict:
    return {
        "cnn": get_gradient_norm(model.cnn),
        "projection": get_gradient_norm(model.projection),
        "lstm": get_gradient_norm(model.lstm),
        "classifier": get_gradient_norm(model.classifier),
        "total": get_gradient_norm(model),
    }


# ==================================================
# Prepare fixed batch
# ==================================================

def prepare_batch(dataset):
    samples = [
        dataset[index]
        for index in SAMPLE_INDICES
    ]

    # Important:
    # All experiments use the same padded image width.
    # This prevents padding differences between batch sizes.

    batch = collate_ocr_batch(samples)

    return {
        key: value
        for key, value in batch.items()
    }


# ==================================================
# Run one diagnostic
# ==================================================

def run_diagnostic(batch, batch_size: int) -> dict:
    set_seed(SEED)

    model = CRNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # Disable dropout for deterministic measurements.
    # Gradients are still calculated normally.
    model.eval()

    model.zero_grad(set_to_none=True)

    images = batch["images"].to(DEVICE)
    targets = batch["targets"].to(DEVICE)
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    sample_count = len(widths)

    ctc_loss = nn.CTCLoss(
        blank=BLANK_ID,
        reduction="none",
        zero_infinity=True,
    )

    sample_losses = []
    blank_steps = 0
    total_steps = 0
    mean_blank_probabilities = []
    mean_max_probabilities = []

    # --------------------------------------------------
    # Gradient accumulation over identical samples
    # --------------------------------------------------

    for start in range(0, sample_count, batch_size):
        end = min(start + batch_size, sample_count)

        current_images = images[start:end]
        current_widths = widths[start:end]
        current_lengths = target_lengths[start:end]

        # Determine target slice in concatenated target tensor.
        target_start = int(target_lengths[:start].sum().item())
        target_end = int(target_lengths[:end].sum().item())

        current_targets = targets[target_start:target_end]

        log_probs = model(
            current_images,
            current_widths,
        )

        input_lengths = model.output_lengths(
            current_widths
        ).to(
            device=DEVICE,
            dtype=torch.long,
        )

        current_lengths_device = current_lengths.to(
            device=DEVICE,
            dtype=torch.long,
        )

        # Individual CTC losses.
        losses = ctc_loss(
            log_probs,
            current_targets,
            input_lengths,
            current_lengths_device,
        )

        # PyTorch CTCLoss(reduction="mean") divides each
        # sample loss by its target length, then averages.
        normalized_losses = losses / current_lengths_device

        # Weight by the fraction of samples in this chunk.
        # This gives equivalent sample weighting across
        # batch sizes when accumulating gradients.
        weighted_loss = (
            normalized_losses.mean()
            * (end - start)
            / sample_count
        )

        weighted_loss.backward()

        sample_losses.extend(
            losses.detach().cpu().tolist()
        )

        # --------------------------------------------------
        # Prediction diagnostics
        # --------------------------------------------------

        probabilities = log_probs.detach().exp()
        predictions = probabilities.argmax(dim=2)

        for local_index in range(end - start):
            valid_steps = int(input_lengths[local_index].item())

            raw_tokens = predictions[
                :valid_steps,
                local_index,
            ]

            blank_count = (
                raw_tokens == BLANK_ID
            ).sum().item()

            blank_steps += blank_count
            total_steps += valid_steps

            valid_probabilities = probabilities[
                :valid_steps,
                local_index,
            ]

            mean_blank_probabilities.append(
                valid_probabilities[:, BLANK_ID].mean().item()
            )

            mean_max_probabilities.append(
                valid_probabilities.max(dim=1).values.mean().item()
            )

    # --------------------------------------------------
    # CTC feasibility
    # --------------------------------------------------

    ctc_margins = []

    target_offset = 0

    for index, target_length in enumerate(target_lengths.tolist()):
        target = targets[
            target_offset:target_offset + target_length
        ].tolist()

        target_offset += target_length

        repeated = sum(
            a == b
            for a, b in zip(target, target[1:])
        )

        minimum_steps = target_length + repeated

        available_steps = int(
            CRNN.output_lengths(widths[index:index + 1]).item()
        )

        ctc_margins.append(
            available_steps - minimum_steps
        )

    # --------------------------------------------------
    # Gradient statistics
    # --------------------------------------------------

    gradient_stats = get_gradient_statistics(model)

    result = {
        "batch_size": batch_size,
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "mean_ctc_loss": float(
            np.mean(sample_losses)
        ),
        "mean_normalized_ctc_loss": float(
            np.mean([
                loss / length
                for loss, length in zip(
                    sample_losses,
                    target_lengths.tolist(),
                )
            ])
        ),
        "mean_sample_ctc_loss": float(
            np.mean(sample_losses)
        ),
        "blank_ratio": blank_steps / max(total_steps, 1),
        "mean_blank_probability": float(
            np.mean(mean_blank_probabilities)
        ),
        "mean_max_probability": float(
            np.mean(mean_max_probabilities)
        ),
        "gradient_norms": gradient_stats,
        "ctc_margin": {
            "minimum": min(ctc_margins),
            "maximum": max(ctc_margins),
            "mean": float(np.mean(ctc_margins)),
            "samples_with_zero_or_negative_margin": sum(
                margin <= 0
                for margin in ctc_margins
            ),
        },
        "sample_losses": sample_losses,
    }

    return result


# ==================================================
# Main
# ==================================================

def main():
    set_seed(SEED)

    print("=" * 65)
    print("NURSERY OCR - BATCH GRADIENT DIAGNOSTIC")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Samples: {len(SAMPLE_INDICES)}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Dataset: {DATASET_DIR}")

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError(
            "A selected sample index is outside the dataset."
        )

    batch = prepare_batch(dataset)

    print("\nPrepared identical input batch.")
    print(f"Image tensor shape: {tuple(batch['images'].shape)}")
    print(f"Target tensor shape: {tuple(batch['targets'].shape)}")
    print(f"Image widths: {batch['widths'].tolist()}")
    print(f"Target lengths: {batch['target_lengths'].tolist()}")

    results = []

    for batch_size in BATCH_SIZES:
        print("\n" + "-" * 65)
        print(f"DIAGNOSTIC: BATCH SIZE {batch_size}")
        print("-" * 65)

        result = run_diagnostic(
            batch=batch,
            batch_size=batch_size,
        )

        results.append(result)

        print(
            f"Mean CTC Loss:             "
            f"{result['mean_ctc_loss']:.6f}"
        )

        print(
            f"Normalized CTC Loss:       "
            f"{result['mean_normalized_ctc_loss']:.6f}"
        )

        print(
            f"Blank Ratio:               "
            f"{result['blank_ratio'] * 100:.2f}%"
        )

        print(
            f"Mean Blank Probability:    "
            f"{result['mean_blank_probability']:.4f}"
        )

        print(
            f"Mean Maximum Probability:  "
            f"{result['mean_max_probability']:.4f}"
        )

        print("\nGradient Norms:")

        for name, value in result["gradient_norms"].items():
            print(f"  {name:<15} {value:.8f}")

        print("\nCTC Margin:")
        print(f"  Minimum: {result['ctc_margin']['minimum']}")
        print(f"  Maximum: {result['ctc_margin']['maximum']}")
        print(f"  Mean:    {result['ctc_margin']['mean']:.2f}")

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / "batch_gradient_diagnostic.json"

    output = {
        "seed": SEED,
        "sample_indices": SAMPLE_INDICES,
        "batch_sizes": BATCH_SIZES,
        "dataset": str(DATASET_DIR),
        "device": str(DEVICE),
        "results": results,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 65)

    print(f"Results saved to:\n{output_path}")


if __name__ == "__main__":
    main()
