from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ml.ocr.config.charset import (
    CHARACTERS,
    NUM_CLASSES,
    encode_text,
)
from ml.ocr.data_loader import create_dataloader
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
GRADIENT_CLIP_NORM = 5.0
LOG_INTERVAL = 100

DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")

TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

# JSONL image paths are resolved relative to rendered/.
IMAGES_DIR = DATASET_DIR

CHECKPOINT_DIR = Path("ml/ocr/checkpoints/v3_3_2")


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Dataset preflight
# --------------------------------------------------

def validate_labels_file(labels_path: Path) -> int:
    """
    Check every text label against the active OCR charset before training.
    Also checks that every referenced image exists.
    """
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    sample_count = 0

    with labels_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue

            import json

            try:
                sample = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {labels_path}, line {line_number}: {exc}"
                ) from exc

            if "text" not in sample or "image" not in sample:
                raise KeyError(
                    f"Missing 'text' or 'image' in {labels_path}, "
                    f"line {line_number}"
                )

            try:
                encode_text(sample["text"])
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported label in {labels_path}, line {line_number}: "
                    f"{sample['text']!r}\n{exc}"
                ) from exc

            image_path = DATASET_DIR / sample["image"]
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image referenced by {labels_path}, line {line_number}, "
                    f"does not exist:\n{image_path}"
                )

            sample_count += 1

    if sample_count == 0:
        raise RuntimeError(f"No samples found in {labels_path}")

    print(f"  {labels_path.name}: {sample_count:,} samples — passed")
    return sample_count


def run_preflight() -> None:
    print("\n--- Dataset Preflight ---")
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Character count:   {len(CHARACTERS)}")
    print(f"Model classes:     {NUM_CLASSES} (including CTC blank)")

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Rendered dataset directory not found: {DATASET_DIR}"
        )

    train_count = validate_labels_file(TRAIN_LABELS)
    validation_count = validate_labels_file(VALIDATION_LABELS)

    print(f"Total train/validation samples: {train_count + validation_count:,}")


# --------------------------------------------------
# Edit distance / CER
# --------------------------------------------------

def edit_distance(reference: str, hypothesis: str) -> int:
    """Calculate Levenshtein distance using insertion/deletion/substitution."""
    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = (
                previous_row[j - 1] + (ref_char != hyp_char)
            )
            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1

            current_row.append(
                min(substitution, deletion, insertion)
            )

        previous_row = current_row

    return previous_row[-1]


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_one_epoch(
    model: CRNN,
    loader,
    criterion: OCRCTCLoss,
    optimizer,
    device: torch.device,
) -> float:
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader):
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)

        widths = batch["widths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)

        log_probs = model(images, widths)

        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss in batch {batch_index + 1}: {loss.item()}"
            )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP_NORM,
        )

        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (batch_index + 1) % LOG_INTERVAL == 0:
            print(
                f"  Batch {batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    if total_samples == 0:
        raise RuntimeError("Training loader produced no samples.")

    return total_loss / total_samples


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate(
    model: CRNN,
    loader,
    criterion: OCRCTCLoss,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_errors = 0
    total_characters = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)

            widths = batch["widths"]
            target_lengths = batch["target_lengths"]
            texts = batch["texts"]

            log_probs = model(images, widths)

            loss = criterion(
                log_probs,
                targets,
                widths,
                target_lengths,
            )

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            input_lengths = model.output_lengths(widths)

            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            for prediction, target in zip(predictions, texts):
                total_errors += edit_distance(target, prediction)
                total_characters += len(target)

    if total_samples == 0 or total_characters == 0:
        raise RuntimeError("Validation loader produced no usable samples.")

    average_loss = total_loss / total_samples
    cer = total_errors / total_characters

    return average_loss, cer


# --------------------------------------------------
# Main
# --------------------------------------------------

def main() -> None:
    set_seed(SEED)
    run_preflight()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nUsing device: {device}")

    train_loader = create_dataloader(
        labels_path=TRAIN_LABELS,
        images_dir=IMAGES_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = create_dataloader(
        labels_path=VALIDATION_LABELS,
        images_dir=IMAGES_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Training samples:   {len(train_loader.dataset):,}")
    print(f"Validation samples: {len(validation_loader.dataset):,}")
    print(f"Training batches:   {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")

    model = CRNN().to(device)

    if model.classifier.out_features != NUM_CLASSES:
        raise RuntimeError(
            "CRNN output classes do not match the active charset: "
            f"{model.classifier.out_features} != {NUM_CLASSES}"
        )

    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_cer = float("inf")
    best_validation_loss = float("inf")

    print("\n--- Training Configuration ---")
    print(f"Batch size:       {BATCH_SIZE}")
    print(f"Epochs:            {EPOCHS}")
    print(f"Learning rate:     {LEARNING_RATE}")
    print(f"Gradient clip:     {GRADIENT_CLIP_NORM}")
    print(f"Seed:              {SEED}")
    print(f"Checkpoint folder: {CHECKPOINT_DIR}")

    for epoch in range(EPOCHS):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 60}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_loss, validation_cer = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        print(f"\nTraining Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")
        print(f"Validation CER:  {validation_cer:.2%}")

        # CER is the primary selection metric for this recognition task.
        if validation_cer < best_validation_cer:
            best_validation_cer = validation_cer
            best_validation_loss = validation_loss

            checkpoint_path = CHECKPOINT_DIR / "best_model.pt"

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "validation_cer": validation_cer,
                    "characters": CHARACTERS,
                    "num_classes": NUM_CLASSES,
                    "seed": SEED,
                    "dataset_version": "v3_3_2",
                },
                checkpoint_path,
            )

            print(
                "New best model saved "
                f"(Validation CER: {best_validation_cer:.2%}): "
                f"{checkpoint_path}"
            )

    print("\nTraining completed.")
    print(f"Best validation CER:  {best_validation_cer:.2%}")
    print(f"Validation loss at best CER: {best_validation_loss:.4f}")
    print(f"Best checkpoint: {CHECKPOINT_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
