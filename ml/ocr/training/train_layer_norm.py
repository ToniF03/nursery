
from pathlib import Path

import torch
import torch.nn as nn

from ml.ocr.data_loader import create_dataloader
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

DATASET_DIR = Path("ml/ocr/dataset/v2")

SPLITS_DIR = DATASET_DIR / "splits"

TRAIN_LABELS = SPLITS_DIR / "train.jsonl"
VALIDATION_LABELS = SPLITS_DIR / "validation.jsonl"

IMAGES_DIR = DATASET_DIR

# Separate checkpoint directory.
# The original CRNN checkpoints remain untouched.
CHECKPOINT_DIR = Path(
    "ml/ocr/checkpoints/v2_layer_norm"
)

GRADIENT_CLIP = 5.0


# --------------------------------------------------
# Character Error Rate
# --------------------------------------------------

def edit_distance(reference: str, hypothesis: str) -> int:
    """
    Calculate Levenshtein distance between two strings.
    """

    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):

        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):

            substitution = (
                previous_row[j - 1]
                + (ref_char != hyp_char)
            )

            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1

            current_row.append(
                min(
                    substitution,
                    deletion,
                    insertion,
                )
            )

        previous_row = current_row

    return previous_row[-1]


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader):

        images = batch["images"].to(device)
        targets = batch["targets"].to(device)

        widths = batch["widths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        log_probs = model(images, widths)

        # CTC loss
        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss in batch "
                f"{batch_index}: {loss.item()}"
            )

        # Backpropagation
        loss.backward()

        # Gradient clipping
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (batch_index + 1) % 100 == 0:
            print(
                f"  Batch {batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    return total_loss / total_samples


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_distance = 0
    total_characters = 0

    exact_matches = 0

    with torch.no_grad():

        for batch in loader:

            images = batch["images"].to(device)
            targets = batch["targets"].to(device)

            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            texts = batch["texts"]

            # Forward pass
            log_probs = model(images, widths)

            # CTC loss
            loss = criterion(
                log_probs,
                targets,
                widths,
                target_lengths,
            )

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Calculate valid sequence lengths
            input_lengths = model.output_lengths(widths)

            # Greedy decoding
            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            # Calculate CER
            for reference, prediction in zip(
                texts,
                predictions,
            ):

                distance = edit_distance(
                    reference,
                    prediction,
                )

                total_distance += distance
                total_characters += len(reference)

                if reference == prediction:
                    exact_matches += 1

    average_loss = total_loss / total_samples

    cer = (
        total_distance / total_characters
        if total_characters > 0
        else 0.0
    )

    exact_match_accuracy = exact_matches / total_samples

    return (
        average_loss,
        cer,
        exact_match_accuracy,
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # Load datasets
    # --------------------------------------------------

    print("\nLoading datasets...")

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

    print(f"Training batches:   {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")

    # --------------------------------------------------
    # Initialize model
    # --------------------------------------------------

    print("\nInitializing CRNN with LayerNorm...")

    model = CRNNLayerNorm().to(device)

    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------
    # Checkpoint directory
    # --------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_cer = float("inf")

    print("\n--- Training Configuration ---")
    print(f"Batch size:        {BATCH_SIZE}")
    print(f"Maximum epochs:    {EPOCHS}")
    print(f"Learning rate:     {LEARNING_RATE}")
    print(f"Gradient clipping: {GRADIENT_CLIP}")
    print(f"Device:            {device}")
    print(f"Checkpoint:        {CHECKPOINT_DIR}")

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 50}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        (
            validation_loss,
            validation_cer,
            exact_match_accuracy,
        ) = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        print(f"\nTraining Loss:       {train_loss:.4f}")
        print(f"Validation Loss:     {validation_loss:.4f}")
        print(f"Validation CER:      {validation_cer:.2%}")
        print(f"Exact Match Accuracy:{exact_match_accuracy:.2%}")

        # --------------------------------------------------
        # Save latest checkpoint
        # --------------------------------------------------

        latest_checkpoint_path = (
            CHECKPOINT_DIR / "latest_model.pt"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_cer": validation_cer,
                "exact_match_accuracy": exact_match_accuracy,
            },
            latest_checkpoint_path,
        )

        # --------------------------------------------------
        # Save best model based on CER
        # --------------------------------------------------

        if validation_cer < best_validation_cer:

            best_validation_cer = validation_cer

            checkpoint_path = (
                CHECKPOINT_DIR / "best_model.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "validation_cer": validation_cer,
                    "exact_match_accuracy": exact_match_accuracy,
                },
                checkpoint_path,
            )

            print(
                f"\nNew best model saved: {checkpoint_path}"
            )

    print("\nTraining completed.")
    print(f"Best validation CER: {best_validation_cer:.2%}")


if __name__ == "__main__":
    main()
