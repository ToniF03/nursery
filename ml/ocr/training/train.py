
from pathlib import Path

import torch
import torch.nn as nn

from ml.ocr.data_loader import create_dataloader
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN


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

CHECKPOINT_DIR = Path("ml/ocr/checkpoints/v2")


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

        # 1. Clear gradients from previous step
        optimizer.zero_grad(set_to_none=True)

        # 2. Forward pass
        log_probs = model(images, widths)

        # 3. Calculate CTC loss
        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss in batch {batch_index}: {loss.item()}"
            )

        # 4. Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        # 5. Update model parameters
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

    with torch.no_grad():

        for batch in loader:

            images = batch["images"].to(device)
            targets = batch["targets"].to(device)

            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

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

    return total_loss / total_samples


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load datasets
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

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")

    # Initialize model and loss
    model = CRNN().to(device)
    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_loss = float("inf")

    # Training loop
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

        validation_loss = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        print(f"\nTraining Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        # Save best model
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            checkpoint_path = CHECKPOINT_DIR / "best_model.pt"

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                },
                checkpoint_path,
            )

            print(f"New best model saved: {checkpoint_path}")

    print("\nTraining completed.")
    print(f"Best validation loss: {best_validation_loss:.4f}")


if __name__ == "__main__":
    main()
