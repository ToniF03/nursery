
import time
from pathlib import Path

import torch
import torch.optim as optim

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.crnn import CRNN
from ml.ocr.loss import OCRCTCLoss


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

GRADIENT_CLIP = 5.0
EARLY_STOPPING_PATIENCE = 5

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
SPLITS_DIR = DATASET_DIR / "splits"

CHECKPOINT_DIR = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v2"
)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

def create_loaders():
    print("\nLoading datasets...")

    train_loader = create_dataloader(
        labels_path=SPLITS_DIR / "train.jsonl",
        images_dir=DATASET_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = create_dataloader(
        labels_path=SPLITS_DIR / "validation.jsonl",
        images_dir=DATASET_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Training batches:   {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")

    return train_loader, validation_loader


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    processed_batches = 0

    for batch_index, batch in enumerate(loader):
        start_time = time.time()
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
                f"Non-finite training loss at batch "
                f"{batch_index}: {loss.item()}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        total_loss += loss.item()
        processed_batches += 1

        if (batch_index + 1) % 100 == 0:
            print(
                f"  Batch {batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.4f} "
                f"| Elapsed Time: {time.time() - start_time:.2f} min"
            )

    return total_loss / processed_batches


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    processed_batches = 0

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

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite validation loss."
                )

            total_loss += loss.item()
            processed_batches += 1

    return total_loss / processed_batches


# --------------------------------------------------
# Checkpoint
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    validation_loss,
):
    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
        },
        BEST_MODEL_PATH,
    )

    print(f"  Saved best model: {BEST_MODEL_PATH}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    train_loader, validation_loader = create_loaders()

    print("\nInitializing model...")

    model = CRNN().to(device)

    criterion = OCRCTCLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    print("\n--- Training Configuration ---")
    print(f"Batch size:        {BATCH_SIZE}")
    print(f"Maximum epochs:    {EPOCHS}")
    print(f"Learning rate:     {LEARNING_RATE}")
    print(f"Gradient clipping: {GRADIENT_CLIP}")
    print(f"Device:            {device}")
    print(f"Checkpoint:        {BEST_MODEL_PATH}")

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        validation_loss = validate(
            model,
            validation_loader,
            criterion,
        )

        elapsed = time.time() - epoch_start

        print(f"\nTrain Loss:      {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")
        print(f"Duration:        {elapsed / 60:.2f} minutes")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                validation_loss,
            )
        else:
            epochs_without_improvement += 1

            print(
                "No validation improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\n--- Training Completed ---")
    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )
    print(f"Best checkpoint: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
