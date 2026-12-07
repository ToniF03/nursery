
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import CHARACTERS


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
LABELS_PATH = DATASET_DIR / "splits" / "train.jsonl"

CHECKPOINT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "overfit_test_layer_norm"
)

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pt"
LATEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "latest_checkpoint.pt"

SAMPLE_INDICES = [
    20952,
    3648,
    819,
    24299,
    9012,
    8024,
    7314,
    4572,
]

BATCH_SIZE = 8
ADDITIONAL_EPOCHS = 300
LEARNING_RATE = 0.001
PRINT_INTERVAL = 10


# --------------------------------------------------
# Edit Distance
# --------------------------------------------------

def edit_distance(reference: str, hypothesis: str) -> int:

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
                min(substitution, deletion, insertion)
            )

        previous_row = current_row

    return previous_row[-1]


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, loader, device):

    model.eval()

    total_errors = 0
    total_characters = 0
    exact_matches = 0
    total_samples = 0

    examples = []

    with torch.no_grad():

        for batch in loader:

            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["texts"]

            log_probs = model(images, widths)

            input_lengths = model.output_lengths(widths)

            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            for prediction, target in zip(predictions, targets):

                total_errors += edit_distance(target, prediction)
                total_characters += len(target)

                if prediction == target:
                    exact_matches += 1

                total_samples += 1
                examples.append((target, prediction))

    cer = (
        total_errors / total_characters
        if total_characters > 0
        else 0.0
    )

    exact_match = (
        exact_matches / total_samples
        if total_samples > 0
        else 0.0
    )

    return cer, exact_match, examples


# --------------------------------------------------
# Raw CTC Diagnostics
# --------------------------------------------------

def inspect_raw_predictions(model, loader, device):

    from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR

    model.eval()

    with torch.no_grad():

        batch = next(iter(loader))

        images = batch["images"].to(device)
        widths = batch["widths"]
        targets = batch["texts"]

        log_probs = model(images, widths)

        input_lengths = model.output_lengths(widths)
        raw_predictions = log_probs.argmax(dim=2)

        print("\n--- Raw CTC Diagnostics ---")
        print("Log probabilities shape:", tuple(log_probs.shape))
        print("Input lengths:", input_lengths.tolist())

        total_blanks = 0
        total_steps = 0

        for index, target in enumerate(targets):

            tokens = raw_predictions[
                :input_lengths[index],
                index,
            ].tolist()

            decoded = []
            previous_token = None

            for token in tokens:

                if token != previous_token and token != BLANK_ID:
                    decoded.append(ID_TO_CHAR[token])

                previous_token = token

            blank_count = sum(
                token == BLANK_ID for token in tokens
            )

            total_blanks += blank_count
            total_steps += len(tokens)

            print(f"\nSample {index}")
            print("Expected:", repr(target))
            print("Blank steps:", blank_count)
            print("Decoded:", repr("".join(decoded)))

        blank_ratio = (
            total_blanks / total_steps
            if total_steps > 0
            else 0.0
        )

        print(
            f"\nTotal blank ratio: {blank_ratio:.2%}"
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    torch.manual_seed(42)
    random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
    )

    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError("Sample index exceeds dataset size.")

    subset = Subset(dataset, SAMPLE_INDICES)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    print(f"Dataset size: {len(subset)}")
    print(f"Training batches: {len(loader)}")

    # --------------------------------------------------
    # Initialize model and optimizer
    # --------------------------------------------------

    model = CRNNLayerNorm().to(device)
    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------
    # Load existing checkpoint
    # --------------------------------------------------

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    required_keys = [
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "cer",
        "characters",
    ]

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint is missing required key: {key}"
            )

    if list(checkpoint["characters"]) != list(CHARACTERS):
        raise ValueError(
            "Checkpoint charset does not match the current charset."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = int(checkpoint["epoch"])
    best_cer = float(checkpoint["cer"])

    print("\nCheckpoint loaded successfully.")
    print(f"Starting from epoch: {start_epoch}")
    print(f"Best CER so far: {best_cer:.2%}")

    for group in optimizer.param_groups:
        print(f"Restored learning rate: {group['lr']}")

    # --------------------------------------------------
    # Continue training
    # --------------------------------------------------

    print("\nContinuing LayerNorm overfit test...\n")

    for additional_epoch in range(1, ADDITIONAL_EPOCHS + 1):

        epoch = start_epoch + additional_epoch

        model.train()
        total_loss = 0.0

        for batch in loader:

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
                    f"Non-finite loss at epoch {epoch}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        # Evaluate on the same eight samples
        cer, exact_match, examples = evaluate(
            model,
            loader,
            device,
        )

        improved = cer < best_cer

        # Save best checkpoint
        if improved:

            best_cer = cer

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": average_loss,
                    "cer": cer,
                    "characters": CHARACTERS,
                },
                CHECKPOINT_PATH,
            )

            print(
                f"\nNew best checkpoint saved at epoch {epoch}!"
            )

        # Save latest state for recovery
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": average_loss,
                "cer": cer,
                "best_cer": best_cer,
                "characters": CHARACTERS,
            },
            LATEST_CHECKPOINT_PATH,
        )

        if (
            additional_epoch % PRINT_INTERVAL == 0
            or additional_epoch == 1
            or improved
            or exact_match == 1.0
        ):

            print(
                f"Epoch {epoch:3d} "
                f"| Loss: {average_loss:.4f} "
                f"| CER: {cer:.2%} "
                f"| Best CER: {best_cer:.2%} "
                f"| Exact: {exact_match:.2%}"
            )

            for target, prediction in examples:
                print(f"  Expected:  {target}")
                print(f"  Predicted: {prediction}")

            print("-" * 60)

        if exact_match == 1.0:

            print("\nAll eight samples recognized perfectly!")
            break

    # --------------------------------------------------
    # Load best checkpoint for final evaluation
    # --------------------------------------------------

    best_checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    print("\n--- Final Evaluation ---")
    print(f"Best epoch: {best_checkpoint['epoch']}")
    print(f"Best CER: {best_checkpoint['cer']:.2%}")

    cer, exact_match, examples = evaluate(
        model,
        loader,
        device,
    )

    print(f"Final CER: {cer:.2%}")
    print(f"Exact Match: {exact_match:.2%}")

    for target, prediction in examples:
        print(f"Expected:  {target}")
        print(f"Predicted: {prediction}")

    inspect_raw_predictions(
        model,
        loader,
        device,
    )

    print("\nContinuation completed.")


if __name__ == "__main__":
    main()
