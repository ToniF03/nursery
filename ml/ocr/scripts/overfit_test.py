
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import CHARACTERS


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"

LABELS_PATH = DATASET_DIR / "splits" / "train.jsonl"

CHECKPOINT_DIR = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "overfit_test"
)

# Exactly the same samples as in inspect_dataset.py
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
EPOCHS = 300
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

        for batch_index, batch in enumerate(loader):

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

                errors = edit_distance(target, prediction)

                total_errors += errors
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

    exact_match = exact_matches / total_samples

    return cer, exact_match, examples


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

            print(f"\nSample {index}")
            print("Expected:", repr(target))
            print("Raw tokens:", len(tokens))
            print("Blank steps:", blank_count)
            print("Decoded:", repr("".join(decoded)))

            print("First 40 raw predictions:")

            print([
                "<BLANK>" if token == BLANK_ID
                else ID_TO_CHAR[token]
                for token in tokens[:40]
            ])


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

    # Load original dataset
    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
    )

    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError("Sample index exceeds dataset size.")

    # Select exactly eight samples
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

    best_cer = float("inf")

    print("\nStarting overfit test...")

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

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
                    f"Non-finite loss at epoch {epoch + 1}"
                )

            loss.backward()

            # --------------------------------------------------
            # Gradient Diagnostics (first batch, first epoch)
            # --------------------------------------------------

            if epoch == 0 and batch_index == 0:

                print("\n--- Gradient Diagnostics ---")

                module_gradients = {
                    "CNN": [],
                    "Projection": [],
                    "LSTM": [],
                    "Classifier": [],
                }

                for name, parameter in model.named_parameters():

                    if parameter.grad is None:
                        print(f"{name}: NO GRADIENT")
                        continue

                    gradient = parameter.grad.detach()

                    if not torch.isfinite(gradient).all():
                        print(f"{name}: NON-FINITE GRADIENT")
                        continue

                    norm = gradient.norm().item()

                    if name.startswith("cnn."):
                        module_gradients["CNN"].append(norm)
                    elif name.startswith("projection."):
                        module_gradients["Projection"].append(norm)
                    elif name.startswith("lstm."):
                        module_gradients["LSTM"].append(norm)
                    elif name.startswith("classifier."):
                        module_gradients["Classifier"].append(norm)

                for module_name, gradients in module_gradients.items():

                    if gradients:
                        total_norm = sum(g ** 2 for g in gradients) ** 0.5

                        print(
                            f"{module_name:12s} | "
                            f"Gradient norm: {total_norm:.8f} | "
                            f"Parameters: {len(gradients)}"
                        )
                    else:
                        print(f"{module_name:12s} | NO GRADIENTS")

                print("----------------------------\n")

            # Gradient clipping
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

        print_every_epoch = (
            (epoch + 1) % PRINT_INTERVAL == 0
            or epoch == 0
        )

        if print_every_epoch:

            print(
                f"Epoch {epoch + 1:3d}/{EPOCHS} "
                f"| Loss: {average_loss:.4f} "
                f"| CER: {cer:.2%} "
                f"| Exact: {exact_match:.2%}"
            )

            for target, prediction in examples:
                print(f"  Expected:  {target}")
                print(f"  Predicted: {prediction}")

            print("-" * 60)

        # Save best checkpoint
        if cer < best_cer:

            best_cer = cer

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": average_loss,
                "cer": cer,
                "characters": CHARACTERS,
            }

            torch.save(
                checkpoint,
                CHECKPOINT_DIR / "best_model.pt",
            )

        # Stop if all eight samples are recognized perfectly
        if exact_match == 1.0:

            print("\nAll eight samples recognized perfectly!")
            break
        
    # Load the best model before inspecting its raw predictions.
    checkpoint = torch.load(
        CHECKPOINT_DIR / "best_model.pt",
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    inspect_raw_predictions(
        model,
        loader,
        device,
    )

    print("\nOverfit test completed.")
    print(f"Best CER: {best_cer:.2%}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
