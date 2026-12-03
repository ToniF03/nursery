
import torch
import torch.nn as nn

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BATCH_SIZE = 4
TRAINING_STEPS = 2000
LEARNING_RATE = 0.001

LABELS_PATH = "ml/ocr/dataset/splits/train.jsonl"
IMAGES_DIR = "ml/ocr/dataset"

PRINT_INTERVAL = 100


# --------------------------------------------------
# Find a batch with different text labels
# --------------------------------------------------

def find_diverse_batch(loader):

    best_batch = None
    best_unique_count = 0

    for batch in loader:

        unique_count = len(set(batch["texts"]))

        if unique_count > best_unique_count:
            best_batch = batch
            best_unique_count = unique_count

        if unique_count == BATCH_SIZE:
            break

    if best_batch is None:
        raise RuntimeError("Could not find a training batch.")

    print(
        f"Selected batch with "
        f"{best_unique_count}/{BATCH_SIZE} unique texts."
    )

    return best_batch


def inspect_ctc_resolution(batch):
    widths = batch["widths"]
    targets = batch["targets"]
    target_lengths = batch["target_lengths"]

    output_lengths = CRNN.output_lengths(widths)

    offset = 0

    print("\n--- CTC Resolution Analysis ---")

    for index, target_length_tensor in enumerate(target_lengths):
        target_length = int(target_length_tensor.item())

        target = targets[
            offset:offset + target_length
        ].tolist()

        offset += target_length

        repeated = sum(
            a == b
            for a, b in zip(target, target[1:])
        )

        minimum_steps = target_length + repeated

        image_width = int(widths[index].item())
        available_steps = int(output_lengths[index].item())

        reserve = available_steps - minimum_steps

        print(f"\nSample {index}: {batch['texts'][index]}")
        print(f"Image width:       {image_width}")
        print(f"Available steps:   {available_steps}")
        print(f"Target characters: {target_length}")
        print(f"Repeated chars:    {repeated}")
        print(f"Minimum steps:     {minimum_steps}")
        print(f"Remaining reserve: {reserve}")

        if reserve < 0:
            print("STATUS: IMPOSSIBLE - insufficient CTC steps")
        elif reserve == 0:
            print("STATUS: CRITICAL - no alignment reserve")
        else:
            print("STATUS: OK")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Load dataset
    loader = create_dataloader(
        labels_path=LABELS_PATH,
        images_dir=IMAGES_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # Select a batch with diverse text labels
    batch = find_diverse_batch(loader)
    
    # Inspect the CTC resolution for the selected batch
    inspect_ctc_resolution(batch)

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)

    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    texts = batch["texts"]

    print("\n--- Selected Training Samples ---")

    for index, text in enumerate(texts):
        print(f"{index}: {text}")

    # Initialize a fresh model
    model = CRNN().to(device)

    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("\n--- Overfitting Test ---")

    for step in range(1, TRAINING_STEPS + 1):

        model.train()

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        log_probs = model(images, widths)

        # Calculate CTC loss
        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        # Backpropagation
        loss.backward()

        # Gradient clipping
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        # Update parameters
        optimizer.step()

        # Inspect predictions periodically
        if step == 1 or step % PRINT_INTERVAL == 0:

            model.eval()

            with torch.no_grad():

                log_probs = model(images, widths)

                input_lengths = model.output_lengths(widths)

                predictions = ctc_greedy_decode(
                    log_probs,
                    input_lengths,
                )

            exact_matches = sum(
                predicted == expected
                for predicted, expected in zip(predictions, texts)
            )

            print(
                f"\nStep {step:03d}/{TRAINING_STEPS} "
                f"| Loss: {loss.item():.6f} "
                f"| Exact matches: {exact_matches}/{BATCH_SIZE}"
            )

            for expected, predicted in zip(texts, predictions):

                print(f"Expected:  {expected}")
                print(f"Predicted: {predicted}")
                print("-" * 45)

            # Stop if all four samples are recognized perfectly
            if exact_matches == BATCH_SIZE:
                print("All samples recognized correctly!")
                break

    print("\nOverfitting test completed.")


if __name__ == "__main__":
    main()
