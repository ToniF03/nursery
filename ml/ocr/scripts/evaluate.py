
from collections import Counter
from pathlib import Path

import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.models.crnn import CRNN

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES


# ==================================================
# Configuration
# ==================================================

# Select the dataset to evaluate.
#
# Available:
#   train      -> Training dataset
#   validation -> Validation dataset
#   test       -> Test dataset

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
SPLITS_DIR = DATASET_DIR / "splits"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "v2"
    / "best_model.pt"
)

DATASET_SPLIT = "validation"

DATASET_PATHS = {
    "train": "ml/ocr/dataset/splits/train.jsonl",
    "validation": "ml/ocr/dataset/splits/validation.jsonl",
    "test": "ml/ocr/dataset/splits/test.jsonl",
}

IMAGES_DIR = "ml/ocr/dataset"

BATCH_SIZE = 16

# Number of recognition examples to display
NUM_EXAMPLES = 10


# ==================================================
# Utility: Edit Distance
# ==================================================

def edit_distance(reference: str, hypothesis: str) -> int:
    """
    Calculate the Levenshtein distance between two strings.

    The Levenshtein distance measures the minimum number
    of character operations required to transform one
    string into another.

    Allowed operations:
        - Substitution
        - Deletion
        - Insertion
    """

    # Initial row:
    # Transform an empty reference into the hypothesis.
    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):

        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):

            # Replace one character
            substitution = (
                previous_row[j - 1]
                + (ref_char != hyp_char)
            )

            # Delete one character
            deletion = previous_row[j] + 1

            # Insert one character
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


# ==================================================
# Dataset Evaluation
# ==================================================

def evaluate_model(
    model,
    loader,
    device,
):
    """
    Evaluate the OCR model on an entire dataset.

    Calculates:
        - Character Error Rate (CER)
        - Exact Match Accuracy
        - CTC Blank Ratio
        - Average predicted sequence length
        - Most frequently predicted characters

    Also collects a few recognition examples.
    """

    model.eval()

    # --------------------------------------------------
    # Evaluation counters
    # --------------------------------------------------

    total_distance = 0
    total_characters = 0

    exact_matches = 0
    total_samples = 0

    blank_steps = 0
    total_steps = 0

    predicted_characters = 0
    expected_characters = 0

    predicted_token_counts = Counter()

    examples = []

    batches_processed = 0

    # --------------------------------------------------
    # Process all batches
    # --------------------------------------------------

    with torch.no_grad():

        for batch in loader:

            batches_processed += 1

            images = batch["images"].to(device)

            # Original image widths before padding
            widths = batch["widths"]

            # Actual text labels
            targets = batch["texts"]

            # --------------------------------------------------
            # Model prediction
            # --------------------------------------------------

            log_probs = model(
                images,
                widths,
            )

            # Calculate valid output lengths.
            # The CNN reduces the horizontal resolution by 4.
            input_lengths = model.output_lengths(widths)

            # --------------------------------------------------
            # CTC Greedy Decoding
            # --------------------------------------------------

            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            # Raw predictions before CTC collapsing.
            #
            # Shape:
            # [time_steps, batch_size]
            raw_predictions = log_probs.argmax(dim=2)

            # --------------------------------------------------
            # Analyze individual samples
            # --------------------------------------------------

            for index, (prediction, target) in enumerate(
                zip(predictions, targets)
            ):

                # Extract the raw token predictions for this image.
                # Ignore padded time steps.
                raw_tokens = raw_predictions[
                    :input_lengths[index],
                    index,
                ].tolist()

                # Count blank predictions
                blank_count = sum(
                    token == BLANK_ID
                    for token in raw_tokens
                )

                blank_steps += blank_count
                total_steps += len(raw_tokens)

                # Count predicted and expected characters
                predicted_characters += len(prediction)
                expected_characters += len(target)

                # Count predicted non-blank tokens
                predicted_token_counts.update(
                    token
                    for token in raw_tokens
                    if token != BLANK_ID
                )

                # Calculate edit distance
                distance = edit_distance(
                    target,
                    prediction,
                )

                total_distance += distance
                total_characters += len(target)

                # Check exact match
                if prediction == target:
                    exact_matches += 1

                total_samples += 1

                # Save a few examples
                if len(examples) < NUM_EXAMPLES:
                    examples.append(
                        (target, prediction)
                    )

    # --------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------

    cer = (
        total_distance / total_characters
        if total_characters > 0
        else 0.0
    )

    exact_match = (
        exact_matches / total_samples
        if total_samples > 0
        else 0.0
    )

    blank_ratio = (
        blank_steps / total_steps
        if total_steps > 0
        else 0.0
    )

    average_predicted = (
        predicted_characters / total_samples
        if total_samples > 0
        else 0.0
    )

    average_expected = (
        expected_characters / total_samples
        if total_samples > 0
        else 0.0
    )

    # --------------------------------------------------
    # Print evaluation results
    # --------------------------------------------------

    print("\n--- Evaluation Results ---")

    print(f"Samples:       {total_samples}")
    print(f"Total errors:  {total_distance}")
    print(f"CER:           {cer:.4%}")
    print(f"Exact matches: {exact_match:.2%}")

    # --------------------------------------------------
    # Dataset processing verification
    # --------------------------------------------------

    print("\n--- Dataset Verification ---")

    expected_dataset_size = len(loader.dataset)

    print(f"Dataset size:       {expected_dataset_size}")
    print(f"Samples processed:  {total_samples}")
    print(f"Batches available:  {len(loader)}")
    print(f"Batches processed:  {batches_processed}")

    if total_samples != expected_dataset_size:
        print(
            "WARNING: Not all dataset samples were processed!"
        )
    else:
        print("Dataset processing: PASSED")

    # --------------------------------------------------
    # CTC Diagnostics
    # --------------------------------------------------

    print("\n--- CTC Diagnostics ---")

    print(f"Blank ratio: {blank_ratio:.2%}")

    print(
        f"Average predicted characters: "
        f"{average_predicted:.2f}"
    )

    print(
        f"Average expected characters: "
        f"{average_expected:.2f}"
    )

    # --------------------------------------------------
    # Most frequent predicted characters
    # --------------------------------------------------

    print("\nMost frequent predicted characters:")

    for token, count in predicted_token_counts.most_common(15):

        character = ID_TO_CHAR[token]

        print(
            f"{character!r}: {count}"
        )

    # --------------------------------------------------
    # Recognition examples
    # --------------------------------------------------

    print("\n--- Recognition Examples ---")

    for target, prediction in examples:

        print(f"Expected:   {target}")
        print(f"Predicted:  {prediction}")
        print("-" * 50)


# ==================================================
# Main
# ==================================================

def main():

    # --------------------------------------------------
    # Device selection
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # Validate configuration
    # --------------------------------------------------

    if DATASET_SPLIT not in DATASET_PATHS:
        raise ValueError(
            f"Unknown dataset split: {DATASET_SPLIT}"
        )

    labels_path = Path(DATASET_PATHS[DATASET_SPLIT])

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Dataset labels not found: {labels_path}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    loader = create_dataloader(
    labels_path=SPLITS_DIR / f"{DATASET_SPLIT}.jsonl",
    images_dir=DATASET_DIR,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

    print(f"\nDataset split: {DATASET_SPLIT}")
    print(f"Dataset size: {len(loader.dataset)}")
    print(f"Number of batches: {len(loader)}")

    # --------------------------------------------------
    # Initialize model
    # --------------------------------------------------

    model = CRNN().to(device)

    # Load trained weights
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )
    
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    print("\n--- Checkpoint Diagnostics ---")

    print("Checkpoint keys:")
    for key in checkpoint.keys():
        print(f"  {key}")

    print("\nModel state dict:")
    for name, tensor in checkpoint["model_state_dict"].items():
        print(f"{name}: {tuple(tensor.shape)}")

    print("\nCurrent number of classes:", NUM_CLASSES)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"\nLoaded checkpoint from epoch: "
        f"{checkpoint['epoch']}"
    )

    print(
        f"Checkpoint validation loss: "
        f"{checkpoint['validation_loss']:.4f}"
    )

    # --------------------------------------------------
    # Run evaluation
    # --------------------------------------------------

    evaluate_model(
        model=model,
        loader=loader,
        device=device,
    )


if __name__ == "__main__":
    main()
