
from collections import Counter
from pathlib import Path
import unicodedata

import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES


# ==================================================
# Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
SPLITS_DIR = DATASET_DIR / "splits"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "v2_layer_norm"
    / "best_model.pt"
)

DATASET_SPLIT = "test"

BATCH_SIZE = 16
NUM_EXAMPLES = 15


# ==================================================
# Text normalization
# ==================================================

def normalize_text(text: str) -> str:
    """
    Apply the same Unicode normalization used by the charset.
    """

    text = text.replace("µ", "μ")

    return unicodedata.normalize("NFC", text)


# ==================================================
# Edit Distance
# ==================================================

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


# ==================================================
# Checkpoint Loading
# ==================================================

def load_model(device):

    print("\nLoading LayerNorm CRNN...")

    model = CRNNLayerNorm().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\n--- Checkpoint Information ---")

    print(f"Epoch: {checkpoint.get('epoch', 'Unknown')}")

    print(
        "Validation CER:",
        checkpoint.get("validation_cer", "Not stored")
    )

    print(
        "Validation Loss:",
        checkpoint.get("validation_loss", "Not stored")
    )

    print(f"Number of classes: {NUM_CLASSES}")

    return model


# ==================================================
# Evaluation
# ==================================================

def evaluate_model(model, loader, device):

    model.eval()

    total_errors = 0
    total_characters = 0

    exact_matches = 0
    total_samples = 0

    blank_steps = 0
    total_steps = 0

    predicted_character_counts = Counter()

    examples = []

    print("\nStarting evaluation...")

    with torch.no_grad():

        for batch_index, batch in enumerate(loader):

            images = batch["images"].to(device)
            widths = batch["widths"]

            targets = batch["texts"]

            log_probs = model(
                images,
                widths,
            )

            input_lengths = model.output_lengths(widths)

            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            raw_predictions = log_probs.argmax(dim=2)

            for index, (prediction, target) in enumerate(
                zip(predictions, targets)
            ):

                target = normalize_text(target)
                prediction = normalize_text(prediction)

                # Valid CTC time steps for this sample.
                raw_tokens = raw_predictions[
                    :input_lengths[index],
                    index,
                ].tolist()

                # Blank statistics.
                blank_count = sum(
                    token == BLANK_ID
                    for token in raw_tokens
                )

                blank_steps += blank_count
                total_steps += len(raw_tokens)

                # Character distribution after CTC decoding.
                predicted_character_counts.update(prediction)

                # Edit distance.
                distance = edit_distance(
                    target,
                    prediction,
                )

                total_errors += distance
                total_characters += len(target)

                # Exact match.
                if prediction == target:
                    exact_matches += 1

                total_samples += 1

                # Store all errors for later inspection.
                if distance > 0:
                    examples.append({
                        "target": target,
                        "prediction": prediction,
                        "distance": distance,
                    })

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed "
                    f"{batch_index + 1}/{len(loader)} batches"
                )

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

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

    blank_ratio = (
        blank_steps / total_steps
        if total_steps > 0
        else 0.0
    )

    average_predicted = (
        sum(len(example) for example in [])
        if total_samples == 0
        else None
    )

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    print(f"Samples evaluated:    {total_samples}")
    print(f"Total character errors: {total_errors}")
    print(f"Total reference chars:  {total_characters}")

    print(f"\nCharacter Error Rate:  {cer:.4%}")
    print(f"Exact Match Accuracy:  {exact_match:.2%}")

    print(f"\nCTC Blank Ratio:       {blank_ratio:.2%}")

    print("\n--- Dataset Verification ---")

    print(f"Dataset size:       {len(loader.dataset)}")
    print(f"Samples processed:  {total_samples}")
    print(f"Batches available:  {len(loader)}")

    if total_samples != len(loader.dataset):
        print("WARNING: Not all samples were processed!")
    else:
        print("Dataset processing: PASSED")

    # --------------------------------------------------
    # Character distribution
    # --------------------------------------------------

    print("\n--- Most Frequently Predicted Characters ---")

    for character, count in predicted_character_counts.most_common(15):
        print(f"{character!r}: {count}")

    # --------------------------------------------------
    # Worst recognition examples
    # --------------------------------------------------

    examples.sort(
        key=lambda item: item["distance"],
        reverse=True,
    )

    print("\n--- Recognition Errors ---")

    if not examples:
        print("No recognition errors found!")
    else:
        for example in examples[:NUM_EXAMPLES]:

            print(f"\nExpected:  {example['target']!r}")
            print(f"Predicted: {example['prediction']!r}")
            print(f"Edit distance: {example['distance']}")
            print("-" * 50)


# ==================================================
# Main
# ==================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # Validate paths
    # --------------------------------------------------

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    labels_path = SPLITS_DIR / f"{DATASET_SPLIT}.jsonl"

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Dataset labels not found: {labels_path}"
        )

    # --------------------------------------------------
    # Load test dataset
    # --------------------------------------------------

    print("\nLoading test dataset...")

    loader = create_dataloader(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Test samples: {len(loader.dataset)}")
    print(f"Test batches: {len(loader)}")

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------

    model = load_model(device)

    # --------------------------------------------------
    # Evaluate
    # --------------------------------------------------

    evaluate_model(
        model=model,
        loader=loader,
        device=device,
    )


if __name__ == "__main__":
    main()
