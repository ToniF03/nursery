from collections import Counter
from pathlib import Path
import unicodedata

import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.config.charset import BLANK_ID, NUM_CLASSES


# ==================================================
# Configuration
# ==================================================

# Expected location:
# ml/ocr/scripts/real_world/medication/evaluate_medication.py
ROOT_DIR = Path(__file__).resolve().parents[5]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"
IMAGE_DIR = (
    DATASET_DIR
    / "images"
    / "medication_v2"
    / "line_crops"
)
ANNOTATION_DIR = (
    DATASET_DIR
    / "annotations"
    / "medication_v2_lines"
)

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
NUM_EXAMPLES = 20


# ==================================================
# Text normalization
# ==================================================

def normalize_text(text: str) -> str:
    """Apply the same Unicode normalization used by the charset."""
    text = text.replace("µ", "μ")
    return unicodedata.normalize("NFC", text)


# ==================================================
# Edit distance
# ==================================================

def edit_distance(reference: str, hypothesis: str) -> int:
    """Levenshtein distance using O(len(hypothesis)) memory."""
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
# Checkpoint loading
# ==================================================

def load_model(device: torch.device):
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

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n--- Checkpoint Information ---")
    print(f"Path:             {CHECKPOINT_PATH}")
    print(f"Epoch:            {checkpoint.get('epoch', 'Unknown')}")
    print(
        "Validation CER:   "
        f"{checkpoint.get('validation_cer', 'Not stored')}"
    )
    print(
        "Validation Loss:  "
        f"{checkpoint.get('validation_loss', 'Not stored')}"
    )
    print(f"Number of classes: {NUM_CLASSES}")

    return model


# ==================================================
# Evaluation
# ==================================================

def evaluate_model(model, loader, device: torch.device):
    model.eval()

    total_errors = 0
    total_characters = 0
    exact_matches = 0
    total_samples = 0

    blank_steps = 0
    total_steps = 0
    total_predicted_characters = 0

    predicted_character_counts = Counter()
    examples = []

    print("\nStarting medication document evaluation...")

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

            raw_predictions = log_probs.argmax(dim=2)

            for index, (prediction, target) in enumerate(
                zip(predictions, targets)
            ):
                target = normalize_text(target)
                prediction = normalize_text(prediction)

                valid_steps = int(input_lengths[index].item())
                raw_tokens = raw_predictions[:valid_steps, index].tolist()

                blank_count = sum(
                    token == BLANK_ID
                    for token in raw_tokens
                )

                blank_steps += blank_count
                total_steps += len(raw_tokens)

                predicted_character_counts.update(prediction)
                total_predicted_characters += len(prediction)

                distance = edit_distance(target, prediction)

                total_errors += distance
                total_characters += len(target)

                if prediction == target:
                    exact_matches += 1

                total_samples += 1

                if distance > 0:
                    examples.append({
                        "target": target,
                        "prediction": prediction,
                        "distance": distance,
                    })

            if (batch_index + 1) % 25 == 0:
                print(
                    f"Processed {batch_index + 1}/"
                    f"{len(loader)} batches"
                )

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
    average_prediction_length = (
        total_predicted_characters / total_samples
        if total_samples > 0
        else 0.0
    )

    print("\n" + "=" * 60)
    print("MEDICATION DOCUMENT BASELINE RESULTS")
    print("=" * 60)

    print(f"Samples evaluated:       {total_samples}")
    print(f"Exact matches:            {exact_matches}")
    print(f"Total character errors:   {total_errors}")
    print(f"Total reference chars:    {total_characters}")
    print(f"Average prediction length:{average_prediction_length:8.2f}")

    print(f"\nCharacter Error Rate:     {cer:.4%}")
    print(f"Exact Match Accuracy:     {exact_match:.2%}")
    print(f"CTC Blank Ratio:          {blank_ratio:.2%}")

    print("\n--- Dataset Verification ---")
    print(f"Dataset size:             {len(loader.dataset)}")
    print(f"Samples processed:        {total_samples}")
    print(f"Batches available:        {len(loader)}")

    if total_samples != len(loader.dataset):
        print("Dataset processing: FAILED")
    else:
        print("Dataset processing: PASSED")

    print("\n--- Most Frequently Predicted Characters ---")
    for character, count in predicted_character_counts.most_common(15):
        print(f"{character!r}: {count}")

    examples.sort(
        key=lambda item: item["distance"],
        reverse=True,
    )

    print("\n--- Recognition Errors ---")
    if not examples:
        print("No recognition errors found!")
    else:
        for example in examples[:NUM_EXAMPLES]:
            print(f"\nExpected:      {example['target']!r}")
            print(f"Predicted:     {example['prediction']!r}")
            print(f"Edit distance: {example['distance']}")
            print("-" * 50)

    return {
        "samples": total_samples,
        "cer": cer,
        "exact_match": exact_match,
        "blank_ratio": blank_ratio,
        "errors": total_errors,
        "reference_characters": total_characters,
    }


# ==================================================
# Main
# ==================================================

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Dataset split: {DATASET_SPLIT}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Line-crop image directory not found: {IMAGE_DIR}"
        )

    labels_path = ANNOTATION_DIR / f"{DATASET_SPLIT}.jsonl"

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Dataset labels not found: {labels_path}"
        )

    print("\nLoading medication line-crop dataset...")

    loader = create_dataloader(
        labels_path=labels_path,
        images_dir=IMAGE_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Test samples: {len(loader.dataset)}")
    print(f"Test batches: {len(loader)}")

    model = load_model(device)

    evaluate_model(
        model=model,
        loader=loader,
        device=device,
    )


if __name__ == "__main__":
    main()
