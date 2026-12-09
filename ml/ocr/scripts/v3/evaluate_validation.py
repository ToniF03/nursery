
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import BLANK_ID, NUM_CLASSES


# ==================================================
# Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "v3_3_2"
    / "rendered"
)

VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "learning_rate_comparison"
    / "lr_0_0005"
    / "final_model.pt"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_2"
)

OUTPUT_PATH = OUTPUT_DIR / "validation_evaluation.json"

BATCH_SIZE = 16
NUM_WORST_EXAMPLES = 30


# ==================================================
# Metrics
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


def calculate_wer(reference: str, hypothesis: str) -> tuple[int, int]:

    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    errors = edit_distance(
        reference_words,
        hypothesis_words,
    )

    return errors, len(reference_words)


# ==================================================
# Evaluation
# ==================================================

def evaluate_model(model, loader, device):

    model.eval()

    total_char_errors = 0
    total_reference_chars = 0

    total_word_errors = 0
    total_reference_words = 0

    exact_matches = 0
    total_samples = 0

    blank_steps = 0
    total_steps = 0

    predicted_characters = 0
    expected_characters = 0

    predicted_character_counts = Counter()

    category_metrics = defaultdict(lambda: {
        "samples": 0,
        "character_errors": 0,
        "reference_characters": 0,
        "exact_matches": 0,
    })

    examples = []

    sample_index = 0

    print("\nStarting validation evaluation...")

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

                prediction = prediction
                target = target

                # Retrieve category from the original JSONL entry.
                metadata = loader.dataset.samples[sample_index]
                category = metadata.get("category", "unknown")

                sample_index += 1

                # CTC blank statistics.
                raw_tokens = raw_predictions[
                    :input_lengths[index],
                    index,
                ].tolist()

                blank_steps += sum(
                    token == BLANK_ID
                    for token in raw_tokens
                )

                total_steps += len(raw_tokens)

                # Character statistics.
                predicted_character_counts.update(prediction)

                predicted_characters += len(prediction)
                expected_characters += len(target)

                char_errors = edit_distance(
                    target,
                    prediction,
                )

                word_errors, reference_words = calculate_wer(
                    target,
                    prediction,
                )

                total_char_errors += char_errors
                total_reference_chars += len(target)

                total_word_errors += word_errors
                total_reference_words += reference_words

                is_exact_match = prediction == target

                if is_exact_match:
                    exact_matches += 1

                # Category metrics.
                category_metrics[category]["samples"] += 1
                category_metrics[category]["character_errors"] += char_errors
                category_metrics[category]["reference_characters"] += len(target)

                if is_exact_match:
                    category_metrics[category]["exact_matches"] += 1

                # Keep every sample for later inspection.
                examples.append({
                    "index": sample_index - 1,
                    "category": category,
                    "target": target,
                    "prediction": prediction,
                    "character_errors": char_errors,
                    "exact_match": is_exact_match,
                })

                total_samples += 1

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed {sample_index}/"
                    f"{len(loader.dataset)} samples"
                )

    # ==================================================
    # Aggregate metrics
    # ==================================================

    cer = (
        total_char_errors / total_reference_chars
        if total_reference_chars else 0.0
    )

    wer = (
        total_word_errors / total_reference_words
        if total_reference_words else 0.0
    )

    exact_match = (
        exact_matches / total_samples
        if total_samples else 0.0
    )

    blank_ratio = (
        blank_steps / total_steps
        if total_steps else 0.0
    )

    average_predicted_length = (
        predicted_characters / total_samples
        if total_samples else 0.0
    )

    average_expected_length = (
        expected_characters / total_samples
        if total_samples else 0.0
    )

    category_results = {}

    for category, metrics in sorted(category_metrics.items()):

        category_cer = (
            metrics["character_errors"]
            / metrics["reference_characters"]
            if metrics["reference_characters"] else 0.0
        )

        category_exact_match = (
            metrics["exact_matches"] / metrics["samples"]
            if metrics["samples"] else 0.0
        )

        category_results[category] = {
            "samples": metrics["samples"],
            "cer": category_cer,
            "exact_match": category_exact_match,
        }

    # ==================================================
    # Worst examples
    # ==================================================

    worst_examples = sorted(
        examples,
        key=lambda item: (
            item["character_errors"],
            not item["exact_match"],
        ),
        reverse=True,
    )[:NUM_WORST_EXAMPLES]

    # ==================================================
    # Result object
    # ==================================================

    results = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),

        "summary": {
            "samples_evaluated": total_samples,
            "character_errors": total_char_errors,
            "reference_characters": total_reference_chars,
            "word_errors": total_word_errors,
            "reference_words": total_reference_words,

            "cer": cer,
            "wer": wer,
            "exact_match": exact_match,
            "blank_ratio": blank_ratio,

            "average_predicted_characters": average_predicted_length,
            "average_expected_characters": average_expected_length,
        },

        "categories": category_results,

        "predicted_character_distribution": {
            character: count
            for character, count
            in predicted_character_counts.most_common()
        },

        "worst_examples": worst_examples,

        "all_examples": examples,
    }

    return results


# ==================================================
# Main
# ==================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("NURSERY OCR - V3.3.2 VALIDATION EVALUATION")
    print("=" * 60)

    print(f"\nDevice: {device}")

    # --------------------------------------------------
    # Validate paths
    # --------------------------------------------------

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not VALIDATION_LABELS.exists():
        raise FileNotFoundError(
            f"Validation labels not found: {VALIDATION_LABELS}"
        )

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    print("\nLoading validation dataset...")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    print(f"Validation samples: {len(dataset)}")
    print(f"Validation batches: {len(loader)}")

    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

    print("\nLoading checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model = CRNN(
        num_classes=NUM_CLASSES,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded successfully.")

    for key in ("step", "learning_rate", "cer"):
        if key in checkpoint:
            print(f"{key}: {checkpoint[key]}")

    # --------------------------------------------------
    # Evaluate
    # --------------------------------------------------

    results = evaluate_model(
        model=model,
        loader=loader,
        device=device,
    )

    # --------------------------------------------------
    # Verify complete evaluation
    # --------------------------------------------------

    evaluated = results["summary"]["samples_evaluated"]

    print("\n--- Dataset Verification ---")

    print(f"Dataset size:      {len(dataset)}")
    print(f"Samples evaluated: {evaluated}")

    if evaluated != len(dataset):
        raise RuntimeError(
            "Not all validation samples were evaluated."
        )

    print("Dataset processing: PASSED")

    # --------------------------------------------------
    # Print results
    # --------------------------------------------------

    summary = results["summary"]

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print(f"Samples:             {summary['samples_evaluated']}")
    print(f"CER:                 {summary['cer']:.4%}")
    print(f"WER:                 {summary['wer']:.4%}")
    print(f"Exact Match:         {summary['exact_match']:.2%}")
    print(f"CTC Blank Ratio:     {summary['blank_ratio']:.2%}")

    print(
        "Average prediction: "
        f"{summary['average_predicted_characters']:.2f} characters"
    )

    print(
        "Average reference:  "
        f"{summary['average_expected_characters']:.2f} characters"
    )

    # --------------------------------------------------
    # Category results
    # --------------------------------------------------

    print("\n--- CER by Category ---")

    for category, metrics in results["categories"].items():

        print(
            f"{category:20} "
            f"| Samples: {metrics['samples']:4} "
            f"| CER: {metrics['cer']:8.2%} "
            f"| Exact: {metrics['exact_match']:8.2%}"
        )

    # --------------------------------------------------
    # Worst examples
    # --------------------------------------------------

    print("\n--- Worst Recognition Examples ---")

    for example in results["worst_examples"]:

        print(f"\nCategory:   {example['category']}")
        print(f"Expected:   {example['target']!r}")
        print(f"Predicted:  {example['prediction']!r}")
        print(f"Errors:     {example['character_errors']}")

    # --------------------------------------------------
    # Save JSON
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Results saved to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
