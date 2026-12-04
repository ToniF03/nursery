
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.crnn import CRNN
from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
SPLITS_DIR = DATASET_DIR / "splits"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml" / "ocr" / "checkpoints"
    / "v2" / "best_model.pt"
)

OUTPUT_DIR = DATASET_DIR / "analysis"

BATCH_SIZE = 16

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Greedy CTC decoder
# --------------------------------------------------

def greedy_decode(log_probs, input_lengths):
    """
    Converts CTC predictions into character sequences.

    1. Select the most probable class at each timestep.
    2. Collapse consecutive duplicate tokens.
    3. Remove blank tokens.
    """

    predictions = log_probs.argmax(dim=2)
    predictions = predictions.transpose(0, 1)

    decoded = []

    for batch_index, sequence in enumerate(predictions):
        length = input_lengths[batch_index].item()

        sequence = sequence[:length].tolist()

        result = []
        previous = None

        for token in sequence:
            if token != previous and token != BLANK_ID:
                result.append(ID_TO_CHAR[token])

            previous = token

        decoded.append("".join(result))

    return decoded


# --------------------------------------------------
# Levenshtein alignment
# --------------------------------------------------

def align_strings(reference, prediction):
    """
    Returns an optimal character-level alignment.

    Operations:
        S = substitution
        D = deletion
        I = insertion
        M = match
    """

    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = (
                0 if reference[i - 1] == prediction[j - 1]
                else 1
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    # Backtracking
    alignment = []

    i = len(reference)
    j = len(prediction)

    while i > 0 or j > 0:

        # Match or substitution
        if i > 0 and j > 0:
            cost = (
                0 if reference[i - 1] == prediction[j - 1]
                else 1
            )

            if dp[i][j] == dp[i - 1][j - 1] + cost:
                operation = "M" if cost == 0 else "S"

                alignment.append((
                    operation,
                    reference[i - 1],
                    prediction[j - 1],
                ))

                i -= 1
                j -= 1
                continue

        # Deletion
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append((
                "D",
                reference[i - 1],
                None,
            ))

            i -= 1
            continue

        # Insertion
        if j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            alignment.append((
                "I",
                None,
                prediction[j - 1],
            ))

            j -= 1
            continue

        raise RuntimeError("Alignment backtracking failed.")

    alignment.reverse()

    return alignment


# --------------------------------------------------
# Error analysis
# --------------------------------------------------

def analyze_alignment(reference, prediction, stats):
    alignment = align_strings(reference, prediction)

    for operation, expected, predicted in alignment:

        if operation == "M":
            stats["matches"] += 1

        elif operation == "S":
            stats["substitutions"] += 1
            stats["substitution_pairs"][(expected, predicted)] += 1

        elif operation == "D":
            stats["deletions"] += 1
            stats["deleted_characters"][expected] += 1

        elif operation == "I":
            stats["insertions"] += 1
            stats["inserted_characters"][predicted] += 1


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print(f"Using device: {device}")

    loader = create_dataloader(
        labels_path=SPLITS_DIR / "test.jsonl",
        images_dir=DATASET_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = CRNN().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Loaded checkpoint: epoch {checkpoint['epoch']}"
    )

    stats = {
        "matches": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "substitution_pairs": Counter(),
        "deleted_characters": Counter(),
        "inserted_characters": Counter(),
    }

    field_stats = defaultdict(
        lambda: {
            "samples": 0,
            "errors": 0,
            "reference_characters": 0,
        }
    )

    examples = []

    total_samples = 0

    print("\nAnalyzing test dataset...")

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):

            images = batch["images"].to(device)
            widths = batch["widths"]
            texts = batch["texts"]

            log_probs = model(images, widths)

            input_lengths = CRNN.output_lengths(widths)

            predictions = greedy_decode(
                log_probs,
                input_lengths,
            )

            for reference, prediction in zip(texts, predictions):

                analyze_alignment(
                    reference,
                    prediction,
                    stats,
                )

                field = (
                    reference.split(":", 1)[0]
                    if ":" in reference
                    else "Unknown"
                )

                alignment = align_strings(
                    reference,
                    prediction,
                )

                errors = sum(
                    operation != "M"
                    for operation, _, _ in alignment
                )

                field_stats[field]["samples"] += 1
                field_stats[field]["errors"] += errors
                field_stats[field]["reference_characters"] += len(reference)

                if errors > 0 and len(examples) < 30:
                    examples.append({
                        "reference": reference,
                        "prediction": prediction,
                        "errors": errors,
                    })

                total_samples += 1

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed {total_samples} samples"
                )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    total_errors = (
        stats["substitutions"]
        + stats["deletions"]
        + stats["insertions"]
    )

    total_reference_characters = (
        stats["matches"]
        + stats["substitutions"]
        + stats["deletions"]
    )

    cer = (
        total_errors / total_reference_characters
        if total_reference_characters else 0
    )

    print("\n--- Character Error Analysis ---")

    print(f"Samples:       {total_samples}")
    print(f"Matches:       {stats['matches']}")
    print(f"Substitutions: {stats['substitutions']}")
    print(f"Deletions:     {stats['deletions']}")
    print(f"Insertions:    {stats['insertions']}")
    print(f"Total errors:  {total_errors}")
    print(f"CER:           {cer * 100:.4f}%")

    print("\n--- Most Common Substitutions ---")

    for (expected, predicted), count in (
        stats["substitution_pairs"].most_common(20)
    ):
        print(
            f"{repr(expected):8} -> "
            f"{repr(predicted):8} : {count}"
        )

    print("\n--- Most Common Deletions ---")

    for character, count in (
        stats["deleted_characters"].most_common(15)
    ):
        print(f"{repr(character):8} : {count}")

    print("\n--- Most Common Insertions ---")

    for character, count in (
        stats["inserted_characters"].most_common(15)
    ):
        print(f"{repr(character):8} : {count}")

    print("\n--- CER by Field Type ---")

    for field, values in sorted(field_stats.items()):

        reference_length = values["reference_characters"]

        # Calculate field-specific edit distance.
        field_errors = values["errors"]

        field_cer = (
            field_errors / reference_length
            if reference_length else 0
        )

        print(
            f"{field:24} "
            f"Samples: {values['samples']:4} "
            f"Errors: {field_errors:6} "
            f"Reference chars: {reference_length:7} "
            f"CER: {field_cer * 100:7.2f}%"
        )

    print("\n--- Recognition Examples ---")

    for example in examples:
        print(f"\nExpected:  {example['reference']}")
        print(f"Predicted: {example['prediction']}")
        print(f"Errors:    {example['errors']}")

    # --------------------------------------------------
    # Save machine-readable results
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result = {
        "checkpoint_epoch": checkpoint["epoch"],
        "samples": total_samples,
        "matches": stats["matches"],
        "substitutions": stats["substitutions"],
        "deletions": stats["deletions"],
        "insertions": stats["insertions"],
        "total_errors": total_errors,
        "cer": cer,
        "substitution_pairs": [
            {
                "expected": expected,
                "predicted": predicted,
                "count": count,
            }
            for (expected, predicted), count
            in stats["substitution_pairs"].most_common()
        ],
    }

    output_path = OUTPUT_DIR / "error_analysis.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved analysis to: {output_path}")


if __name__ == "__main__":
    main()
