from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = Path(
    "ml/ocr/checkpoints/v3_3_2/"
    "multi_seed_normalization_ab/seed_456/layer_norm/best_model.pt"
)
OUTPUT_DIR = Path("ml/ocr/results/v3_3_2/error_analysis/seed_456_layer_norm")

IMAGE_HEIGHT = 64
BATCH_SIZE = 16
NUM_WORKERS = 0
TOP_N_ERRORS = 200
DELETION_LABEL = "<DELETION>"
INSERTION_LABEL = "<INSERTION>"


class IndexedOCRDataset(Dataset):
    """Wrap OCRDataset so each prediction maps to its manifest record."""

    def __init__(self, dataset: OCRDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[int, dict]:
        return index, self.dataset[index]


def collate_indexed_batch(batch: list[tuple[int, dict]]) -> dict:
    indices = [item[0] for item in batch]
    samples = [item[1] for item in batch]
    result = collate_ocr_batch(samples)
    result["indices"] = indices
    return result


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def align_characters(reference: str, prediction: str) -> list[tuple[str | None, str | None]]:
    """Optimal alignment as (reference char, predicted char) pairs."""
    n, m = len(reference), len(prediction)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost,
            )

    aligned: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        # Prefer diagonal when optimal (match or substitution).
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                aligned.append((reference[i - 1], prediction[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append((reference[i - 1], None))
            i -= 1
            continue
        if j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            aligned.append((None, prediction[j - 1]))
            j -= 1
            continue
        raise RuntimeError("Could not backtrace Levenshtein alignment.")

    aligned.reverse()
    return aligned


def json_safe_metadata(sample: dict) -> dict:
    fields = (
        "id", "sample_id", "group_id", "template_family_id", "font",
        "font_size", "category", "document_type", "template",
    )
    return {key: sample[key] for key in fields if key in sample}


def load_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary.")

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise KeyError("Checkpoint has no valid 'model_state_dict'.")
    model.load_state_dict(state_dict, strict=True)

    saved_classes = checkpoint.get("num_classes")
    if saved_classes is not None and saved_classes != NUM_CLASSES:
        raise ValueError(
            f"Checkpoint has {saved_classes} classes, current charset has {NUM_CLASSES}."
        )
    saved_characters = checkpoint.get("characters")
    if saved_characters is not None and list(saved_characters) != CHARACTERS:
        raise ValueError("Checkpoint character mapping differs from current charset.")
    return checkpoint


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )
    if len(base_dataset) == 0:
        raise RuntimeError("Validation dataset is empty.")

    loader = DataLoader(
        IndexedOCRDataset(base_dataset),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_indexed_batch,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    checkpoint_info = load_checkpoint(model, CHECKPOINT_PATH, device)
    model.eval()

    print("=" * 76)
    print("NURSERY OCR - CHARACTER ERROR ANALYSIS BY METADATA")
    print("=" * 76)
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Validation samples: {len(base_dataset):,}")
    print(f"Character classes: {NUM_CLASSES}")
    print(f"Output directory: {OUTPUT_DIR}")
    if "epoch" in checkpoint_info:
        print(f"Checkpoint epoch: {checkpoint_info['epoch']}")
    if "seed" in checkpoint_info:
        print(f"Checkpoint seed: {checkpoint_info['seed']}")

    records: list[dict] = []
    substitutions: Counter[tuple[str, str]] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    operation_counts: Counter[str] = Counter()
    total_char_errors = total_reference_chars = 0
    total_word_errors = total_reference_words = 0
    exact_matches = 0

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"]
            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)

            for local_index, prediction in enumerate(predictions):
                dataset_index = batch["indices"][local_index]
                source = base_dataset.samples[dataset_index]
                reference = batch["texts"][local_index]
                raw_reference = batch["raw_texts"][local_index]
                char_errors = edit_distance(reference, prediction)
                reference_words = reference.split()
                prediction_words = prediction.split()
                word_errors = edit_distance(reference_words, prediction_words)
                aligned = align_characters(reference, prediction)
                sample_ops: Counter[str] = Counter()
                sample_substitutions: Counter[tuple[str, str]] = Counter()

                for ref_char, pred_char in aligned:
                    if ref_char is None:
                        operation_counts["insertion"] += 1
                        sample_ops["insertion"] += 1
                        insertions[pred_char] += 1
                    elif pred_char is None:
                        operation_counts["deletion"] += 1
                        sample_ops["deletion"] += 1
                        deletions[ref_char] += 1
                    elif ref_char != pred_char:
                        operation_counts["substitution"] += 1
                        sample_ops["substitution"] += 1
                        substitutions[(ref_char, pred_char)] += 1
                        sample_substitutions[(ref_char, pred_char)] += 1
                    else:
                        operation_counts["correct"] += 1
                        sample_ops["correct"] += 1

                aligned_edit_count = (
                    sample_ops["substitution"]
                    + sample_ops["deletion"]
                    + sample_ops["insertion"]
                )
                if aligned_edit_count != char_errors:
                    raise RuntimeError(
                        f"Alignment/edit-distance mismatch for dataset index "
                        f"{dataset_index}: alignment={aligned_edit_count}, "
                        f"distance={char_errors}"
                    )

                total_char_errors += char_errors
                total_reference_chars += len(reference)
                total_word_errors += word_errors
                total_reference_words += len(reference_words)
                exact_matches += int(reference == prediction)

                records.append({
                    "dataset_index": dataset_index,
                    "image": source["image"],
                    "reference": reference,
                    "raw_reference": raw_reference,
                    "prediction": prediction,
                    "character_errors": char_errors,
                    "reference_characters": len(reference),
                    "cer": char_errors / max(len(reference), 1),
                    "word_errors": word_errors,
                    "reference_words": len(reference_words),
                    "wer": word_errors / max(len(reference_words), 1),
                    "exact_match": reference == prediction,
                    "operations": dict(sample_ops),
                    "substitutions": [
                        {"reference": ref_char, "prediction": pred_char, "count": count}
                        for (ref_char, pred_char), count in sample_substitutions.items()
                    ],
                    "metadata": json_safe_metadata(source),
                })

            if batch_number % 25 == 0 or batch_number == len(loader):
                processed = min(batch_number * BATCH_SIZE, len(base_dataset))
                print(f"Processed {processed:,}/{len(base_dataset):,} samples")

    if total_reference_chars == 0:
        raise RuntimeError("No reference characters found.")

    cer = total_char_errors / total_reference_chars
    wer = total_word_errors / max(total_reference_words, 1)
    exact_rate = exact_matches / len(base_dataset)
    worst_records = sorted(
        records,
        key=lambda item: (item["cer"], item["character_errors"]),
        reverse=True,
    )[:TOP_N_ERRORS]

    predictions_path = OUTPUT_DIR / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(OUTPUT_DIR / "top_errors.json", worst_records)

    confusion_path = OUTPUT_DIR / "character_confusions.csv"
    columns = list(CHARACTERS) + [DELETION_LABEL, INSERTION_LABEL]
    with confusion_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reference_char", *columns])
        for ref_char in CHARACTERS:
            row = [ref_char]
            row.extend(substitutions[(ref_char, pred_char)] for pred_char in CHARACTERS)
            row.append(deletions[ref_char])
            row.append(0)
            writer.writerow(row)
        insertion_row = [INSERTION_LABEL]
        insertion_row.extend(0 for _ in CHARACTERS)
        insertion_row.extend([0, sum(insertions.values())])
        writer.writerow(insertion_row)

    substitution_total = sum(substitutions.values())
    deletion_total = sum(deletions.values())
    insertion_total = sum(insertions.values())
    summary = {
        "experiment": "ocr_error_analysis",
        "dataset_version": "v3_3_2",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_seed": checkpoint_info.get("seed"),
        "checkpoint_epoch": checkpoint_info.get("epoch"),
        "samples": len(base_dataset),
        "reference_characters": total_reference_chars,
        "character_errors": total_char_errors,
        "cer": cer,
        "reference_words": total_reference_words,
        "word_errors": total_word_errors,
        "wer": wer,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_rate,
        "alignment_operations": {
            "correct": operation_counts["correct"],
            "substitution": substitution_total,
            "deletion": deletion_total,
            "insertion": insertion_total,
            "total_edit_operations": substitution_total + deletion_total + insertion_total,
        },
        "top_substitutions": [
            {"reference": ref_char, "prediction": pred_char, "count": count}
            for (ref_char, pred_char), count in substitutions.most_common(50)
        ],
        "top_deletions": [
            {"reference": char, "count": count}
            for char, count in deletions.most_common(30)
        ],
        "top_insertions": [
            {"prediction": char, "count": count}
            for char, count in insertions.most_common(30)
        ],
        "outputs": {
            "predictions": str(predictions_path),
            "top_errors": str(OUTPUT_DIR / "top_errors.json"),
            "character_confusions": str(confusion_path),
        },
        "notes": [
            "References use the same canonical normalization as OCRDataset.",
            "CER and WER are computed over the complete validation split.",
            "Character confusion counts come from Levenshtein alignment.",
            "Ambiguous edit alignments can have multiple optimal solutions.",
            "Greedy CTC decoding matches the current inference decoder.",
        ],
    }
    write_json(OUTPUT_DIR / "summary.json", summary)
    write_metadata_outputs(OUTPUT_DIR, records)

    print("\n" + "=" * 76)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 76)
    print(f"CER: {cer:.4%} ({total_char_errors:,}/{total_reference_chars:,})")
    print(f"WER: {wer:.4%} ({total_word_errors:,}/{total_reference_words:,})")
    print(f"Exact matches: {exact_matches:,}/{len(base_dataset):,} ({exact_rate:.2%})")
    print(
        "Edit operations: "
        f"substitutions={substitution_total:,}, "
        f"deletions={deletion_total:,}, insertions={insertion_total:,}"
    )
    print("\nTop 10 substitutions:")
    for item in summary["top_substitutions"][:10]:
        print(f"  {item['reference']!r} -> {item['prediction']!r}: {item['count']}")
    print(f"\nSummary: {OUTPUT_DIR / 'summary.json'}")
    print(f"Predictions: {predictions_path}")
    print(f"Top errors: {OUTPUT_DIR / 'top_errors.json'}")
    print(f"Confusion matrix: {confusion_path}")


if __name__ == "__main__":
    main()
