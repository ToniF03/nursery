from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES
from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "dataset" / "v3_3_2" / "rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "v3_3_2" / "best_model.pt"

BATCH_SIZE = 16
NUM_EXAMPLES = 20
TOP_CHARACTERS = 20


def edit_distance(reference: str, hypothesis: str) -> int:
    previous_row = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = previous_row[j - 1] + (ref_char != hyp_char)
            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1
            current_row.append(min(substitution, deletion, insertion))
        previous_row = current_row
    return previous_row[-1]


def get_sample_category(sample: dict) -> str:
    for key in ("category", "text_type", "category_id", "type"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unknown"


def load_category_metadata(labels_path: Path) -> list[str]:
    categories = []
    with labels_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {labels_path}, line {line_number}: {error}"
                ) from error
            categories.append(get_sample_category(sample))
    return categories


def format_character(character: str) -> str:
    if character == " ":
        return "<SPACE>"
    if character == "\n":
        return "<NEWLINE>"
    if character == "\t":
        return "<TAB>"
    return repr(character)


def load_model(device: torch.device):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n--- Checkpoint ---")
    print(f"Path:             {CHECKPOINT_PATH}")
    print(f"Epoch:            {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation CER:   {checkpoint.get('validation_cer', 'not stored')}")
    print(f"Validation loss:  {checkpoint.get('validation_loss', 'not stored')}")
    print(f"Model classes:    {NUM_CLASSES}")
    return model


def evaluate(model, loader, categories, device):
    model.eval()

    total_errors = 0
    total_reference_characters = 0
    exact_matches = 0
    total_samples = 0
    blank_steps = 0
    total_time_steps = 0
    predicted_characters = 0
    expected_characters = 0

    decoded_character_counts = Counter()
    raw_class_counts = Counter()
    category_metrics = defaultdict(
        lambda: {"errors": 0, "characters": 0, "samples": 0, "exact_matches": 0}
    )

    examples = []
    sample_offset = 0
    batches_processed = 0

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batches_processed += 1
            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["texts"]

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            raw_predictions = log_probs.argmax(dim=2)

            for index, (prediction, target) in enumerate(zip(predictions, targets)):
                valid_length = int(input_lengths[index].item())
                raw_tokens = raw_predictions[:valid_length, index].tolist()

                blank_steps += sum(token == BLANK_ID for token in raw_tokens)
                total_time_steps += len(raw_tokens)
                raw_class_counts.update(raw_tokens)
                decoded_character_counts.update(prediction)

                distance = edit_distance(target, prediction)
                reference_length = len(target)
                total_errors += distance
                total_reference_characters += reference_length
                predicted_characters += len(prediction)
                expected_characters += reference_length

                is_exact = prediction == target
                exact_matches += int(is_exact)
                total_samples += 1

                category = categories[sample_offset]
                metrics = category_metrics[category]
                metrics["errors"] += distance
                metrics["characters"] += reference_length
                metrics["samples"] += 1
                metrics["exact_matches"] += int(is_exact)

                if len(examples) < NUM_EXAMPLES:
                    examples.append({
                        "target": target,
                        "prediction": prediction,
                        "distance": distance,
                        "category": category,
                    })

                sample_offset += 1

            if batch_index % 25 == 0 or batch_index == len(loader):
                print(
                    f"Processed {batch_index}/{len(loader)} batches "
                    f"({sample_offset}/{len(loader.dataset)} samples)"
                )

    cer = total_errors / total_reference_characters if total_reference_characters else 0.0
    exact_match_rate = exact_matches / total_samples if total_samples else 0.0
    blank_ratio = blank_steps / total_time_steps if total_time_steps else 0.0

    print("\n" + "=" * 64)
    print("V3.3.2 OCR DIAGNOSTICS")
    print("=" * 64)

    print("\n--- Dataset processing ---")
    print(f"Samples in dataset:      {len(loader.dataset)}")
    print(f"Samples processed:       {total_samples}")
    print(f"Batches available:       {len(loader)}")
    print(f"Batches processed:       {batches_processed}")
    print("Dataset processing:     " + (
        "PASSED" if total_samples == len(loader.dataset) else "WARNING"
    ))

    print("\n--- Recognition metrics ---")
    print(f"Total edit errors:       {total_errors}")
    print(f"Reference characters:    {total_reference_characters}")
    print(f"Character Error Rate:    {cer:.4%}")
    print(f"Exact-match accuracy:    {exact_match_rate:.2%}")
    print(f"Exact matches:           {exact_matches}/{total_samples}")

    print("\n--- CTC alignment diagnostics ---")
    print(f"Valid CTC time steps:    {total_time_steps}")
    print(f"Blank frames:            {blank_steps}")
    print(f"Blank ratio:             {blank_ratio:.2%}")
    print(f"Average predicted chars: {predicted_characters / max(total_samples, 1):.2f}")
    print(f"Average expected chars:  {expected_characters / max(total_samples, 1):.2f}")
    print(f"Prediction/reference:    {predicted_characters / max(expected_characters, 1):.2%}")

    print("\n--- CER by document category ---")
    if not category_metrics or set(category_metrics) == {"unknown"}:
        print("No category metadata found in validation.jsonl; category CER unavailable.")
    else:
        print(f"{'Category':<24} {'Samples':>8} {'CER':>12} {'Exact':>12}")
        print("-" * 60)
        for category, metrics in sorted(category_metrics.items()):
            category_cer = metrics["errors"] / metrics["characters"] if metrics["characters"] else 0.0
            category_exact = metrics["exact_matches"] / metrics["samples"] if metrics["samples"] else 0.0
            print(
                f"{category:<24} {metrics['samples']:>8} "
                f"{category_cer:>11.2%} {category_exact:>11.2%}"
            )

    print("\n--- Most frequent decoded characters ---")
    if decoded_character_counts:
        for character, count in decoded_character_counts.most_common(TOP_CHARACTERS):
            print(f"{format_character(character):<14} {count:>10}")
    else:
        print("The model produced no decoded characters.")

    print("\n--- Most frequent raw CTC classes (frame counts) ---")
    for token_id, count in raw_class_counts.most_common(TOP_CHARACTERS):
        label = "<BLANK>" if token_id == BLANK_ID else format_character(ID_TO_CHAR[token_id])
        print(f"{label:<14} {count:>10}")

    print("\n--- Recognition examples ---")
    for index, example in enumerate(examples, start=1):
        print(f"\nExample {index} [{example['category']}]")
        print(f"Expected:   {example['target']!r}")
        print(f"Predicted:  {example['prediction']!r}")
        print(f"Edit dist.: {example['distance']}")

    print("\n" + "=" * 64)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 64)


def main():
    print("=" * 64)
    print("NURSERY OCR - V3.3.2 CHECKPOINT DIAGNOSTICS")
    print("=" * 64)

    if not VALIDATION_LABELS.exists():
        raise FileNotFoundError(f"Validation labels not found: {VALIDATION_LABELS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Labels:  {VALIDATION_LABELS}")

    categories = load_category_metadata(VALIDATION_LABELS)
    loader = create_dataloader(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    if len(categories) != len(loader.dataset):
        raise RuntimeError(
            "Category metadata and dataset sample counts differ: "
            f"{len(categories)} vs {len(loader.dataset)}"
        )

    print(f"Validation samples: {len(loader.dataset)}")
    print(f"Validation batches: {len(loader)}")

    model = load_model(device)
    evaluate(model, loader, categories, device)


if __name__ == "__main__":
    main()
