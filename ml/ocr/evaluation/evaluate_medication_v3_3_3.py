from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ml.ocr.config.charset import (
    BLANK_ID,
    CHARACTERS,
    ID_TO_CHAR,
    NUM_CLASSES,
    normalize_ocr_text,
)
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

REAL_WORLD_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"
IMAGES_DIR = REAL_WORLD_DIR / "images" / "medication_v2" / "line_crops"
LABELS_PATH = (
    REAL_WORLD_DIR
    / "annotations"
    / "medication_v2_lines"
    / "test.jsonl"
)

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "v3_3_3"
    / "final_training"
    / "best_model.pt"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_3"
    / "real_world"
)

BATCH_SIZE = 16
NUM_WORKERS = 0
MAX_CONFUSIONS = 30
MAX_ERROR_EXAMPLES = 30

# Medical-document text can contain patient-identifying information.
# By default, predictions.jsonl contains metrics and anonymized document
# labels only. Pass --include-text to additionally write reference/prediction
# strings into that file.
SAVE_TEXT_PREDICTIONS_DEFAULT = False


# ============================================================
# Utility functions
# ============================================================

def edit_distance(reference: list[Any], hypothesis: list[Any]) -> int:
    """Levenshtein distance for arbitrary token sequences."""
    previous = list(range(len(hypothesis) + 1))

    for i, ref_token in enumerate(reference, start=1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_token != hyp_token),
                )
            )
        previous = current

    return previous[-1]


def levenshtein_alignment(
    reference: str,
    hypothesis: str,
) -> tuple[int, int, int, int, Counter]:
    """Return character edit distance, S/I/D counts and substitution pairs."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1

    dp = [[0] * cols for _ in range(rows)]
    backtrack = [[None] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
        if i:
            backtrack[i][0] = "deletion"

    for j in range(cols):
        dp[0][j] = j
        if j:
            backtrack[0][j] = "insertion"

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            candidates = [
                (dp[i - 1][j - 1] + cost,
                 "match" if cost == 0 else "substitution"),
                (dp[i - 1][j] + 1, "deletion"),
                (dp[i][j - 1] + 1, "insertion"),
            ]
            dp[i][j], backtrack[i][j] = min(
                candidates, key=lambda item: item[0]
            )

    substitutions = insertions = deletions = 0
    confusions = Counter()
    i, j = len(reference), len(hypothesis)

    while i > 0 or j > 0:
        operation = backtrack[i][j]

        if operation in ("match", "substitution"):
            if operation == "substitution":
                substitutions += 1
                confusions[(reference[i - 1], hypothesis[j - 1])] += 1
            i -= 1
            j -= 1
        elif operation == "deletion":
            deletions += 1
            i -= 1
        elif operation == "insertion":
            insertions += 1
            j -= 1
        else:
            raise RuntimeError("Could not reconstruct edit-distance alignment.")

    return dp[-1][-1], substitutions, insertions, deletions, confusions


def safe_label(value: Any) -> str:
    """Normalize metadata values for stable grouping/report keys."""
    if value is None:
        return "unknown"
    value = str(value).strip()
    return value if value else "unknown"


# ============================================================
# Dataset
# ============================================================

class MedicationEvaluationDataset(OCRDataset):
    """OCRDataset with medication-document metadata attached to each line."""

    def __init__(self, labels_path: Path, images_dir: Path):
        super().__init__(labels_path=labels_path, images_dir=images_dir)

        # The base dataset already parsed and validated the JSONL records.
        document_ids = sorted({
            safe_label(sample.get("document_id"))
            for sample in self.samples
        })
        self.document_labels = {
            document_id: f"document_{index:02d}"
            for index, document_id in enumerate(document_ids, start=1)
        }

        missing_images = []
        for sample in self.samples:
            image_path = self.images_dir / sample["image"]
            if not image_path.is_file():
                missing_images.append(str(image_path))

        if missing_images:
            preview = "\n".join(missing_images[:10])
            raise FileNotFoundError(
                f"{len(missing_images)} image file(s) are missing. "
                f"First missing paths:\n{preview}"
            )

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        metadata = self.samples[index]

        document_id = safe_label(metadata.get("document_id"))
        item.update({
            "role": safe_label(metadata.get("role")),
            "block_type": safe_label(metadata.get("block_type")),
            "layout": safe_label(metadata.get("layout")),
            "document_label": self.document_labels[document_id],
            "group_id": safe_label(metadata.get("group_id")),
            "image_path": str(self.images_dir / metadata["image"]),
        })
        return item


def evaluation_collate(samples: list[dict]) -> dict:
    batch = collate_ocr_batch(samples)
    for key in (
        "role",
        "block_type",
        "layout",
        "document_label",
        "group_id",
        "image_path",
    ):
        batch[key + "s" if key != "image_path" else "image_paths"] = [
            sample[key] for sample in samples
        ]
    return batch


# ============================================================
# CTC decoding
# ============================================================

def greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
) -> list[str]:
    """Greedy CTC decoding for [T, B, C] log probabilities."""
    predictions = log_probs.argmax(dim=2)
    decoded: list[str] = []

    for batch_index in range(predictions.size(1)):
        sequence_length = int(input_lengths[batch_index].item())
        tokens = predictions[:sequence_length, batch_index].tolist()

        characters = []
        previous_token = None

        for token in tokens:
            if token != previous_token and token != BLANK_ID:
                if token not in ID_TO_CHAR:
                    raise ValueError(f"Unknown character token in model output: {token}")
                characters.append(ID_TO_CHAR[token])
            previous_token = token

        decoded.append("".join(characters))

    return decoded


# ============================================================
# Metrics
# ============================================================

class MetricBucket:
    def __init__(self):
        self.samples = 0
        self.exact_matches = 0
        self.reference_characters = 0
        self.character_errors = 0
        self.reference_words = 0
        self.word_errors = 0
        self.substitutions = 0
        self.insertions = 0
        self.deletions = 0
        self.blank_steps = 0
        self.total_steps = 0
        self.confusions = Counter()

    def add(
        self,
        reference: str,
        hypothesis: str,
        blank_steps: int,
        total_steps: int,
    ) -> dict:
        distance, substitutions, insertions, deletions, confusions = (
            levenshtein_alignment(reference, hypothesis)
        )

        reference_words = reference.split()
        hypothesis_words = hypothesis.split()
        word_errors = edit_distance(reference_words, hypothesis_words)

        self.samples += 1
        self.exact_matches += int(reference == hypothesis)
        self.reference_characters += len(reference)
        self.character_errors += distance
        self.reference_words += len(reference_words)
        self.word_errors += word_errors
        self.substitutions += substitutions
        self.insertions += insertions
        self.deletions += deletions
        self.blank_steps += blank_steps
        self.total_steps += total_steps
        self.confusions.update(confusions)

        return {
            "edit_distance": distance,
            "word_errors": word_errors,
            "substitutions": substitutions,
            "insertions": insertions,
            "deletions": deletions,
        }

    def report(self) -> dict:
        return {
            "samples": self.samples,
            "exact_matches": self.exact_matches,
            "exact_match_accuracy": (
                self.exact_matches / self.samples if self.samples else 0.0
            ),
            "reference_characters": self.reference_characters,
            "character_errors": self.character_errors,
            "cer": (
                self.character_errors / self.reference_characters
                if self.reference_characters else 0.0
            ),
            "reference_words": self.reference_words,
            "word_errors": self.word_errors,
            "wer": (
                self.word_errors / self.reference_words
                if self.reference_words else 0.0
            ),
            "substitutions": self.substitutions,
            "insertions": self.insertions,
            "deletions": self.deletions,
            "blank_steps": self.blank_steps,
            "total_steps": self.total_steps,
            "blank_ratio": (
                self.blank_steps / self.total_steps if self.total_steps else 0.0
            ),
            "confusions": [
                {"reference": source, "prediction": target, "count": count}
                for (source, target), count
                in self.confusions.most_common(MAX_CONFUSIONS)
            ],
        }


# ============================================================
# Model loading
# ============================================================

def load_model(device: torch.device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    checkpoint_characters = checkpoint.get("characters")
    if checkpoint_characters is not None:
        if list(checkpoint_characters) != CHARACTERS:
            raise ValueError(
                "Checkpoint character vocabulary does not match the current "
                "ml.ocr.config.charset.CHARACTERS ordering. Refusing evaluation."
            )

    checkpoint_num_classes = checkpoint.get("num_classes")
    if checkpoint_num_classes is not None:
        if int(checkpoint_num_classes) != NUM_CLASSES:
            raise ValueError(
                f"Checkpoint has {checkpoint_num_classes} classes, but the "
                f"current charset defines {NUM_CLASSES}."
            )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print("Checkpoint loaded:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Model classes:", NUM_CLASSES)
    return model, checkpoint


# ============================================================
# Evaluation
# ============================================================

def evaluate(model, loader, device, include_text: bool) -> dict:
    overall = MetricBucket()
    grouped: dict[str, dict[str, MetricBucket]] = {
        "roles": defaultdict(MetricBucket),
        "block_types": defaultdict(MetricBucket),
        "layouts": defaultdict(MetricBucket),
        "documents": defaultdict(MetricBucket),
    }

    predictions_output = []
    error_examples = []

    print("\nStarting medication-document evaluation...")
    print("Samples:", len(loader.dataset))
    print("Batches:", len(loader))

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)

            references = batch["texts"]
            raw_references = batch["raw_texts"]
            roles = batch["roles"]
            block_types = batch["block_types"]
            layouts = batch["layouts"]
            document_labels = batch["document_labels"]
            group_ids = batch["group_ids"]
            image_paths = batch["image_paths"]

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            decoded = greedy_decode(log_probs, input_lengths)
            raw_predictions = log_probs.argmax(dim=2)

            for index, (reference, decoded_text) in enumerate(zip(references, decoded)):
                # OCRDataset normalizes references before encoding. Apply the
                # exact same canonical Unicode normalization to predictions.
                hypothesis = normalize_ocr_text(decoded_text)

                valid_length = int(input_lengths[index].item())
                raw_tokens = raw_predictions[:valid_length, index]
                blank_steps = int((raw_tokens == BLANK_ID).sum().item())

                operation_metrics = overall.add(
                    reference, hypothesis, blank_steps, valid_length
                )

                dimensions = {
                    "roles": roles[index],
                    "block_types": block_types[index],
                    "layouts": layouts[index],
                    "documents": document_labels[index],
                }
                for dimension, value in dimensions.items():
                    grouped[dimension][value].add(
                        reference, hypothesis, blank_steps, valid_length
                    )

                record = {
                    "image": image_paths[index],
                    "document": document_labels[index],
                    "role": roles[index],
                    "block_type": block_types[index],
                    "layout": layouts[index],
                    "group_id_sha256": hashlib.sha256(
                        group_ids[index].encode("utf-8")
                    ).hexdigest()[:12],
                    "exact_match": reference == hypothesis,
                    **operation_metrics,
                    "input_length": valid_length,
                    "blank_steps": blank_steps,
                    "blank_ratio": (
                        blank_steps / valid_length if valid_length else 0.0
                    ),
                }

                if include_text:
                    record["reference"] = reference
                    record["raw_reference"] = raw_references[index]
                    record["prediction"] = hypothesis

                predictions_output.append(record)

                if reference != hypothesis:
                    # Error report deliberately excludes text by default.
                    error_record = {
                        "image": image_paths[index],
                        "document": document_labels[index],
                        "role": roles[index],
                        "block_type": block_types[index],
                        "layout": layouts[index],
                        **operation_metrics,
                    }
                    if include_text:
                        error_record.update({
                            "reference": reference,
                            "prediction": hypothesis,
                        })
                    error_examples.append(error_record)

            if batch_index % 10 == 0 or batch_index == len(loader):
                processed = min(batch_index * BATCH_SIZE, len(loader.dataset))
                print(f"Processed {processed}/{len(loader.dataset)} samples")

    return {
        "overall": overall,
        "grouped": grouped,
        "predictions": predictions_output,
        "errors": error_examples,
        "include_text": include_text,
    }


# ============================================================
# Reporting and saving
# ============================================================

def bucket_reports(grouped: dict) -> dict:
    return {
        dimension: {
            key: bucket.report()
            for key, bucket in sorted(buckets.items())
        }
        for dimension, buckets in grouped.items()
    }


def save_results(results: dict, dataset: MedicationEvaluationDataset) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    overall_report = results["overall"].report()
    grouped_reports = bucket_reports(results["grouped"])

    dataset_summary = {
        "samples": len(dataset),
        "documents": len(dataset.document_labels),
        "document_labels": sorted(dataset.document_labels.values()),
        "labels_file": str(LABELS_PATH),
        "images_dir": str(IMAGES_DIR),
    }

    evaluation_report = {
        "dataset": dataset_summary,
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": results.get("checkpoint_step"),
        "text_predictions_included": results["include_text"],
        "overall": overall_report,
        **grouped_reports,
        "interpretation_note": (
            "The test split contains a small number of held-out documents. "
            "Line-level samples from the same document are correlated and "
            "must not be treated as independent documents."
        ),
    }

    with (OUTPUT_DIR / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(evaluation_report, file, indent=2, ensure_ascii=False)

    for dimension, filename in (
        ("roles", "role_metrics.json"),
        ("block_types", "block_type_metrics.json"),
        ("layouts", "layout_metrics.json"),
        ("documents", "document_metrics.json"),
    ):
        with (OUTPUT_DIR / filename).open("w", encoding="utf-8") as file:
            json.dump(grouped_reports[dimension], file, indent=2, ensure_ascii=False)

    with (OUTPUT_DIR / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for record in results["predictions"]:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (OUTPUT_DIR / "errors.jsonl").open("w", encoding="utf-8") as file:
        for record in results["errors"]:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_report(results: dict) -> None:
    overall = results["overall"].report()

    print("\n" + "=" * 72)
    print("NURSERY OCR - V3.3.3 MEDICATION DOCUMENT EVALUATION")
    print("=" * 72)
    print(f"Samples evaluated:       {overall['samples']}")
    print(f"Exact matches:            {overall['exact_matches']}")
    print(f"Exact match accuracy:     {overall['exact_match_accuracy']:.4%}")
    print(f"Character errors:         {overall['character_errors']}")
    print(f"Reference characters:     {overall['reference_characters']}")
    print(f"Character Error Rate:     {overall['cer']:.4%}")
    print(f"Word errors:              {overall['word_errors']}")
    print(f"Reference words:          {overall['reference_words']}")
    print(f"Word Error Rate:          {overall['wer']:.4%}")
    print(f"CTC blank ratio:          {overall['blank_ratio']:.2%}")

    print("\n--- Character Error Operations ---")
    print(f"Substitutions:             {overall['substitutions']}")
    print(f"Insertions:                {overall['insertions']}")
    print(f"Deletions:                 {overall['deletions']}")

    for dimension, heading in (
        ("roles", "Role"),
        ("block_types", "Block type"),
        ("layouts", "Layout"),
        ("documents", "Anonymized document"),
    ):
        print(f"\n--- Metrics by {heading} ---")
        print(f"{'Group':<32}{'Samples':>9}{'CER':>12}{'Exact match':>16}")
        print("-" * 69)
        for key, metrics in bucket_reports(results["grouped"])[dimension].items():
            print(
                f"{key[:31]:<32}"
                f"{metrics['samples']:>9}"
                f"{metrics['cer']:>11.2%}"
                f"{metrics['exact_match_accuracy']:>15.2%}"
            )

    print("\n--- Most Frequent Character Confusions ---")
    for item in overall["confusions"]:
        print(
            f"{item['reference']!r} -> "
            f"{item['prediction']!r}: {item['count']}"
        )

    print("\n--- Error Examples ---")
    if not results["errors"]:
        print("No recognition errors.")
    else:
        for error in results["errors"][:MAX_ERROR_EXAMPLES]:
            print(
                f"{error['document']} | {error['role']} | "
                f"{error['image']} | edit distance={error['edit_distance']}"
            )
            if "reference" in error:
                print("  Expected: ", repr(error["reference"]))
                print("  Predicted:", repr(error["prediction"]))

    print("\nResults saved to:", OUTPUT_DIR)
    if not results["include_text"]:
        print(
            "Text strings were excluded from output files. "
            "Use --include-text only when you need text-level error inspection."
        )


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Nursery v3.3.3 OCR checkpoint on medication_v2."
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        default=SAVE_TEXT_PREDICTIONS_DEFAULT,
        help=(
            "Write normalized/raw reference text and predictions to output JSONL. "
            "These files may contain sensitive patient information."
        ),
    )
    args = parser.parse_args()

    print("=" * 72)
    print("NURSERY OCR - MEDICATION DOCUMENT EVALUATION")
    print("=" * 72)
    print("Dataset:   ", LABELS_PATH)
    print("Images:    ", IMAGES_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Output:    ", OUTPUT_DIR)

    for path in (LABELS_PATH, IMAGES_DIR, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)

    dataset = MedicationEvaluationDataset(
        labels_path=LABELS_PATH,
        images_dir=IMAGES_DIR,
    )
    if not len(dataset):
        raise RuntimeError("Medication test dataset is empty.")

    print("Loaded line samples:", len(dataset))
    print("Unique documents:", len(dataset.document_labels))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=evaluation_collate,
        pin_memory=device.type == "cuda",
    )

    model, checkpoint = load_model(device)
    results = evaluate(
        model=model,
        loader=loader,
        device=device,
        include_text=args.include_text,
    )
    results["checkpoint_step"] = checkpoint.get("step")

    # Store checkpoint metadata in the report without dumping checkpoint data.
    save_results(results, dataset)
    print_report(results)
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
