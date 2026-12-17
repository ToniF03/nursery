
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ml.ocr.config.charset import (
    BLANK_ID,
    ID_TO_CHAR,
    NUM_CLASSES,
    CHARACTERS,
)

from ml.ocr.data_loader import (
    OCRDataset,
    collate_ocr_batch,
)
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

RENDERED_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "v3_3_2"
    / "rendered"
)

LABELS_PATH = RENDERED_DIR / "test.jsonl"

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
    / "synthetic_test"
)

BATCH_SIZE = 16
NUM_WORKERS = 0
MAX_ERROR_EXAMPLES = 30
MAX_CONFUSIONS = 30


# ============================================================
# Dataset
# ============================================================

class EvaluationDataset(OCRDataset):
    """
    Extends OCRDataset with category and image-path metadata.

    Important:
    images_dir points to rendered/, because JSONL image paths
    already contain their relative subdirectory, e.g.
    images/test/example.png.
    """

    def __init__(
        self,
        labels_path: Path,
        images_dir: Path,
    ):
        super().__init__(
            labels_path=labels_path,
            images_dir=images_dir,
        )

        self.metadata = []

        with open(labels_path, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                self.metadata.append(json.loads(line))

        if len(self.metadata) != len(self):
            raise RuntimeError(
                "Metadata count does not match OCRDataset length."
            )

    @staticmethod
    def get_category(sample: dict[str, Any]) -> str:
        """
        Attempts to retrieve the document category.

        If the JSONL does not contain a category field,
        the sample is assigned to 'unknown'.
        """

        possible_keys = [
            "category",
            "document_category",
            "document_type",
            "type",
        ]

        for key in possible_keys:
            value = sample.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        for parent_key in ["metadata", "source", "document"]:
            parent = sample.get(parent_key)

            if isinstance(parent, dict):
                for key in possible_keys:
                    value = parent.get(key)

                    if isinstance(value, str) and value.strip():
                        return value.strip()

        return "unknown"

    def __getitem__(self, index: int):
        item = super().__getitem__(index)

        metadata = self.metadata[index]

        item["category"] = self.get_category(metadata)
        item["image_path"] = str(
            self.images_dir / metadata["image"]
        )

        return item


# ============================================================
# Collate
# ============================================================

def evaluation_collate(samples):
    batch = collate_ocr_batch(samples)

    batch["categories"] = [
        sample["category"]
        for sample in samples
    ]

    batch["image_paths"] = [
        sample["image_path"]
        for sample in samples
    ]

    return batch


# ============================================================
# CTC Decoder
# ============================================================

def greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
) -> list[str]:
    """
    Greedy CTC decoding.

    Input:
        log_probs: [T, B, C]
        input_lengths: [B]

    Output:
        List of decoded strings.
    """

    predictions = log_probs.argmax(dim=2)

    decoded = []

    for batch_index in range(predictions.size(1)):
        sequence_length = int(
            input_lengths[batch_index].item()
        )

        tokens = predictions[
            :sequence_length,
            batch_index,
        ].tolist()

        characters = []
        previous_token = None

        for token in tokens:
            if (
                token != previous_token
                and token != BLANK_ID
            ):
                characters.append(
                    ID_TO_CHAR[token]
                )

            previous_token = token

        decoded.append("".join(characters))

    return decoded


# ============================================================
# Levenshtein Alignment
# ============================================================

def levenshtein_alignment(
    reference: str,
    hypothesis: str,
):
    """
    Calculates edit distance and character-level operations.

    Returns:
        distance
        substitutions
        insertions
        deletions
        confusion pairs
    """

    rows = len(reference) + 1
    cols = len(hypothesis) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    backtrack = [
        [None] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            substitution_cost = (
                0
                if reference[i - 1] == hypothesis[j - 1]
                else 1
            )

            candidates = [
                (
                    dp[i - 1][j - 1]
                    + substitution_cost,
                    "match" if substitution_cost == 0
                    else "substitution",
                ),
                (
                    dp[i - 1][j] + 1,
                    "deletion",
                ),
                (
                    dp[i][j - 1] + 1,
                    "insertion",
                ),
            ]

            dp[i][j], backtrack[i][j] = min(
                candidates,
                key=lambda item: item[0],
            )

    substitutions = 0
    insertions = 0
    deletions = 0
    confusions = Counter()

    i = len(reference)
    j = len(hypothesis)

    while i > 0 or j > 0:

        operation = backtrack[i][j]

        if operation in ("match", "substitution"):

            if operation == "substitution":
                substitutions += 1

                confusions[
                    (reference[i - 1], hypothesis[j - 1])
                ] += 1

            i -= 1
            j -= 1

        elif operation == "deletion":
            deletions += 1
            i -= 1

        elif operation == "insertion":
            insertions += 1
            j -= 1

        else:
            break

    return (
        dp[-1][-1],
        substitutions,
        insertions,
        deletions,
        confusions,
    )


# ============================================================
# Metric Aggregation
# ============================================================

class MetricBucket:

    def __init__(self):
        self.samples = 0
        self.exact_matches = 0

        self.reference_characters = 0
        self.character_errors = 0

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
    ):

        (
            distance,
            substitutions,
            insertions,
            deletions,
            confusions,
        ) = levenshtein_alignment(
            reference,
            hypothesis,
        )

        self.samples += 1

        if reference == hypothesis:
            self.exact_matches += 1

        self.reference_characters += len(reference)
        self.character_errors += distance

        self.substitutions += substitutions
        self.insertions += insertions
        self.deletions += deletions

        self.blank_steps += blank_steps
        self.total_steps += total_steps

        self.confusions.update(confusions)

    def report(self):

        cer = (
            self.character_errors
            / self.reference_characters
            if self.reference_characters
            else 0.0
        )

        exact_match = (
            self.exact_matches / self.samples
            if self.samples
            else 0.0
        )

        blank_ratio = (
            self.blank_steps / self.total_steps
            if self.total_steps
            else 0.0
        )

        return {
            "samples": self.samples,
            "exact_matches": self.exact_matches,
            "exact_match_accuracy": exact_match,
            "reference_characters": self.reference_characters,
            "character_errors": self.character_errors,
            "cer": cer,
            "substitutions": self.substitutions,
            "insertions": self.insertions,
            "deletions": self.deletions,
            "blank_steps": self.blank_steps,
            "total_steps": self.total_steps,
            "blank_ratio": blank_ratio,
            "confusions": [
                {
                    "reference": source,
                    "prediction": target,
                    "count": count,
                }
                for (source, target), count
                in self.confusions.most_common(
                    MAX_CONFUSIONS
                )
            ],
        }


# ============================================================
# Checkpoint Loading
# ============================================================

def load_model(device):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("\nInitializing CRNNLayerNorm...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )
    
    checkpoint_characters = checkpoint.get("characters")

    if checkpoint_characters is not None:
        if checkpoint_characters != CHARACTERS:
            raise ValueError(
                "Checkpoint charset does not match current charset!"
            )

    if checkpoint.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise ValueError(
            "Checkpoint class count does not match current model!"
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model = CRNNLayerNorm(
        num_classes=NUM_CLASSES
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded successfully.")
    print(
        "Checkpoint step:",
        checkpoint.get("step", "Unknown"),
    )

    validation_cer = checkpoint.get(
        "validation_cer",
        checkpoint.get("val_cer"),
    )

    if validation_cer is not None:
        print(
            f"Checkpoint validation CER: "
            f"{float(validation_cer):.4%}"
        )

    return model, checkpoint


# ============================================================
# Evaluation
# ============================================================

def evaluate(
    model,
    loader,
    device,
):

    overall = MetricBucket()
    categories = defaultdict(MetricBucket)

    predictions_output = []
    error_examples = []

    model.eval()

    print("\nStarting test evaluation...")
    print("Test samples:", len(loader.dataset))
    print("Batches:", len(loader))

    with torch.inference_mode():

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):

            images = batch["images"].to(device)
            widths = batch["widths"].to(device)

            references = batch["texts"]
            raw_references = batch["raw_texts"]

            batch_categories = batch["categories"]
            image_paths = batch["image_paths"]

            log_probs = model(
                images,
                widths,
            )

            input_lengths = model.output_lengths(
                widths
            )

            decoded = greedy_decode(
                log_probs,
                input_lengths,
            )

            raw_predictions = log_probs.argmax(dim=2)

            for index, (
                reference,
                hypothesis,
                category,
            ) in enumerate(
                zip(
                    references,
                    decoded,
                    batch_categories,
                )
            ):

                valid_length = int(
                    input_lengths[index].item()
                )

                raw_tokens = raw_predictions[
                    :valid_length,
                    index,
                ]

                blank_steps = int(
                    (raw_tokens == BLANK_ID).sum().item()
                )

                total_steps = valid_length

                overall.add(
                    reference,
                    hypothesis,
                    blank_steps,
                    total_steps,
                )

                categories[category].add(
                    reference,
                    hypothesis,
                    blank_steps,
                    total_steps,
                )

                record = {
                    "image": image_paths[index],
                    "category": category,
                    "reference": reference,
                    "raw_reference": raw_references[index],
                    "prediction": hypothesis,
                    "exact_match": reference == hypothesis,
                    "edit_distance": levenshtein_alignment(
                        reference,
                        hypothesis,
                    )[0],
                    "input_length": valid_length,
                    "blank_steps": blank_steps,
                    "blank_ratio": (
                        blank_steps / total_steps
                        if total_steps
                        else 0.0
                    ),
                }

                predictions_output.append(record)

                if reference != hypothesis:
                    error_examples.append(record)

            if (
                batch_index % 10 == 0
                or batch_index == len(loader)
            ):
                print(
                    f"Processed "
                    f"{min(batch_index * BATCH_SIZE, len(loader.dataset))}"
                    f"/{len(loader.dataset)} samples"
                )

    return {
        "overall": overall,
        "categories": categories,
        "predictions": predictions_output,
        "errors": error_examples,
    }


# ============================================================
# Save Results
# ============================================================

def save_results(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    overall_report = results["overall"].report()

    category_reports = {
        category: bucket.report()
        for category, bucket
        in sorted(results["categories"].items())
    }

    evaluation_report = {
        "dataset": str(LABELS_PATH),
        "checkpoint": str(CHECKPOINT_PATH),
        "overall": overall_report,
        "categories": category_reports,
    }

    with open(
        OUTPUT_DIR / "evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            evaluation_report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with open(
        OUTPUT_DIR / "category_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            category_reports,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with open(
        OUTPUT_DIR / "predictions.jsonl",
        "w",
        encoding="utf-8",
    ) as file:

        for prediction in results["predictions"]:
            file.write(
                json.dumps(
                    prediction,
                    ensure_ascii=False,
                )
                + "\n"
            )


# ============================================================
# Report
# ============================================================

def print_report(results):

    overall = results["overall"].report()

    print("\n")
    print("=" * 65)
    print("NURSERY OCR - LAYERNORM TEST RESULTS")
    print("=" * 65)

    print(
        f"Samples evaluated:       {overall['samples']}"
    )

    print(
        f"Exact matches:            {overall['exact_matches']}"
    )

    print(
        f"Character errors:         {overall['character_errors']}"
    )

    print(
        f"Reference characters:     {overall['reference_characters']}"
    )

    print(
        f"Character Error Rate:     {overall['cer']:.4%}"
    )

    print(
        f"Exact Match Accuracy:     {overall['exact_match_accuracy']:.4%}"
    )

    print(
        f"CTC Blank Ratio:          {overall['blank_ratio']:.2%}"
    )

    print("\n--- Error Operations ---")

    print(
        f"Substitutions:             {overall['substitutions']}"
    )

    print(
        f"Insertions:                {overall['insertions']}"
    )

    print(
        f"Deletions:                 {overall['deletions']}"
    )

    print("\n--- Category Metrics ---")

    print(
        f"{'Category':<25}"
        f"{'Samples':>10}"
        f"{'CER':>12}"
        f"{'Exact Match':>16}"
    )

    print("-" * 65)

    for category, metrics in sorted(
        results["categories"].items()
    ):

        report = metrics.report()

        print(
            f"{category:<25}"
            f"{report['samples']:>10}"
            f"{report['cer']:>11.2%}"
            f"{report['exact_match_accuracy']:>15.2%}"
        )

    print("\n--- Most Frequent Character Confusions ---")

    for item in overall["confusions"][:MAX_CONFUSIONS]:

        print(
            f"{item['reference']!r} -> "
            f"{item['prediction']!r}: "
            f"{item['count']}"
        )

    print("\n--- Recognition Errors ---")

    for example in results["errors"][:MAX_ERROR_EXAMPLES]:

        print("\nExpected:  ", repr(example["reference"]))
        print("Predicted: ", repr(example["prediction"]))
        print("Category:  ", example["category"])
        print("Image:     ", example["image"])
        print(
            "Edit distance:",
            example["edit_distance"],
        )

        print("-" * 65)

    print("\nResults saved to:")
    print(OUTPUT_DIR)


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("NURSERY OCR - LAYERNORM TEST EVALUATION")
    print("=" * 65)

    print("\nDataset:   ", LABELS_PATH)
    print("Images:    ", RENDERED_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Output:    ", OUTPUT_DIR)
    print("\nDevice:", device)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("\nLoading test dataset...")

    dataset = EvaluationDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
    )

    print("Loaded samples:", len(dataset))

    if len(dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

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
    )

    save_results(results)
    print_report(results)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
