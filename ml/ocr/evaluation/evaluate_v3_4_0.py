from __future__ import annotations

import argparse
import csv
import json
import re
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


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_4_0"
DEFAULT_CHECKPOINT = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_3"
    / "final_training" / "best_model.pt"
)
DEFAULT_OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "results" / "v3_4_0" / "baseline_v3_3_3"

BATCH_SIZE = 16
NUM_WORKERS = 0
MAX_CONFUSIONS = 30
GUARD_PADDING_PIXELS = 8


def levenshtein(reference: str, hypothesis: str) -> tuple[int, int, int, int, Counter]:
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
        back[i][0] = "deletion" if i else None
    for j in range(cols):
        dp[0][j] = j
        back[0][j] = "insertion" if j else None

    for i in range(1, rows):
        for j in range(1, cols):
            sub_cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            choices = (
                (dp[i - 1][j - 1] + sub_cost, "match" if sub_cost == 0 else "substitution"),
                (dp[i - 1][j] + 1, "deletion"),
                (dp[i][j - 1] + 1, "insertion"),
            )
            dp[i][j], back[i][j] = min(choices, key=lambda x: x[0])

    substitutions = insertions = deletions = 0
    confusions: Counter = Counter()
    i, j = len(reference), len(hypothesis)
    while i or j:
        op = back[i][j]
        if op in ("match", "substitution"):
            if op == "substitution":
                substitutions += 1
                confusions[(reference[i - 1], hypothesis[j - 1])] += 1
            i -= 1
            j -= 1
        elif op == "deletion":
            deletions += 1
            i -= 1
        elif op == "insertion":
            insertions += 1
            j -= 1
        else:
            break
    return dp[-1][-1], substitutions, insertions, deletions, confusions


def word_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    # Word-level Levenshtein distance.
    rows, cols = len(ref_words) + 1, len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    return dp[-1][-1], len(ref_words)


def greedy_decode(log_probs: torch.Tensor, input_lengths: torch.Tensor) -> list[str]:
    predictions = log_probs.argmax(dim=2)
    decoded: list[str] = []
    for batch_index in range(predictions.size(1)):
        length = int(input_lengths[batch_index].item())
        tokens = predictions[:length, batch_index].tolist()
        chars = []
        previous = None
        for token in tokens:
            if token != previous and token != BLANK_ID:
                chars.append(ID_TO_CHAR[token])
            previous = token
        decoded.append(normalize_ocr_text("".join(chars)))
    return decoded


def get_metadata_value(sample: dict[str, Any], candidates: tuple[str, ...]) -> str:
    """Read a grouping field from the sample or common nested metadata objects."""
    for key in candidates:
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    for parent_key in ("metadata", "source", "render", "augmentation"):
        parent = sample.get(parent_key)
        if isinstance(parent, dict):
            for key in candidates:
                value = parent.get(key)
                if value is not None and str(value).strip():
                    return str(value).strip()
    return "unknown"


class EvaluationDataset(OCRDataset):
    def __init__(self, labels_path: Path, images_dir: Path):
        super().__init__(labels_path=labels_path, images_dir=images_dir, image_height=64)
        self.records: list[dict[str, Any]] = []
        with labels_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {labels_path}:{line_number}: {exc}") from exc
                self.records.append(record)
        if len(self.records) != len(self):
            raise RuntimeError("Metadata count does not match OCRDataset length.")

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        record = self.records[index]
        item["metadata"] = {
            "font_family": get_metadata_value(record, ("font_family", "font")),
            "font_weight": get_metadata_value(record, ("font_weight", "weight")),
            "degradation_profile": get_metadata_value(record, ("degradation_profile", "degradation")),
            "text_type": get_metadata_value(record, ("text_type", "role", "category")),
            "template_family_id": get_metadata_value(record, ("template_family_id",)),
            "image": record["image"],
        }
        return item


def evaluation_collate(samples: list[dict]) -> dict:
    batch = collate_ocr_batch(samples)
    batch["metadata"] = [sample["metadata"] for sample in samples]
    return batch


class Bucket:
    def __init__(self):
        self.samples = self.exact = 0
        self.ref_chars = self.char_errors = 0
        self.ref_words = self.word_errors = 0
        self.substitutions = self.insertions = self.deletions = 0
        self.blank_steps = self.total_steps = 0
        self.confusions: Counter = Counter()

    def add(self, ref: str, hyp: str, blank: int, steps: int):
        dist, sub, ins, dele, conf = levenshtein(ref, hyp)
        word_errors, ref_words = word_error_counts(ref, hyp)
        self.samples += 1
        self.exact += int(ref == hyp)
        self.ref_chars += len(ref)
        self.char_errors += dist
        self.ref_words += ref_words
        self.word_errors += word_errors
        self.substitutions += sub
        self.insertions += ins
        self.deletions += dele
        self.blank_steps += blank
        self.total_steps += steps
        self.confusions.update(conf)

    def report(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "exact_matches": self.exact,
            "exact_match_accuracy": self.exact / self.samples if self.samples else 0.0,
            "reference_characters": self.ref_chars,
            "character_errors": self.char_errors,
            "cer": self.char_errors / self.ref_chars if self.ref_chars else 0.0,
            "reference_words": self.ref_words,
            "word_errors": self.word_errors,
            "wer": self.word_errors / self.ref_words if self.ref_words else 0.0,
            "substitutions": self.substitutions,
            "insertions": self.insertions,
            "deletions": self.deletions,
            "blank_steps": self.blank_steps,
            "total_steps": self.total_steps,
            "blank_ratio": self.blank_steps / self.total_steps if self.total_steps else 0.0,
            "confusions": [
                {"reference": a, "prediction": b, "count": n}
                for (a, b), n in self.confusions.most_common(MAX_CONFUSIONS)
            ],
        }


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    checkpoint_characters = checkpoint.get("characters")
    if checkpoint_characters is not None and checkpoint_characters != CHARACTERS:
        raise ValueError("Checkpoint character list differs from current charset.")
    if checkpoint.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise ValueError("Checkpoint num_classes differs from current charset.")
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint has no model_state_dict.")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def evaluate(model, loader, device: torch.device, include_text: bool):
    overall = Bucket()
    grouped: dict[str, dict[str, Bucket]] = {
        key: defaultdict(Bucket)
        for key in ("font_family", "font_weight", "degradation_profile", "text_type", "text_length")
    }
    per_sample: list[dict[str, Any]] = []
    model.eval()

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, 1):
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"].to(device)
            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            decoded = greedy_decode(log_probs, input_lengths)
            token_predictions = log_probs.argmax(dim=2)

            for i, (reference, hypothesis, metadata) in enumerate(
                zip(batch["texts"], decoded, batch["metadata"])
            ):
                steps = int(input_lengths[i].item())
                tokens = token_predictions[:steps, i]
                blank = int((tokens == BLANK_ID).sum().item())
                overall.add(reference, hypothesis, blank, steps)

                text_length = (
                    "short_1_10" if len(reference) <= 10
                    else "medium_11_30" if len(reference) <= 30
                    else "long_31_plus"
                )
                values = {
                    "font_family": metadata["font_family"],
                    "font_weight": metadata["font_weight"],
                    "degradation_profile": metadata["degradation_profile"],
                    "text_type": metadata["text_type"],
                    "text_length": text_length,
                }
                for key, value in values.items():
                    grouped[key][value].add(reference, hypothesis, blank, steps)

                row: dict[str, Any] = {
                    "image": metadata["image"],
                    "exact_match": reference == hypothesis,
                    "edit_distance": levenshtein(reference, hypothesis)[0],
                    **values,
                }
                if include_text:
                    row["reference"] = reference
                    row["prediction"] = hypothesis
                per_sample.append(row)

            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"Processed {min(batch_index * BATCH_SIZE, len(loader.dataset)):,}/{len(loader.dataset):,}")

    return {
        "overall": overall.report(),
        "groups": {
            key: {name: bucket.report() for name, bucket in sorted(buckets.items())}
            for key, buckets in grouped.items()
        },
        "samples": per_sample,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the V3.3.3 checkpoint on the V3.4.0 validation split."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit opt-in before evaluating the held-out test split.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Store reference/prediction strings in per-sample CSV. Avoid if data may be sensitive.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.split == "test" and not args.allow_test:
        parser.error("Test split is held out. Pass --allow-test only for the final evaluation.")

    labels_path = args.dataset_dir / f"{args.split}.jsonl"
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(args.dataset_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("NURSERY OCR - V3.4.0 BASELINE EVALUATION")
    print("=" * 72)
    print(f"Split:      {args.split}")
    print(f"Dataset:    {labels_path}")
    print(f"Images:     {args.dataset_dir}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output:     {args.output_dir}")
    print(f"Device:     {device}")
    print("Model:      CRNNLayerNorm | preprocessing: OCRDataset height=64")
    if args.split == "validation":
        print("Test split is NOT loaded.")
    print("=" * 72)

    dataset = EvaluationDataset(labels_path, args.dataset_dir)
    if not len(dataset):
        raise RuntimeError("Dataset is empty.")
    print(f"Samples: {len(dataset):,}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=evaluation_collate,
        pin_memory=device.type == "cuda",
    )
    model, checkpoint = load_model(args.checkpoint, device)
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    if checkpoint.get("epoch") is not None:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")

    results = evaluate(model, loader, device, args.include_text)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "v3_3_3_checkpoint_on_v3_4_0",
        "split": args.split,
        "dataset": str(labels_path),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "image_height": 64,
        "batch_size": args.batch_size,
        "samples": len(dataset),
        "overall": results["overall"],
        "groups": results["groups"],
        "metadata_grouping_note": (
            "Groups are read from JSONL metadata. Missing fields are reported as 'unknown'. "
            "Text length is derived from normalized reference text."
        ),
        "text_in_sample_csv": bool(args.include_text),
    }
    report_path = args.output_dir / f"{args.split}_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(args.output_dir / f"{args.split}_per_sample.csv", results["samples"])

    print("\n" + "=" * 72)
    print(f"V3.4.0 {args.split.upper()} BASELINE")
    print("=" * 72)
    for label, key, fmt in (
        ("Samples", "samples", "int"),
        ("Exact matches", "exact_matches", "int"),
        ("CER", "cer", "pct"),
        ("WER", "wer", "pct"),
        ("Exact Match Accuracy", "exact_match_accuracy", "pct"),
        ("CTC blank ratio", "blank_ratio", "pct"),
        ("Character errors", "character_errors", "int"),
        ("Word errors", "word_errors", "int"),
        ("Substitutions", "substitutions", "int"),
        ("Insertions", "insertions", "int"),
        ("Deletions", "deletions", "int"),
    ):
        value = results["overall"][key]
        print(f"{label:<24}: {value:.4%}" if fmt == "pct" else f"{label:<24}: {value:,}")
    print("\nGrouped metrics:")
    for group_key, buckets in results["groups"].items():
        print(f"  {group_key}:")
        for group_name, metrics in buckets.items():
            print(
                f"    {group_name}: n={metrics['samples']}, "
                f"CER={metrics['cer']:.3%}, WER={metrics['wer']:.3%}, "
                f"exact={metrics['exact_match_accuracy']:.2%}"
            )
    print(f"\nSaved: {report_path}")
    print(f"Saved: {args.output_dir / f'{args.split}_per_sample.csv'}")
    print("Evaluation complete. No training or checkpoint modification performed.")


if __name__ == "__main__":
    main()
