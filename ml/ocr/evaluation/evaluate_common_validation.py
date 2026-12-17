from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ml.ocr.config.charset import (
    BLANK_ID,
    ID_TO_CHAR,
    NUM_CLASSES,
    normalize_ocr_text,
)
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


def edit_distance(a: list[Any], b: list[Any]) -> int:
    """Levenshtein distance with O(min(n,m)) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (item_a != item_b),
            ))
        previous = current
    return previous[-1]


def decode_batch(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    """Shared greedy CTC decoder; always applies the project's text normalization."""
    best = log_probs.argmax(dim=2)  # [T, B]
    decoded: list[str] = []

    for batch_index in range(best.shape[1]):
        valid_length = int(lengths[batch_index].item())
        tokens = best[:valid_length, batch_index].tolist()

        chars: list[str] = []
        previous_token = None
        for token in tokens:
            if token != previous_token and token != BLANK_ID:
                if token not in ID_TO_CHAR:
                    raise ValueError(f"Unknown character ID {token}.")
                chars.append(ID_TO_CHAR[token])
            previous_token = token

        decoded.append(normalize_ocr_text("".join(chars)))

    return decoded


def load_checkpoint(path: Path, device: torch.device) -> tuple[CRNNLayerNorm, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"{path} has no 'model_state_dict'.")

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def evaluate_one(
    name: str,
    checkpoint_path: Path,
    dataset: OCRDataset,
    loader: DataLoader,
    output_dir: Path,
    device: torch.device,
) -> dict:
    print(f"\n{'=' * 72}\nEvaluating: {name}\nCheckpoint: {checkpoint_path}\n{'=' * 72}")
    model, checkpoint = load_checkpoint(checkpoint_path, device)

    total_char_errors = 0
    total_ref_chars = 0
    total_word_errors = 0
    total_ref_words = 0
    exact_matches = 0
    first_char_correct = 0
    first_char_total = 0
    blank_frames = 0
    total_frames = 0
    predictions_path = output_dir / f"{name}_predictions.jsonl"

    with predictions_path.open("w", encoding="utf-8") as pred_file:
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, start=1):
                images = batch["images"].to(device)
                widths = batch["widths"].to(device)
                references = [normalize_ocr_text(x) for x in batch["texts"]]

                log_probs = model(images, widths)  # [T, B, C]
                input_lengths = model.output_lengths(widths)
                hypotheses = decode_batch(log_probs, input_lengths)

                frame_predictions = log_probs.argmax(dim=2)
                for i, (reference, hypothesis) in enumerate(zip(references, hypotheses)):
                    char_errors = edit_distance(list(reference), list(hypothesis))
                    ref_words = reference.split()
                    hyp_words = hypothesis.split()
                    word_errors = edit_distance(ref_words, hyp_words)

                    total_char_errors += char_errors
                    total_ref_chars += len(reference)
                    total_word_errors += word_errors
                    total_ref_words += len(ref_words)
                    exact_matches += int(reference == hypothesis)

                    if reference:
                        first_char_total += 1
                        first_char_correct += int(
                            bool(hypothesis) and reference[0] == hypothesis[0]
                        )

                    valid_length = int(input_lengths[i].item())
                    valid_frames = frame_predictions[:valid_length, i]
                    blank_frames += int((valid_frames == BLANK_ID).sum().item())
                    total_frames += valid_length

                    source = dataset.samples[
                        # DataLoader is sequential (shuffle=False); derive global row.
                        (batch_index - 1) * loader.batch_size + i
                    ]
                    record = {
                        "image": source["image"],
                        "reference": reference,
                        "prediction": hypothesis,
                        "char_errors": char_errors,
                        "reference_chars": len(reference),
                        "cer": char_errors / max(1, len(reference)),
                        "word_errors": word_errors,
                        "reference_words": len(ref_words),
                        "exact_match": reference == hypothesis,
                    }
                    pred_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                if batch_index % 20 == 0 or batch_index == len(loader):
                    processed = min(batch_index * loader.batch_size, len(dataset))
                    print(f"  Processed {processed}/{len(dataset)}")

    n = len(dataset)
    metrics = {
        "model": name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_step": checkpoint.get("step"),
        "samples": n,
        "character_errors": total_char_errors,
        "reference_characters": total_ref_chars,
        "cer": total_char_errors / max(1, total_ref_chars),
        "word_errors": total_word_errors,
        "reference_words": total_ref_words,
        "wer": total_word_errors / max(1, total_ref_words),
        "exact_matches": exact_matches,
        "exact_match_accuracy": exact_matches / max(1, n),
        "first_character_correct": first_char_correct,
        "first_character_total": first_char_total,
        "first_character_accuracy": first_char_correct / max(1, first_char_total),
        "ctc_blank_frames": blank_frames,
        "ctc_total_frames": total_frames,
        "ctc_blank_ratio": blank_frames / max(1, total_frames),
        "predictions_file": str(predictions_path),
    }

    print(f"\n{name} RESULTS")
    print(f"  CER:                    {metrics['cer']:.4%} ({total_char_errors}/{total_ref_chars})")
    print(f"  WER:                    {metrics['wer']:.4%} ({total_word_errors}/{total_ref_words})")
    print(f"  Exact Match:            {metrics['exact_match_accuracy']:.4%} ({exact_matches}/{n})")
    print(f"  First Character:        {metrics['first_character_accuracy']:.4%}")
    print(f"  CTC Blank Ratio:        {metrics['ctc_blank_ratio']:.4%}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate V3.3.3 and V3.4.0 checkpoints with one identical validation pipeline."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help=(
            "Dataset root used to resolve image paths. If omitted, the directory "
            "containing the selected validation JSONL is used."
        ),
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional explicit validation JSONL path.",
    )
    parser.add_argument(
        "--v3-3-3",
        type=Path,
        default=Path("ml/ocr/checkpoints/v3_3_3/final_training/best_model.pt"),
        help="V3.3.3 baseline checkpoint.",
    )
    parser.add_argument(
        "--v3-4-0-best",
        type=Path,
        default=Path("ml/ocr/checkpoints/v3_4_0/best_model.pt"),
        help="V3.4.0 best-CER checkpoint (epoch 9).",
    )
    parser.add_argument(
        "--v3-4-0-last",
        type=Path,
        default=Path("ml/ocr/checkpoints/v3_4_0/last_checkpoint.pt"),
        help="Optional V3.4.0 last-epoch checkpoint. Pass an empty string to skip.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/ocr/results/v3_4_0/common_validation_comparison"),
    )
    args = parser.parse_args()

    # Resolve labels first. In this dataset version, validation.jsonl lives at
    # dataset/v3_4_0/ and its image paths are relative to that same directory
    # (e.g. images/validation/<filename>.png), not to a "rendered" subfolder.
    if args.labels is not None:
        labels_path = args.labels.resolve()
    elif args.dataset_dir is not None:
        labels_path = (args.dataset_dir / "validation.jsonl").resolve()
    else:
        labels_path = Path("ml/ocr/dataset/v3_4_0/validation.jsonl").resolve()

    if not labels_path.exists():
        raise FileNotFoundError(f"Validation labels not found: {labels_path}")

    # Explicit --dataset-dir wins. Otherwise, resolve relative image paths from
    # the directory containing validation.jsonl. This supports both layouts:
    #   dataset/v3_4_0/validation.jsonl + dataset/v3_4_0/images/...
    #   dataset/v3_4_0/rendered/validation.jsonl + dataset/v3_4_0/rendered/images/...
    dataset_dir = (
        args.dataset_dir.resolve()
        if args.dataset_dir is not None
        else labels_path.parent
    )

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    # OCRDataset expects image paths in JSONL to be relative to dataset_dir.
    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=dataset_dir,
        image_height=64,
    )
    if len(dataset) == 0:
        raise RuntimeError("Validation dataset is empty.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_ocr_batch,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NURSERY OCR - COMMON CHECKPOINT VALIDATION")
    print("=" * 72)
    print(f"Dataset:      {labels_path}")
    print(f"Images root:  {dataset_dir}")
    print(f"Samples:      {len(dataset)}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Device:       {device}")
    print("Normalization: normalize_ocr_text applied to BOTH references and hypotheses")
    print("Decoder:       identical greedy CTC implementation for every checkpoint")
    print("Test split:    NOT loaded")

    checkpoints = [
        ("v3_3_3_baseline", args.v3_3_3),
        ("v3_4_0_best_cer", args.v3_4_0_best),
    ]
    if str(args.v3_4_0_last).strip():
        checkpoints.append(("v3_4_0_last_epoch", args.v3_4_0_last))

    all_metrics = []
    for name, path in checkpoints:
        all_metrics.append(
            evaluate_one(name, path.resolve(), dataset, loader, output_dir, device)
        )

    summary = {
        "dataset": str(labels_path),
        "samples": len(dataset),
        "batch_size": args.batch_size,
        "device": str(device),
        "normalization": "normalize_ocr_text on references and hypotheses",
        "decoder": "shared greedy CTC decoder",
        "test_split_used": False,
        "models": all_metrics,
    }
    summary_path = output_dir / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n{'=' * 72}\nCOMPARISON SUMMARY\n{'=' * 72}")
    print(f"{'Model':<24} {'CER':>10} {'WER':>10} {'Exact':>10} {'1st char':>10}")
    for m in all_metrics:
        print(
            f"{m['model']:<24} "
            f"{m['cer']:>9.4%} "
            f"{m['wer']:>9.4%} "
            f"{m['exact_match_accuracy']:>9.4%} "
            f"{m['first_character_accuracy']:>9.4%}"
        )
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
