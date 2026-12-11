from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.checkpoint_utils import validate_checkpoint_charset
from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[4]
RENDERED_DIR = ROOT / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
CHECKPOINT_PATH = (
    ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_2" / "overfit_test_best.pt"
)


def find_labels_file() -> Path:
    candidates = (
        RENDERED_DIR / "train.jsonl",
        RENDERED_DIR / "splits" / "train.jsonl",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "train.jsonl not found in rendered/ or rendered/splits/."
    )


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def main() -> None:
    print("=" * 72)
    print("NURSERY OCR - CHECKPOINT-DRIVEN OVERFIT DIAGNOSTICS")
    print("=" * 72)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Run the corrected overfit_test.py first."
        )

    labels_path = find_labels_file()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint does not contain model_state_dict.")

    validate_checkpoint_charset(checkpoint)

    metadata = checkpoint.get("metadata", {})
    sample_indices = checkpoint.get("sample_indices")
    if sample_indices is None:
        sample_indices = metadata.get("sample_indices")
    if not isinstance(sample_indices, list) or not sample_indices:
        raise RuntimeError(
            "Checkpoint has no valid sample_indices. "
            "Cannot determine which examples were used."
        )

    saved_texts = checkpoint.get("texts", metadata.get("texts"))
    if saved_texts is not None and len(saved_texts) != len(sample_indices):
        raise RuntimeError(
            "Checkpoint texts and sample_indices have different lengths."
        )

    print(f"Dataset:    {RENDERED_DIR}")
    print(f"Labels:     {labels_path}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Device:     {device}")
    print(f"Checkpoint step: {checkpoint.get('step', metadata.get('step', 'unknown'))}")
    print(f"Saved best CER:  {checkpoint.get('best_cer', metadata.get('best_cer', 'unknown'))}")
    print(f"Saved samples:   {len(sample_indices)}")
    print(f"Top-level keys:  {list(checkpoint.keys())}")

    dataset = OCRDataset(labels_path=labels_path, images_dir=RENDERED_DIR)
    if min(sample_indices) < 0 or max(sample_indices) >= len(dataset):
        raise IndexError(
            f"Checkpoint sample index outside dataset of size {len(dataset)}."
        )

    subset = Subset(dataset, sample_indices)
    loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    model = CRNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    total_errors = 0
    total_characters = 0
    exact_matches = 0

    print("\n--- Per-sample diagnostics ---")
    for position, batch in enumerate(loader):
        dataset_index = sample_indices[position]
        target = batch["texts"][0]

        if saved_texts is not None and target != saved_texts[position]:
            raise RuntimeError(
                f"Text mismatch for dataset index {dataset_index}: "
                f"checkpoint={saved_texts[position]!r}, dataset={target!r}. "
                "The dataset or normalization version may have changed."
            )

        images = batch["images"].to(device)
        widths = batch["widths"]
        with torch.inference_mode():
            log_probs = model(images, widths)

        input_length = int(model.output_lengths(widths)[0].item())
        raw_ids = log_probs[:input_length, 0, :].argmax(dim=-1).tolist()
        prediction = ctc_greedy_decode(
            log_probs,
            model.output_lengths(widths),
        )[0]

        blank_steps = sum(token == BLANK_ID for token in raw_ids)
        raw_counts = Counter(raw_ids)
        errors = edit_distance(target, prediction)
        cer = errors / max(len(target), 1)
        exact = prediction == target

        total_errors += errors
        total_characters += len(target)
        exact_matches += int(exact)

        print("\n" + "-" * 72)
        print(f"Sample position: {position + 1}")
        print(f"Dataset index:   {dataset_index}")
        print(f"Image width:     {int(widths[0])} px")
        print(f"Time steps:      {input_length}")
        print(f"Blank frames:    {blank_steps}/{input_length} ({blank_steps / max(input_length, 1):.2%})")
        print(f"Edit errors:     {errors} | CER: {cer:.2%} | Exact: {exact}")
        print("Target:         ", repr(target))
        print("Prediction:     ", repr(prediction))
        print("Most frequent raw classes:")
        for token_id, count in raw_counts.most_common(12):
            label = "<BLANK>" if token_id == BLANK_ID else repr(ID_TO_CHAR[token_id])
            print(f"  {label:12s} {count:4d} ({count / max(input_length, 1):.1%})")

    overall_cer = total_errors / max(total_characters, 1)
    print("\n" + "=" * 72)
    print(f"OVERALL CER:      {overall_cer:.2%}")
    print(f"EXACT MATCHES:    {exact_matches}/{len(sample_indices)}")
    print("Read-only diagnostics completed; no files were modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
