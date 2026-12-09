from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR


ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
CHECKPOINT_PATH = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2" / "overfit_test.pt"

# The exact 16 dataset indices from the uploaded overfit-test log.
SAMPLE_INDICES = [
    0, 2, 3, 4, 6, 12, 5274, 2085,
    5660, 3222, 2991, 4822, 791, 3620, 6707, 3387,
]


def char_for(token):
    if token == BLANK_ID:
        return "<BLANK>"
    try:
        return ID_TO_CHAR[token]
    except (IndexError, KeyError, TypeError):
        return f"<ID:{token}>"


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j - 1] + (ca != cb),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1]


def collapse_raw(tokens):
    """Return CTC greedy output and the compressed argmax path."""
    decoded, runs = [], []
    previous = None
    for token in tokens:
        if token != previous:
            label = char_for(token)
            runs.append(label)
            if token != BLANK_ID:
                decoded.append(char_for(token))
        previous = token
    return "".join(decoded), runs


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    labels_candidates = [
        DATASET_DIR / "splits" / "train.jsonl",
        DATASET_DIR / "train.jsonl",
    ]
    labels_path = next((p for p in labels_candidates if p.exists()), None)
    if labels_path is None:
        raise FileNotFoundError("train.jsonl not found in rendered/ or rendered/splits/.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("NURSERY OCR V3.3.2 — 16-SAMPLE CHECKPOINT DIAGNOSTICS")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Labels: {labels_path}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    dataset = OCRDataset(labels_path=labels_path, images_dir=DATASET_DIR)
    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError(f"Sample index {max(SAMPLE_INDICES)} exceeds dataset size {len(dataset)}.")

    loader = DataLoader(
        Subset(dataset, SAMPLE_INDICES),
        batch_size=16,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    print("\n--- Checkpoint metadata ---")
    if isinstance(checkpoint, dict):
        print("Keys:", list(checkpoint.keys()))
        for key in ("step", "global_step", "epoch", "loss", "cer", "best_cer"):
            if key in checkpoint:
                print(f"{key}: {checkpoint[key]}")
        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            state_dict = checkpoint.get("state_dict")
        if state_dict is None:
            state_dict = checkpoint.get("model")
        if state_dict is None and checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            state_dict = checkpoint
        if state_dict is None:
            raise KeyError("Checkpoint contains no recognized model state dictionary.")
    else:
        state_dict = checkpoint

    model = CRNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    total_errors = total_chars = total_blanks = total_steps = 0
    exact = 0
    decoded_counts = Counter()
    raw_counts = Counter()
    sample_number = 0

    print("\n--- Per-sample diagnostics ---")
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["texts"]

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            raw_argmax = log_probs.argmax(dim=2)

            for i, (target, prediction) in enumerate(zip(targets, predictions)):
                sample_number += 1
                valid_steps = int(input_lengths[i].item())
                tokens = raw_argmax[:valid_steps, i].tolist()
                blank_count = sum(t == BLANK_ID for t in tokens)
                raw_decoded, compressed = collapse_raw(tokens)
                errors = edit_distance(target, prediction)
                cer = errors / max(1, len(target))

                total_errors += errors
                total_chars += len(target)
                total_blanks += blank_count
                total_steps += valid_steps
                exact += int(target == prediction)
                decoded_counts.update(prediction)
                raw_counts.update(char_for(t) for t in tokens if t != BLANK_ID)

                print(f"\nSample {sample_number} | Dataset index {SAMPLE_INDICES[sample_number - 1]}")
                print(f"Target ({len(target)} chars):  {target!r}")
                print(f"Decoded ({len(prediction)} chars): {prediction!r}")
                print(f"Raw-path decode:               {raw_decoded!r}")
                print(f"Edit distance / CER:           {errors} / {cer:.2%}")
                print(f"CTC frames: {valid_steps} | blank frames: {blank_count} ({blank_count / max(1, valid_steps):.2%})")
                print("Compressed argmax path:")
                print("  " + " | ".join(compressed[:180]))
                if len(compressed) > 180:
                    print(f"  ... {len(compressed) - 180} additional runs")

    print("\n" + "=" * 72)
    print("AGGREGATE RESULTS")
    print("=" * 72)
    print(f"Samples:             {sample_number}")
    print(f"Overall CER:         {total_errors / max(1, total_chars):.2%}")
    print(f"Exact matches:       {exact}/{sample_number}")
    print(f"Overall blank ratio: {total_blanks / max(1, total_steps):.2%}")
    print(f"Valid CTC steps:     {total_steps}")
    print(f"Blank frames:        {total_blanks}")

    print("\nMost frequent decoded characters:")
    for char, count in decoded_counts.most_common(30):
        print(f"  {repr(char):12s} {count:6d}")

    print("\nMost frequent nonblank raw argmax classes:")
    for char, count in raw_counts.most_common(30):
        print(f"  {repr(char):12s} {count:6d}")

    print("\nDiagnostic completed. No files were modified.")


if __name__ == "__main__":
    main()
