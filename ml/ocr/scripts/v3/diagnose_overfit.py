"""
Diagnose the V3.3.2 four-sample overfit checkpoint.
Run from the Nursery repository root:
    python -m ml.ocr.scripts.diagnose_overfit_v3_3_2
Read-only: does not train or overwrite checkpoints.
"""
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Subset, DataLoader

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR

ROOT = Path(__file__).resolve().parents[4]
RENDERED_DIR = ROOT / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
CHECKPOINT_PATH = ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_2" / "overfit_test.pt"
SAMPLE_INDICES = [4, 2, 3, 6]


def find_labels_file():
    for path in (RENDERED_DIR / "train.jsonl", RENDERED_DIR / "splits" / "train.jsonl"):
        if path.exists():
            return path
    raise FileNotFoundError("train.jsonl not found in rendered/ or rendered/splits/.")


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value:
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    keys = list(checkpoint.keys()) if isinstance(checkpoint, dict) else type(checkpoint)
    raise RuntimeError(f"No recognizable model state dict. Checkpoint keys/type: {keys}")


def main():
    print("=" * 72)
    print("NURSERY OCR - V3.3.2 OVERFIT CHECKPOINT DIAGNOSTICS")
    print("=" * 72)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    labels_path = find_labels_file()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dataset:    {RENDERED_DIR}")
    print(f"Labels:     {labels_path}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Device:     {device}")

    # Only load checkpoints generated locally by this project.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    print("\n--- Checkpoint metadata ---")
    if isinstance(checkpoint, dict):
        for key in ("epoch", "step", "global_step", "loss", "cer", "best_cer"):
            if key in checkpoint:
                print(f"{key}: {checkpoint[key]}")
        print("Top-level keys:", list(checkpoint.keys()))

    model = CRNN().to(device)
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    model.eval()
    dataset = OCRDataset(labels_path=labels_path, images_dir=RENDERED_DIR)
    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError(f"Dataset index exceeds dataset length {len(dataset)}.")

    total_errors = total_chars = 0
    print("\n--- Per-sample diagnostics ---")
    for sample_index in SAMPLE_INDICES:
        loader = DataLoader(Subset(dataset, [sample_index]), batch_size=1,
                            shuffle=False, collate_fn=collate_ocr_batch, num_workers=0)
        batch = next(iter(loader))
        image = batch["images"].to(device)
        width = batch["widths"]
        target = batch["texts"][0]
        with torch.no_grad():
            log_probs = model(image, width)

        input_length = int(model.output_lengths(width)[0].item())
        raw_ids = log_probs[:input_length, 0, :].argmax(dim=-1).tolist()
        prediction = ctc_greedy_decode(log_probs, model.output_lengths(width))[0]
        blank_steps = sum(token == BLANK_ID for token in raw_ids)
        raw_counts = Counter(raw_ids)
        decoded_counts = Counter(prediction)
        errors = edit_distance(target, prediction)
        cer = errors / max(len(target), 1)
        total_errors += errors
        total_chars += len(target)
        min_steps = len(target) + sum(a == b for a, b in zip(target, target[1:]))

        print("\n" + "-" * 72)
        print(f"Dataset index: {sample_index}")
        print(f"Image width: {int(width[0])} px | Time steps: {input_length}")
        print(f"Target length: {len(target)} | CTC minimum: {min_steps}")
        print(f"Blank frames: {blank_steps}/{input_length} ({blank_steps / max(input_length, 1):.2%})")
        print(f"Edit errors: {errors} | CER: {cer:.2%} | Exact: {prediction == target}")
        print("Target:    ", repr(target))
        print("Prediction:", repr(prediction))
        print("\nMost frequent raw classes:")
        for token_id, count in raw_counts.most_common(12):
            label = "<BLANK>" if token_id == BLANK_ID else repr(ID_TO_CHAR[token_id])
            print(f"  {label:12s} {count:4d} ({count / input_length:.1%})")
        print("\nMost frequent decoded characters:")
        for char, count in decoded_counts.most_common(12):
            print(f"  {repr(char):12s} {count:4d}")
        raw_labels = ["<B>" if token == BLANK_ID else ID_TO_CHAR[token] for token in raw_ids]
        print("\nRaw argmax path (<B> = CTC blank):")
        for start in range(0, len(raw_labels), 50):
            print("  " + " ".join(raw_labels[start:start + 50]))

    print("\n" + "=" * 72)
    print(f"OVERALL CER ON FOUR SAMPLES: {total_errors / max(total_chars, 1):.2%}")
    print("No model weights or dataset files were modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
