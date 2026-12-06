import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import (
    BLANK_ID,
    CHARACTERS,
    ID_TO_CHAR,
    NUM_CLASSES,
    encode_text,
)
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
LABELS_PATH = DATASET_DIR / "splits" / "train.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "overfit_test"
    / "best_model.pt"
)

SAMPLE_INDICES = [
    20952,
    3648,
    819,
    24299,
    9012,
    8024,
    7314,
    4572,
]

BATCH_SIZE = 8


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def load_checkpoint(path: Path, device: torch.device):
    """
    Load a checkpoint while remaining compatible with PyTorch
    versions that do not support the weights_only argument.
    """
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=device)


def greedy_decode(log_probs: torch.Tensor, input_lengths: torch.Tensor):
    """Simple CTC greedy decoder for diagnostic output."""
    predictions = log_probs.argmax(dim=2)
    decoded_texts = []

    for batch_index, input_length in enumerate(input_lengths.tolist()):
        output = []
        previous_token = None

        for token in predictions[:input_length, batch_index].tolist():
            if token != previous_token and token != BLANK_ID:
                output.append(ID_TO_CHAR[token])

            previous_token = token

        decoded_texts.append("".join(output))

    return decoded_texts


# --------------------------------------------------
# Main diagnostic
# --------------------------------------------------

def main():
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Dataset labels: {LABELS_PATH}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Training labels not found: {LABELS_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Overfit checkpoint not found. Run overfit_test.py first: "
            f"{CHECKPOINT_PATH}"
        )

    # Dataset and fixed subset
    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
    )

    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError(
            f"Sample index {max(SAMPLE_INDICES)} exceeds "
            f"dataset size {len(dataset)}."
        )

    subset = Subset(dataset, SAMPLE_INDICES)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    widths = batch["widths"]
    targets = batch["targets"]
    target_lengths = batch["target_lengths"]
    texts = batch["texts"]

    # Load model checkpoint
    checkpoint = load_checkpoint(CHECKPOINT_PATH, device)

    checkpoint_characters = checkpoint.get("characters")

    print("\n--- Checkpoint / Charset ---")
    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Checkpoint CER:", checkpoint.get("cer", "not stored"))
    print("Current number of classes:", NUM_CLASSES)

    if checkpoint_characters is None:
        print("Checkpoint charset: not stored")
    else:
        same_charset = list(checkpoint_characters) == list(CHARACTERS)
        print("Checkpoint charset matches current charset:", same_charset)

        if not same_charset:
            print("\nWARNING: Charset order differs!")
            print("Checkpoint charset length:", len(checkpoint_characters))
            print("Current charset length:", len(CHARACTERS))
            print("Do not interpret character predictions until this is resolved.")

    model = CRNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Forward pass
    with torch.no_grad():
        log_probs = model(images, widths)

    input_lengths = model.output_lengths(widths)

    if log_probs.shape[2] != NUM_CLASSES:
        raise ValueError(
            f"Model outputs {log_probs.shape[2]} classes, "
            f"but current charset defines {NUM_CLASSES}."
        )

    # CTC loss per sample, without reduction or zero-infinity masking.
    ctc_loss = nn.CTCLoss(
        blank=BLANK_ID,
        reduction="none",
        zero_infinity=False,
    )

    # CTCLoss accepts concatenated targets. Keep lengths on CPU for
    # compatibility across PyTorch versions.
    per_sample_losses = ctc_loss(
        log_probs.detach().cpu(),
        targets.detach().cpu(),
        input_lengths.detach().cpu().to(dtype=torch.long),
        target_lengths.detach().cpu().to(dtype=torch.long),
    )

    predictions = greedy_decode(
        log_probs.detach().cpu(),
        input_lengths.detach().cpu(),
    )

    # --------------------------------------------------
    # Detailed per-sample report
    # --------------------------------------------------

    print("\n--- Per-Sample CTC Diagnostics ---")
    print("Log probabilities shape [T, B, C]:", tuple(log_probs.shape))
    print("Batch image tensor shape:", tuple(images.shape))

    offset = 0
    total_target_characters = 0
    total_raw_loss = 0.0

    for index, text in enumerate(texts):
        target_length = int(target_lengths[index].item())
        input_length = int(input_lengths[index].item())
        input_width = int(widths[index].item())

        target_ids = targets[offset:offset + target_length].tolist()
        offset += target_length

        expected_ids = encode_text(text)
        ids_match = target_ids == expected_ids

        repeated_adjacent = sum(
            left == right
            for left, right in zip(target_ids, target_ids[1:])
        )

        minimum_ctc_steps = target_length + repeated_adjacent
        available_margin = input_length - minimum_ctc_steps

        sample_log_probs = log_probs[:input_length, index, :]
        sample_probabilities = sample_log_probs.exp()

        blank_probability = (
            sample_probabilities[:, BLANK_ID].mean().item()
        )

        predicted_ids = sample_log_probs.argmax(dim=1)
        blank_ratio = (
            predicted_ids.eq(BLANK_ID).float().mean().item()
        )

        raw_loss = float(per_sample_losses[index].item())
        normalized_loss = raw_loss / max(target_length, 1)

        total_target_characters += target_length
        total_raw_loss += raw_loss

        print(f"\nSample {index} (dataset index {SAMPLE_INDICES[index]})")
        print("  Target:                 ", repr(text))
        print("  Greedy prediction:      ", repr(predictions[index]))
        print("  Target IDs match encode:", ids_match)
        print("  Image width:            ", input_width)
        print("  Input time steps:       ", input_length)
        print("  Target length:          ", target_length)
        print("  Adjacent repeats:       ", repeated_adjacent)
        print("  Minimum CTC steps:      ", minimum_ctc_steps)
        print("  CTC step margin:        ", available_margin)
        print("  Raw CTC loss:           ", f"{raw_loss:.6f}")
        print("  Loss / target char:     ", f"{normalized_loss:.6f}")
        print("  Argmax blank ratio:     ", f"{blank_ratio:.2%}")
        print("  Mean blank probability: ", f"{blank_probability:.2%}")

        if not ids_match:
            print("  WARNING: Target IDs do not match current encode_text().")

        if available_margin < 0:
            print("  ERROR: Not enough CTC time steps for this target.")

    print("\n--- Batch Summary ---")
    print("Total target characters:", total_target_characters)
    print("Mean raw CTC loss:", f"{total_raw_loss / len(texts):.6f}")
    print(
        "Mean loss per target character:",
        f"{total_raw_loss / max(total_target_characters, 1):.6f}",
    )

    print("\nDiagnostic completed. No model parameters were changed.")


if __name__ == "__main__":
    main()
