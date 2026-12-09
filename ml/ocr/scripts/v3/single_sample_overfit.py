from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"

LABEL_CANDIDATES = [
    DATASET_DIR / "train.jsonl",
    DATASET_DIR / "splits" / "train.jsonl",
]

TARGET_TEXT = "Patientenkennung: PAT-72701"

CHECKPOINT_DIR = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"
OUTPUT_CHECKPOINT = CHECKPOINT_DIR / "single_sample_overfit.pt"

SEED = 42
MAX_STEPS = 2000
LEARNING_RATE = 0.001
LOG_EVERY = 50


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_train_labels() -> Path:
    for candidate in LABEL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "train.jsonl not found. Checked:\n"
        + "\n".join(str(path) for path in LABEL_CANDIDATES)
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


def evaluate(model, batch, device):
    model.eval()
    with torch.inference_mode():
        log_probs = model(
            batch["images"].to(device),
            batch["widths"],
        )
        input_lengths = model.output_lengths(batch["widths"])
        prediction = ctc_greedy_decode(log_probs, input_lengths)[0]

    target = batch["texts"][0]
    cer = edit_distance(target, prediction) / max(1, len(target))
    return cer, prediction


def main() -> None:
    set_seed(SEED)

    print("=" * 68)
    print("NURSERY OCR - V3.3.2 SINGLE-SAMPLE OVERFIT TEST")
    print("=" * 68)

    labels_path = find_train_labels()
    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    matching_indices = [
        index
        for index, sample in enumerate(dataset.samples)
        if sample.get("text") == TARGET_TEXT
    ]
    if not matching_indices:
        raise RuntimeError(
            f"Target text not found in training labels: {TARGET_TEXT!r}"
        )

    # Use the first exact match, deterministically.
    dataset_index = matching_indices[0]
    loader = DataLoader(
        Subset(dataset, [dataset_index]),
        batch_size=1,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    batch = next(iter(loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    width = int(batch["widths"][0].item())
    target_length = int(batch["target_lengths"][0].item())
    input_length = int(CRNN.output_lengths(batch["widths"])[0].item())

    print(f"\nDataset:       {DATASET_DIR}")
    print(f"Labels:        {labels_path}")
    print(f"Dataset index: {dataset_index}")
    print(f"Image:         {dataset.samples[dataset_index]['image']}")
    print(f"Image width:   {width}px")
    print(f"Target:        {batch['texts'][0]!r}")
    print(f"Target length: {target_length}")
    print(f"CTC time steps:{input_length}")
    print(f"Device:        {device}")
    print(f"Model classes: {NUM_CLASSES}")
    print(f"Max steps:     {MAX_STEPS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # Check that the target can be represented by the model's CTC timeline.
    target_ids = batch["targets"].tolist()
    repeated_neighbors = sum(
        left == right for left, right in zip(target_ids, target_ids[1:])
    )
    minimum_steps = target_length + repeated_neighbors
    print(
        f"CTC minimum:   {minimum_steps} steps "
        f"(including {repeated_neighbors} repeated adjacent labels)"
    )
    if input_length < minimum_steps:
        raise RuntimeError(
            f"CTC sequence too short: {input_length} available, "
            f"{minimum_steps} required."
        )

    image = batch["images"][0, 0]
    print(
        "Image tensor:  "
        f"shape={tuple(batch['images'].shape)}, "
        f"min={float(image.min()):.4f}, "
        f"max={float(image.max()):.4f}, "
        f"mean={float(image.mean()):.4f}"
    )

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    best_cer = float("inf")
    best_loss = float("inf")
    best_prediction = ""

    print("\n--- Training from scratch on exactly one image ---")
    print("No previous checkpoint is loaded.")
    print("The normal best_model.pt will not be overwritten.")

    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        log_probs = model(images, widths)
        loss = criterion(log_probs, targets, widths, target_lengths)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        current_loss = float(loss.item())
        best_loss = min(best_loss, current_loss)

        if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
            cer, prediction = evaluate(model, batch, device)
            if cer < best_cer:
                best_cer = cer
                best_prediction = prediction

            print(
                f"Step {step:4d}/{MAX_STEPS} | "
                f"Loss: {current_loss:.4f} | "
                f"CER: {cer:.2%} | "
                f"Exact: {prediction == TARGET_TEXT} | "
                f"Grad norm: {float(grad_norm):.4f}"
            )
            print(f"  Target: {TARGET_TEXT!r}")
            print(f"  Pred.:  {prediction!r}")

            if prediction == TARGET_TEXT:
                print("\nExact transcription achieved. Stopping early.")
                break

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "steps": step,
            "seed": SEED,
            "dataset_index": dataset_index,
            "text": TARGET_TEXT,
            "best_loss": best_loss,
            "best_cer": best_cer,
            "best_prediction": best_prediction,
            "dataset_version": "v3_3_2",
            "test_type": "single_sample_overfit",
        },
        OUTPUT_CHECKPOINT,
    )

    final_cer, final_prediction = evaluate(model, batch, device)

    print("\n" + "=" * 68)
    print("SINGLE-SAMPLE OVERFIT TEST COMPLETED")
    print("=" * 68)
    print(f"Steps completed:  {step}")
    print(f"Best observed loss: {best_loss:.4f}")
    print(f"Best observed CER:  {best_cer:.2%}")
    print(f"Best prediction:    {best_prediction!r}")
    print(f"Final CER:          {final_cer:.2%}")
    print(f"Final prediction:   {final_prediction!r}")
    print(f"Exact match:        {final_prediction == TARGET_TEXT}")
    print(f"Checkpoint:         {OUTPUT_CHECKPOINT}")


if __name__ == "__main__":
    main()
