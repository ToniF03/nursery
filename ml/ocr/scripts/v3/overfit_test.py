from __future__ import annotations

import json
import random
from pathlib import Path
from torch.utils.data import DataLoader, Subset

import torch
import torch.nn as nn

from ml.ocr.config.charset import NUM_CLASSES, CHARACTERS, NORMALIZATION_VERSION
from ml.ocr.checkpoint_utils import save_checkpoint
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"

# The current project may store split files directly in rendered/
# or in rendered/splits/. Detect either layout without moving files.
LABEL_CANDIDATES = [
    DATASET_DIR / "train.jsonl",
    DATASET_DIR / "splits" / "train.jsonl",
]

CHECKPOINT_DIR = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"
BEST_CHECKPOINT = CHECKPOINT_DIR / "overfit_test_best.pt"
FINAL_CHECKPOINT = CHECKPOINT_DIR / "overfit_test_final.pt"

SEED = 42
NUM_SAMPLES = 16
MAX_STEPS = 5000
LEARNING_RATE = 0.001
LOG_EVERY = 25

# Stop early only when all selected examples are decoded perfectly.
STOP_ON_PERFECT_MATCH = True


# ============================================================
# Helpers
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_train_labels() -> Path:
    for candidate in LABEL_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = "\n".join(str(path) for path in LABEL_CANDIDATES)
    raise FileNotFoundError(
        "Could not find train.jsonl. Checked:\n" + searched
    )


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


def calculate_cer(targets: list[str], predictions: list[str]) -> float:
    errors = sum(
        edit_distance(target, prediction)
        for target, prediction in zip(targets, predictions)
    )
    characters = sum(len(target) for target in targets)

    return errors / characters if characters else 0.0


def load_category(sample: dict) -> str:
    for key in ("category", "text_type", "category_id", "type"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unknown"


def select_indices(dataset: OCRDataset) -> list[int]:
    """
    Deterministically select four samples from different categories
    when possible. Selection is based on the training JSONL metadata.
    """
    chosen_by_category: dict[str, int] = {}

    for index, sample in enumerate(dataset.samples):
        category = load_category(sample)

        if category not in chosen_by_category:
            chosen_by_category[category] = index

    available = list(chosen_by_category.values())

    if len(available) >= NUM_SAMPLES:
        rng = random.Random(SEED)
        rng.shuffle(available)
        return available[:NUM_SAMPLES]

    # If fewer than four categories exist, fill from remaining samples.
    selected = available[:]
    remaining = [
        index for index in range(len(dataset))
        if index not in selected
    ]

    rng = random.Random(SEED)
    rng.shuffle(remaining)
    selected.extend(remaining[:NUM_SAMPLES - len(selected)])

    if len(selected) < NUM_SAMPLES:
        raise RuntimeError(
            f"Training dataset contains only {len(dataset)} samples."
        )

    return selected


def evaluate_batch(model, batch, device):
    model.eval()

    with torch.inference_mode():
        images = batch["images"].to(device)
        widths = batch["widths"]
        log_probs = model(images, widths)
        input_lengths = model.output_lengths(widths)
        predictions = ctc_greedy_decode(log_probs, input_lengths)

    targets = batch["texts"]
    cer = calculate_cer(targets, predictions)
    exact_matches = sum(
        target == prediction
        for target, prediction in zip(targets, predictions)
    )

    return cer, exact_matches, predictions


# ============================================================
# Main
# ============================================================

def main():
    set_seed(SEED)

    print("=" * 68)
    print("NURSERY OCR - V3.3.2 FIXED-BATCH OVERFIT TEST")
    print("=" * 68)

    labels_path = find_train_labels()

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    print(f"\nDataset directory: {DATASET_DIR}")
    print(f"Training labels:   {labels_path}")

    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if len(dataset) < NUM_SAMPLES:
        raise RuntimeError(
            f"Need at least {NUM_SAMPLES} samples, found {len(dataset)}."
        )

    selected_indices = select_indices(dataset)
    subset = Subset(dataset, selected_indices)

    loader = DataLoader(
        subset,
        batch_size=NUM_SAMPLES,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    # Keep one fixed batch and reuse it for every optimization step.
    batch = next(iter(loader))

    print("\n--- Selected training samples ---")
    for position, (dataset_index, text, width) in enumerate(
        zip(selected_indices, batch["texts"], batch["widths"].tolist()),
        start=1,
    ):
        metadata = dataset.samples[dataset_index]
        category = load_category(metadata)

        print(f"\nSample {position}")
        print(f"Dataset index: {dataset_index}")
        print(f"Category:      {category}")
        print(f"Image:         {metadata['image']}")
        print(f"Image width:   {width}px")
        print(f"Text length:   {len(text)}")
        print(f"Target:        {text!r}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")
    print(f"Model classes: {NUM_CLASSES}")
    print(f"Batch size:    {NUM_SAMPLES}")
    print(f"Max steps:     {MAX_STEPS}")
    print(f"Learning rate: {LEARNING_RATE}")

    images = batch["images"]
    widths = batch["widths"]
    targets = batch["targets"]
    target_lengths = batch["target_lengths"]

    # Explicitly verify that each target has enough CTC time steps.
    input_lengths = CRNN.output_lengths(widths)
    offset = 0

    print("\n--- CTC feasibility ---")
    for index, target_length in enumerate(target_lengths.tolist()):
        target_ids = targets[offset:offset + target_length].tolist()
        offset += target_length

        repeated_adjacent = sum(
            left == right
            for left, right in zip(target_ids, target_ids[1:])
        )
        minimum_steps = target_length + repeated_adjacent
        available_steps = int(input_lengths[index].item())

        print(
            f"Sample {index + 1}: "
            f"{available_steps} time steps available, "
            f"{minimum_steps} required "
            f"(target length {target_length}, "
            f"repeated neighbors {repeated_adjacent})"
        )

        if available_steps < minimum_steps:
            raise RuntimeError(
                f"Sample {index + 1} is not CTC-feasible: "
                f"{available_steps} available, {minimum_steps} required."
            )

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    images = images.to(device)
    targets = targets.to(device)

    print("\n--- Starting overfit test ---")
    print("A new model is initialized; the V3.3.2 checkpoint is NOT loaded.")
    print("Existing checkpoints will NOT be overwritten.")

    best_cer = float("inf")
    best_step = 0
    best_loss = float("inf")
    train_loss_before_update_at_best_cer = None

    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        log_probs = model(images, widths)

        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite CTC loss at step {step}: {loss.item()}"
            )

        loss.backward()

        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        current_loss = float(loss.item())
        best_loss = min(best_loss, current_loss)

        if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
            cer, exact_matches, predictions = evaluate_batch(
                model,
                batch,
                device,
            )
            improved = cer < best_cer
            if improved:
                best_cer = cer
                best_step = step
                train_loss_before_update_at_best_cer = current_loss

                save_checkpoint(
                    BEST_CHECKPOINT,
                    model=model,
                    optimizer=optimizer,
                    metadata={
                        "experiment": "v3_3_2_overfit",
                        "dataset_version": "v3_3_2",
                        "model_class": model.__class__.__name__,
                        "seed": SEED,
                        "step": step,
                        "sample_indices": list(selected_indices),
                        "texts": list(batch["texts"]),
                        "cer": cer,
                        "exact_matches": exact_matches,
                        "train_loss_before_update": current_loss,
                        "best_cer": cer,
                        "best_step": step,
                        "num_samples": NUM_SAMPLES,
                        "normalization_version": NORMALIZATION_VERSION,
                    },
                )
                print(f"  -> New best checkpoint saved: {BEST_CHECKPOINT}")

            print(
                f"Step {step:4d}/{MAX_STEPS} | "
                f"Loss: {current_loss:.4f} | "
                f"CER: {cer:.2%} | "
                f"Exact: {exact_matches}/{NUM_SAMPLES} | "
                f"Grad norm: {float(gradient_norm):.4f}"
            )

            for index, (target, prediction) in enumerate(
                zip(batch["texts"], predictions),
                start=1,
            ):
                print(f"  {index}. Target: {target!r}")
                print(f"     Pred.:  {prediction!r}")

            if (
                STOP_ON_PERFECT_MATCH
                and exact_matches == NUM_SAMPLES
            ):
                print(
                    "\nAll selected training samples are decoded perfectly. "
                    "Stopping early."
                )
                break

    final_cer, final_exact, final_predictions = evaluate_batch(
        model,
        batch,
        device,
    )

    save_checkpoint(
        FINAL_CHECKPOINT,
        model=model,
        optimizer=optimizer,
        metadata={
            "experiment": "v3_3_2_overfit",
            "dataset_version": "v3_3_2",
            "model_class": model.__class__.__name__,
            "seed": SEED,
            "step": step,
            "sample_indices": list(selected_indices),
            "texts": list(batch["texts"]),
            "cer": final_cer,
            "exact_matches": final_exact,
            "best_cer": best_cer,
            "best_step": best_step,
            "minimum_train_loss": best_loss,
            "train_loss_before_update_at_best_cer": train_loss_before_update_at_best_cer,
            "num_samples": NUM_SAMPLES,
            "normalization_version": NORMALIZATION_VERSION,
        },
    )

    print("\n" + "=" * 68)
    print("OVERFIT TEST COMPLETED")
    print("=" * 68)
    print(f"Steps completed:  {step}")
    print(f"Minimum observed loss: {best_loss:.4f}")
    print(f"Best CER:             {best_cer:.2%} at step {best_step}")
    print(f"Train loss at best CER: {train_loss_before_update_at_best_cer}")
    print(f"Final CER:          {final_cer:.2%}")
    print(f"Final exact matches:{final_exact}/{NUM_SAMPLES}")
    print(f"Best checkpoint:    {BEST_CHECKPOINT}")
    print(f"Final checkpoint:   {FINAL_CHECKPOINT}")
    print("The legacy overfit_test.pt was not modified.")

    print("\n--- Final predictions ---")
    for index, (target, prediction) in enumerate(
        zip(batch["texts"], final_predictions),
        start=1,
    ):
        print(f"\nSample {index}")
        print(f"Target:     {target!r}")
        print(f"Prediction: {prediction!r}")


if __name__ == "__main__":
    main()
