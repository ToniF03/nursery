from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
CHECKPOINT_DIR = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"

# The previous 16-sample checkpoint is used only to retrieve its exact
# sample indices and seed. It is never overwritten.
SOURCE_CHECKPOINT = CHECKPOINT_DIR / "overfit_test.pt"

# New, separate output files for this experiment.
BEST_CHECKPOINT = CHECKPOINT_DIR / "overfit_test_batch1_best.pt"
FINAL_CHECKPOINT = CHECKPOINT_DIR / "overfit_test_batch1_final.pt"

LEARNING_RATE = 0.001
TOTAL_STEPS = 5000
EVALUATE_EVERY = 250
GRADIENT_CLIP = 5.0


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j - 1] + (ref_char != hyp_char),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1]


def evaluate(model, loader, device):
    model.eval()
    total_errors = 0
    total_chars = 0
    exact_matches = 0
    examples = []

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["texts"]

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)

            for target, prediction in zip(targets, predictions):
                errors = edit_distance(target, prediction)
                total_errors += errors
                total_chars += len(target)
                exact_matches += int(target == prediction)
                examples.append((target, prediction, errors))

    cer = total_errors / max(1, total_chars)
    return cer, exact_matches, examples


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    if not SOURCE_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found: {SOURCE_CHECKPOINT}"
        )

    labels_candidates = [
        DATASET_DIR / "splits" / "train.jsonl",
        DATASET_DIR / "train.jsonl",
    ]
    labels_path = next((p for p in labels_candidates if p.exists()), None)
    if labels_path is None:
        raise FileNotFoundError(
            "Could not find train.jsonl in rendered/ or rendered/splits/."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read the exact sample selection and seed from the previous experiment.
    source = torch.load(
        SOURCE_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(source, dict) or "sample_indices" not in source:
        raise KeyError(
            "The source checkpoint does not contain 'sample_indices'."
        )

    sample_indices = [int(x) for x in source["sample_indices"]]
    seed = int(source.get("seed", 42))

    if len(sample_indices) != 16:
        raise ValueError(
            f"Expected exactly 16 sample indices, found {len(sample_indices)}: "
            f"{sample_indices}"
        )

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
    )

    if max(sample_indices) >= len(dataset):
        raise IndexError(
            f"Sample index {max(sample_indices)} exceeds dataset size {len(dataset)}."
        )

    subset = Subset(dataset, sample_indices)

    # Training: one sample per optimizer update.
    train_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    # Evaluation: same 16 samples together, in fixed order.
    eval_loader = DataLoader(
        subset,
        batch_size=16,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    model = CRNN().to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NURSERY OCR V3.3.2 — OVERFIT EXPERIMENT, BATCH SIZE 1")
    print("=" * 72)
    print(f"Device:             {device}")
    print(f"Samples:            {len(sample_indices)}")
    print(f"Sample indices:     {sample_indices}")
    print(f"Seed:               {seed}")
    print(f"Learning rate:      {LEARNING_RATE}")
    print(f"Optimizer steps:    {TOTAL_STEPS}")
    print(f"Evaluation interval:{EVALUATE_EVERY}")
    print(f"Training batch size:1")
    print(f"Best checkpoint:    {BEST_CHECKPOINT}")
    print(f"Final checkpoint:   {FINAL_CHECKPOINT}")
    print("\nStarting training...\n")

    best_cer = float("inf")
    best_step = 0
    iterator = iter(train_loader)

    for step in range(1, TOTAL_STEPS + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        model.train()
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        widths = batch["widths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)
        log_probs = model(images, widths)

        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at optimizer step {step}.")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )
        optimizer.step()

        should_evaluate = (
            step == 1
            or step % EVALUATE_EVERY == 0
            or step == TOTAL_STEPS
        )

        if should_evaluate:
            cer, exact_matches, examples = evaluate(
                model,
                eval_loader,
                device,
            )

            print(
                f"Step {step:4d}/{TOTAL_STEPS} "
                f"| Train loss: {loss.item():.4f} "
                f"| 16-sample CER: {cer:.2%} "
                f"| Exact: {exact_matches}/16 "
                f"| Grad norm: {float(grad_norm):.4f}"
            )

            # Print per-sample status at each evaluation point.
            for index, (target, prediction, errors) in enumerate(examples):
                marker = "OK" if errors == 0 else f"{errors} errors"
                print(
                    f"  [{index + 1:02d}] {marker:10s} "
                    f"Predicted: {prediction!r}"
                )

            if cer < best_cer:
                best_cer = cer
                best_step = step
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "step": step,
                        "seed": seed,
                        "sample_indices": sample_indices,
                        "best_cer": best_cer,
                        "train_loss": loss.item(),
                        "dataset_version": "v3_3_2",
                        "test_type": "16_sample_overfit_batch_size_1",
                    },
                    BEST_CHECKPOINT,
                )
                print(f"  -> New best checkpoint saved at step {step}.")

    # Save the final state separately; preserve the best checkpoint.
    final_cer, final_exact, final_examples = evaluate(
        model,
        eval_loader,
        device,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": TOTAL_STEPS,
            "seed": seed,
            "sample_indices": sample_indices,
            "final_cer": final_cer,
            "exact_matches": final_exact,
            "dataset_version": "v3_3_2",
            "test_type": "16_sample_overfit_batch_size_1_final",
        },
        FINAL_CHECKPOINT,
    )

    print("\n" + "=" * 72)
    print("BATCH-1 OVERFIT TEST COMPLETED")
    print("=" * 72)
    print(f"Best CER:       {best_cer:.2%} at step {best_step}")
    print(f"Final CER:      {final_cer:.2%}")
    print(f"Final exact:    {final_exact}/16")
    print(f"Best model:     {BEST_CHECKPOINT}")
    print(f"Final model:    {FINAL_CHECKPOINT}")
    print("The original overfit_test.pt was not modified.")


if __name__ == "__main__":
    main()
