from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
SEED = 42
BATCH_SIZE = 8
LEARNING_RATE = 0.0005
EPOCHS = 3
GRADIENT_CLIP = 5.0
MIN_CER_IMPROVEMENT = 0.0001
NUM_WORKERS = 0

DATASET_VERSION = "v3_3_2"
DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

# Separate output directory: the old 32/64 pilot remains untouched.
EXPERIMENT = "full_dataset_normalization_ab"
CHECKPOINT_ROOT = Path(f"ml/ocr/checkpoints/v3_3_2/{EXPERIMENT}")
OUTPUT_ROOT = Path(f"ml/ocr/results/v3_3_2/{EXPERIMENT}")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def edit_distance(a: Any, b: Any) -> int:
    """Levenshtein distance for strings or other token sequences."""
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, 1):
        current = [i]
        for j, token_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (token_a != token_b),
                )
            )
        previous = current
    return previous[-1]


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def get_metadata_ids(dataset: OCRDataset, field: str) -> set[str]:
    values = set()
    for index, sample in enumerate(dataset.samples):
        value = sample.get(field)
        if value is None or value == "":
            raise ValueError(
                f"Missing '{field}' in dataset sample {index}. "
                "The full-dataset experiment requires split metadata."
            )
        values.add(str(value))
    return values


def validate_splits(train_dataset: OCRDataset, validation_dataset: OCRDataset) -> None:
    """Fail early if groups or template families leak across train/validation."""
    for field in ("group_id", "template_family_id"):
        train_ids = get_metadata_ids(train_dataset, field)
        validation_ids = get_metadata_ids(validation_dataset, field)
        overlap = train_ids & validation_ids
        if overlap:
            preview = sorted(overlap)[:5]
            raise RuntimeError(
                f"{field} leakage between train and validation: "
                f"{len(overlap)} overlapping IDs; examples: {preview}"
            )


def make_shared_epoch_batches(
    sample_count: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> list[list[list[int]]]:
    """
    Build one deterministic shuffled epoch schedule.
    The exact same schedules are reused for baseline and LayerNorm.
    Every training sample appears exactly once per epoch.
    """
    schedules: list[list[list[int]]] = []
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(sample_count, generator=generator).tolist()
        batches = [
            order[start : start + batch_size]
            for start in range(0, sample_count, batch_size)
        ]
        schedules.append(batches)
    return schedules


def make_eval_loader(dataset: OCRDataset, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: OCRCTCLoss,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_char_errors = 0
    total_reference_chars = 0
    total_word_errors = 0
    total_reference_words = 0
    exact_matches = 0
    blank_steps = 0
    total_steps = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            argmax = log_probs.argmax(dim=2)

            batch_size = len(batch["texts"])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            for batch_index, sequence_length in enumerate(input_lengths.tolist()):
                blank_steps += int(
                    (argmax[:sequence_length, batch_index] == 0).sum().item()
                )
                total_steps += int(sequence_length)

            for target, prediction in zip(batch["texts"], predictions):
                total_char_errors += edit_distance(target, prediction)
                total_reference_chars += len(target)

                target_words = target.split()
                prediction_words = prediction.split()
                total_word_errors += edit_distance(target_words, prediction_words)
                total_reference_words += len(target_words)

                exact_matches += int(target == prediction)

    if total_samples == 0 or total_reference_chars == 0:
        raise RuntimeError("Evaluation produced no samples or no reference characters.")

    return {
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "cer": total_char_errors / total_reference_chars,
        "wer": total_word_errors / max(total_reference_words, 1),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / total_samples,
        "blank_ratio": blank_steps / max(total_steps, 1),
        "character_errors": total_char_errors,
        "reference_characters": total_reference_chars,
        "word_errors": total_word_errors,
        "reference_words": total_reference_words,
    }


def train_variant(
    name: str,
    model: nn.Module,
    train_dataset: OCRDataset,
    train_eval_loader: DataLoader,
    validation_loader: DataLoader,
    shared_epoch_batches: list[list[list[int]]],
    device: torch.device,
) -> dict:
    checkpoint_dir = CHECKPOINT_ROOT / name
    result_dir = OUTPUT_ROOT / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best_model.pt"
    final_path = checkpoint_dir / "final_model.pt"
    history_path = result_dir / "training_history.json"
    results_path = result_dir / "results.json"

    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Reinitialize the RNG before each variant so dropout gets a comparable
    # random sequence. Batch order is controlled independently below.
    set_seed(SEED)

    best_cer = float("inf")
    best_epoch = 0
    best_state = None
    best_validation_metrics = None
    clipped_steps = 0
    total_steps = 0
    history = []

    initial_validation = evaluate(model, validation_loader, criterion, device)
    print(
        f"\n[{name}] Initial validation: "
        f"CER={initial_validation['cer']:.2%}, "
        f"WER={initial_validation['wer']:.2%}, "
        f"blank={initial_validation['blank_ratio']:.2%}"
    )

    for epoch_index, epoch_batches in enumerate(shared_epoch_batches, start=1):
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=epoch_batches,
            collate_fn=collate_ocr_batch,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )

        model.train()
        epoch_loss_sum = 0.0
        epoch_samples = 0

        for batch in train_loader:
            total_steps += 1
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            optimizer.zero_grad(set_to_none=True)
            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"{name}: non-finite loss at epoch {epoch_index}, "
                    f"step {total_steps}."
                )

            loss.backward()
            gradient_norm = float(
                nn.utils.clip_grad_norm_(
                    model.parameters(), GRADIENT_CLIP
                ).item()
            )
            was_clipped = gradient_norm > GRADIENT_CLIP
            clipped_steps += int(was_clipped)
            optimizer.step()

            batch_samples = len(batch["texts"])
            epoch_loss_sum += float(loss.item()) * batch_samples
            epoch_samples += batch_samples

        validation_metrics = evaluate(
            model, validation_loader, criterion, device
        )
        epoch_train_loss = epoch_loss_sum / max(epoch_samples, 1)

        improved = (
            validation_metrics["cer"] < best_cer - MIN_CER_IMPROVEMENT
        )
        if improved:
            best_cer = validation_metrics["cer"]
            best_epoch = epoch_index
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_validation_metrics = validation_metrics.copy()

            torch.save(
                {
                    "variant": name,
                    "epoch": epoch_index,
                    "step": total_steps,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_metrics": validation_metrics,
                    "characters": CHARACTERS,
                    "num_classes": NUM_CLASSES,
                    "seed": SEED,
                    "dataset_version": DATASET_VERSION,
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "train_samples": len(train_dataset),
                    "validation_samples": len(validation_loader.dataset),
                },
                best_path,
            )

        entry = {
            "epoch": epoch_index,
            "steps_completed": total_steps,
            "train_loss": epoch_train_loss,
            "validation": validation_metrics,
            "best_validation_cer": best_cer,
            "best_epoch": best_epoch,
            "improved": improved,
        }
        history.append(entry)
        save_json(history_path, {"history": history})

        print(
            f"[{name}] Epoch {epoch_index}/{EPOCHS} | "
            f"steps={total_steps} | "
            f"train loss={epoch_train_loss:.4f} | "
            f"val CER={validation_metrics['cer']:.2%} | "
            f"val WER={validation_metrics['wer']:.2%} | "
            f"exact={validation_metrics['exact_matches']}/"
            f"{validation_metrics['samples']} | "
            f"blank={validation_metrics['blank_ratio']:.2%}"
            + (" | BEST" if improved else "")
        )

    if best_state is None or best_validation_metrics is None:
        raise RuntimeError(f"{name}: no best checkpoint was saved.")

    torch.save(
        {
            "variant": name,
            "epoch": EPOCHS,
            "step": total_steps,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "dataset_version": DATASET_VERSION,
            "seed": SEED,
        },
        final_path,
    )

    # Report training performance for the best validation checkpoint, not
    # the final epoch if that epoch was worse.
    model.load_state_dict(best_state)
    best_train_metrics = evaluate(
        model, train_eval_loader, criterion, device
    )

    results = {
        "experiment": EXPERIMENT,
        "variant": name,
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_completed": total_steps,
        "gradient_clip_norm": GRADIENT_CLIP,
        "clipped_steps": clipped_steps,
        "clipping_ratio": clipped_steps / max(total_steps, 1),
        "best_epoch": best_epoch,
        "best_train": best_train_metrics,
        "best_validation": best_validation_metrics,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_loader.dataset),
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "history": history,
    }
    save_json(results_path, results)

    print(
        f"\n[{name}] BEST epoch={best_epoch} | "
        f"train CER={best_train_metrics['cer']:.2%} | "
        f"val CER={best_validation_metrics['cer']:.2%} | "
        f"val WER={best_validation_metrics['wer']:.2%} | "
        f"exact={best_validation_metrics['exact_matches']}/"
        f"{best_validation_metrics['samples']}"
    )
    return results


def main() -> None:
    set_seed(SEED)

    for path in (DATASET_DIR, TRAIN_LABELS, VALIDATION_LABELS):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    train_dataset = OCRDataset(
        labels_path=TRAIN_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )
    validation_dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise RuntimeError("Train or validation dataset is empty.")

    validate_splits(train_dataset, validation_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_eval_loader = make_eval_loader(train_dataset, device)
    validation_loader = make_eval_loader(validation_dataset, device)

    shared_epoch_batches = make_shared_epoch_batches(
        sample_count=len(train_dataset),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )
    batches_per_epoch = len(shared_epoch_batches[0])
    total_planned_steps = sum(len(batches) for batches in shared_epoch_batches)

    print("=" * 76)
    print("NURSERY OCR - FULL DATASET CRNN / LAYERNORM A/B TEST")
    print("=" * 76)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES} ({len(CHARACTERS)} characters + CTC blank)")
    print(
        f"Train / validation samples: "
        f"{len(train_dataset):,} / {len(validation_dataset):,}"
    )
    print(
        f"Batch size: {BATCH_SIZE} | LR: {LEARNING_RATE} | "
        f"Epochs: {EPOCHS}"
    )
    print(
        f"Batches per epoch: {batches_per_epoch:,} | "
        f"planned steps per model: {total_planned_steps:,}"
    )
    print(f"Gradient clip: {GRADIENT_CLIP} | Seed: {SEED}")
    print(f"Output directory: {OUTPUT_ROOT}")
    print("Train/validation group and template-family leakage: none detected.")
    print("The test split is not loaded or used.")

    # Initialize the baseline and copy its common parameters into LayerNorm.
    # LayerNorm's gamma/beta are the only newly introduced parameters.
    set_seed(SEED)
    baseline = CRNN(num_classes=NUM_CLASSES)
    set_seed(SEED)
    layer_norm = CRNNLayerNorm(num_classes=NUM_CLASSES)

    load_result = layer_norm.load_state_dict(
        baseline.state_dict(), strict=False
    )
    expected_missing = {"sequence_norm.weight", "sequence_norm.bias"}
    if (
        set(load_result.missing_keys) != expected_missing
        or load_result.unexpected_keys
    ):
        raise RuntimeError(
            "Unexpected shared-weight mapping: "
            f"missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )

    if baseline.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("Baseline classifier size does not match charset.")
    if layer_norm.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("LayerNorm classifier size does not match charset.")

    baseline = baseline.to(device)
    layer_norm = layer_norm.to(device)

    print(
        "Shared initialization: CNN, projection, LSTM and classifier "
        "parameters are identical."
    )
    print("LayerNorm gamma/beta use their standard initialization.")
    print(
        f"Shared batch schedule: {EPOCHS} epochs; "
        "each training sample is used once per epoch."
    )

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    baseline_result = train_variant(
        "baseline",
        baseline,
        train_dataset,
        train_eval_loader,
        validation_loader,
        shared_epoch_batches,
        device,
    )
    layer_norm_result = train_variant(
        "layer_norm",
        layer_norm,
        train_dataset,
        train_eval_loader,
        validation_loader,
        shared_epoch_batches,
        device,
    )

    comparison = {
        "experiment": EXPERIMENT,
        "dataset_version": DATASET_VERSION,
        "configuration": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "planned_steps_per_model": total_planned_steps,
            "gradient_clip_norm": GRADIENT_CLIP,
        },
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "same_full_train_split": True,
        "same_full_validation_split": True,
        "same_batch_sequence": True,
        "shared_layer_initialization": True,
        "test_split_used": False,
        "baseline": {
            "best_epoch": baseline_result["best_epoch"],
            "train_cer": baseline_result["best_train"]["cer"],
            "validation_cer": baseline_result["best_validation"]["cer"],
            "validation_wer": baseline_result["best_validation"]["wer"],
            "validation_exact_matches": baseline_result["best_validation"][
                "exact_matches"
            ],
            "validation_blank_ratio": baseline_result["best_validation"][
                "blank_ratio"
            ],
            "validation_loss": baseline_result["best_validation"]["loss"],
            "clipping_ratio": baseline_result["clipping_ratio"],
        },
        "layer_norm": {
            "best_epoch": layer_norm_result["best_epoch"],
            "train_cer": layer_norm_result["best_train"]["cer"],
            "validation_cer": layer_norm_result["best_validation"]["cer"],
            "validation_wer": layer_norm_result["best_validation"]["wer"],
            "validation_exact_matches": layer_norm_result["best_validation"][
                "exact_matches"
            ],
            "validation_blank_ratio": layer_norm_result["best_validation"][
                "blank_ratio"
            ],
            "validation_loss": layer_norm_result["best_validation"]["loss"],
            "clipping_ratio": layer_norm_result["clipping_ratio"],
        },
    }
    comparison["validation_cer_delta_layer_norm_minus_baseline"] = (
        comparison["layer_norm"]["validation_cer"]
        - comparison["baseline"]["validation_cer"]
    )
    save_json(OUTPUT_ROOT / "comparison.json", comparison)

    print("\n" + "=" * 76)
    print("FULL-DATASET A/B TEST COMPLETED")
    print("=" * 76)
    for name in ("baseline", "layer_norm"):
        result = comparison[name]
        print(
            f"{name:10s} | "
            f"Val CER {result['validation_cer']:.2%} | "
            f"Val WER {result['validation_wer']:.2%} | "
            f"Blank {result['validation_blank_ratio']:.2%} | "
            f"Exact {result['validation_exact_matches']}/"
            f"{len(validation_dataset)}"
        )
    print(
        "CER delta (LayerNorm - Baseline): "
        f"{comparison['validation_cer_delta_layer_norm_minus_baseline']:+.2%}"
    )
    print(f"Report: {OUTPUT_ROOT / 'comparison.json'}")


if __name__ == "__main__":
    main()
