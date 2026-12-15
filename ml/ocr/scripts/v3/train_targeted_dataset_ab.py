from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ---------------------------------------------------------------------------
# Paired A/B experiment:
#   A: original V3.3.2 training set
#   B: targeted V3.3.3 training set
#
# Both arms:
#   - start from exactly the same random model initialization
#   - use the same optimizer and hyperparameters
#   - perform exactly the same number of optimizer updates
#   - validate on the frozen V3.3.2 validation rendering
#
# The V3.3.3 set is traversed once per epoch. To match its number of updates,
# the smaller V3.3.2 set is sampled with replacement for the same number of
# examples. The test split is deliberately not loaded.
# ---------------------------------------------------------------------------

SEED = 456
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 0.0005
GRADIENT_CLIP_NORM = 5.0
MIN_CER_IMPROVEMENT = 0.0001
NUM_WORKERS = 0
IMAGE_HEIGHT = 64

ROOT_DIR = Path(__file__).resolve().parents[4]
BASE_DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
TARGETED_DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_3/rendered"
VALIDATION_DATASET_DIR = BASE_DATASET_DIR
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_3/targeted_dataset_ab"
CHECKPOINT_DIR = ROOT_DIR / "ml/ocr/checkpoints/v3_3_3/targeted_dataset_ab"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def preflight_images(dataset: OCRDataset, name: str) -> None:
    """Load every item once so missing images/unsupported labels fail early."""
    for index in range(len(dataset)):
        dataset[index]
        if (index + 1) % 2000 == 0:
            print(f"  {name}: checked {index + 1:,}/{len(dataset):,}")


def build_epoch_batches(
    dataset_size: int,
    examples_per_epoch: int,
    batch_size: int,
    epochs: int,
    seed: int,
    sample_with_replacement: bool,
) -> list[list[list[int]]]:
    schedules: list[list[list[int]]] = []
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(seed + epoch)
        if sample_with_replacement:
            indices = torch.randint(
                low=0,
                high=dataset_size,
                size=(examples_per_epoch,),
                generator=generator,
            ).tolist()
        else:
            if examples_per_epoch != dataset_size:
                raise ValueError(
                    "Without-replacement arm must traverse the complete dataset."
                )
            indices = torch.randperm(dataset_size, generator=generator).tolist()

        batches = [
            indices[start:start + batch_size]
            for start in range(0, len(indices), batch_size)
        ]
        schedules.append(batches)
    return schedules


def evaluate(
    model: CRNNLayerNorm,
    loader: DataLoader,
    criterion: OCRCTCLoss,
    device: torch.device,
    include_predictions: bool = False,
) -> dict:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    char_errors = 0
    reference_chars = 0
    word_errors = 0
    reference_words = 0
    exact_matches = 0
    first_char_correct = 0

    # Metrics grouped by the first non-whitespace reference character.
    by_initial: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "samples": 0,
            "correct_first_char": 0,
            "exact_matches": 0,
            "char_errors": 0,
            "reference_chars": 0,
        }
    )
    prediction_rows = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            predictions = ctc_greedy_decode(
                log_probs, model.output_lengths(widths)
            )

            batch_size = len(batch["texts"])
            total_loss += float(loss.item()) * batch_size
            sample_count += batch_size

            for reference, prediction in zip(batch["texts"], predictions):
                distance = edit_distance(reference, prediction)
                ref_words = reference.split()
                pred_words = prediction.split()
                # WER is computed on word sequences, not character strings.
                word_distance = edit_distance_words(ref_words, pred_words)

                exact = reference == prediction
                ref_initial = first_non_whitespace(reference)
                pred_initial = first_non_whitespace(prediction)
                first_ok = ref_initial == pred_initial

                char_errors += distance
                reference_chars += len(reference)
                word_errors += word_distance
                reference_words += len(ref_words)
                exact_matches += int(exact)
                first_char_correct += int(first_ok)

                bucket = by_initial[ref_initial or "<EMPTY>"]
                bucket["samples"] += 1
                bucket["correct_first_char"] += int(first_ok)
                bucket["exact_matches"] += int(exact)
                bucket["char_errors"] += distance
                bucket["reference_chars"] += len(reference)

                if include_predictions:
                    prediction_rows.append({
                        "reference": reference,
                        "prediction": prediction,
                        "character_errors": distance,
                        "exact_match": exact,
                        "reference_initial": ref_initial,
                        "prediction_initial": pred_initial,
                        "first_character_correct": first_ok,
                    })

    if sample_count == 0 or reference_chars == 0:
        raise RuntimeError("Validation set is empty.")

    initial_metrics = {}
    for initial, values in sorted(by_initial.items()):
        initial_metrics[initial] = {
            "samples": values["samples"],
            "first_character_accuracy": (
                values["correct_first_char"] / values["samples"]
            ),
            "exact_match_rate": values["exact_matches"] / values["samples"],
            "cer": values["char_errors"] / max(values["reference_chars"], 1),
        }

    result = {
        "samples": sample_count,
        "loss": total_loss / sample_count,
        "cer": char_errors / reference_chars,
        "wer": word_errors / max(reference_words, 1),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / sample_count,
        "first_character_accuracy": first_char_correct / sample_count,
        "character_errors": char_errors,
        "reference_characters": reference_chars,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "by_initial_character": initial_metrics,
    }
    if include_predictions:
        result["predictions"] = prediction_rows
    return result


def edit_distance_words(reference: list[str], prediction: list[str]) -> int:
    previous = list(range(len(prediction) + 1))
    for i, word_ref in enumerate(reference, start=1):
        current = [i]
        for j, word_pred in enumerate(prediction, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (word_ref != word_pred),
            ))
        previous = current
    return previous[-1]


def train_arm(
    name: str,
    dataset: OCRDataset,
    schedule: list[list[list[int]]],
    initial_state: dict[str, torch.Tensor],
    validation_loader: DataLoader,
    device: torch.device,
) -> dict:
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(initial_state, strict=True)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Identical dropout RNG stream at the start of each arm.
    set_seed(SEED)

    best_cer = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    global_step = 0

    for epoch_index, epoch_batches in enumerate(schedule, start=1):
        loader = DataLoader(
            dataset,
            batch_sampler=epoch_batches,
            collate_fn=collate_ocr_batch,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch in loader:
            global_step += 1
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
                    f"step {global_step}"
                )

            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=GRADIENT_CLIP_NORM
            )
            optimizer.step()

            count = len(batch["texts"])
            train_loss_sum += float(loss.item()) * count
            train_samples += count

        validation = evaluate(
            model, validation_loader, criterion, device
        )
        improved = validation["cer"] < best_cer - MIN_CER_IMPROVEMENT

        if improved:
            best_cer = validation["cer"]
            best_epoch = epoch_index
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            checkpoint_dir = CHECKPOINT_DIR / name
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "variant": name,
                "epoch": epoch_index,
                "step": global_step,
                "model_state_dict": best_state,
                "validation_metrics": validation,
                "characters": CHARACTERS,
                "num_classes": NUM_CLASSES,
                "seed": SEED,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "validation_dataset": "v3_3_2_frozen",
            }, checkpoint_dir / "best_model.pt")

        history.append({
            "epoch": epoch_index,
            "steps_completed": global_step,
            "train_samples": train_samples,
            "train_loss": train_loss_sum / max(train_samples, 1),
            "validation": validation,
            "best_validation_cer": best_cer,
            "improved": improved,
        })

        print(
            f"[{name}] Epoch {epoch_index}/{EPOCHS} | "
            f"steps={global_step} | "
            f"train_loss={train_loss_sum / max(train_samples, 1):.5f} | "
            f"CER={validation['cer']:.4%} | "
            f"WER={validation['wer']:.4%} | "
            f"exact={validation['exact_match_rate']:.2%} | "
            f"first-char={validation['first_character_accuracy']:.2%}"
            + (" | BEST" if improved else "")
        )

    if best_state is None:
        raise RuntimeError(f"{name}: no best checkpoint was saved.")

    model.load_state_dict(best_state)
    best_metrics = evaluate(
        model, validation_loader, criterion, device, include_predictions=True
    )
    prediction_rows = best_metrics.pop("predictions")

    output_dir = OUTPUT_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    if prediction_rows:
        with (output_dir / "validation_predictions.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(prediction_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(prediction_rows)

    result = {
        "variant": name,
        "seed": SEED,
        "best_epoch": best_epoch,
        "steps_completed": global_step,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "best_validation": best_metrics,
        "history": history,
    }
    save_json(output_dir / "results.json", result)
    return result


def main() -> None:
    global OUTPUT_DIR, CHECKPOINT_DIR

    parser = argparse.ArgumentParser(
        description="Paired OCR A/B: V3.3.2 baseline vs V3.3.3 targeted data."
    )
    parser.add_argument("--base-dataset", type=Path, default=BASE_DATASET_DIR)
    parser.add_argument("--targeted-dataset", type=Path, default=TARGETED_DATASET_DIR)
    parser.add_argument(
        "--validation-dataset", type=Path, default=VALIDATION_DATASET_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    CHECKPOINT_DIR = args.checkpoint_dir

    for directory in (
        args.base_dataset, args.targeted_dataset, args.validation_dataset
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {directory}")

    required_files = [
        args.base_dataset / "train.jsonl",
        args.targeted_dataset / "train.jsonl",
        args.validation_dataset / "validation.jsonl",
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required labels file not found: {path}")

    base_train = OCRDataset(
        args.base_dataset / "train.jsonl",
        args.base_dataset,
        image_height=IMAGE_HEIGHT,
    )
    targeted_train = OCRDataset(
        args.targeted_dataset / "train.jsonl",
        args.targeted_dataset,
        image_height=IMAGE_HEIGHT,
    )
    validation = OCRDataset(
        args.validation_dataset / "validation.jsonl",
        args.validation_dataset,
        image_height=IMAGE_HEIGHT,
    )

    if min(len(base_train), len(targeted_train), len(validation)) == 0:
        raise RuntimeError("At least one dataset is empty.")

    print("Preflight: checking image files and labels...")
    preflight_images(base_train, "V3.3.2 train")
    preflight_images(targeted_train, "V3.3.3 train")
    preflight_images(validation, "Frozen V3.3.2 validation")

    # The targeted arm traverses the full V3.3.3 dataset once per epoch.
    # The baseline arm samples the same number of examples with replacement.
    examples_per_epoch = len(targeted_train)
    baseline_schedule = build_epoch_batches(
        dataset_size=len(base_train),
        examples_per_epoch=examples_per_epoch,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        seed=SEED,
        sample_with_replacement=True,
    )
    targeted_schedule = build_epoch_batches(
        dataset_size=len(targeted_train),
        examples_per_epoch=examples_per_epoch,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        seed=SEED + 100_000,
        sample_with_replacement=False,
    )

    set_seed(SEED)
    initial_model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in initial_model.state_dict().items()
    }
    del initial_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_loader = DataLoader(
        validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    steps_per_epoch = len(targeted_schedule[0])
    print("\n" + "=" * 72)
    print("NURSERY OCR - TARGETED DATASET PAIRED A/B")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES} ({len(CHARACTERS)} characters + CTC blank)")
    print(f"V3.3.2 train samples: {len(base_train):,}")
    print(f"V3.3.3 train samples: {len(targeted_train):,}")
    print(f"Frozen V3.3.2 validation samples: {len(validation):,}")
    print(f"Examples per epoch and arm: {examples_per_epoch:,}")
    print(f"Optimizer steps per epoch: {steps_per_epoch:,}")
    print(f"Total optimizer steps per arm: {steps_per_epoch * EPOCHS:,}")
    print(f"Batch size: {BATCH_SIZE} | epochs: {EPOCHS} | seed: {SEED}")
    print(f"Learning rate: {LEARNING_RATE}")
    print("Same initial model weights; same validation set.")
    print("V3.3.2 baseline uses replacement sampling to match update budget.")
    print("V3.3.3 targeted arm sees every training sample once per epoch.")
    print("Test split is not loaded.")
    print("=" * 72 + "\n")

    baseline = train_arm(
        "baseline_v3_3_2",
        base_train,
        baseline_schedule,
        initial_state,
        validation_loader,
        device,
    )
    targeted = train_arm(
        "targeted_v3_3_3",
        targeted_train,
        targeted_schedule,
        initial_state,
        validation_loader,
        device,
    )

    base_metrics = baseline["best_validation"]
    target_metrics = targeted["best_validation"]
    comparison = {
        "experiment": "targeted_dataset_paired_ab",
        "seed": SEED,
        "configuration": {
            "model": "CRNNLayerNorm",
            "num_classes": NUM_CLASSES,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "gradient_clip_norm": GRADIENT_CLIP_NORM,
            "examples_per_epoch_per_arm": examples_per_epoch,
            "steps_per_epoch": steps_per_epoch,
            "base_train_samples": len(base_train),
            "targeted_train_samples": len(targeted_train),
            "validation_samples": len(validation),
            "validation_dataset": "v3_3_2 frozen rendering",
            "initialization": "same seed-controlled random initialization",
            "baseline_sampling": "with replacement",
            "targeted_sampling": "full dataset once per epoch, no replacement",
        },
        "baseline": base_metrics,
        "targeted_v3_3_3": target_metrics,
        "delta_targeted_minus_baseline": {
            metric: target_metrics[metric] - base_metrics[metric]
            for metric in (
                "cer",
                "wer",
                "exact_match_rate",
                "first_character_accuracy",
            )
        },
        "note": (
            "Single-seed experiment. The optimizer update budget is matched. "
            "The baseline uses replacement sampling to match the larger "
            "V3.3.3 dataset size; therefore this compares the practical effect "
            "of the targeted expanded dataset under equal update budget, not "
            "a perfectly isolated font/rendering-only effect. Repeat with "
            "additional seeds before drawing a general conclusion."
        ),
    }
    save_json(OUTPUT_DIR / "comparison.json", comparison)

    print("\nFINAL COMPARISON")
    for label, metrics in (
        ("V3.3.2 baseline", base_metrics),
        ("V3.3.3 targeted", target_metrics),
    ):
        initial_ue = metrics["by_initial_character"].get("Ü", {})
        print(
            f"{label:18s} | CER={metrics['cer']:.4%} | "
            f"WER={metrics['wer']:.4%} | "
            f"exact={metrics['exact_match_rate']:.2%} | "
            f"first-char={metrics['first_character_accuracy']:.2%} | "
            f"initial Ü={initial_ue.get('correct_first_char', 'see CSV')}"
        )
        if initial_ue:
            print(
                f"  Ü: n={initial_ue['samples']} | "
                f"first-char accuracy={initial_ue['first_character_accuracy']:.2%} | "
                f"CER={initial_ue['cer']:.4%}"
            )

    print(f"\nResults written to: {OUTPUT_DIR}")
    print(f"Checkpoints written to: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
