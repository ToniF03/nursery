from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# Experiment C:
# Original V3.3.2 rendered training data + ONLY the newly generated
# targeted V3.3.3 rendered fragments. Original V3.3.2 images are not rerendered.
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
TARGETED_RENDERED_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_3/rendered"
BASE_SOURCE_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/splits"
TARGETED_SOURCE_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_3/source_splits"
VALIDATION_DATASET_DIR = BASE_DATASET_DIR
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_3/targeted_dataset_isolation_c"
CHECKPOINT_DIR = ROOT_DIR / "ml/ocr/checkpoints/v3_3_3/targeted_dataset_isolation_c"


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


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def preflight_images(dataset: Dataset, name: str) -> None:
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


def train_arm(
    name: str,
    dataset: Dataset,
    schedule: list[list[list[int]]],
    initial_state: dict[str, torch.Tensor],
    validation_loader: DataLoader,
    device: torch.device,
) -> dict:
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(initial_state, strict=True)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Reproduce the same dropout RNG stream at the start of this arm.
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

        validation = evaluate(model, validation_loader, criterion, device)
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
                "training_dataset": (
                    "v3_3_2_original_rendered_plus_v3_3_3_targeted_only"
                ),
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
        description=(
            "Experiment C: original V3.3.2 rendered train data plus only "
            "the new targeted V3.3.3 rendered fragments."
        )
    )
    parser.add_argument("--base-dataset", type=Path, default=BASE_DATASET_DIR)
    parser.add_argument(
        "--targeted-rendered", type=Path, default=TARGETED_RENDERED_DIR
    )
    parser.add_argument(
        "--targeted-source", type=Path, default=TARGETED_SOURCE_DIR
    )
    parser.add_argument(
        "--validation-dataset", type=Path, default=VALIDATION_DATASET_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--expected-targeted-fragments",
        type=int,
        default=1208,
        help="Expected number of rendered targeted line fragments.",
    )
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    CHECKPOINT_DIR = args.checkpoint_dir

    for directory in (
        args.base_dataset,
        args.targeted_rendered,
        args.targeted_source,
        args.validation_dataset,
        BASE_SOURCE_DIR,
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {directory}")

    base_train_path = args.base_dataset / "train.jsonl"
    targeted_train_path = args.targeted_rendered / "train.jsonl"
    generated_source_path = args.targeted_source / "train.jsonl"
    base_source_path = BASE_SOURCE_DIR / "train.jsonl"
    validation_path = args.validation_dataset / "validation.jsonl"

    for path in (
        base_train_path,
        targeted_train_path,
        generated_source_path,
        base_source_path,
        validation_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required labels file not found: {path}")

    # Identify generated rows by comparing source-level IDs. This includes
    # every newly generated example (including controls), without relying on
    # optional metadata such as target_character.
    base_source_ids = {
        row["sample_id"] for row in read_jsonl(base_source_path)
    }
    targeted_source_rows = read_jsonl(generated_source_path)
    generated_source_rows = [
        row for row in targeted_source_rows
        if row["sample_id"] not in base_source_ids
    ]
    generated_source_ids = {
        row["sample_id"] for row in generated_source_rows
    }
    if not generated_source_ids:
        raise RuntimeError(
            "No generated source rows with target_character were found. "
            "Refusing to silently train on the full rerendered V3.3.3 set."
        )

    targeted_rendered_rows = read_jsonl(targeted_train_path)
    targeted_indices = [
        index
        for index, row in enumerate(targeted_rendered_rows)
        if row.get("source_sample_id") in generated_source_ids
    ]
    rendered_targeted_source_ids = {
        targeted_rendered_rows[index].get("source_sample_id")
        for index in targeted_indices
    }
    missing_source_ids = generated_source_ids - rendered_targeted_source_ids

    if missing_source_ids:
        raise RuntimeError(
            f"{len(missing_source_ids)} generated source samples have no "
            "rendered line fragment."
        )
    if len(targeted_indices) != args.expected_targeted_fragments:
        raise RuntimeError(
            "Unexpected targeted fragment count: "
            f"found {len(targeted_indices):,}, expected "
            f"{args.expected_targeted_fragments:,}. "
            "Check the V3.3.3 generation/render manifest before training."
        )

    base_train = OCRDataset(
        base_train_path, args.base_dataset, image_height=IMAGE_HEIGHT
    )
    targeted_all = OCRDataset(
        targeted_train_path, args.targeted_rendered, image_height=IMAGE_HEIGHT
    )
    targeted_only = Subset(targeted_all, targeted_indices)
    combined_train = ConcatDataset([base_train, targeted_only])
    validation = OCRDataset(
        validation_path, args.validation_dataset, image_height=IMAGE_HEIGHT
    )

    if len(base_train) == 0 or len(targeted_only) == 0 or len(validation) == 0:
        raise RuntimeError("At least one required dataset component is empty.")

    # Confirm that the base dataset and selected targeted subset are disjoint
    # at source-sample level.
    base_rows = read_jsonl(base_train_path)
    base_source_ids = {
        row.get("source_sample_id") for row in base_rows
        if row.get("source_sample_id") is not None
    }
    overlap = base_source_ids & generated_source_ids
    if overlap:
        raise RuntimeError(
            f"Found {len(overlap)} source IDs shared by base and generated data."
        )

    print("Preflight: checking original and targeted images...")
    preflight_images(base_train, "Original V3.3.2 train")
    preflight_images(targeted_only, "New targeted fragments only")
    preflight_images(validation, "Frozen V3.3.2 validation")

    # C traverses all combined samples once per epoch. The baseline uses
    # replacement sampling to match exactly the same example/update budget.
    examples_per_epoch = len(combined_train)
    baseline_schedule = build_epoch_batches(
        dataset_size=len(base_train),
        examples_per_epoch=examples_per_epoch,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        seed=SEED,
        sample_with_replacement=True,
    )
    combined_schedule = build_epoch_batches(
        dataset_size=len(combined_train),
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

    steps_per_epoch = len(combined_schedule[0])
    print("\n" + "=" * 76)
    print("NURSERY OCR - EXPERIMENT C: ISOLATED TARGETED DATA")
    print("=" * 76)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES} ({len(CHARACTERS)} characters + CTC blank)")
    print(f"Original V3.3.2 train samples: {len(base_train):,}")
    print(f"New targeted source samples: {len(generated_source_ids):,}")
    print(f"New targeted rendered fragments: {len(targeted_only):,}")
    print(f"Combined C training samples: {len(combined_train):,}")
    print(f"Frozen V3.3.2 validation samples: {len(validation):,}")
    print(f"Examples per epoch and arm: {examples_per_epoch:,}")
    print(f"Optimizer steps per epoch: {steps_per_epoch:,}")
    print(f"Total optimizer steps per arm: {steps_per_epoch * EPOCHS:,}")
    print(f"Batch size: {BATCH_SIZE} | epochs: {EPOCHS} | seed: {SEED}")
    print(f"Learning rate: {LEARNING_RATE}")
    print("Same initial model weights; same frozen validation set.")
    print("Baseline: original V3.3.2 sampled with replacement.")
    print("Experiment C: original V3.3.2 + targeted fragments, no replacement.")
    print("Original V3.3.2 rendered images are used unchanged.")
    print("The full rerendered V3.3.3 base portion is NOT used.")
    print("Test split is not loaded.")
    print("=" * 76 + "\n")

    baseline = train_arm(
        "baseline_v3_3_2",
        base_train,
        baseline_schedule,
        initial_state,
        validation_loader,
        device,
    )
    experiment_c = train_arm(
        "experiment_c_original_plus_targeted",
        combined_train,
        combined_schedule,
        initial_state,
        validation_loader,
        device,
    )

    base_metrics = baseline["best_validation"]
    c_metrics = experiment_c["best_validation"]
    comparison = {
        "experiment": "targeted_dataset_isolation_c",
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
            "generated_source_samples": len(generated_source_ids),
            "targeted_rendered_fragments": len(targeted_only),
            "combined_train_samples": len(combined_train),
            "validation_samples": len(validation),
            "validation_dataset": "v3_3_2 frozen rendering",
            "initialization": "same seed-controlled random initialization",
            "baseline_sampling": "with replacement",
            "experiment_c_sampling": "combined dataset once per epoch, no replacement",
            "targeted_selection": (
                "rendered rows whose source_sample_id belongs to V3.3.3 "
                "source IDs absent from the original V3.3.2 train split"
            ),
        },
        "baseline": base_metrics,
        "experiment_c": c_metrics,
        "delta_c_minus_baseline": {
            metric: c_metrics[metric] - base_metrics[metric]
            for metric in (
                "cer",
                "wer",
                "exact_match_rate",
                "first_character_accuracy",
            )
        },
        "note": (
            "Single-seed isolation experiment. C retains original V3.3.2 "
            "rendered training samples and appends only the newly generated "
            "targeted V3.3.3 fragments. This isolates the addition of targeted "
            "data from the rerendering of the original V3.3.2 samples. "
            "Repeat with additional seeds before drawing a general conclusion."
        ),
    }
    save_json(OUTPUT_DIR / "comparison.json", comparison)

    print("\nFINAL COMPARISON")
    for label, metrics in (
        ("V3.3.2 baseline", base_metrics),
        ("Experiment C", c_metrics),
    ):
        initial_ue = metrics["by_initial_character"].get("Ü", {})
        print(
            f"{label:18s} | CER={metrics['cer']:.4%} | "
            f"WER={metrics['wer']:.4%} | "
            f"exact={metrics['exact_match_rate']:.2%} | "
            f"first-char={metrics['first_character_accuracy']:.2%}"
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
