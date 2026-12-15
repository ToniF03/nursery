from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------
SEED = 456
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 0.0005
GRADIENT_CLIP_NORM = 5.0
MIN_CER_IMPROVEMENT = 0.0001
MAX_LEFT_SHIFT_PX = 8
LOG_EVERY_BATCHES = 100
NUM_WORKERS = 0

DATASET_VERSION = "v3_3_2"
ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

EXPERIMENT = "random_left_shift_ab"
OUTPUT_ROOT = ROOT_DIR / f"ml/ocr/results/v3_3_2/{EXPERIMENT}"
CHECKPOINT_ROOT = ROOT_DIR / f"ml/ocr/checkpoints/v3_3_2/{EXPERIMENT}"

VARIANTS = ("baseline", "random_left_shift")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def edit_distance(a: Any, b: Any) -> int:
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        current = [i]
        for j, token_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (token_a != token_b),
            ))
        previous = current
    return previous[-1]


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def get_metadata_ids(dataset: OCRDataset, field: str) -> set[str]:
    values = set()
    for index, sample in enumerate(dataset.samples):
        value = sample.get(field)
        if value is None or value == "":
            raise ValueError(
                f"Missing '{field}' in dataset sample {index}; "
                "cannot verify train/validation separation."
            )
        values.add(str(value))
    return values


def validate_splits(train_dataset: OCRDataset,
                    validation_dataset: OCRDataset) -> None:
    for field in ("group_id", "template_family_id"):
        overlap = (
            get_metadata_ids(train_dataset, field)
            & get_metadata_ids(validation_dataset, field)
        )
        if overlap:
            raise RuntimeError(
                f"{field} leakage detected: {len(overlap)} overlapping IDs; "
                f"examples={sorted(overlap)[:5]}"
            )


def make_shared_epoch_batches(
    sample_count: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> list[list[list[int]]]:
    schedules = []
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(sample_count, generator=generator).tolist()
        schedules.append([
            order[start:start + batch_size]
            for start in range(0, sample_count, batch_size)
        ])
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


def apply_random_left_shift(
    images: torch.Tensor,
    widths: torch.Tensor,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """
    Shift each valid image independently by 0..MAX_LEFT_SHIFT_PX pixels.

    Images are white (1.0) outside the valid image region. The existing
    GUARD_PADDING_PIXELS=8 in collate_ocr_batch provides enough room for
    the maximum shift. Returned widths include the shift so CTC/LSTM
    sequence lengths include the translated content.
    """
    batch_size, channels, height, padded_width = images.shape
    shifts = torch.randint(
        low=0,
        high=MAX_LEFT_SHIFT_PX + 1,
        size=(batch_size,),
        generator=generator,
        device="cpu",
    ).tolist()

    shifted = torch.ones_like(images)
    shifted_widths = widths.clone()

    for index, shift in enumerate(shifts):
        original_width = int(widths[index].item())
        new_end = shift + original_width
        if new_end > padded_width:
            raise RuntimeError(
                "Insufficient right guard padding: "
                f"sample {index}, width={original_width}, shift={shift}, "
                f"padded_width={padded_width}. "
                "Increase GUARD_PADDING_PIXELS in data_loader.py."
            )
        shifted[index, :, :, shift:new_end] = (
            images[index, :, :, :original_width].clone()
        )
        shifted_widths[index] = original_width + shift

    return shifted, shifted_widths, shifts


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: OCRCTCLoss,
    device: torch.device,
    dataset: OCRDataset,
    export_predictions: bool = False,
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

    per_template = defaultdict(lambda: {
        "samples": 0,
        "char_errors": 0,
        "reference_characters": 0,
        "word_errors": 0,
        "reference_words": 0,
        "exact_matches": 0,
        "initial_ue_samples": 0,
        "initial_ue_correct": 0,
        "first_character_correct": 0,
    })
    prediction_rows = []

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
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

            for batch_item, sequence_length in enumerate(input_lengths.tolist()):
                blank_steps += int(
                    (argmax[:sequence_length, batch_item] == 0).sum().item()
                )
                total_steps += int(sequence_length)

            for local_index, (reference, prediction) in enumerate(
                zip(batch["texts"], predictions)
            ):
                dataset_index = batch_index * BATCH_SIZE + local_index
                metadata = dataset.samples[dataset_index]
                template = str(metadata.get("template_family_id", "unknown"))

                char_errors = edit_distance(reference, prediction)
                reference_words = reference.split()
                prediction_words = prediction.split()
                word_errors = edit_distance(reference_words, prediction_words)
                exact = reference == prediction

                reference_first = first_non_whitespace(reference)
                prediction_first = first_non_whitespace(prediction)
                first_correct = reference_first == prediction_first
                is_initial_ue = reference_first == "Ü"

                total_char_errors += char_errors
                total_reference_chars += len(reference)
                total_word_errors += word_errors
                total_reference_words += len(reference_words)
                exact_matches += int(exact)

                item = per_template[template]
                item["samples"] += 1
                item["char_errors"] += char_errors
                item["reference_characters"] += len(reference)
                item["word_errors"] += word_errors
                item["reference_words"] += len(reference_words)
                item["exact_matches"] += int(exact)
                item["first_character_correct"] += int(first_correct)
                item["initial_ue_samples"] += int(is_initial_ue)
                item["initial_ue_correct"] += int(
                    is_initial_ue and prediction_first == "Ü"
                )

                if export_predictions:
                    prediction_rows.append({
                        "dataset_index": dataset_index,
                        "template_family_id": template,
                        "font": metadata.get("font", ""),
                        "font_size": metadata.get("font_size", ""),
                        "reference": reference,
                        "prediction": prediction,
                        "character_errors": char_errors,
                        "reference_characters": len(reference),
                        "cer": char_errors / max(len(reference), 1),
                        "word_errors": word_errors,
                        "reference_words": len(reference_words),
                        "wer": word_errors / max(len(reference_words), 1),
                        "exact_match": exact,
                        "reference_first_char": reference_first,
                        "prediction_first_char": prediction_first,
                        "first_character_correct": first_correct,
                    })

    if total_samples == 0 or total_reference_chars == 0:
        raise RuntimeError("Evaluation produced no samples or no reference characters.")

    formatted_templates = {}
    for template, values in sorted(per_template.items()):
        formatted_templates[template] = {
            "samples": values["samples"],
            "cer": values["char_errors"] / max(values["reference_characters"], 1),
            "wer": values["word_errors"] / max(values["reference_words"], 1),
            "exact_match_rate": values["exact_matches"] / max(values["samples"], 1),
            "first_character_accuracy": (
                values["first_character_correct"] / max(values["samples"], 1)
            ),
            "initial_ue_samples": values["initial_ue_samples"],
            "initial_ue_correct": values["initial_ue_correct"],
            "initial_ue_accuracy": (
                values["initial_ue_correct"] / values["initial_ue_samples"]
                if values["initial_ue_samples"] else None
            ),
        }

    result = {
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "cer": total_char_errors / total_reference_chars,
        "wer": total_word_errors / max(total_reference_words, 1),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / total_samples,
        "first_character_accuracy": sum(
            values["first_character_correct"] for values in per_template.values()
        ) / total_samples,
        "blank_ratio": blank_steps / max(total_steps, 1),
        "character_errors": total_char_errors,
        "reference_characters": total_reference_chars,
        "word_errors": total_word_errors,
        "reference_words": total_reference_words,
        "per_template": formatted_templates,
    }
    if export_predictions:
        result["predictions"] = prediction_rows
    return result


def train_variant(
    name: str,
    initial_state: dict[str, torch.Tensor],
    train_dataset: OCRDataset,
    train_eval_loader: DataLoader,
    validation_loader: DataLoader,
    shared_epoch_batches: list[list[list[int]]],
    device: torch.device,
    seed: int,
) -> dict:
    checkpoint_dir = CHECKPOINT_ROOT / f"seed_{seed}" / name
    result_dir = OUTPUT_ROOT / f"seed_{seed}" / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(initial_state, strict=True)

    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Same dropout RNG stream for both variants. Shift randomness uses its
    # own CPU Generator and therefore does not consume the global RNG.
    set_seed(seed)

    shift_generator = torch.Generator(device="cpu")
    shift_generator.manual_seed(seed + 900_001)

    best_cer = float("inf")
    best_epoch = 0
    best_state = None
    best_validation_metrics = None
    clipped_steps = 0
    total_steps = 0
    history = []

    initial_validation = evaluate(
        model, validation_loader, criterion, device, validation_loader.dataset
    )
    print(
        f"\n[{name}] Initial validation: "
        f"CER={initial_validation['cer']:.4%} | "
        f"WER={initial_validation['wer']:.4%} | "
        f"exact={initial_validation['exact_match_rate']:.2%}"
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
        epoch_shift_counts = defaultdict(int)

        for batch_index, batch in enumerate(train_loader):
            total_steps += 1
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            if name == "random_left_shift":
                images, widths, shifts = apply_random_left_shift(
                    images, widths, generator=shift_generator
                )
                for shift in shifts:
                    epoch_shift_counts[str(shift)] += 1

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
                    model.parameters(), max_norm=GRADIENT_CLIP_NORM
                ).item()
            )
            clipped_steps += int(gradient_norm > GRADIENT_CLIP_NORM)
            optimizer.step()

            batch_samples = len(batch["texts"])
            epoch_loss_sum += float(loss.item()) * batch_samples
            epoch_samples += batch_samples

            if (batch_index + 1) % LOG_EVERY_BATCHES == 0:
                print(
                    f"[{name}] Epoch {epoch_index}/{EPOCHS} "
                    f"batch {batch_index + 1}/{len(train_loader)} "
                    f"loss={loss.item():.4f}"
                )

        validation_metrics = evaluate(
            model, validation_loader, criterion, device, validation_loader.dataset
        )
        epoch_train_loss = epoch_loss_sum / max(epoch_samples, 1)
        improved = validation_metrics["cer"] < (
            best_cer - MIN_CER_IMPROVEMENT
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
                    "model_state_dict": best_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_metrics": validation_metrics,
                    "characters": CHARACTERS,
                    "num_classes": NUM_CLASSES,
                    "seed": seed,
                    "dataset_version": DATASET_VERSION,
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "train_samples": len(train_dataset),
                    "validation_samples": len(validation_loader.dataset),
                    "augmentation": {
                        "type": "random_white_left_translation"
                        if name == "random_left_shift" else "none",
                        "max_shift_px": MAX_LEFT_SHIFT_PX if name == "random_left_shift" else 0,
                    },
                },
                checkpoint_dir / "best_model.pt",
            )

        history_entry = {
            "epoch": epoch_index,
            "steps_completed": total_steps,
            "train_loss": epoch_train_loss,
            "validation": validation_metrics,
            "best_validation_cer": best_cer,
            "best_epoch": best_epoch,
            "improved": improved,
            "shift_counts": dict(epoch_shift_counts),
        }
        history.append(history_entry)
        save_json(result_dir / "training_history.json", {"history": history})

        print(
            f"\n[{name}] Epoch {epoch_index}/{EPOCHS} | "
            f"steps={total_steps} | train loss={epoch_train_loss:.4f} | "
            f"val CER={validation_metrics['cer']:.4%} | "
            f"val WER={validation_metrics['wer']:.4%} | "
            f"exact={validation_metrics['exact_match_rate']:.2%} | "
            f"first-char={validation_metrics['first_character_accuracy']:.2%}"
            + (" | BEST" if improved else "")
        )

    if best_state is None or best_validation_metrics is None:
        raise RuntimeError(f"{name}: no best checkpoint was produced.")

    model.load_state_dict(best_state)
    best_train_metrics = evaluate(
        model, train_eval_loader, criterion, device, train_dataset
    )
    best_validation_metrics = evaluate(
        model,
        validation_loader,
        criterion,
        device,
        validation_loader.dataset,
        export_predictions=True,
    )

    # Save the selected best checkpoint's validation predictions separately.
    prediction_rows = best_validation_metrics.pop("predictions")
    prediction_path = result_dir / "validation_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_rows)

    results = {
        "experiment": EXPERIMENT,
        "variant": name,
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_completed": total_steps,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "clipped_steps": clipped_steps,
        "clipping_ratio": clipped_steps / max(total_steps, 1),
        "best_epoch": best_epoch,
        "best_train": best_train_metrics,
        "best_validation": best_validation_metrics,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_loader.dataset),
        "best_checkpoint": str(checkpoint_dir / "best_model.pt"),
        "validation_predictions": str(prediction_path),
        "history": history,
    }
    save_json(result_dir / "results.json", results)

    print(
        f"\n[{name}] BEST epoch={best_epoch} | "
        f"train CER={best_train_metrics['cer']:.4%} | "
        f"val CER={best_validation_metrics['cer']:.4%} | "
        f"val WER={best_validation_metrics['wer']:.4%} | "
        f"exact={best_validation_metrics['exact_match_rate']:.2%}"
    )
    return results


def main() -> None:
    for path in (DATASET_DIR, TRAIN_LABELS, VALIDATION_LABELS):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    set_seed(SEED)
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
        len(train_dataset), EPOCHS, BATCH_SIZE, SEED
    )

    batches_per_epoch = len(shared_epoch_batches[0])
    steps_per_model = batches_per_epoch * EPOCHS

    print("=" * 78)
    print("NURSERY OCR - RANDOM LEFT-SHIFT AUGMENTATION A/B EXPERIMENT")
    print("=" * 78)
    print(f"Device: {device}")
    print(f"Dataset: {DATASET_VERSION}")
    print(f"Train / validation: {len(train_dataset):,} / {len(validation_dataset):,}")
    print(f"Batch size: {BATCH_SIZE} | LR: {LEARNING_RATE} | Epochs: {EPOCHS}")
    print(f"Batches per epoch: {batches_per_epoch:,} | steps per model: {steps_per_model:,}")
    print(f"Seed: {SEED} | Max random left shift: {MAX_LEFT_SHIFT_PX}px")
    print("Variants: baseline vs random_left_shift")
    print("Both variants share identical initial weights and batch schedules.")
    print("The validation images are never shifted.")
    print("The test split is not loaded or used.")
    print("Train/validation group and template-family leakage: none detected.")

    # Construct one initial LayerNorm model. Both variants receive an exact
    # clone of these weights. LayerNorm parameters are included in this state.
    set_seed(SEED)
    initial_model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    if initial_model.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("Model classifier does not match the active charset.")
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in initial_model.state_dict().items()
    }
    del initial_model

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    results = {}
    for variant in VARIANTS:
        print("\n" + "#" * 78)
        print(f"STARTING VARIANT: {variant}")
        print("#" * 78)
        results[variant] = train_variant(
            name=variant,
            initial_state=initial_state,
            train_dataset=train_dataset,
            train_eval_loader=train_eval_loader,
            validation_loader=validation_loader,
            shared_epoch_batches=shared_epoch_batches,
            device=device,
            seed=SEED,
        )

    baseline = results["baseline"]["best_validation"]
    augmented = results["random_left_shift"]["best_validation"]

    comparison = {
        "experiment": EXPERIMENT,
        "seed": SEED,
        "configuration": {
            "dataset_version": DATASET_VERSION,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "steps_per_model": steps_per_model,
            "max_left_shift_px": MAX_LEFT_SHIFT_PX,
            "model": "CRNNLayerNorm",
            "selection_metric": "validation CER",
        },
        "baseline": baseline,
        "random_left_shift": augmented,
        "deltas_augmented_minus_baseline": {
            "cer": augmented["cer"] - baseline["cer"],
            "wer": augmented["wer"] - baseline["wer"],
            "exact_match_rate": (
                augmented["exact_match_rate"] - baseline["exact_match_rate"]
            ),
            "first_character_accuracy": (
                augmented["first_character_accuracy"]
                - baseline["first_character_accuracy"]
            ),
        },
        "nursing_20": {
            "baseline": baseline["per_template"].get("nursing_20"),
            "random_left_shift": augmented["per_template"].get("nursing_20"),
        },
        "note": (
            "Single-seed controlled experiment. Positive or negative results "
            "are preliminary and should be repeated across additional seeds "
            "before drawing a general conclusion. Validation is used for "
            "checkpoint selection; the test split is intentionally untouched."
        ),
    }
    save_json(OUTPUT_ROOT / "comparison.json", comparison)

    print("\n" + "=" * 78)
    print("FINAL A/B COMPARISON")
    print("=" * 78)
    for name, metrics in (
        ("baseline", baseline),
        ("random_left_shift", augmented),
    ):
        nursing = metrics["per_template"].get("nursing_20", {})
        print(
            f"{name:20s} | CER={metrics['cer']:.4%} | "
            f"WER={metrics['wer']:.4%} | "
            f"Exact={metrics['exact_match_rate']:.2%} | "
            f"First={metrics['first_character_accuracy']:.2%} | "
            f"nursing_20 CER={nursing.get('cer', float('nan')):.4%} | "
            f"initial Ü={nursing.get('initial_ue_correct', 0)}/"
            f"{nursing.get('initial_ue_samples', 0)}"
        )

    print("\nDeltas (random_left_shift - baseline):")
    for metric, delta in comparison["deltas_augmented_minus_baseline"].items():
        print(f"  {metric}: {delta:+.6f}")
    print(f"\nComparison: {OUTPUT_ROOT / 'comparison.json'}")


if __name__ == "__main__":
    main()
