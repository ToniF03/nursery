from __future__ import annotations

import copy
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

SEED = 42

BATCH_SIZE = 8
LEARNING_RATE = 0.0005
MAX_STEPS = 3000
EVALUATION_INTERVAL = 25
EARLY_STOPPING_PATIENCE = None  # evaluation rounds without improvement
MIN_CER_IMPROVEMENT = 0.0001
GRADIENT_CLIP_NORM = 5.0

DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
SELECTION_PATH = Path(
    "ml/ocr/results/v3_3_2/generalization_32/selection.json"
)

CHECKPOINT_DIR = Path(
    "ml/ocr/checkpoints/v3_3_2/generalization_32"
)
OUTPUT_DIR = Path(
    "ml/ocr/results/v3_3_2/generalization_32"
)

IMAGE_HEIGHT = 64
DATASET_VERSION = "v3_3_2"


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility is preferred over maximum throughput here.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Metrics
# ============================================================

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


def calculate_blank_ratio(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
) -> float:
    predicted_classes = log_probs.argmax(dim=2)
    blank_steps = 0
    total_steps = 0

    for batch_index, length in enumerate(input_lengths.tolist()):
        sequence = predicted_classes[:length, batch_index]
        blank_steps += int((sequence == 0).sum().item())
        total_steps += int(length)

    return blank_steps / total_steps if total_steps else 0.0


def evaluate(
    model: CRNN,
    loader: DataLoader,
    criterion: OCRCTCLoss,
    device: torch.device,
    ordered_indices: list[int],
    category_by_index: dict[int, str],
) -> dict[str, Any]:
    model.eval()

    total_loss = 0.0
    total_samples = 0
    total_errors = 0
    total_characters = 0
    exact_matches = 0
    total_blank_steps = 0
    total_steps = 0

    category_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"errors": 0, "characters": 0, "exact": 0, "samples": 0}
    )
    examples: list[dict[str, Any]] = []

    sample_cursor = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)

            loss = criterion(
                log_probs,
                targets,
                widths,
                target_lengths,
            )

            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            blank_ratio = calculate_blank_ratio(log_probs, input_lengths)

            batch_size = len(batch["texts"])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            predicted_classes = log_probs.argmax(dim=2)
            for batch_index, length in enumerate(input_lengths.tolist()):
                total_blank_steps += int(
                    (predicted_classes[:length, batch_index] == 0).sum().item()
                )
                total_steps += int(length)

            for target, prediction in zip(batch["texts"], predictions):
                errors = edit_distance(target, prediction)
                characters = len(target)
                is_exact = target == prediction

                total_errors += errors
                total_characters += characters
                exact_matches += int(is_exact)

                if sample_cursor >= len(ordered_indices):
                    raise RuntimeError("Evaluation returned more samples than selected.")

                dataset_index = ordered_indices[sample_cursor]
                category = category_by_index[dataset_index]
                sample_cursor += 1

                stats = category_stats[category]
                stats["errors"] += errors
                stats["characters"] += characters
                stats["exact"] += int(is_exact)
                stats["samples"] += 1

                examples.append(
                    {
                        "dataset_index": dataset_index,
                        "category": category,
                        "target": target,
                        "prediction": prediction,
                        "errors": errors,
                        "exact_match": is_exact,
                    }
                )

    if total_samples != len(ordered_indices):
        raise RuntimeError(
            f"Evaluation expected {len(ordered_indices)} samples, "
            f"but processed {total_samples}."
        )

    if total_characters == 0:
        raise RuntimeError("Evaluation set contains no target characters.")

    per_category = {}
    for category, stats in sorted(category_stats.items()):
        per_category[category] = {
            "samples": stats["samples"],
            "cer": stats["errors"] / max(stats["characters"], 1),
            "exact_matches": stats["exact"],
            "exact_match_rate": stats["exact"] / max(stats["samples"], 1),
        }

    return {
        "loss": total_loss / total_samples,
        "cer": total_errors / total_characters,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / total_samples,
        "blank_ratio": total_blank_steps / max(total_steps, 1),
        "samples": total_samples,
        "per_category": per_category,
        "examples": examples,
    }


# ============================================================
# Data preparation
# ============================================================

def load_selection() -> dict[str, Any]:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(
            f"Selection file not found: {SELECTION_PATH}\n"
            "Run prepare_generalization_experiment.py first."
        )

    with SELECTION_PATH.open("r", encoding="utf-8") as file:
        selection = json.load(file)

    if selection.get("dataset_version") != DATASET_VERSION:
        raise ValueError(
            f"Expected dataset version {DATASET_VERSION!r}, "
            f"got {selection.get('dataset_version')!r}."
        )

    train_samples = selection.get("train_samples", [])
    validation_samples = selection.get("validation_samples", [])

    if len(train_samples) != 32:
        raise ValueError(f"Expected 32 training samples, got {len(train_samples)}.")
    if len(validation_samples) != 64:
        raise ValueError(
            f"Expected 64 validation samples, got {len(validation_samples)}."
        )

    train_groups = {sample["group_id"] for sample in train_samples}
    validation_groups = {sample["group_id"] for sample in validation_samples}
    if train_groups & validation_groups:
        raise RuntimeError("Train/validation selection shares group IDs.")

    train_families = {
        sample["template_family_id"] for sample in train_samples
    }
    validation_families = {
        sample["template_family_id"] for sample in validation_samples
    }
    if train_families & validation_families:
        raise RuntimeError("Train/validation selection shares template families.")

    return selection


def make_selected_loader(
    dataset: OCRDataset,
    samples: list[dict[str, Any]],
    *,
    batch_size: int,
    shuffle: bool,
) -> tuple[DataLoader, list[int]]:
    indices = [int(sample["dataset_index"]) for sample in samples]

    if any(index < 0 or index >= len(dataset) for index in indices):
        raise IndexError("Selection contains an index outside its dataset.")

    # Verify that selection metadata still points to the expected source records.
    for sample in samples:
        index = int(sample["dataset_index"])
        source = dataset.samples[index]

        if source["image"] != sample["image"]:
            raise RuntimeError(
                f"Image mismatch at dataset index {index}: "
                f"{source['image']!r} != {sample['image']!r}"
            )
        if source["text"] != sample["text"]:
            raise RuntimeError(
                f"Text mismatch at dataset index {index}: "
                "selection.json and JSONL do not match."
            )

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_ocr_batch,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, indices


# ============================================================
# Training
# ============================================================

def train_step(
    model: CRNN,
    batch: dict[str, Any],
    criterion: OCRCTCLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, bool]:
    model.train()

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    optimizer.zero_grad(set_to_none=True)

    log_probs = model(images, widths)
    loss = criterion(log_probs, targets, widths, target_lengths)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite training loss: {loss.item()}")

    loss.backward()

    raw_gradient_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP_NORM,
    )
    raw_gradient_norm_value = float(raw_gradient_norm.item())
    was_clipped = raw_gradient_norm_value > GRADIENT_CLIP_NORM

    optimizer.step()

    return float(loss.item()), raw_gradient_norm_value, was_clipped


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    set_seed(SEED)

    print("=" * 76)
    print("NURSERY OCR - GENERALIZATION EXPERIMENT")
    print("=" * 76)

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")
    if not TRAIN_LABELS.is_file():
        raise FileNotFoundError(f"Training labels not found: {TRAIN_LABELS}")
    if not VALIDATION_LABELS.is_file():
        raise FileNotFoundError(f"Validation labels not found: {VALIDATION_LABELS}")

    selection = load_selection()

    train_dataset = OCRDataset(
        labels_path=TRAIN_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )
    validation_dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )

    train_loader, train_indices = make_selected_loader(
        train_dataset,
        selection["train_samples"],
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    train_eval_loader, train_eval_indices = make_selected_loader(
        train_dataset,
        selection["train_samples"],
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    validation_loader, validation_indices = make_selected_loader(
        validation_dataset,
        selection["validation_samples"],
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    train_category_by_index = {
        int(sample["dataset_index"]): sample["category"]
        for sample in selection["train_samples"]
    }
    validation_category_by_index = {
        int(sample["dataset_index"]): sample["category"]
        for sample in selection["validation_samples"]
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device:             {device}")
    print(f"Character count:    {len(CHARACTERS)}")
    print(f"Model classes:      {NUM_CLASSES}")
    print(f"Training samples:   {len(train_indices)}")
    print(f"Validation samples: {len(validation_indices)}")
    print(f"Batch size:         {BATCH_SIZE}")
    print(f"Learning rate:      {LEARNING_RATE}")
    print(f"Maximum steps:      {MAX_STEPS}")
    print(f"Evaluation interval:{EVALUATION_INTERVAL}")
    print(f"Gradient clip:      {GRADIENT_CLIP_NORM}")
    print(f"Seed:               {SEED}")

    # This reproduces the initialization used in the previous LR comparison:
    # seed 42, then instantiate CRNN with the active NUM_CLASSES.
    set_seed(SEED)
    model = CRNN(num_classes=NUM_CLASSES).to(device)

    if model.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("CRNN classifier does not match the active charset.")

    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = CHECKPOINT_DIR / "best_generalization.pt"
    final_checkpoint_path = CHECKPOINT_DIR / "final_generalization.pt"
    history_path = OUTPUT_DIR / "training_history.json"
    results_path = OUTPUT_DIR / "generalization_results.json"

    best_validation_cer = float("inf")
    best_step = 0
    best_state: dict[str, Any] | None = None
    evaluations_without_improvement = 0

    history: list[dict[str, Any]] = []
    train_iterator = iter(train_loader)

    clipped_steps = 0
    total_steps = 0
    step = 0

    print("\n--- Initial evaluation (untrained model) ---")
    initial_train_metrics = evaluate(
        model,
        train_eval_loader,
        criterion,
        device,
        train_eval_indices,
        train_category_by_index,
    )
    initial_validation_metrics = evaluate(
        model,
        validation_loader,
        criterion,
        device,
        validation_indices,
        validation_category_by_index,
    )
    print(
        f"Initial train CER: {initial_train_metrics['cer']:.2%} | "
        f"validation CER: {initial_validation_metrics['cer']:.2%} | "
        f"blank ratio: {initial_validation_metrics['blank_ratio']:.2%}"
    )

    print("\n--- Training ---")

    for step in range(1, MAX_STEPS + 1):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)

        train_loss, gradient_norm, was_clipped = train_step(
            model,
            batch,
            criterion,
            optimizer,
            device,
        )

        total_steps += 1
        clipped_steps += int(was_clipped)

        should_evaluate = (
            step == 1
            or step % EVALUATION_INTERVAL == 0
            or step == MAX_STEPS
        )

        if not should_evaluate:
            continue

        train_metrics = evaluate(
            model,
            train_eval_loader,
            criterion,
            device,
            train_eval_indices,
            train_category_by_index,
        )
        validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
            device,
            validation_indices,
            validation_category_by_index,
        )

        validation_cer = validation_metrics["cer"]
        improved = validation_cer < (
            best_validation_cer - MIN_CER_IMPROVEMENT
        )

        if improved:
            best_validation_cer = validation_cer
            best_step = step
            evaluations_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(
                {
                    "epoch": None,
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_metrics["loss"],
                    "validation_cer": validation_cer,
                    "train_cer": train_metrics["cer"],
                    "characters": CHARACTERS,
                    "num_classes": NUM_CLASSES,
                    "seed": SEED,
                    "dataset_version": DATASET_VERSION,
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE,
                    "train_indices": train_indices,
                    "validation_indices": validation_indices,
                    "selection_seed": selection.get("seed"),
                },
                best_checkpoint_path,
            )
        else:
            evaluations_without_improvement += 1

        entry = {
            "step": step,
            "train_step_loss": train_loss,
            "gradient_norm_before_clipping": gradient_norm,
            "was_clipped": was_clipped,
            "train": {
                key: value
                for key, value in train_metrics.items()
                if key != "examples"
            },
            "validation": {
                key: value
                for key, value in validation_metrics.items()
                if key != "examples"
            },
            "best_validation_cer": best_validation_cer,
            "best_step": best_step,
        }
        history.append(entry)

        save_json(history_path, {"history": history})

        print(
            f"Step {step:4d}/{MAX_STEPS} | "
            f"Train CER: {train_metrics['cer']:.2%} | "
            f"Val CER: {validation_cer:.2%} | "
            f"Val exact: {validation_metrics['exact_matches']}/64 | "
            f"Blank: {validation_metrics['blank_ratio']:.2%} | "
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Val loss: {validation_metrics['loss']:.4f}"
        )

        if improved:
            print(f"  New best validation CER: {best_validation_cer:.2%}")
        else:
            print(
                "  No validation improvement "
                f"({evaluations_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE})"
            )

        if EARLY_STOPPING_PATIENCE is not None and evaluations_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping: validation CER has stopped improving.")
            break

    if best_state is None:
        raise RuntimeError("No best model checkpoint was produced.")

    # Save the final state separately; keep the best checkpoint untouched.
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "dataset_version": DATASET_VERSION,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "train_indices": train_indices,
            "validation_indices": validation_indices,
        },
        final_checkpoint_path,
    )

    # Re-evaluate the best validation checkpoint and export per-sample outputs.
    model.load_state_dict(best_state)
    best_train_metrics = evaluate(
        model,
        train_eval_loader,
        criterion,
        device,
        train_eval_indices,
        train_category_by_index,
    )
    best_validation_metrics = evaluate(
        model,
        validation_loader,
        criterion,
        device,
        validation_indices,
        validation_category_by_index,
    )

    clipping_ratio = clipped_steps / max(total_steps, 1)

    results = {
        "experiment": "generalization_32_extended",
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_steps": MAX_STEPS,
        "steps_completed": step,
        "evaluation_interval": EVALUATION_INTERVAL,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "clipped_steps": clipped_steps,
        "total_steps": total_steps,
        "clipping_ratio": clipping_ratio,
        "best_step": best_step,
        "best_validation_cer": best_validation_cer,
        "best_train": best_train_metrics,
        "best_validation": best_validation_metrics,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "best_checkpoint": str(best_checkpoint_path),
        "final_checkpoint": str(final_checkpoint_path),
        "history": history,
    }
    save_json(results_path, results)

    print("\n" + "=" * 76)
    print("GENERALIZATION EXPERIMENT COMPLETED")
    print("=" * 76)
    print(f"Best step:             {best_step}")
    print(f"Best training CER:     {best_train_metrics['cer']:.2%}")
    print(f"Best validation CER:   {best_validation_metrics['cer']:.2%}")
    print(
        f"Validation exact:     "
        f"{best_validation_metrics['exact_matches']}/64"
    )
    print(f"Validation blank:      {best_validation_metrics['blank_ratio']:.2%}")
    print(f"Gradient clipping:     {clipping_ratio:.2%}")
    print(f"Best checkpoint:       {best_checkpoint_path}")
    print(f"Final checkpoint:      {final_checkpoint_path}")
    print(f"Results:               {results_path}")

    print("\n--- Validation CER by category ---")
    for category, metrics in best_validation_metrics["per_category"].items():
        print(
            f"{category:18s} | "
            f"CER: {metrics['cer']:.2%} | "
            f"Exact: {metrics['exact_matches']}/{metrics['samples']}"
        )

    print("\n--- Validation predictions ---")
    for example in best_validation_metrics["examples"]:
        print(f"\n[{example['category']}] index={example['dataset_index']}")
        print(f"Target:     {example['target']!r}")
        print(f"Prediction: {example['prediction']!r}")


if __name__ == "__main__":
    main()
