
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.checkpoint_utils import save_checkpoint
from ml.ocr.config.charset import NUM_CLASSES, NORMALIZATION_VERSION
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = (
    ROOT_DIR
    / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
)

LABEL_CANDIDATES = [
    DATASET_DIR / "train.jsonl",
    DATASET_DIR / "splits" / "train.jsonl",
]

OUTPUT_DIR = (
    ROOT_DIR
    / "ml" / "ocr" / "results"
    / "v3_3_2" / "overfit_lr_comparison"
)

CHECKPOINT_DIR = (
    ROOT_DIR
    / "ml" / "ocr" / "checkpoints"
    / "v3_3_2" / "overfit_lr_comparison"
)

SEED = 42
NUM_SAMPLES = 16
MAX_STEPS = 8000
LOG_EVERY = 25
GRADIENT_CLIP_NORM = 5.0

LEARNING_RATES = {
    "lr_0_0005": 0.0005,
    "lr_0_001": 0.001,
    "lr_0_00025": 0.00025,
}

STOP_ON_PERFECT_MATCH = True


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Dataset helpers
# ============================================================

def find_train_labels() -> Path:
    for candidate in LABEL_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = "\n".join(str(path) for path in LABEL_CANDIDATES)

    raise FileNotFoundError(
        "Could not find train.jsonl. Checked:\n" + searched
    )


def load_category(sample: dict) -> str:
    for key in ("category", "text_type", "category_id", "type"):
        value = sample.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return "unknown"


def select_indices(dataset: OCRDataset) -> list[int]:
    """
    Select up to 16 samples from different categories first.
    Remaining positions are filled deterministically.
    """

    chosen_by_category: dict[str, int] = {}

    for index, sample in enumerate(dataset.samples):
        category = load_category(sample)

        if category not in chosen_by_category:
            chosen_by_category[category] = index

    available = list(chosen_by_category.values())

    rng = random.Random(SEED)
    rng.shuffle(available)

    selected = available[:NUM_SAMPLES]

    if len(selected) < NUM_SAMPLES:
        remaining = [
            index
            for index in range(len(dataset))
            if index not in selected
        ]

        rng.shuffle(remaining)

        selected.extend(
            remaining[:NUM_SAMPLES - len(selected)]
        )

    if len(selected) != NUM_SAMPLES:
        raise RuntimeError(
            f"Could not select {NUM_SAMPLES} samples. "
            f"Dataset contains {len(dataset)} samples."
        )

    return selected


# ============================================================
# Metrics
# ============================================================

def edit_distance(reference: str, hypothesis: str) -> int:
    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = (
                previous_row[j - 1]
                + (ref_char != hyp_char)
            )

            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1

            current_row.append(
                min(substitution, deletion, insertion)
            )

        previous_row = current_row

    return previous_row[-1]


def calculate_cer(
    targets: list[str],
    predictions: list[str],
) -> float:

    errors = sum(
        edit_distance(target, prediction)
        for target, prediction in zip(targets, predictions)
    )

    characters = sum(len(target) for target in targets)

    return errors / characters if characters else 0.0


def calculate_blank_ratio(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
) -> float:
    """
    Percentage of valid time steps whose most likely class is CTC blank.
    """

    predicted_classes = log_probs.argmax(dim=2)

    blank_steps = 0
    total_steps = 0

    for batch_index, length in enumerate(input_lengths.tolist()):
        sequence = predicted_classes[:length, batch_index]

        blank_steps += int((sequence == 0).sum().item())
        total_steps += int(length)

    return blank_steps / total_steps if total_steps else 0.0


def calculate_gradient_norm(
    parameters,
) -> float:
    """
    Calculate the global L2 norm of gradients after clipping.
    """

    squared_norm = 0.0

    for parameter in parameters:
        if parameter.grad is not None:
            param_norm = parameter.grad.detach().norm(2).item()
            squared_norm += param_norm ** 2

    return squared_norm ** 0.5


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(
    model: CRNN,
    batch: dict,
    criterion: OCRCTCLoss,
    device: torch.device,
) -> dict[str, Any]:

    model.eval()

    images = batch["images"].to(device)
    widths = batch["widths"]
    targets = batch["targets"].to(device)
    target_lengths = batch["target_lengths"]

    with torch.inference_mode():
        log_probs = model(images, widths)

        eval_loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        input_lengths = model.output_lengths(widths)

        predictions = ctc_greedy_decode(
            log_probs,
            input_lengths,
        )

        blank_ratio = calculate_blank_ratio(
            log_probs,
            input_lengths,
        )

    target_texts = list(batch["texts"])

    cer = calculate_cer(
        target_texts,
        predictions,
    )

    exact_matches = sum(
        target == prediction
        for target, prediction in zip(
            target_texts,
            predictions,
        )
    )

    return {
        "eval_loss": float(eval_loss.item()),
        "cer": cer,
        "exact_matches": exact_matches,
        "blank_ratio": blank_ratio,
        "predictions": predictions,
        "targets": target_texts,
    }


# ============================================================
# Checkpoint and result helpers
# ============================================================

def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def save_experiment_checkpoint(
    path: Path,
    model: CRNN,
    optimizer: torch.optim.Optimizer,
    metadata: dict,
) -> None:

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        metadata=metadata,
    )


# ============================================================
# Single experiment
# ============================================================

def run_experiment(
    *,
    experiment_name: str,
    learning_rate: float,
    batch: dict,
    selected_indices: list[int],
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:

    print("\n" + "=" * 76)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Learning rate: {learning_rate}")
    print("=" * 76)

    # Reset RNG so both experiments start with the same
    # stochastic state as well as identical model weights.
    set_seed(SEED)

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(initial_state)

    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    images = batch["images"].to(device)
    widths = batch["widths"]
    targets = batch["targets"].to(device)
    target_lengths = batch["target_lengths"]

    experiment_checkpoint_dir = (
        CHECKPOINT_DIR / experiment_name
    )

    experiment_output_dir = (
        OUTPUT_DIR / experiment_name
    )

    best_checkpoint = (
        experiment_checkpoint_dir / "best.pt"
    )

    final_checkpoint = (
        experiment_checkpoint_dir / "final.pt"
    )

    best_cer = float("inf")
    best_step = 0
    best_metrics = None

    minimum_train_loss = float("inf")

    clipped_steps = 0
    total_steps = 0

    history: list[dict[str, Any]] = []

    for step in range(1, MAX_STEPS + 1):

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        model.train()
        optimizer.zero_grad(set_to_none=True)

        log_probs = model(images, widths)

        train_loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(train_loss):
            raise RuntimeError(
                f"Non-finite training loss at step {step}: "
                f"{train_loss.item()}"
            )

        train_loss.backward()

        # clip_grad_norm_ returns the norm BEFORE clipping.
        raw_gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP_NORM,
        )

        raw_gradient_norm = float(raw_gradient_norm.item())

        # Calculate the actual norm AFTER clipping.
        clipped_gradient_norm = calculate_gradient_norm(
            model.parameters()
        )

        was_clipped = (
            raw_gradient_norm > GRADIENT_CLIP_NORM
        )

        if was_clipped:
            clipped_steps += 1

        total_steps += 1

        optimizer.step()

        train_loss_value = float(train_loss.item())

        minimum_train_loss = min(
            minimum_train_loss,
            train_loss_value,
        )

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        if (
            step == 1
            or step % LOG_EVERY == 0
            or step == MAX_STEPS
        ):

            metrics = evaluate_model(
                model,
                batch,
                criterion,
                device,
            )

            cer = metrics["cer"]
            exact_matches = metrics["exact_matches"]

            improved = cer < best_cer

            if improved:
                best_cer = cer
                best_step = step
                best_metrics = copy.deepcopy(metrics)

                metadata = {
                    "experiment": experiment_name,
                    "dataset_version": "v3_3_2",
                    "learning_rate": learning_rate,
                    "seed": SEED,
                    "step": step,
                    "sample_indices": selected_indices,
                    "texts": metrics["targets"],
                    "cer": cer,
                    "exact_matches": exact_matches,
                    "eval_loss": metrics["eval_loss"],
                    "train_loss": train_loss_value,
                    "blank_ratio": metrics["blank_ratio"],
                    "num_samples": NUM_SAMPLES,
                    "normalization_version": NORMALIZATION_VERSION,
                }

                save_experiment_checkpoint(
                    best_checkpoint,
                    model,
                    optimizer,
                    metadata,
                )

            history_entry = {
                "step": step,
                "train_loss": train_loss_value,
                "eval_loss": metrics["eval_loss"],
                "cer": cer,
                "exact_matches": exact_matches,
                "blank_ratio": metrics["blank_ratio"],
                "raw_gradient_norm": raw_gradient_norm,
                "clipped_gradient_norm": clipped_gradient_norm,
                "was_clipped": was_clipped,
            }

            history.append(history_entry)

            print(
                f"Step {step:5d}/{MAX_STEPS} | "
                f"Train Loss: {train_loss_value:.4f} | "
                f"Eval Loss: {metrics['eval_loss']:.4f} | "
                f"CER: {cer:.2%} | "
                f"Exact: {exact_matches}/{NUM_SAMPLES} | "
                f"Blank: {metrics['blank_ratio']:.2%}"
            )

            print(
                f"  Grad norm: {raw_gradient_norm:.4f} "
                f"-> {clipped_gradient_norm:.4f} "
                f"| Clipped: {was_clipped}"
            )

            if improved:
                print(
                    f"  New best CER: {best_cer:.2%} "
                    f"at step {best_step}"
                )

            if (
                STOP_ON_PERFECT_MATCH
                and exact_matches == NUM_SAMPLES
            ):
                print(
                    "\nAll 16 samples decoded perfectly. "
                    "Stopping early."
                )
                break

    # --------------------------------------------------------
    # Final evaluation and checkpoint
    # --------------------------------------------------------

    final_metrics = evaluate_model(
        model,
        batch,
        criterion,
        device,
    )

    final_metadata = {
        "experiment": experiment_name,
        "dataset_version": "v3_3_2",
        "learning_rate": learning_rate,
        "seed": SEED,
        "step": step,
        "sample_indices": selected_indices,
        "texts": final_metrics["targets"],
        "cer": final_metrics["cer"],
        "exact_matches": final_metrics["exact_matches"],
        "eval_loss": final_metrics["eval_loss"],
        "best_cer": best_cer,
        "best_step": best_step,
        "minimum_train_loss": minimum_train_loss,
        "blank_ratio": final_metrics["blank_ratio"],
        "num_samples": NUM_SAMPLES,
        "normalization_version": NORMALIZATION_VERSION,
    }

    save_experiment_checkpoint(
        final_checkpoint,
        model,
        optimizer,
        final_metadata,
    )

    clipping_ratio = (
        clipped_steps / total_steps
        if total_steps
        else 0.0
    )

    results = {
        "experiment": experiment_name,
        "learning_rate": learning_rate,
        "seed": SEED,
        "sample_indices": selected_indices,
        "steps_completed": step,
        "best_cer": best_cer,
        "best_step": best_step,
        "best_exact_matches": (
            best_metrics["exact_matches"]
            if best_metrics is not None
            else None
        ),
        "best_eval_loss": (
            best_metrics["eval_loss"]
            if best_metrics is not None
            else None
        ),
        "final_cer": final_metrics["cer"],
        "final_exact_matches": final_metrics["exact_matches"],
        "final_eval_loss": final_metrics["eval_loss"],
        "final_train_loss": train_loss_value,
        "minimum_train_loss": minimum_train_loss,
        "final_blank_ratio": final_metrics["blank_ratio"],
        "clipped_steps": clipped_steps,
        "total_steps": total_steps,
        "clipping_ratio": clipping_ratio,
        "history": history,
        "best_predictions": (
            best_metrics["predictions"]
            if best_metrics is not None
            else []
        ),
        "final_predictions": final_metrics["predictions"],
        "targets": final_metrics["targets"],
        "best_checkpoint": str(best_checkpoint),
        "final_checkpoint": str(final_checkpoint),
    }

    save_json(
        experiment_output_dir / "results.json",
        results,
    )

    print("\n--- Experiment summary ---")
    print(f"Best CER:          {best_cer:.2%}")
    print(f"Best step:         {best_step}")
    print(f"Final CER:         {final_metrics['cer']:.2%}")
    print(
        f"Final exact match: "
        f"{final_metrics['exact_matches']}/{NUM_SAMPLES}"
    )
    print(f"Minimum train loss:{minimum_train_loss:.4f}")
    print(f"Clipped steps:     {clipped_steps}/{total_steps}")
    print(f"Clipping ratio:    {clipping_ratio:.2%}")

    print("\n--- Best predictions ---")

    if best_metrics is not None:
        for index, (target, prediction) in enumerate(
            zip(
                best_metrics["targets"],
                best_metrics["predictions"],
            ),
            start=1,
        ):
            print(f"\nSample {index}")
            print(f"Target:     {target!r}")
            print(f"Prediction: {prediction!r}")

    return results


# ============================================================
# Main
# ============================================================

def main() -> None:

    set_seed(SEED)

    print("=" * 76)
    print("NURSERY OCR - CONTROLLED LEARNING RATE COMPARISON")
    print("=" * 76)

    labels_path = find_train_labels()

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    print(f"\nDataset: {DATASET_DIR}")
    print(f"Labels:  {labels_path}")

    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if len(dataset) < NUM_SAMPLES:
        raise RuntimeError(
            f"Need at least {NUM_SAMPLES} samples, "
            f"found {len(dataset)}."
        )

    selected_indices = select_indices(dataset)

    subset = Subset(
        dataset,
        selected_indices,
    )

    loader = DataLoader(
        subset,
        batch_size=NUM_SAMPLES,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    # This exact batch is reused by BOTH experiments.
    batch = next(iter(loader))

    print("\n--- Selected samples ---")

    for position, (dataset_index, text, width) in enumerate(
        zip(
            selected_indices,
            batch["texts"],
            batch["widths"].tolist(),
        ),
        start=1,
    ):
        metadata = dataset.samples[dataset_index]

        print(f"\nSample {position}")
        print(f"Dataset index: {dataset_index}")
        print(f"Category:      {load_category(metadata)}")
        print(f"Image:         {metadata['image']}")
        print(f"Width:         {width}px")
        print(f"Target:        {text!r}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice:       {device}")
    print(f"Samples:      {NUM_SAMPLES}")
    print(f"Batch size:   {NUM_SAMPLES}")
    print(f"Max steps:    {MAX_STEPS}")
    print(f"Log interval: {LOG_EVERY}")
    print(f"Gradient clip:{GRADIENT_CLIP_NORM}")

    # --------------------------------------------------------
    # CTC feasibility check
    # --------------------------------------------------------

    input_lengths = CRNN.output_lengths(
        batch["widths"]
    )

    offset = 0

    print("\n--- CTC feasibility ---")

    for index, target_length in enumerate(
        batch["target_lengths"].tolist()
    ):
        target_ids = batch["targets"][
            offset:offset + target_length
        ].tolist()

        offset += target_length

        repeated_adjacent = sum(
            left == right
            for left, right in zip(
                target_ids,
                target_ids[1:],
            )
        )

        minimum_steps = (
            target_length + repeated_adjacent
        )

        available_steps = int(
            input_lengths[index].item()
        )

        print(
            f"Sample {index + 1:2d}: "
            f"{available_steps} available, "
            f"{minimum_steps} required"
        )

        if available_steps < minimum_steps:
            raise RuntimeError(
                f"Sample {index + 1} is not CTC-feasible."
            )

    # --------------------------------------------------------
    # Create one initial model state for both experiments
    # --------------------------------------------------------

    set_seed(SEED)

    initial_model = CRNN(
        num_classes=NUM_CLASSES
    )

    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in initial_model.state_dict().items()
    }

    del initial_model

    print(
        "\nBoth experiments will use the exact same "
        "initial model weights."
    )

    # --------------------------------------------------------
    # Run experiments sequentially
    # --------------------------------------------------------

    all_results = {}

    for experiment_name, learning_rate in LEARNING_RATES.items():

        result = run_experiment(
            experiment_name=experiment_name,
            learning_rate=learning_rate,
            batch=batch,
            selected_indices=selected_indices,
            initial_state=initial_state,
            device=device,
        )

        all_results[experiment_name] = result

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    comparison = {
        "seed": SEED,
        "sample_indices": selected_indices,
        "num_samples": NUM_SAMPLES,
        "max_steps": MAX_STEPS,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "experiments": {
            name: {
                "learning_rate": result["learning_rate"],
                "best_cer": result["best_cer"],
                "best_step": result["best_step"],
                "best_exact_matches": result["best_exact_matches"],
                "final_cer": result["final_cer"],
                "final_exact_matches": result["final_exact_matches"],
                "minimum_train_loss": result["minimum_train_loss"],
                "final_eval_loss": result["final_eval_loss"],
                "clipping_ratio": result["clipping_ratio"],
            }
            for name, result in all_results.items()
        },
    }

    save_json(
        OUTPUT_DIR / "comparison.json",
        comparison,
    )

    print("\n" + "=" * 76)
    print("LEARNING RATE COMPARISON COMPLETED")
    print("=" * 76)

    for name, result in all_results.items():
        print(f"\n{name}")
        print(f"Learning rate: {result['learning_rate']}")
        print(f"Best CER:      {result['best_cer']:.2%}")
        print(f"Best step:     {result['best_step']}")
        print(
            f"Exact matches: "
            f"{result['best_exact_matches']}/{NUM_SAMPLES}"
        )
        print(f"Final CER:     {result['final_cer']:.2%}")
        print(f"Clipping:      {result['clipping_ratio']:.2%}")

    print(f"\nComparison saved to: {OUTPUT_DIR / 'comparison.json'}")
    print("Existing OCR checkpoints were not overwritten.")


if __name__ == "__main__":
    main()
