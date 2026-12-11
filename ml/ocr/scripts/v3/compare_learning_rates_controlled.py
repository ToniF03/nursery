from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# Controlled learning-rate comparison.
SEED = 42
BATCH_SIZE = 8
LEARNING_RATES = (0.0005, 0.0001, 0.00005)
STEPS = 100
EVALUATION_INTERVAL = 5
GRADIENT_CLIP_NORM = 5.0

DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
SELECTION_PATH = Path("ml/ocr/results/v3_3_2/generalization_32/selection.json")
OUTPUT_DIR = Path("ml/ocr/results/v3_3_2/lr_comparison_100")
IMAGE_HEIGHT = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(dataset, samples, shuffle: bool):
    indices = [int(item["dataset_index"]) for item in samples]
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_ocr_batch,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, indices


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def evaluate(model, loader, criterion, device):
    model.eval()
    errors = characters = exact = samples = 0
    blank_steps = total_steps = 0
    blank_probability_sum = 0.0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)

            argmax = log_probs.argmax(dim=2)
            probabilities = log_probs.exp()
            for b, length in enumerate(input_lengths.tolist()):
                blank_steps += int((argmax[:length, b] == 0).sum().item())
                total_steps += int(length)
                blank_probability_sum += float(probabilities[:length, b, 0].sum().item())

            for target, prediction in zip(batch["texts"], predictions):
                errors += edit_distance(target, prediction)
                characters += len(target)
                exact += int(target == prediction)
                samples += 1

    return {
        "cer": errors / max(characters, 1),
        "exact_matches": exact,
        "samples": samples,
        "blank_argmax_ratio": blank_steps / max(total_steps, 1),
        "blank_mean_probability": blank_probability_sum / max(total_steps, 1),
        "ctc_loss": float(loss.detach().item()),
    }


def main():
    if not TRAIN_LABELS.is_file() or not VALIDATION_LABELS.is_file():
        raise FileNotFoundError(
            f"Dataset not found under {DATASET_DIR}. Run from the repository root."
        )
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {SELECTION_PATH}. Run prepare_generalization_experiment.py first."
        )

    with SELECTION_PATH.open("r", encoding="utf-8") as f:
        selection = json.load(f)
    if selection.get("dataset_version") != "v3_3_2":
        raise ValueError("Selection is not from dataset v3_3_2.")

    train_samples = selection["train_samples"]
    validation_samples = selection["validation_samples"]
    if len(train_samples) != 32 or len(validation_samples) != 64:
        raise ValueError("Expected exactly 32 train and 64 validation samples.")

    train_dataset = OCRDataset(TRAIN_LABELS, DATASET_DIR, image_height=IMAGE_HEIGHT)
    validation_dataset = OCRDataset(
        VALIDATION_LABELS, DATASET_DIR, image_height=IMAGE_HEIGHT
    )
    train_loader, _ = make_loader(train_dataset, train_samples, shuffle=True)
    train_eval_loader, _ = make_loader(train_dataset, train_samples, shuffle=False)
    validation_loader, _ = make_loader(
        validation_dataset, validation_samples, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Match the previous experiment's RNG order: seed immediately before
    # model construction, then create the shuffled iterator after the model.
    set_seed(SEED)
    base_model = CRNN(num_classes=NUM_CLASSES).to(device)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in base_model.state_dict().items()
    }
    criterion = OCRCTCLoss()

    # Materialize one common sequence of batches. Each LR sees these exact
    # batches in this exact order, including DataLoader reshuffles on rollover.
    train_iterator = iter(train_loader)
    common_batches = []
    for _ in range(STEPS):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        common_batches.append({
            key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
            for key, value in batch.items()
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {
        "experiment": "controlled_learning_rate_comparison",
        "seed": SEED,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rates": list(LEARNING_RATES),
        "same_initial_weights": True,
        "same_batch_sequence": True,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "runs": {},
    }

    for lr in LEARNING_RATES:
        print(f"\n{'=' * 68}\nLearning rate: {lr}\n{'=' * 68}")
        model = CRNN(num_classes=NUM_CLASSES).to(device)
        model.load_state_dict(initial_state)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        history = []

        initial_train = evaluate(model, train_eval_loader, criterion, device)
        initial_val = evaluate(model, validation_loader, criterion, device)
        print(
            f"Initial | train CER {initial_train['cer']:.2%} | "
            f"val CER {initial_val['cer']:.2%} | "
            f"val blank argmax {initial_val['blank_argmax_ratio']:.2%}"
        )

        for step, batch in enumerate(common_batches, start=1):
            model.train()
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            optimizer.zero_grad(set_to_none=True)
            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at LR={lr}, step={step}")
            loss.backward()
            raw_norm = nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=GRADIENT_CLIP_NORM
            )
            optimizer.step()

            if step == 1 or step % EVALUATION_INTERVAL == 0 or step == STEPS:
                train_metrics = evaluate(model, train_eval_loader, criterion, device)
                val_metrics = evaluate(model, validation_loader, criterion, device)
                row = {
                    "step": step,
                    "train_step_loss": float(loss.detach().item()),
                    "gradient_norm_before_clipping": float(raw_norm.detach().item()),
                    "train": train_metrics,
                    "validation": val_metrics,
                }
                history.append(row)
                print(
                    f"Step {step:3d} | "
                    f"train CER {train_metrics['cer']:.2%} | "
                    f"val CER {val_metrics['cer']:.2%} | "
                    f"val blank argmax {val_metrics['blank_argmax_ratio']:.2%} | "
                    f"val blank P {val_metrics['blank_mean_probability']:.3%} | "
                    f"val loss {val_metrics['ctc_loss']:.4f}"
                )

        all_results["runs"][str(lr)] = {
            "initial_train": initial_train,
            "initial_validation": initial_val,
            "history": history,
        }

    output_path = OUTPUT_DIR / "learning_rate_comparison.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    print("\nComparison summary (last evaluation):")
    for lr, result in all_results["runs"].items():
        last = result["history"][-1]
        val = last["validation"]
        print(
            f"LR {lr:>8} | CER {val['cer']:.2%} | "
            f"blank argmax {val['blank_argmax_ratio']:.2%} | "
            f"blank P {val['blank_mean_probability']:.3%}"
        )


if __name__ == "__main__":
    main()
