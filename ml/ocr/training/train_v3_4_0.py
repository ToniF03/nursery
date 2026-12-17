from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "ml" / "ocr" / "dataset" / "v3_4_0"
DEFAULT_OUTPUT = ROOT / "ml" / "ocr" / "results" / "v3_4_0" / "training"
DEFAULT_CHECKPOINTS = ROOT / "ml" / "ocr" / "checkpoints" / "v3_4_0"

DEFAULTS = {
    "seed": 34017,
    "batch_size": 8,
    "max_epochs": 60,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "gradient_clip_norm": 5.0,
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
    "scheduler_threshold": 1e-4,
    "min_learning_rate": 1e-6,
    "early_stopping_patience": 10,
    "early_stopping_min_cer_improvement": 5e-5,
    "num_workers": 0,
    "image_height": 64,
}



def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def print_model_summary(model: CRNNLayerNorm, device: torch.device) -> dict[str, Any]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    non_trainable_params = total_params - trainable_params

    print("\n" + "=" * 76)
    print("MODEL SUMMARY")
    print("=" * 76)
    print(model)
    print("-" * 76)
    print("Architecture:          CRNNLayerNorm")
    print("Input shape:           [B, 1, 64, W] (grayscale)")
    print("Example input:         [1, 1, 64, 256]")
    print("CNN feature channels:  128")
    print("Projection:            Conv2d(128 -> 256, kernel_size=(16, 1))")
    print("Sequence normalization: LayerNorm(256)")
    print("Recurrent layer:       2-layer bidirectional LSTM")
    print("LSTM hidden size:      128 per direction")
    print(f"Classifier:            Linear(256 -> {NUM_CLASSES})")
    print(f"Output format:         [T, B, {NUM_CLASSES}] (log probabilities)")
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print(f"Non-trainable params:  {non_trainable_params:,}")

    was_training = model.training
    model.eval()
    example = torch.ones((1, 1, 64, 256), dtype=torch.float32, device=device)
    widths = torch.tensor([256], dtype=torch.long, device="cpu")
    with torch.inference_mode():
        output = model(example, widths)
    if was_training:
        model.train()
    print(f"Example output shape: {list(output.shape)}")
    print(f"Example sequence len: {int(model.output_lengths(widths)[0])}")
    print("=" * 76 + "\n")

    return {
        "architecture": "CRNNLayerNorm",
        "input_shape": "[B, 1, 64, W]",
        "example_input_shape": [1, 1, 64, 256],
        "example_output_shape": list(output.shape),
        "num_classes": NUM_CLASSES,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": non_trainable_params,
    }

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def dataset_metadata_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"samples": len(rows)}
    for key in ("font_family", "font_weight", "degradation_profile", "text_type"):
        counts = Counter(str(row.get(key, "unknown")) for row in rows)
        summary[key] = dict(sorted(counts.items()))
    return summary


def preflight(dataset: OCRDataset, label: str) -> None:
    print(f"Preflight {label}: {len(dataset):,} samples")
    for index in range(len(dataset)):
        dataset[index]
        if (index + 1) % 2000 == 0:
            print(f"  checked {index + 1:,}/{len(dataset):,}")
    print(f"  {label}: OK")


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def evaluate(
    model: CRNNLayerNorm,
    loader: DataLoader,
    criterion: OCRCTCLoss,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    samples = reference_chars = character_errors = 0
    reference_words = word_errors = exact_matches = first_correct = 0
    initial_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"samples": 0, "first_correct": 0, "exact": 0, "errors": 0, "chars": 0}
    )

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            decoded = ctc_greedy_decode(log_probs, model.output_lengths(widths))

            count = len(batch["texts"])
            loss_sum += float(loss.item()) * count

            for reference, hypothesis in zip(batch["texts"], decoded):
                distance = edit_distance(reference, hypothesis)
                ref_words = reference.split()
                hyp_words = hypothesis.split()
                word_distance = edit_distance(" ".join(ref_words), " ".join(hyp_words))
                # Word-level edit distance, kept separate from character distance.
                word_distance = edit_distance_words(ref_words, hyp_words)

                ref_initial = next((char for char in reference if not char.isspace()), "")
                hyp_initial = next((char for char in hypothesis if not char.isspace()), "")
                first_ok = ref_initial == hyp_initial
                exact_ok = reference == hypothesis

                samples += 1
                reference_chars += len(reference)
                character_errors += distance
                reference_words += len(ref_words)
                word_errors += word_distance
                exact_matches += int(exact_ok)
                first_correct += int(first_ok)

                bucket = initial_stats[ref_initial or "<EMPTY>"]
                bucket["samples"] += 1
                bucket["first_correct"] += int(first_ok)
                bucket["exact"] += int(exact_ok)
                bucket["errors"] += distance
                bucket["chars"] += len(reference)

    if samples == 0 or reference_chars == 0:
        raise RuntimeError("Validation dataset is empty or contains no reference characters.")

    return {
        "samples": samples,
        "loss": loss_sum / samples,
        "cer": character_errors / reference_chars,
        "wer": word_errors / max(reference_words, 1),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / samples,
        "first_character_accuracy": first_correct / samples,
        "character_errors": character_errors,
        "reference_characters": reference_chars,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "by_initial_character": {
            key: {
                "samples": value["samples"],
                "first_character_accuracy": value["first_correct"] / value["samples"],
                "exact_match_rate": value["exact"] / value["samples"],
                "cer": value["errors"] / max(value["chars"], 1),
            }
            for key, value in sorted(initial_stats.items())
        },
    }


def edit_distance_words(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1]


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_history(history: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "epoch", "step", "duration_seconds", "duration", "learning_rate", "train_loss", "validation_loss",
        "cer", "wer", "exact_match_rate", "first_character_accuracy",
        "best_checkpoint_cer", "epochs_without_significant_improvement",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in history)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Nursery OCR V3.4.0 using the standalone V3.4.0 dataset."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=DEFAULTS["early_stopping_patience"],
    )
    parser.add_argument(
        "--early-stopping-min-cer-improvement",
        type=float,
        default=DEFAULTS["early_stopping_min_cer_improvement"],
    )
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_epochs < 1:
        parser.error("--batch-size and --max-epochs must be positive.")
    if args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be positive.")
    if args.early_stopping_min_cer_improvement < 0:
        parser.error("--early-stopping-min-cer-improvement cannot be negative.")

    train_labels = args.dataset_dir / "train.jsonl"
    validation_labels = args.dataset_dir / "validation.jsonl"
    for path in (train_labels, validation_labels):
        if not path.is_file():
            raise FileNotFoundError(path)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(train_labels)
    validation_rows = read_jsonl(validation_labels)
    if not train_rows or not validation_rows:
        raise RuntimeError("Training or validation JSONL is empty.")

    train = OCRDataset(train_labels, args.dataset_dir, image_height=DEFAULTS["image_height"])
    validation = OCRDataset(
        validation_labels, args.dataset_dir, image_height=DEFAULTS["image_height"]
    )

    if not args.skip_preflight:
        preflight(train, "training")
        preflight(validation, "validation")

    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_ocr_batch,
        num_workers=DEFAULTS["num_workers"],
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=DEFAULTS["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model_summary = print_model_summary(model, device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=DEFAULTS["scheduler_factor"],
        patience=DEFAULTS["scheduler_patience"],
        threshold=DEFAULTS["scheduler_threshold"],
        min_lr=DEFAULTS["min_learning_rate"],
    )

    config = {
        **DEFAULTS,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_cer_improvement": args.early_stopping_min_cer_improvement,
        "model": "CRNNLayerNorm",
        "num_classes": NUM_CLASSES,
        "training_dataset": "v3_4_0",
        "validation_dataset": "v3_4_0",
        "image_height": DEFAULTS["image_height"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (args.output_dir / "training_config.json").write_text(
        json.dumps(
            {
                "config": config,
                "training_data": dataset_metadata_summary(train_rows),
                "validation_data": dataset_metadata_summary(validation_rows),
                "model_summary": model_summary,
                "test_split_loaded": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    best_path = args.checkpoint_dir / "best_model.pt"
    last_path = args.checkpoint_dir / "last_checkpoint.pt"
    best_cer = float("inf")
    early_stop_reference_cer = float("inf")
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    step = 0
    history: list[dict[str, Any]] = []

    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(args.resume)
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("config", {}).get("training_dataset") != "v3_4_0":
            raise ValueError("Resume checkpoint does not belong to V3.4.0 training.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_cer = checkpoint["best_checkpoint_cer"]
        early_stop_reference_cer = checkpoint["early_stop_reference_cer"]
        best_epoch = checkpoint["best_epoch"]
        stale_epochs = checkpoint["epochs_without_significant_improvement"]
        start_epoch = checkpoint["epoch"] + 1
        step = checkpoint["step"]
        history = checkpoint.get("history", [])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        print(f"Resuming from epoch {start_epoch}: {args.resume}")

    print("=" * 76)
    print("NURSERY OCR V3.4.0 - FULL TRAINING")
    print("=" * 76)
    print(f"Device: {device} | classes: {NUM_CLASSES}")
    print(f"Training samples: {len(train):,} | batches/epoch: {len(train_loader):,}")
    print(f"Validation samples: {len(validation):,} | batches: {len(validation_loader):,}")
    print(f"Batch size: {args.batch_size} | max epochs: {args.max_epochs}")
    print(f"Learning rate: {args.learning_rate:.2e} | seed: {args.seed}")
    print("Test split is NOT loaded.")
    print("Best checkpoint: saved on every strict CER improvement.")
    print("=" * 76)

    training_started_at = datetime.now().astimezone()
    training_started_perf = time.perf_counter()
    print(f"Training start: {training_started_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")

    for epoch in range(start_epoch, args.max_epochs + 1):
        epoch_started_perf = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0

        for batch in train_loader:
            step += 1
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            optimizer.zero_grad(set_to_none=True)
            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), DEFAULTS["gradient_clip_norm"])
            optimizer.step()

            batch_count = len(batch["texts"])
            loss_sum += float(loss.item()) * batch_count
            seen += batch_count

        train_loss = loss_sum / max(seen, 1)
        metrics = evaluate(model, validation_loader, criterion, device)
        scheduler.step(metrics["cer"])
        epoch_duration_seconds = time.perf_counter() - epoch_started_perf
        epoch_duration = format_duration(epoch_duration_seconds)

        # Checkpoint selection and early stopping are deliberately independent:
        # any strict CER improvement replaces best_model.pt.
        checkpoint_improved = metrics["cer"] < best_cer
        if checkpoint_improved:
            best_cer = metrics["cer"]
            best_epoch = epoch
            best_payload = {
                "variant": "nursery_ocr_v3_4_0",
                "epoch": epoch,
                "step": step,
                "model_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "validation_metrics": metrics,
                "characters": CHARACTERS,
                "num_classes": NUM_CLASSES,
                "config": config,
                "training_data": dataset_metadata_summary(train_rows),
            }
            atomic_torch_save(best_payload, best_path)

        significant_improvement = (
            metrics["cer"]
            < early_stop_reference_cer - args.early_stopping_min_cer_improvement
        )
        if significant_improvement:
            early_stop_reference_cer = metrics["cer"]
            stale_epochs = 0
        else:
            stale_epochs += 1

        learning_rate = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "step": step,
            "duration_seconds": round(epoch_duration_seconds, 3),
            "duration": epoch_duration,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "validation_loss": metrics["loss"],
            "cer": metrics["cer"],
            "wer": metrics["wer"],
            "exact_match_rate": metrics["exact_match_rate"],
            "first_character_accuracy": metrics["first_character_accuracy"],
            "best_checkpoint_cer": best_cer,
            "epochs_without_significant_improvement": stale_epochs,
        }
        history.append(row)
        save_history(history, args.output_dir / "training_history.csv")

        last_payload = {
            "variant": "nursery_ocr_v3_4_0_last",
            "epoch": epoch,
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_checkpoint_cer": best_cer,
            "early_stop_reference_cer": early_stop_reference_cer,
            "best_epoch": best_epoch,
            "epochs_without_significant_improvement": stale_epochs,
            "history": history,
            "config": config,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }
        atomic_torch_save(last_payload, last_path)

        print(
            f"Epoch {epoch:03d}/{args.max_epochs} | duration={epoch_duration} | step={step:,} | "
            f"train_loss={train_loss:.5f} | val_loss={metrics['loss']:.5f} | "
            f"CER={metrics['cer']:.4%} | WER={metrics['wer']:.4%} | "
            f"exact={metrics['exact_match_rate']:.2%} | "
            f"first-char={metrics['first_character_accuracy']:.2%} | "
            f"LR={learning_rate:.2e}"
            + (" | BEST CHECKPOINT" if checkpoint_improved else "")
            + (" | SIGNIFICANT IMPROVEMENT" if significant_improvement else "")
        )

        if stale_epochs >= args.early_stopping_patience:
            print(
                f"Early stopping after {stale_epochs} epochs without "
                "significant CER improvement."
            )
            break

    if not best_path.is_file():
        raise RuntimeError("Training ended without producing best_model.pt.")

    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    best_metrics = evaluate(model, validation_loader, criterion, device)
    training_ended_at = datetime.now().astimezone()
    training_elapsed_seconds = time.perf_counter() - training_started_perf

    summary = {
        "experiment": "nursery_ocr_v3_4_0_full_training",
        "best_epoch": best_checkpoint["epoch"],
        "last_epoch": history[-1]["epoch"] if history else 0,
        "global_step": step,
        "training_started_at": training_started_at.isoformat(),
        "training_ended_at": training_ended_at.isoformat(),
        "training_elapsed_seconds": round(training_elapsed_seconds, 3),
        "training_elapsed": format_duration(training_elapsed_seconds),
        "model_summary": model_summary,
        "best_validation": best_metrics,
        "training_data": dataset_metadata_summary(train_rows),
        "validation_data": dataset_metadata_summary(validation_rows),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "config": config,
        "history": history,
        "test_split_loaded": False,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETE")
    print(f"Training start: {training_started_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"Training end:   {training_ended_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"Total duration: {format_duration(training_elapsed_seconds)}")
    print(f"Best epoch: {best_checkpoint['epoch']} | step: {best_checkpoint['step']:,}")
    print(f"Best validation CER: {best_metrics['cer']:.4%}")
    print(f"Best validation WER: {best_metrics['wer']:.4%}")
    print(f"Exact Match: {best_metrics['exact_match_rate']:.2%}")
    print(f"Best checkpoint: {best_path}")
    print(f"Training summary: {args.output_dir / 'training_summary.json'}")
    print("Test split was NOT loaded.")


if __name__ == "__main__":
    main()
