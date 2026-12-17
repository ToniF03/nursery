from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "ml/ocr/dataset/v3_3_2/rendered"
TARGET_RENDERED = ROOT / "ml/ocr/dataset/v3_3_3/rendered"
BASE_SOURCE = ROOT / "ml/ocr/dataset/v3_3_2/splits"
TARGET_SOURCE = ROOT / "ml/ocr/dataset/v3_3_3/source_splits"
VALIDATION = BASE
OUTPUT = ROOT / "ml/ocr/results/v3_3_3/final_training"
CHECKPOINTS = ROOT / "ml/ocr/checkpoints/v3_3_3/final_training"

IMAGE_HEIGHT = 64
DEFAULTS = {
    "seed": 456, "batch_size": 8, "max_epochs": 60,
    "learning_rate": 5e-4, "weight_decay": 1e-4,
    "gradient_clip_norm": 5.0, "scheduler_factor": 0.5,
    "scheduler_patience": 3, "scheduler_threshold": 1e-4,
    "min_learning_rate": 1e-6, "early_stopping_patience": 10,
    "min_cer_improvement": 5e-5, "num_workers": 0,
    "expected_targeted_fragments": 1208,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {path}:{n}") from exc
    return rows


def preflight(dataset, label):
    print(f"Preflight {label}: {len(dataset):,} samples")
    for i in range(len(dataset)):
        dataset[i]
        if (i + 1) % 2000 == 0:
            print(f"  checked {i + 1:,}/{len(dataset):,}")


def build_train(args):
    base_labels = args.base_dataset / "train.jsonl"
    target_labels = args.targeted_rendered / "train.jsonl"
    base_source_labels = args.base_source / "train.jsonl"
    target_source_labels = args.targeted_source / "train.jsonl"
    for p in (base_labels, target_labels, base_source_labels, target_source_labels):
        if not p.is_file():
            raise FileNotFoundError(p)

    base_ids = {r["sample_id"] for r in read_jsonl(base_source_labels)}
    new_ids = {
        r["sample_id"] for r in read_jsonl(target_source_labels)
        if r["sample_id"] not in base_ids
    }
    if not new_ids:
        raise RuntimeError("No new V3.3.3 source samples found.")

    target_rows = read_jsonl(target_labels)
    selected = [i for i, r in enumerate(target_rows) if r.get("source_sample_id") in new_ids]
    found_ids = {target_rows[i].get("source_sample_id") for i in selected}
    missing = new_ids - found_ids
    if missing:
        raise RuntimeError(f"{len(missing)} generated source IDs lack rendered fragments.")
    if len(selected) != args.expected_targeted_fragments:
        raise RuntimeError(
            f"Expected {args.expected_targeted_fragments} targeted fragments, found {len(selected)}."
        )

    base = OCRDataset(base_labels, args.base_dataset, image_height=IMAGE_HEIGHT)
    target_all = OCRDataset(target_labels, args.targeted_rendered, image_height=IMAGE_HEIGHT)
    target = Subset(target_all, selected)
    base_rendered_ids = {
        r.get("source_sample_id") for r in read_jsonl(base_labels)
        if r.get("source_sample_id") is not None
    }
    if base_rendered_ids & new_ids:
        raise RuntimeError("Source ID overlap between original and targeted training data.")

    combined = ConcatDataset([base, target])
    return combined, {
        "original_v3_3_2_samples": len(base),
        "new_targeted_source_samples": len(new_ids),
        "targeted_rendered_fragments": len(target),
        "combined_samples": len(combined),
    }


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    samples = chars = char_errors = words = word_errors = exact = first = 0
    initial = defaultdict(lambda: {"n": 0, "first": 0, "exact": 0, "errors": 0, "chars": 0})
    predictions_out = []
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
            loss_sum += loss.item() * count
            for ref, hyp in zip(batch["texts"], decoded):
                dist = edit_distance(ref, hyp)
                rw, hw = ref.split(), hyp.split()
                wd = edit_distance(rw, hw)
                ri = next((c for c in ref if not c.isspace()), "")
                hi = next((c for c in hyp if not c.isspace()), "")
                ok_first = ri == hi
                ok_exact = ref == hyp
                samples += 1
                chars += len(ref)
                char_errors += dist
                words += len(rw)
                word_errors += wd
                exact += int(ok_exact)
                first += int(ok_first)
                b = initial[ri or "<EMPTY>"]
                b["n"] += 1
                b["first"] += int(ok_first)
                b["exact"] += int(ok_exact)
                b["errors"] += dist
                b["chars"] += len(ref)
                predictions_out.append({
                    "reference": ref, "prediction": hyp,
                    "character_errors": dist, "exact_match": ok_exact,
                    "reference_initial": ri, "prediction_initial": hi,
                    "first_character_correct": ok_first,
                })
    if not samples or not chars:
        raise RuntimeError("Validation set is empty.")
    return {
        "samples": samples, "loss": loss_sum / samples,
        "cer": char_errors / chars, "wer": word_errors / max(words, 1),
        "exact_matches": exact, "exact_match_rate": exact / samples,
        "first_character_accuracy": first / samples,
        "character_errors": char_errors, "reference_characters": chars,
        "word_errors": word_errors, "reference_words": words,
        "by_initial_character": {
            k: {"samples": v["n"], "first_character_accuracy": v["first"] / v["n"],
                "exact_match_rate": v["exact"] / v["n"],
                "cer": v["errors"] / max(v["chars"], 1)}
            for k, v in sorted(initial.items())
        },
        "predictions": predictions_out,
    }


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_history(history, path):
    fields = ["epoch", "step", "learning_rate", "train_loss", "validation_loss",
              "cer", "wer", "exact_match_rate", "first_character_accuracy",
              "best_cer", "epochs_without_improvement"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in history)


def main():
    p = argparse.ArgumentParser(description="Nursery OCR V3.3.3 full training")
    p.add_argument("--base-dataset", type=Path, default=BASE)
    p.add_argument("--targeted-rendered", type=Path, default=TARGET_RENDERED)
    p.add_argument("--base-source", type=Path, default=BASE_SOURCE)
    p.add_argument("--targeted-source", type=Path, default=TARGET_SOURCE)
    p.add_argument("--validation-dataset", type=Path, default=VALIDATION)
    p.add_argument("--output-dir", type=Path, default=OUTPUT)
    p.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    p.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--early-stopping-patience", type=int, default=DEFAULTS["early_stopping_patience"])
    p.add_argument("--expected-targeted-fragments", type=int, default=DEFAULTS["expected_targeted_fragments"])
    args = p.parse_args()
    if args.batch_size < 1 or args.max_epochs < 1:
        p.error("batch size and max epochs must be positive")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train, train_stats = build_train(args)
    val_labels = args.validation_dataset / "validation.jsonl"
    if not val_labels.is_file():
        raise FileNotFoundError(val_labels)
    val = OCRDataset(val_labels, args.validation_dataset, image_height=IMAGE_HEIGHT)
    if not len(train) or not len(val):
        raise RuntimeError("Training or validation dataset is empty.")

    preflight(train, "combined training")
    preflight(val, "frozen validation")
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_ocr_batch, num_workers=DEFAULTS["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_ocr_batch, num_workers=DEFAULTS["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=DEFAULTS["scheduler_factor"],
        patience=DEFAULTS["scheduler_patience"],
        threshold=DEFAULTS["scheduler_threshold"],
        min_lr=DEFAULTS["min_learning_rate"],
    )

    config = {
        **DEFAULTS, "seed": args.seed, "batch_size": args.batch_size,
        "max_epochs": args.max_epochs, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "early_stopping_patience": args.early_stopping_patience,
        "model": "CRNNLayerNorm", "num_classes": NUM_CLASSES,
        "training_dataset": "v3_3_2_original_plus_v3_3_3_targeted_only",
        "validation_dataset": "v3_3_2_frozen",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "training_config.json").write_text(
        json.dumps({"config": config, "training_data": train_stats,
                    "validation_samples": len(val)}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    best_path = args.checkpoint_dir / "best_model.pt"
    last_path = args.checkpoint_dir / "last_checkpoint.pt"
    best_cer, best_epoch, stale, start_epoch, step = float("inf"), 0, 0, 1, 0
    history = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt.get("config", {}).get("model") != "CRNNLayerNorm":
            raise ValueError("Resume checkpoint is not a CRNNLayerNorm training checkpoint.")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        best_cer, best_epoch = ckpt["best_cer"], ckpt["best_epoch"]
        stale, start_epoch, step = ckpt["epochs_without_improvement"], ckpt["epoch"] + 1, ckpt["step"]
        history = ckpt.get("history", [])
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        np.random.set_state(ckpt["numpy_rng_state"])
        random.setstate(ckpt["python_rng_state"])
        print(f"Resuming from epoch {start_epoch}: {args.resume}")

    print("=" * 72)
    print("NURSERY OCR V3.3.3 - FULL TRAINING")
    print("=" * 72)
    print(f"Device: {device}; classes: {NUM_CLASSES}")
    print(f"Training: {train_stats}")
    print(f"Validation samples: {len(val):,}; steps/epoch: {len(train_loader):,}")
    print(f"Batch size: {args.batch_size}; max epochs: {args.max_epochs}")
    print("Test split is not loaded.")
    print("=" * 72)

    for epoch in range(start_epoch, args.max_epochs + 1):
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
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), DEFAULTS["gradient_clip_norm"])
            optimizer.step()
            n = len(batch["texts"])
            loss_sum += loss.item() * n
            seen += n

        train_loss = loss_sum / max(seen, 1)
        metrics = evaluate(model, val_loader, criterion, device)
        metrics.pop("predictions")
        scheduler.step(metrics["cer"])
        improved = metrics["cer"] < best_cer - DEFAULTS["min_cer_improvement"]
        if improved:
            best_cer, best_epoch, stale = metrics["cer"], epoch, 0
            atomic_save({
                "variant": "nursery_ocr_v3_3_3_full_training",
                "epoch": epoch, "step": step,
                "model_state_dict": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()},
                "validation_metrics": metrics, "characters": CHARACTERS,
                "num_classes": NUM_CLASSES, "config": config,
                "training_data": train_stats,
            }, best_path)
        else:
            stale += 1

        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch, "step": step, "learning_rate": lr,
            "train_loss": train_loss, "validation_loss": metrics["loss"],
            "cer": metrics["cer"], "wer": metrics["wer"],
            "exact_match_rate": metrics["exact_match_rate"],
            "first_character_accuracy": metrics["first_character_accuracy"],
            "best_cer": best_cer, "epochs_without_improvement": stale,
        }
        history.append(row)
        save_history(history, args.output_dir / "training_history.csv")

        atomic_save({
            "epoch": epoch, "step": step, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_cer": best_cer, "best_epoch": best_epoch,
            "epochs_without_improvement": stale, "history": history,
            "config": config, "training_data": train_stats,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }, last_path)

        print(
            f"Epoch {epoch:03d}/{args.max_epochs} | step={step:,} | "
            f"train_loss={train_loss:.5f} | val_loss={metrics['loss']:.5f} | "
            f"CER={metrics['cer']:.4%} | WER={metrics['wer']:.4%} | "
            f"exact={metrics['exact_match_rate']:.2%} | "
            f"first-char={metrics['first_character_accuracy']:.2%} | "
            f"LR={lr:.2e}" + (" | BEST" if improved else "")
        )
        if stale >= args.early_stopping_patience:
            print(f"Early stopping after {stale} epochs without CER improvement.")
            break

    if not best_path.is_file():
        raise RuntimeError("No best checkpoint was produced.")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"], strict=True)
    final_metrics = evaluate(model, val_loader, criterion, device)
    prediction_rows = final_metrics.pop("predictions")
    with (args.output_dir / "best_validation_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_rows)

    summary = {
        "experiment": "nursery_ocr_v3_3_3_full_training",
        "best_epoch": best_epoch, "last_epoch": history[-1]["epoch"],
        "global_step": step, "best_validation": final_metrics,
        "training_data": train_stats, "validation_samples": len(val),
        "best_checkpoint": str(best_path), "last_checkpoint": str(last_path),
        "config": config, "history": history, "test_split_loaded": False,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nTRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}; CER: {final_metrics['cer']:.4%}")
    print(f"WER: {final_metrics['wer']:.4%}; exact: {final_metrics['exact_match_rate']:.2%}")
    print(f"Best checkpoint: {best_path}")
    print(f"Results: {args.output_dir}")
    print("Test split was not loaded.")


if __name__ == "__main__":
    main()
