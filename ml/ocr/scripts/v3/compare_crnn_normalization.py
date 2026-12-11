from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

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
MAX_STEPS = 3000
EVALUATION_INTERVAL = 25
GRADIENT_CLIP = 5.0
MIN_CER_IMPROVEMENT = 0.0001

DATASET_VERSION = "v3_3_2"
DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
SELECTION_PATH = Path(
    "ml/ocr/results/v3_3_2/generalization_32/selection.json"
)

# Deliberately separate from the previous generalization_32 output.
EXPERIMENT = "normalization_ab"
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


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_selection() -> dict:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Selection file not found: {SELECTION_PATH}")
    with SELECTION_PATH.open(encoding="utf-8") as f:
        selection = json.load(f)

    if selection.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Dataset version in selection.json does not match.")
    train = selection.get("train_samples", [])
    val = selection.get("validation_samples", [])
    if len(train) != 32 or len(val) != 64:
        raise ValueError(
            f"Expected 32 train / 64 validation samples; got {len(train)} / {len(val)}."
        )

    train_groups = {s["group_id"] for s in train}
    val_groups = {s["group_id"] for s in val}
    train_families = {s["template_family_id"] for s in train}
    val_families = {s["template_family_id"] for s in val}
    if train_groups & val_groups:
        raise RuntimeError("Group leakage between train and validation selection.")
    if train_families & val_families:
        raise RuntimeError("Template-family leakage between train and validation selection.")
    return selection


def make_loader(dataset, samples, shuffle=False):
    indices = [int(s["dataset_index"]) for s in samples]
    for sample in samples:
        source = dataset.samples[int(sample["dataset_index"])]
        if source["image"] != sample["image"] or source["text"] != sample["text"]:
            raise RuntimeError(
                f"selection.json no longer matches dataset at index {sample['dataset_index']}."
            )
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_ocr_batch,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return subset, loader, indices


def make_shared_batches(sample_count: int) -> list[list[int]]:
    """One deterministic batch sequence reused by both model variants."""
    generator = torch.Generator().manual_seed(SEED)
    batches = []
    while len(batches) < MAX_STEPS:
        order = torch.randperm(sample_count, generator=generator).tolist()
        for start in range(0, sample_count, BATCH_SIZE):
            batches.append(order[start:start + BATCH_SIZE])
            if len(batches) == MAX_STEPS:
                break
    return batches


def evaluate(model, loader, criterion, device, indices, category_by_index):
    model.eval()
    total_loss = total_errors = total_chars = total_exact = 0
    blank_steps = total_steps = total_samples = 0
    categories = defaultdict(lambda: {"errors": 0, "chars": 0, "exact": 0, "samples": 0})
    examples = []
    cursor = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            widths = batch["widths"]
            target_lengths = batch["target_lengths"]

            log_probs = model(images, widths)
            loss = criterion(log_probs, targets, widths, target_lengths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            argmax = log_probs.argmax(dim=2)

            n = len(batch["texts"])
            total_loss += float(loss.item()) * n
            total_samples += n

            for b, length in enumerate(input_lengths.tolist()):
                blank_steps += int((argmax[:length, b] == 0).sum().item())
                total_steps += int(length)

            for target, prediction in zip(batch["texts"], predictions):
                errors = edit_distance(target, prediction)
                exact = target == prediction
                total_errors += errors
                total_chars += len(target)
                total_exact += int(exact)

                dataset_index = indices[cursor]
                cursor += 1
                category = category_by_index[dataset_index]
                stats = categories[category]
                stats["errors"] += errors
                stats["chars"] += len(target)
                stats["exact"] += int(exact)
                stats["samples"] += 1
                examples.append({
                    "dataset_index": dataset_index,
                    "category": category,
                    "target": target,
                    "prediction": prediction,
                    "errors": errors,
                    "exact_match": exact,
                })

    if cursor != len(indices) or total_chars == 0:
        raise RuntimeError("Evaluation sample count or target character count is invalid.")

    per_category = {
        name: {
            "samples": s["samples"],
            "cer": s["errors"] / max(s["chars"], 1),
            "exact_matches": s["exact"],
            "exact_match_rate": s["exact"] / max(s["samples"], 1),
        }
        for name, s in sorted(categories.items())
    }

    return {
        "loss": total_loss / total_samples,
        "cer": total_errors / total_chars,
        "exact_matches": total_exact,
        "exact_match_rate": total_exact / total_samples,
        "blank_ratio": blank_steps / max(total_steps, 1),
        "samples": total_samples,
        "per_category": per_category,
        "examples": examples,
    }


def train_variant(
    name,
    model,
    train_subset,
    train_eval_loader,
    validation_loader,
    train_indices,
    validation_indices,
    train_categories,
    validation_categories,
    shared_batches,
    device,
):
    ckpt_dir = CHECKPOINT_ROOT / name
    result_dir = OUTPUT_ROOT / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    best_path = ckpt_dir / "best_model.pt"
    final_path = ckpt_dir / "final_model.pt"
    history_path = result_dir / "training_history.json"
    results_path = result_dir / "results.json"

    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Reset dropout RNG for a comparable stochastic sequence.
    set_seed(SEED)

    # DataLoader receives the exact same precomputed batch order for both runs.
    train_loader = DataLoader(
        train_subset,
        batch_sampler=shared_batches,
        collate_fn=collate_ocr_batch,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    best_cer = float("inf")
    best_step = 0
    best_state = None
    clipped_steps = 0
    history = []

    initial_train = evaluate(
        model, train_eval_loader, criterion, device, train_indices, train_categories
    )
    initial_val = evaluate(
        model, validation_loader, criterion, device, validation_indices, validation_categories
    )
    print(
        f"\n[{name}] Initial train CER={initial_train['cer']:.2%}, "
        f"val CER={initial_val['cer']:.2%}, blank={initial_val['blank_ratio']:.2%}"
    )

    for step, batch in enumerate(train_loader, start=1):
        model.train()
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        widths = batch["widths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)
        log_probs = model(images, widths)
        loss = criterion(log_probs, targets, widths, target_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name}: non-finite loss at step {step}.")
        loss.backward()

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        grad_norm = float(grad_norm.item())
        clipped = grad_norm > GRADIENT_CLIP
        clipped_steps += int(clipped)
        optimizer.step()

        if step != 1 and step % EVALUATION_INTERVAL != 0 and step != MAX_STEPS:
            continue

        train_metrics = evaluate(
            model, train_eval_loader, criterion, device, train_indices, train_categories
        )
        val_metrics = evaluate(
            model, validation_loader, criterion, device, validation_indices, validation_categories
        )
        improved = val_metrics["cer"] < best_cer - MIN_CER_IMPROVEMENT

        if improved:
            best_cer = val_metrics["cer"]
            best_step = step
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            torch.save({
                "variant": name,
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_cer": best_cer,
                "validation_loss": val_metrics["loss"],
                "train_cer": train_metrics["cer"],
                "characters": CHARACTERS,
                "num_classes": NUM_CLASSES,
                "seed": SEED,
                "dataset_version": DATASET_VERSION,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "train_indices": train_indices,
                "validation_indices": validation_indices,
            }, best_path)

        entry = {
            "step": step,
            "train_step_loss": float(loss.item()),
            "gradient_norm_before_clipping": grad_norm,
            "was_clipped": clipped,
            "train": {k: v for k, v in train_metrics.items() if k != "examples"},
            "validation": {k: v for k, v in val_metrics.items() if k != "examples"},
            "best_validation_cer": best_cer,
            "best_step": best_step,
        }
        history.append(entry)
        save_json(history_path, {"history": history})

        print(
            f"[{name}] {step:4d}/{MAX_STEPS} | "
            f"Train CER {train_metrics['cer']:.2%} | "
            f"Val CER {val_metrics['cer']:.2%} | "
            f"Exact {val_metrics['exact_matches']}/64 | "
            f"Blank {val_metrics['blank_ratio']:.2%} | "
            f"Loss {loss.item():.4f}"
            + (" | BEST" if improved else "")
        )

    if best_state is None:
        raise RuntimeError(f"{name}: no best checkpoint was saved.")

    torch.save({
        "variant": name,
        "step": MAX_STEPS,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "dataset_version": DATASET_VERSION,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
    }, final_path)

    model.load_state_dict(best_state)
    best_train = evaluate(
        model, train_eval_loader, criterion, device, train_indices, train_categories
    )
    best_val = evaluate(
        model, validation_loader, criterion, device, validation_indices, validation_categories
    )

    results = {
        "experiment": EXPERIMENT,
        "variant": name,
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_steps": MAX_STEPS,
        "steps_completed": MAX_STEPS,
        "evaluation_interval": EVALUATION_INTERVAL,
        "gradient_clip_norm": GRADIENT_CLIP,
        "clipped_steps": clipped_steps,
        "clipping_ratio": clipped_steps / MAX_STEPS,
        "best_step": best_step,
        "best_validation_cer": best_cer,
        "best_train": best_train,
        "best_validation": best_val,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "history": history,
    }
    save_json(results_path, results)
    print(
        f"\n[{name}] BEST step={best_step}, "
        f"train CER={best_train['cer']:.2%}, "
        f"val CER={best_val['cer']:.2%}, "
        f"exact={best_val['exact_matches']}/64, "
        f"blank={best_val['blank_ratio']:.2%}"
    )
    return results


def main():
    set_seed(SEED)

    for path in (DATASET_DIR, TRAIN_LABELS, VALIDATION_LABELS, SELECTION_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    selection = load_selection()
    train_dataset = OCRDataset(
        labels_path=TRAIN_LABELS, images_dir=DATASET_DIR, image_height=64
    )
    val_dataset = OCRDataset(
        labels_path=VALIDATION_LABELS, images_dir=DATASET_DIR, image_height=64
    )

    train_subset, train_eval_loader, train_indices = make_loader(
        train_dataset, selection["train_samples"], shuffle=False
    )
    _, val_loader, val_indices = make_loader(
        val_dataset, selection["validation_samples"], shuffle=False
    )

    train_categories = {
        int(s["dataset_index"]): s["category"] for s in selection["train_samples"]
    }
    val_categories = {
        int(s["dataset_index"]): s["category"] for s in selection["validation_samples"]
    }

    shared_batches = make_shared_batches(len(train_subset))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("NURSERY OCR - CONTROLLED CRNN / LAYERNORM A/B TEST")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES} ({len(CHARACTERS)} characters + CTC blank)")
    print(f"Train / validation: {len(train_indices)} / {len(val_indices)}")
    print(f"Batch size: {BATCH_SIZE} | LR: {LEARNING_RATE} | Steps: {MAX_STEPS}")
    print(f"Evaluation interval: {EVALUATION_INTERVAL} | Clip: {GRADIENT_CLIP}")
    print(f"Seed: {SEED}")
    print(f"New output directory: {OUTPUT_ROOT}")

    # Initialize baseline, then copy every shared parameter into LayerNorm.
    # This avoids accidentally changing LSTM initialization because LayerNorm
    # itself consumes RNG state during construction.
    set_seed(SEED)
    baseline = CRNN(num_classes=NUM_CLASSES)
    set_seed(SEED)
    layer_norm = CRNNLayerNorm(num_classes=NUM_CLASSES)

    load_result = layer_norm.load_state_dict(baseline.state_dict(), strict=False)
    expected_missing = {"sequence_norm.weight", "sequence_norm.bias"}
    if set(load_result.missing_keys) != expected_missing or load_result.unexpected_keys:
        raise RuntimeError(
            f"Unexpected shared-weight mapping: missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )

    if baseline.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("Baseline classifier size does not match charset.")
    if layer_norm.classifier.out_features != NUM_CLASSES:
        raise RuntimeError("LayerNorm classifier size does not match charset.")

    baseline = baseline.to(device)
    layer_norm = layer_norm.to(device)

    print("Shared initialization: CNN, projection, LSTM and classifier identical.")
    print("LayerNorm gamma/beta are independently initialized.")
    print(f"Shared batch schedule: {len(shared_batches)} batches.")
    print("The test split is not used.")

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    baseline_result = train_variant(
        "baseline", baseline, train_subset, train_eval_loader, val_loader,
        train_indices, val_indices, train_categories, val_categories,
        shared_batches, device,
    )
    layer_norm_result = train_variant(
        "layer_norm", layer_norm, train_subset, train_eval_loader, val_loader,
        train_indices, val_indices, train_categories, val_categories,
        shared_batches, device,
    )

    comparison = {
        "experiment": EXPERIMENT,
        "dataset_version": DATASET_VERSION,
        "configuration": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_steps": MAX_STEPS,
            "evaluation_interval": EVALUATION_INTERVAL,
            "gradient_clip_norm": GRADIENT_CLIP,
        },
        "same_train_indices": baseline_result["train_indices"] == layer_norm_result["train_indices"],
        "same_validation_indices": baseline_result["validation_indices"] == layer_norm_result["validation_indices"],
        "same_batch_sequence": True,
        "shared_layer_initialization": True,
        "baseline": {
            "best_step": baseline_result["best_step"],
            "train_cer": baseline_result["best_train"]["cer"],
            "validation_cer": baseline_result["best_validation"]["cer"],
            "validation_exact_matches": baseline_result["best_validation"]["exact_matches"],
            "validation_blank_ratio": baseline_result["best_validation"]["blank_ratio"],
            "validation_loss": baseline_result["best_validation"]["loss"],
            "clipping_ratio": baseline_result["clipping_ratio"],
        },
        "layer_norm": {
            "best_step": layer_norm_result["best_step"],
            "train_cer": layer_norm_result["best_train"]["cer"],
            "validation_cer": layer_norm_result["best_validation"]["cer"],
            "validation_exact_matches": layer_norm_result["best_validation"]["exact_matches"],
            "validation_blank_ratio": layer_norm_result["best_validation"]["blank_ratio"],
            "validation_loss": layer_norm_result["best_validation"]["loss"],
            "clipping_ratio": layer_norm_result["clipping_ratio"],
        },
    }
    comparison["validation_cer_delta_layer_norm_minus_baseline"] = (
        comparison["layer_norm"]["validation_cer"]
        - comparison["baseline"]["validation_cer"]
    )
    save_json(OUTPUT_ROOT / "comparison.json", comparison)

    print("\n" + "=" * 72)
    print("A/B TEST COMPLETED")
    print("=" * 72)
    for name in ("baseline", "layer_norm"):
        result = comparison[name]
        print(
            f"{name:10s} | Val CER {result['validation_cer']:.2%} | "
            f"Blank {result['validation_blank_ratio']:.2%} | "
            f"Exact {result['validation_exact_matches']}/64"
        )
    print(
        "CER delta (LayerNorm - Baseline): "
        f"{comparison['validation_cer_delta_layer_norm_minus_baseline']:+.2%}"
    )
    print(f"Report: {OUTPUT_ROOT / 'comparison.json'}")


if __name__ == "__main__":
    main()
