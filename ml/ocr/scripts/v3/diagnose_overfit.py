from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from ml.ocr.config.charset import (
    BLANK_ID, CHARACTERS, CHAR_TO_ID, ID_TO_CHAR, NUM_CLASSES,
    encode_text, normalize_ocr_text,
)
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# Configuration
SEED = 42
LEARNING_RATE = 0.0005
MAX_STEPS = 3000
EVALUATION_INTERVAL = 25
GRADIENT_CLIP_NORM = 5.0
BATCH_SIZES = (8, 16)
DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
TRAIN_LABELS = DATASET_DIR / "train.jsonl"
SELECTION_PATH = Path("ml/ocr/results/v3_3_2/generalization_32/selection.json")
OUTPUT_DIR = Path("ml/ocr/results/v3_3_2/batch_diagnostic")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j - 1] + (ref_char != hyp_char),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1]


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result = dict(batch)
    result["images"] = batch["images"].to(device)
    result["targets"] = batch["targets"].to(device)
    return result


def evaluate(model, batch, criterion, device) -> dict[str, Any]:
    model.eval()
    current = move_batch(batch, device)
    with torch.inference_mode():
        log_probs = model(current["images"], current["widths"])
        loss = criterion(log_probs, current["targets"], current["widths"], current["target_lengths"])
        input_lengths = model.output_lengths(current["widths"])
        predictions = ctc_greedy_decode(log_probs, input_lengths)
        predicted_classes = log_probs.argmax(dim=2)
        total_steps = int(input_lengths.sum().item())
        blank_steps = sum(
            int((predicted_classes[:length, i] == BLANK_ID).sum().item())
            for i, length in enumerate(input_lengths.tolist())
        )
        blank_mean_probability = float(
            log_probs.exp()[:, :, BLANK_ID].mean().item()
        )

    errors = 0
    characters = 0
    exact = 0
    examples = []
    for target, prediction in zip(current["texts"], predictions):
        distance = edit_distance(target, prediction)
        errors += distance
        characters += len(target)
        exact += int(target == prediction)
        examples.append({
            "target": target,
            "prediction": prediction,
            "errors": distance,
            "exact_match": target == prediction,
        })
    return {
        "loss": float(loss.item()),
        "cer": errors / max(characters, 1),
        "exact_matches": exact,
        "samples": len(current["texts"]),
        "blank_ratio": blank_steps / max(total_steps, 1),
        "blank_mean_probability": blank_mean_probability,
        "examples": examples,
    }


def inspect_charset_and_samples(dataset, records) -> dict[str, Any]:
    if BLANK_ID != 0:
        raise RuntimeError(f"Expected blank ID 0, got {BLANK_ID}.")
    if len(CHAR_TO_ID) != len(CHARACTERS) or NUM_CLASSES != len(CHARACTERS) + 1:
        raise RuntimeError("Charset size / NUM_CLASSES mismatch.")
    for char, token_id in CHAR_TO_ID.items():
        if not (1 <= token_id < NUM_CLASSES) or ID_TO_CHAR.get(token_id) != char:
            raise RuntimeError(f"Invalid charset mapping for {char!r} -> {token_id}.")

    samples = []
    for record in records:
        idx = int(record["dataset_index"])
        item = dataset[idx]
        normalized = normalize_ocr_text(item["text"])
        encoded = encode_text(normalized)
        if not encoded or any(token == BLANK_ID for token in encoded):
            raise RuntimeError(f"Invalid/blank target at dataset index {idx}.")
        if any(token < 1 or token >= NUM_CLASSES for token in encoded):
            raise RuntimeError(f"Out-of-range target ID at dataset index {idx}.")

        input_length = int(item["width"]) // 4
        repeated = sum(a == b for a, b in zip(encoded, encoded[1:]))
        minimum_steps = len(encoded) + repeated
        if input_length < minimum_steps:
            raise RuntimeError(
                f"CTC-infeasible sample {idx}: input={input_length}, minimum={minimum_steps}."
            )
        samples.append({
            "dataset_index": idx,
            "category": record.get("category"),
            "text": normalized,
            "target_length": len(encoded),
            "input_length": input_length,
            "minimum_ctc_steps": minimum_steps,
            "target_to_input_ratio": len(encoded) / input_length,
            "minimum_to_input_ratio": minimum_steps / input_length,
            "width": int(item["width"]),
            "group_id": record.get("group_id"),
            "template_family_id": record.get("template_family_id"),
        })

    ratios = [sample["minimum_to_input_ratio"] for sample in samples]
    return {
        "blank_id": BLANK_ID,
        "num_characters": len(CHARACTERS),
        "num_classes": NUM_CLASSES,
        "charset_round_trip_checks": len(CHAR_TO_ID),
        "sample_count": len(samples),
        "ctc_minimum_ratio_min": min(ratios),
        "ctc_minimum_ratio_mean": sum(ratios) / len(ratios),
        "ctc_minimum_ratio_max": max(ratios),
        "samples": samples,
    }


def run_fixed_batch(batch_size, batch, device) -> dict[str, Any]:
    # Identical initialization and dropout RNG at the start of each condition.
    set_seed(SEED)
    model = CRNN(num_classes=NUM_CLASSES).to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    initial = evaluate(model, batch, criterion, device)
    history = [{"step": 0, **{k: v for k, v in initial.items() if k != "examples"}}]

    print(
        f"\n[Batch {batch_size}] initial | loss={initial['loss']:.4f} "
        f"CER={initial['cer']:.2%} exact={initial['exact_matches']}/{batch_size} "
        f"blank={initial['blank_ratio']:.2%}"
    )

    for step in range(1, MAX_STEPS + 1):
        model.train()
        current = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        log_probs = model(current["images"], current["widths"])
        loss = criterion(log_probs, current["targets"], current["widths"], current["target_lengths"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at batch={batch_size}, step={step}.")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()

        if step % EVALUATION_INTERVAL == 0 or step == 1 or step == MAX_STEPS:
            metrics = evaluate(model, batch, criterion, device)
            history.append({
                "step": step,
                **{k: v for k, v in metrics.items() if k != "examples"},
                "gradient_norm_before_clipping": float(gradient_norm.item()),
            })
            print(
                f"[Batch {batch_size}] step {step:4d}/{MAX_STEPS} | "
                f"loss={metrics['loss']:.4f} CER={metrics['cer']:.2%} "
                f"exact={metrics['exact_matches']}/{batch_size} "
                f"blank={metrics['blank_ratio']:.2%} "
                f"blank_P={metrics['blank_mean_probability']:.2%} "
                f"grad={gradient_norm.item():.3f}"
            )
            if metrics["exact_matches"] == batch_size:
                print(f"[Batch {batch_size}] All samples memorized at step {step}.")
                break

    return {
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "steps_completed": history[-1]["step"],
        "initial": initial,
        "final": evaluate(model, batch, criterion, device),
        "history": history,
    }


def main() -> None:
    set_seed(SEED)
    for path in (DATASET_DIR, TRAIN_LABELS, SELECTION_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    with SELECTION_PATH.open("r", encoding="utf-8") as file:
        selection = json.load(file)
    if selection.get("dataset_version") != "v3_3_2":
        raise RuntimeError(f"Expected v3_3_2, got {selection.get('dataset_version')!r}.")

    records = selection.get("train_samples", [])
    if len(records) < max(BATCH_SIZES):
        raise RuntimeError(f"Need at least {max(BATCH_SIZES)} selected samples; got {len(records)}.")

    dataset = OCRDataset(TRAIN_LABELS, DATASET_DIR, image_height=64)
    for record in records:
        idx = int(record["dataset_index"])
        source = dataset.samples[idx]
        if source["image"] != record["image"] or source["text"] != record["text"]:
            raise RuntimeError(f"selection.json mismatch at dataset index {idx}.")

    preflight = inspect_charset_and_samples(dataset, records)
    batches = {}
    for batch_size in BATCH_SIZES:
        indices = [int(record["dataset_index"]) for record in records[:batch_size]]
        subset = Subset(dataset, indices)
        batches[batch_size] = collate_ocr_batch([subset[i] for i in range(len(subset))])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print("NURSERY OCR - FIXED-BATCH OVERFIT DIAGNOSTIC")
    print("=" * 76)
    print(f"Device: {device} | Charset: {len(CHARACTERS)} chars / {NUM_CLASSES} classes")
    print(f"LR: {LEARNING_RATE} | Max steps: {MAX_STEPS} | Batch sizes: {BATCH_SIZES}")
    print(
        "CTC minimum/input ratio: "
        f"min={preflight['ctc_minimum_ratio_min']:.3f}, "
        f"mean={preflight['ctc_minimum_ratio_mean']:.3f}, "
        f"max={preflight['ctc_minimum_ratio_max']:.3f}"
    )

    results = {
        "experiment": "fixed_batch_overfit_diagnostic",
        "dataset_version": "v3_3_2",
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "max_steps": MAX_STEPS,
        "evaluation_interval": EVALUATION_INTERVAL,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "device": str(device),
        "charset_and_ctc_preflight": preflight,
        "runs": [],
    }
    for batch_size in BATCH_SIZES:
        results["runs"].append(run_fixed_batch(batch_size, batches[batch_size], device))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "fixed_batch_diagnostic.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 76)
    for run in results["runs"]:
        final = run["final"]
        print(
            f"Batch {run['batch_size']:2d}: CER={final['cer']:.2%}, "
            f"exact={final['exact_matches']}/{run['batch_size']}, "
            f"blank={final['blank_ratio']:.2%}, steps={run['steps_completed']}"
        )
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()
