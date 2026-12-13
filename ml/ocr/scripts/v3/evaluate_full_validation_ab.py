from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

CHECKPOINTS = {
    "controlled_baseline": {
        "path": (
            ROOT_DIR / "ml/ocr/checkpoints/v3_3_2/normalization_ab/"
            "baseline/best_model.pt"
        ),
        "architecture": "baseline",
    },
    "layer_norm": {
        "path": (
            ROOT_DIR / "ml/ocr/checkpoints/v3_3_2/normalization_ab/"
            "layer_norm/best_model.pt"
        ),
        "architecture": "layer_norm",
    },
}

BATCH_SIZE = 16
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/full_validation_ab"


def edit_distance(reference: list, hypothesis: list) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_item != hyp_item),
            ))
        previous = current
    return previous[-1]


def calculate_metrics(references: list[str], predictions: list[str]) -> dict:
    char_errors = 0
    reference_chars = 0
    word_errors = 0
    reference_words = 0
    exact_matches = 0

    for reference, prediction in zip(references, predictions):
        char_errors += edit_distance(list(reference), list(prediction))
        reference_chars += len(reference)
        ref_words = reference.split()
        pred_words = prediction.split()
        word_errors += edit_distance(ref_words, pred_words)
        reference_words += len(ref_words)
        exact_matches += int(reference == prediction)

    count = len(references)
    return {
        "samples": count,
        "character_errors": char_errors,
        "reference_characters": reference_chars,
        "cer": char_errors / max(reference_chars, 1),
        "word_errors": word_errors,
        "reference_words": reference_words,
        "wer": word_errors / max(reference_words, 1),
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / max(count, 1),
        "average_prediction_length": (
            sum(map(len, predictions)) / max(count, 1)
        ),
        "average_reference_length": (
            sum(map(len, references)) / max(count, 1)
        ),
    }


def load_model(name: str, device: torch.device):
    config = CHECKPOINTS[name]
    path = config["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError(f"{name}: checkpoint has no model_state_dict.")

    model = (
        CRNN(num_classes=NUM_CLASSES)
        if config["architecture"] == "baseline"
        else CRNNLayerNorm(num_classes=NUM_CLASSES)
    )

    if tuple(state_dict["classifier.weight"].shape)[0] != NUM_CLASSES:
        raise ValueError(f"{name}: classifier output dimension mismatch.")

    saved_characters = checkpoint.get("characters")
    if saved_characters is None:
        raise ValueError(f"{name}: checkpoint has no charset metadata.")
    if list(saved_characters) != CHARACTERS:
        raise ValueError(f"{name}: checkpoint charset differs from current charset.")

    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    print(
        f"Loaded {name}: step={checkpoint.get('step', 'unknown')}, "
        f"parameters={sum(p.numel() for p in model.parameters()):,}"
    )
    return model, checkpoint


def evaluate(name, model, loader, device):
    references = []
    predictions_all = []
    rows = []
    blank_steps = 0
    total_steps = 0
    sample_index = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"]
            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            argmax = log_probs.argmax(dim=2)

            for batch_i, (reference, prediction) in enumerate(
                zip(batch["texts"], predictions)
            ):
                valid_length = int(input_lengths[batch_i].item())
                tokens = argmax[:valid_length, batch_i]
                blank_steps += int((tokens == 0).sum().item())
                total_steps += valid_length

                errors = edit_distance(list(reference), list(prediction))
                references.append(reference)
                predictions_all.append(prediction)
                rows.append({
                    "dataset_index": sample_index,
                    "reference": reference,
                    "prediction": prediction,
                    "character_errors": errors,
                    "exact_match": reference == prediction,
                })
                sample_index += 1

    metrics = calculate_metrics(references, predictions_all)
    metrics["blank_ratio"] = blank_steps / max(total_steps, 1)
    metrics["blank_steps"] = blank_steps
    metrics["total_steps"] = total_steps
    return metrics, rows


def main():
    if not VALIDATION_LABELS.is_file():
        raise FileNotFoundError(VALIDATION_LABELS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Charset: {len(CHARACTERS)} characters + blank = {NUM_CLASSES}")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    print(f"Full validation set: {len(dataset)} samples")
    print(f"Batch size: {BATCH_SIZE}")
    print("Both models use the complete validation set in identical order.\n")

    results = {}
    predictions_by_model = {}

    for name in CHECKPOINTS:
        print(f"\nEvaluating {name}...")
        model, checkpoint = load_model(name, device)
        metrics, rows = evaluate(name, model, loader, device)
        results[name] = metrics
        predictions_by_model[name] = rows
        print(
            f"{name:20s} | CER={metrics['cer']:.2%} "
            f"| WER={metrics['wer']:.2%} "
            f"| blank={metrics['blank_ratio']:.2%} "
            f"| exact={metrics['exact_matches']}/{metrics['samples']}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_rows = predictions_by_model["controlled_baseline"]
    norm_rows = predictions_by_model["layer_norm"]
    if len(base_rows) != len(norm_rows):
        raise RuntimeError("Model outputs have different sample counts.")

    improved = sum(
        n["character_errors"] < b["character_errors"]
        for b, n in zip(base_rows, norm_rows)
    )
    worsened = sum(
        n["character_errors"] > b["character_errors"]
        for b, n in zip(base_rows, norm_rows)
    )
    unchanged = len(base_rows) - improved - worsened

    comparison = {
        "dataset_version": "v3_3_2",
        "validation_samples": len(dataset),
        "batch_size": BATCH_SIZE,
        "checkpoint_metadata": {
            name: {
                "path": str(config["path"]),
                "architecture": config["architecture"],
            }
            for name, config in CHECKPOINTS.items()
        },
        "results": results,
        "per_sample_comparison": {
            "layer_norm_improved_samples": improved,
            "layer_norm_worsened_samples": worsened,
            "equal_character_error_samples": unchanged,
        },
        "cer_delta_layer_norm_minus_controlled_baseline": (
            results["layer_norm"]["cer"]
            - results["controlled_baseline"]["cer"]
        ),
        "wer_delta_layer_norm_minus_controlled_baseline": (
            results["layer_norm"]["wer"]
            - results["controlled_baseline"]["wer"]
        ),
    }

    json_path = OUTPUT_DIR / "full_validation_ab.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "full_validation_ab_examples.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "dataset_index", "reference",
            "baseline_prediction", "baseline_errors",
            "layer_norm_prediction", "layer_norm_errors",
            "layer_norm_improved",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for base, norm in zip(base_rows, norm_rows):
            writer.writerow({
                "dataset_index": base["dataset_index"],
                "reference": base["reference"],
                "baseline_prediction": base["prediction"],
                "baseline_errors": base["character_errors"],
                "layer_norm_prediction": norm["prediction"],
                "layer_norm_errors": norm["character_errors"],
                "layer_norm_improved": (
                    norm["character_errors"] < base["character_errors"]
                ),
            })

    print("\n" + "=" * 76)
    print("FULL VALIDATION A/B COMPARISON")
    print("=" * 76)
    for name, metric in results.items():
        print(
            f"{name:20s} | CER {metric['cer']:.2%} "
            f"| WER {metric['wer']:.2%} "
            f"| blank {metric['blank_ratio']:.2%} "
            f"| exact {metric['exact_matches']}/{metric['samples']}"
        )
    print(
        "\nPer-sample character errors: "
        f"improved={improved}, worsened={worsened}, unchanged={unchanged}"
    )
    print(
        "CER delta (LayerNorm - baseline): "
        f"{comparison['cer_delta_layer_norm_minus_controlled_baseline']:+.2%}"
    )
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")


if __name__ == "__main__":
    main()
