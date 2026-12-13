from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ------------------------------------------------------------
# Paths and configuration
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
SELECTION_PATH = (
    ROOT_DIR / "ml/ocr/results/v3_3_2/generalization_32/selection.json"
)

# Three checkpoints:
# 1) Legacy LR run: historical reference, charset metadata may be missing.
# 2) Controlled baseline: baseline arm of the normalization A/B experiment.
# 3) LayerNorm: LayerNorm arm of the same controlled experiment.
MODELS = {
    "legacy_baseline": {
        "path": (
            ROOT_DIR / "ml/ocr/checkpoints/learning_rate_comparison/"
            "lr_0_0005/final_model.pt"
        ),
        "architecture": "baseline",
    },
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

OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/checkpoint_ab_three_way"
BATCH_SIZE = 8


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Dataset selection
# ------------------------------------------------------------

def load_validation_subset():
    if not VALIDATION_LABELS.is_file():
        raise FileNotFoundError(VALIDATION_LABELS)
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(SELECTION_PATH)

    with SELECTION_PATH.open("r", encoding="utf-8") as file:
        selection = json.load(file)

    if selection.get("dataset_version") != "v3_3_2":
        raise ValueError("selection.json is not for dataset version v3_3_2.")

    selected_samples = selection.get("validation_samples", [])
    if len(selected_samples) != 64:
        raise ValueError(
            f"Expected exactly 64 validation samples, got {len(selected_samples)}."
        )

    indices = [int(sample["dataset_index"]) for sample in selected_samples]
    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    for sample in selected_samples:
        index = int(sample["dataset_index"])
        source = dataset.samples[index]
        if (
            source["image"] != sample["image"]
            or source["text"] != sample["text"]
        ):
            raise RuntimeError(
                "selection.json no longer matches validation.jsonl "
                f"at dataset index {index}."
            )

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    return loader, indices


# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------

def load_model(name: str, expected_indices: list[int], device: torch.device):
    config = MODELS[name]
    checkpoint_path = config["path"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing {name} checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError(f"{name}: checkpoint has no model_state_dict.")

    if config["architecture"] == "baseline":
        model = CRNN(num_classes=NUM_CLASSES)
    elif config["architecture"] == "layer_norm":
        model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    else:
        raise ValueError(f"Unknown architecture for {name}")

    classifier_shape = tuple(state_dict["classifier.weight"].shape)
    if classifier_shape[0] != NUM_CLASSES:
        raise ValueError(
            f"{name}: checkpoint has {classifier_shape[0]} output classes, "
            f"current charset expects {NUM_CLASSES}."
        )

    saved_characters = checkpoint.get("characters")
    if saved_characters is not None:
        if list(saved_characters) != CHARACTERS:
            raise ValueError(
                f"{name}: stored character order differs from current CHARACTERS."
            )
    else:
        print(
            f"WARNING: {name} has no charset metadata; historical "
            "character-ID order cannot be verified."
        )

    stored_indices = checkpoint.get("validation_indices")
    if stored_indices is not None:
        if list(map(int, stored_indices)) != expected_indices:
            raise ValueError(
                f"{name}: checkpoint validation_indices do not match "
                "the selected 64-sample order."
            )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print(
        f"Loaded {name}: "
        f"step={checkpoint.get('step', checkpoint.get('epoch', 'unknown'))}, "
        f"parameters={sum(p.numel() for p in model.parameters()):,}"
    )
    return model, checkpoint


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

def evaluate_model(name, model, loader, indices, device):
    references = []
    predictions_all = []
    per_sample = []
    blank_steps = 0
    total_steps = 0
    cursor = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            widths = batch["widths"]
            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            argmax = log_probs.argmax(dim=2)

            for batch_index, (reference, prediction) in enumerate(
                zip(batch["texts"], predictions)
            ):
                valid_length = int(input_lengths[batch_index].item())
                tokens = argmax[:valid_length, batch_index]
                blank_steps += int((tokens == 0).sum().item())
                total_steps += valid_length

                dataset_index = indices[cursor]
                cursor += 1
                references.append(reference)
                predictions_all.append(prediction)
                per_sample.append({
                    "dataset_index": dataset_index,
                    "reference": reference,
                    "prediction": prediction,
                    "character_errors": edit_distance(
                        list(reference), list(prediction)
                    ),
                    "exact_match": reference == prediction,
                })

    if cursor != len(indices):
        raise RuntimeError(
            f"{name}: evaluated {cursor} samples, expected {len(indices)}."
        )

    metrics = calculate_metrics(references, predictions_all)
    metrics["blank_ratio"] = blank_steps / max(total_steps, 1)
    metrics["blank_steps"] = blank_steps
    metrics["total_steps"] = total_steps
    return metrics, per_sample


def main():
    for path in (DATASET_DIR, VALIDATION_LABELS, SELECTION_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Current charset: {len(CHARACTERS)} characters + blank = {NUM_CLASSES}")

    loader, indices = load_validation_subset()
    print(f"Validation subset: {len(indices)} samples")
    print(f"Batch size: {BATCH_SIZE}")
    print("All three models use the same samples and batch order.\n")

    results = {}
    all_examples = {}
    checkpoint_metadata = {}

    for name in MODELS:
        print(f"\nEvaluating {name}...")
        model, checkpoint = load_model(name, indices, device)
        metrics, examples = evaluate_model(name, model, loader, indices, device)
        results[name] = metrics
        all_examples[name] = examples
        checkpoint_metadata[name] = {
            "path": str(MODELS[name]["path"]),
            "architecture": MODELS[name]["architecture"],
            "step": checkpoint.get("step", checkpoint.get("epoch")),
            "has_charset_metadata": checkpoint.get("characters") is not None,
            "has_validation_indices": checkpoint.get("validation_indices") is not None,
        }

        print(
            f"{name:20s} | CER={metrics['cer']:.2%} "
            f"| WER={metrics['wer']:.2%} "
            f"| blank={metrics['blank_ratio']:.2%} "
            f"| exact={metrics['exact_matches']}/{metrics['samples']}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    controlled_delta = (
        results["layer_norm"]["cer"] - results["controlled_baseline"]["cer"]
    )
    legacy_delta = (
        results["layer_norm"]["cer"] - results["legacy_baseline"]["cer"]
    )

    comparison = {
        "dataset_version": "v3_3_2",
        "selection_path": str(SELECTION_PATH),
        "validation_indices": indices,
        "batch_size": BATCH_SIZE,
        "checkpoint_metadata": checkpoint_metadata,
        "results": results,
        "cer_delta_layer_norm_minus_controlled_baseline": controlled_delta,
        "cer_delta_layer_norm_minus_legacy_baseline": legacy_delta,
        "interpretation_note": (
            "The controlled_baseline vs layer_norm comparison is the primary "
            "architecture comparison because both checkpoints come from the "
            "controlled normalization A/B experiment. The legacy checkpoint "
            "is included for historical context only. Confirm matching training "
            "metadata and charset order before interpreting its score."
        ),
    }

    json_path = OUTPUT_DIR / "checkpoint_three_way_comparison.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "checkpoint_three_way_examples.csv"
    by_model = {
        name: {row["dataset_index"]: row for row in rows}
        for name, rows in all_examples.items()
    }

    fieldnames = ["dataset_index", "reference"]
    for name in MODELS:
        fieldnames.extend([f"{name}_prediction", f"{name}_errors"])
    fieldnames.extend([
        "layer_norm_better_than_controlled_baseline",
        "all_predictions_equal",
    ])

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for index in indices:
            row = {
                "dataset_index": index,
                "reference": by_model["layer_norm"][index]["reference"],
            }
            for name in MODELS:
                item = by_model[name][index]
                row[f"{name}_prediction"] = item["prediction"]
                row[f"{name}_errors"] = item["character_errors"]

            row["layer_norm_better_than_controlled_baseline"] = (
                by_model["layer_norm"][index]["character_errors"]
                < by_model["controlled_baseline"][index]["character_errors"]
            )
            row["all_predictions_equal"] = len({
                by_model[name][index]["prediction"] for name in MODELS
            }) == 1
            writer.writerow(row)

    print("\n" + "=" * 76)
    print("THREE-WAY CHECKPOINT COMPARISON")
    print("=" * 76)
    for name, metric in results.items():
        print(
            f"{name:20s} | CER {metric['cer']:.2%} "
            f"| WER {metric['wer']:.2%} "
            f"| blank {metric['blank_ratio']:.2%} "
            f"| exact {metric['exact_matches']}/{metric['samples']}"
        )

    print(
        "\nPrimary comparison, LayerNorm - controlled baseline CER: "
        f"{controlled_delta:+.2%}"
    )
    print(f"JSON report: {json_path}")
    print(f"Per-sample CSV: {csv_path}")


if __name__ == "__main__":
    main()
