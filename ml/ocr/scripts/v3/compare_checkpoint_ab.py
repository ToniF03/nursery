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

CHECKPOINTS = {
    "baseline": (
        ROOT_DIR
        / "ml/ocr/checkpoints/learning_rate_comparison/"
        "lr_0_0005/final_model.pt"
    ),
    "layer_norm": (
        ROOT_DIR
        / "ml/ocr/checkpoints/v3_3_2/normalization_ab/"
        "layer_norm/best_model.pt"
    ),
}

OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/checkpoint_ab"
BATCH_SIZE = 8


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def edit_distance(reference: list, hypothesis: list) -> int:
    previous = list(range(len(hypothesis) + 1))

    for i, ref_item in enumerate(reference, start=1):
        current = [i]

        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,          # deletion
                    current[j - 1] + 1,       # insertion
                    previous[j - 1] + (ref_item != hyp_item),
                )
            )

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
        raise ValueError(
            "selection.json is not for dataset version v3_3_2."
        )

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

    # Verify that selection.json still points to the same records.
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

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    return loader, indices


# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------

def load_model(name: str, device: torch.device):
    checkpoint_path = CHECKPOINTS[name]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError(
            f"{name}: checkpoint has no model_state_dict."
        )

    if name == "baseline":
        model = CRNN(num_classes=NUM_CLASSES)
    elif name == "layer_norm":
        model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model: {name}")

    classifier_shape = tuple(state_dict["classifier.weight"].shape)
    if classifier_shape[0] != NUM_CLASSES:
        raise ValueError(
            f"{name}: checkpoint has {classifier_shape[0]} output classes, "
            f"but current charset expects {NUM_CLASSES}."
        )

    # The LayerNorm checkpoint stores its vocabulary; verify it exactly.
    saved_characters = checkpoint.get("characters")
    if saved_characters is not None and list(saved_characters) != CHARACTERS:
        raise ValueError(
            f"{name}: checkpoint character order differs from current CHARACTERS."
        )

    # The legacy checkpoint does not store its charset. We can verify shape,
    # but not prove its historical character-to-ID mapping from this file.
    if saved_characters is None:
        print(
            f"WARNING: {name} checkpoint contains no charset metadata. "
            "Its historical character order cannot be verified."
        )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print(
        f"Loaded {name}: "
        f"step={checkpoint.get('step', checkpoint.get('epoch', 'unknown'))}, "
        f"parameters={sum(p.numel() for p in model.parameters()):,}"
    )

    if name == "layer_norm":
        stored_indices = checkpoint.get("validation_indices")
        if stored_indices is not None:
            if list(map(int, stored_indices)) != indices_for_checkpoint_check:
                raise ValueError(
                    "The LayerNorm checkpoint validation_indices do not "
                    "match selection.json order."
                )

    return model, checkpoint


# Filled immediately before loading models, so the LayerNorm checkpoint's
# stored validation indices can be compared with the selected subset.
indices_for_checkpoint_check: list[int] = []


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
    global indices_for_checkpoint_check

    for path in (DATASET_DIR, VALIDATION_LABELS, SELECTION_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Current charset: {len(CHARACTERS)} characters + blank = {NUM_CLASSES}")

    loader, indices = load_validation_subset()
    indices_for_checkpoint_check = indices

    print(f"Validation subset: {len(indices)} samples")
    print(f"Batch size: {BATCH_SIZE}")
    print("Both models will receive the same samples in the same batch order.\n")

    results = {}
    all_examples = {}

    for name in ("baseline", "layer_norm"):
        print(f"\nEvaluating {name}...")
        model, _ = load_model(name, device)
        metrics, examples = evaluate_model(
            name, model, loader, indices, device
        )
        results[name] = metrics
        all_examples[name] = examples

        print(
            f"{name:10s} | CER={metrics['cer']:.2%} "
            f"| WER={metrics['wer']:.2%} "
            f"| blank={metrics['blank_ratio']:.2%} "
            f"| exact={metrics['exact_matches']}/{metrics['samples']}"
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison = {
        "dataset_version": "v3_3_2",
        "selection_path": str(SELECTION_PATH),
        "validation_indices": indices,
        "batch_size": BATCH_SIZE,
        "results": results,
        "cer_delta_layer_norm_minus_baseline": (
            results["layer_norm"]["cer"] - results["baseline"]["cer"]
        ),
        "wer_delta_layer_norm_minus_baseline": (
            results["layer_norm"]["wer"] - results["baseline"]["wer"]
        ),
        "note": (
            "The legacy baseline checkpoint contains no charset metadata. "
            "Its output dimension matches, but its historical character-ID "
            "mapping cannot be proven from the checkpoint."
        ),
    }

    json_path = OUTPUT_DIR / "checkpoint_ab_comparison.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "checkpoint_ab_examples.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset_index",
                "reference",
                "baseline_prediction",
                "baseline_errors",
                "layer_norm_prediction",
                "layer_norm_errors",
                "same_prediction",
            ],
        )
        writer.writeheader()

        baseline_by_index = {
            item["dataset_index"]: item for item in all_examples["baseline"]
        }
        layer_norm_by_index = {
            item["dataset_index"]: item for item in all_examples["layer_norm"]
        }

        for index in indices:
            base = baseline_by_index[index]
            norm = layer_norm_by_index[index]

            writer.writerow({
                "dataset_index": index,
                "reference": base["reference"],
                "baseline_prediction": base["prediction"],
                "baseline_errors": base["character_errors"],
                "layer_norm_prediction": norm["prediction"],
                "layer_norm_errors": norm["character_errors"],
                "same_prediction": (
                    base["prediction"] == norm["prediction"]
                ),
            })

    print("\n" + "=" * 68)
    print("CHECKPOINT A/B COMPARISON")
    print("=" * 68)
    for name in ("baseline", "layer_norm"):
        metric = results[name]
        print(
            f"{name:10s} | CER {metric['cer']:.2%} "
            f"| WER {metric['wer']:.2%} "
            f"| blank {metric['blank_ratio']:.2%} "
            f"| exact {metric['exact_matches']}/{metric['samples']}"
        )

    print(
        "CER delta (LayerNorm - baseline): "
        f"{comparison['cer_delta_layer_norm_minus_baseline']:+.2%}"
    )
    print(f"\nJSON report: {json_path}")
    print(f"Per-sample CSV: {csv_path}")


if __name__ == "__main__":
    main()
