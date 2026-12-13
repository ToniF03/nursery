from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

# Repository root: <repo>/ml/ocr/scripts/v3/<this_file>.py
ROOT_DIR = Path(__file__).resolve().parents[4]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


RENDERED_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = RENDERED_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"
    / "normalization_ab" / "layer_norm" / "best_model.pt"
)
OUTPUT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "batch_padding_detailed_diagnostic.json"
)

BATCH_SIZE = 16
GUARD_VALUES = (0, 8)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_CLASS_DELTAS = 10


def collate_with_global_guard(samples: list[dict], guard_pixels: int) -> dict:
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    widths = [int(sample["width"]) for sample in samples]
    height = int(samples[0]["image"].shape[-2])
    max_width = max(widths) + guard_pixels

    images = torch.ones(
        (len(samples), 1, height, max_width), dtype=torch.float32
    )

    for index, sample in enumerate(samples):
        image = sample["image"]
        width = int(sample["width"])
        if image.shape[-1] != width:
            raise ValueError(
                f"Sample image width mismatch: tensor={image.shape[-1]}, "
                f"metadata={width}"
            )
        images[index, :, :, :width] = image

    return {
        "images": images,
        "widths": torch.tensor(widths, dtype=torch.long),
        "texts": [sample["text"] for sample in samples],
    }


def decode_one(log_probs: torch.Tensor, length: int) -> str:
    tokens = log_probs[:length].argmax(dim=-1).tolist()
    chars = []
    previous = None
    for token in tokens:
        if token != previous and token != BLANK_ID:
            chars.append(ID_TO_CHAR[token])
        previous = token
    return "".join(chars)


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            cost = 0 if ref_char == hyp_char else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
    )
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Device:", DEVICE)
    return model, checkpoint


def _as_batch_time_features(output: Any, batch_size: int, max_time: int):
    """Normalize hooked sequence outputs to [B,T,C], where possible."""
    if isinstance(output, tuple):
        output = output[0]

    if isinstance(output, PackedSequence):
        output, _ = pad_packed_sequence(
            output, batch_first=True, total_length=max_time
        )
        return output

    if not torch.is_tensor(output):
        return None

    # LSTM output may be [B,T,C].
    if output.ndim == 3 and output.shape[0] == batch_size:
        return output[:, :max_time, :]

    # Projection/activation may be [B,C,1,T].
    if output.ndim == 4 and output.shape[0] == batch_size:
        if output.shape[2] == 1:
            return output.squeeze(2).transpose(1, 2)[:, :max_time, :]
        if output.shape[1] == 1:
            return output.squeeze(1)[:, :max_time, :]

    return None


def attach_diagnostic_hooks(model, batch_size: int, max_time: int):
    """Capture intermediate sequence representations for each forward pass."""
    captures = {}
    handles = []

    for name in (
        "projection_activation",
        "sequence_norm",
        "lstm",
        "classifier",
    ):
        module = getattr(model, name, None)
        if module is None:
            continue

        def make_hook(layer_name):
            def hook(_module, _inputs, output):
                normalized = _as_batch_time_features(
                    output, batch_size, max_time
                )
                if normalized is not None:
                    captures[layer_name] = normalized.detach().float().cpu()
            return hook

        handles.append(module.register_forward_hook(make_hook(name)))

    return captures, handles


def evaluate_condition(model, batches, guard_pixels: int):
    result = {
        "guard_pixels": guard_pixels,
        "samples": 0,
        "exact_matches": 0,
        "reference_characters": 0,
        "character_errors": 0,
        "blank_steps": 0,
        "total_steps": 0,
        "predictions": [],
    }

    with torch.inference_mode():
        for batch_number, samples in enumerate(batches, start=1):
            batch = collate_with_global_guard(samples, guard_pixels)
            images = batch["images"].to(DEVICE)
            widths = batch["widths"].to(DEVICE)

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)

            for index, reference in enumerate(batch["texts"]):
                valid_length = int(input_lengths[index].item())
                valid_log_probs = log_probs[:valid_length, index, :]
                prediction = decode_one(valid_log_probs, valid_length)
                errors = edit_distance(reference, prediction)
                argmax_tokens = valid_log_probs.argmax(dim=-1)
                blank_steps = int((argmax_tokens == BLANK_ID).sum().item())

                result["samples"] += 1
                result["exact_matches"] += int(reference == prediction)
                result["reference_characters"] += len(reference)
                result["character_errors"] += errors
                result["blank_steps"] += blank_steps
                result["total_steps"] += valid_length
                result["predictions"].append({
                    "reference": reference,
                    "prediction": prediction,
                    "exact_match": reference == prediction,
                    "edit_distance": errors,
                    "valid_length": valid_length,
                    "blank_steps": blank_steps,
                })

            if batch_number % 10 == 0 or batch_number == len(batches):
                print(
                    f"  guard={guard_pixels}px: "
                    f"batch {batch_number}/{len(batches)}"
                )

    result["cer"] = (
        result["character_errors"] / result["reference_characters"]
        if result["reference_characters"] else 0.0
    )
    result["exact_match_accuracy"] = (
        result["exact_matches"] / result["samples"]
        if result["samples"] else 0.0
    )
    result["blank_ratio"] = (
        result["blank_steps"] / result["total_steps"]
        if result["total_steps"] else 0.0
    )
    return result


def compare_batch(model, samples, global_start_index: int):
    """Compare one fixed batch and return detailed changed-step diagnostics."""
    batch0 = collate_with_global_guard(samples, 0)
    batch8 = collate_with_global_guard(samples, 8)
    widths = batch0["widths"].to(DEVICE)
    max_time = int(model.output_lengths(widths).max().item())
    batch_size = len(samples)

    captures0, handles0 = attach_diagnostic_hooks(model, batch_size, max_time)
    try:
        with torch.inference_mode():
            output0 = model(batch0["images"].to(DEVICE), widths)
    finally:
        for handle in handles0:
            handle.remove()

    captures8, handles8 = attach_diagnostic_hooks(model, batch_size, max_time)
    try:
        with torch.inference_mode():
            output8 = model(batch8["images"].to(DEVICE), widths)
    finally:
        for handle in handles8:
            handle.remove()

    diagnostics = []
    for local_index, sample in enumerate(samples):
        valid_length = int(model.output_lengths(widths)[local_index].item())
        lp0 = output0[:valid_length, local_index, :].float().cpu()
        lp8 = output8[:valid_length, local_index, :].float().cpu()
        abs_diff = (lp0 - lp8).abs()

        tokens0 = lp0.argmax(dim=-1)
        tokens8 = lp8.argmax(dim=-1)
        changed_steps = torch.nonzero(tokens0 != tokens8).flatten().tolist()

        max_flat = int(abs_diff.argmax().item())
        max_t, max_class = divmod(max_flat, abs_diff.shape[-1])

        # Position is approximate because the CNN has horizontal stride 4.
        width = int(sample["width"])
        per_step = []
        for timestep in changed_steps:
            delta = lp8[timestep] - lp0[timestep]
            top_indices = torch.topk(
                delta.abs(), k=min(TOP_CLASS_DELTAS, delta.numel())
            ).indices.tolist()

            old_class = int(tokens0[timestep].item())
            new_class = int(tokens8[timestep].item())
            per_step.append({
                "timestep": timestep,
                "approx_pixels_from_right_edge": max(
                    0, (valid_length - 1 - timestep) * 4
                ),
                "argmax_0px": {
                    "class_id": old_class,
                    "character": "<BLANK>" if old_class == BLANK_ID else ID_TO_CHAR.get(old_class, "<UNKNOWN>"),
                    "log_probability": float(lp0[timestep, old_class]),
                },
                "argmax_8px": {
                    "class_id": new_class,
                    "character": "<BLANK>" if new_class == BLANK_ID else ID_TO_CHAR.get(new_class, "<UNKNOWN>"),
                    "log_probability": float(lp8[timestep, new_class]),
                },
                "argmax_margin_change": float(
                    lp8[timestep, new_class] - lp8[timestep, old_class]
                    - (lp0[timestep, new_class] - lp0[timestep, old_class])
                ),
                "top_absolute_class_deltas": [
                    {
                        "class_id": int(class_id),
                        "character": "<BLANK>" if int(class_id) == 0 else ID_TO_CHAR.get(int(class_id), "<UNKNOWN>"),
                        "log_prob_0px": float(lp0[timestep, class_id]),
                        "log_prob_8px": float(lp8[timestep, class_id]),
                        "delta_8_minus_0": float(delta[class_id]),
                        "absolute_delta": float(abs(delta[class_id])),
                    }
                    for class_id in top_indices
                ],
            })

        layer_diffs = {}
        for layer_name in sorted(set(captures0) & set(captures8)):
            feature0 = captures0[layer_name]
            feature8 = captures8[layer_name]
            if (
                feature0.ndim == 3 and feature8.ndim == 3
                and feature0.shape[0] == batch_size
                and feature8.shape[0] == batch_size
            ):
                common_time = min(
                    valid_length, feature0.shape[1], feature8.shape[1]
                )
                if common_time > 0 and feature0.shape[2] == feature8.shape[2]:
                    feature_diff = (
                        feature0[local_index, :common_time]
                        - feature8[local_index, :common_time]
                    ).abs()
                    layer_diffs[layer_name] = {
                        "mean_absolute_difference": float(feature_diff.mean()),
                        "max_absolute_difference": float(feature_diff.max()),
                        "changed_time_steps": int(
                            (feature_diff.max(dim=1).values > 0).sum()
                        ),
                    }

        if changed_steps or float(abs_diff.max()) > 0:
            diagnostics.append({
                "dataset_index": global_start_index + local_index,
                "reference": sample["text"],
                "image_width_pixels": width,
                "valid_time_steps": valid_length,
                "changed_argmax_steps": len(changed_steps),
                "changed_time_steps": per_step,
                "max_log_probability_difference": {
                    "absolute_delta": float(abs_diff[max_t, max_class]),
                    "timestep": max_t,
                    "approx_pixels_from_right_edge": max(
                        0, (valid_length - 1 - max_t) * 4
                    ),
                    "class_id": max_class,
                    "character": decode_class(max_class),
                    "log_probability_0px": float(lp0[max_t, max_class]),
                    "log_probability_8px": float(lp8[max_t, max_class]),
                },
                "intermediate_layer_differences": layer_diffs,
            })

    return diagnostics


def decode_class(class_id: int) -> str:
    class_id = int(class_id)

    if class_id == 0:
        return "<BLANK>"

    return ID_TO_CHAR.get(class_id, "<UNKNOWN>")


def main():
    print("=" * 76)
    print("NURSERY OCR - DETAILED BATCH PADDING DIAGNOSTIC: 0px vs 8px")
    print("=" * 76)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
        image_height=64,
    )
    model, checkpoint = load_model()

    batches = [
        [dataset[index] for index in range(start, min(start + BATCH_SIZE, len(dataset)))]
        for start in range(0, len(dataset), BATCH_SIZE)
    ]

    print("Dataset:", LABELS_PATH)
    print("Validation samples:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Batches:", len(batches))
    print("Conditions:", GUARD_VALUES)
    print("Padding value: 1.0 (white)")
    print("LSTM widths: original, unpadded image widths")
    print()

    results = {}
    for guard in GUARD_VALUES:
        print(f"Evaluating global batch guard: {guard}px")
        results[str(guard)] = evaluate_condition(model, batches, guard)

    detailed = []
    global_start_index = 0
    for batch_number, samples in enumerate(batches, start=1):
        detailed.extend(compare_batch(model, samples, global_start_index))
        global_start_index += len(samples)
        if batch_number % 10 == 0 or batch_number == len(batches):
            print(f"Detailed comparison: batch {batch_number}/{len(batches)}")

    comparison = {
        "samples_with_any_tensor_or_argmax_difference": len(detailed),
        "samples_with_changed_argmax": sum(
            item["changed_argmax_steps"] > 0 for item in detailed
        ),
        "total_changed_argmax_steps": sum(
            item["changed_argmax_steps"] for item in detailed
        ),
        "detailed_samples": detailed,
    }

    output = {
        "experiment": "batch_global_padding_detailed_diagnostic_0_vs_8",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step", "unknown"),
        "dataset": str(LABELS_PATH),
        "num_validation_samples": len(dataset),
        "batch_size": BATCH_SIZE,
        "batch_order": "sequential, identical in both conditions",
        "guard_values": list(GUARD_VALUES),
        "padding_value": 1.0,
        "padding_definition": (
            "Batch tensor width = maximum original image width in that batch "
            "+ guard_pixels. The same guard is added once to the whole batch."
        ),
        "widths_passed_to_model": "original_unpadded_widths",
        "metrics": results,
        "comparison_0px_vs_8px": comparison,
        "notes": [
            "Right-edge pixel distances are approximate: CNN horizontal stride is 4.",
            "Intermediate hooks capture sequence-shaped outputs when available.",
            "Layer differences are diagnostic and do not by themselves establish causality.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("RESULTS")
    print("=" * 76)
    for guard in GUARD_VALUES:
        item = results[str(guard)]
        print(
            f"{guard}px: CER={item['cer']:.4%} | "
            f"exact={item['exact_matches']}/{item['samples']} | "
            f"blank={item['blank_ratio']:.2%}"
        )

    print("\nDetailed comparison:")
    print("Samples with differences:", comparison["samples_with_any_tensor_or_argmax_difference"])
    print("Samples with argmax changes:", comparison["samples_with_changed_argmax"])
    print("Changed argmax steps:", comparison["total_changed_argmax_steps"])
    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
