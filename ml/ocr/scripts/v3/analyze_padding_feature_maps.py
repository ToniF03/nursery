from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

RENDERED_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
LABELS_PATH = RENDERED_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2"
    / "normalization_ab/layer_norm/best_model.pt"
)

OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/padding_feature_maps"
JSON_PATH = OUTPUT_DIR / "analysis.json"

SAMPLE_INDICES = [162, 271, 54]
PADDING_DELTAS = [0, 32, 64, 128, 256, 512]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Model and data
# ============================================================

def load_model() -> CRNNLayerNorm:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Device: {DEVICE}")
    return model


def pad_image(image: torch.Tensor, padding_pixels: int) -> torch.Tensor:
    if padding_pixels < 0:
        raise ValueError("padding_pixels must be non-negative")

    # Keep total width divisible by four so CNN time dimensions are clear.
    padding_pixels = ((padding_pixels + 3) // 4) * 4
    if padding_pixels == 0:
        return image

    return F.pad(
        image,
        (0, padding_pixels, 0, 0),
        mode="constant",
        value=1.0,
    )


# ============================================================
# Forward hooks
# ============================================================

def tensor_from_hook_output(output: Any) -> torch.Tensor | None:
    # nn.LSTM returns (sequence_output, (hidden, cell)).
    if isinstance(output, tuple):
        output = output[0]

    if torch.is_tensor(output):
        # Clone because some following modules use inplace operations.
        return output.detach().clone().cpu()

    return None


def register_capture_hooks(model: CRNNLayerNorm):
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            tensor = tensor_from_hook_output(output)
            if tensor is not None:
                captured[name] = tensor
        return hook

    # Capture every operation inside the CNN Sequential module.
    for index, module in enumerate(model.cnn.features):
        handles.append(
            module.register_forward_hook(
                make_hook(f"cnn.features.{index}.{module.__class__.__name__}")
            )
        )

    # Capture the transition from CNN features into sequence features.
    handles.append(model.projection.register_forward_hook(make_hook("projection")))
    handles.append(
        model.projection_activation.register_forward_hook(
            make_hook("projection_activation")
        )
    )
    handles.append(model.sequence_norm.register_forward_hook(make_hook("sequence_norm")))
    handles.append(model.lstm.register_forward_hook(make_hook("lstm")))
    handles.append(model.classifier.register_forward_hook(make_hook("classifier")))

    return captured, handles


# ============================================================
# Comparison helpers
# ============================================================

def valid_axis_length(name: str, original_width: int) -> int | None:
    # CNN feature sequence widths after each operation.
    if name.startswith("cnn.features."):
        index = int(name.split(".")[2])

        if index <= 1:
            return original_width
        if index <= 3:
            return original_width // 2
        return original_width // 4

    # Projection and later layers use the CNN time axis.
    if name in {
        "projection",
        "projection_activation",
        "sequence_norm",
        "lstm",
        "classifier",
    }:
        return original_width // 4

    return None


def compare_activations(
    reference: torch.Tensor,
    current: torch.Tensor,
    valid_length: int,
) -> dict[str, float | int]:
    # Padding changes only the final spatial/time dimension. All other
    # dimensions must remain identical.
    if reference.ndim != current.ndim:
        raise ValueError(
            f"Captured ranks differ: {reference.ndim} vs {current.ndim}"
        )
    if reference.ndim == 4 and reference.shape[:-1] != current.shape[:-1]:
        raise ValueError(
            f"Non-width dimensions differ: {tuple(reference.shape)} vs "
            f"{tuple(current.shape)}"
        )
    if reference.ndim == 3 and (
        reference.shape[0] != current.shape[0]
        or reference.shape[2] != current.shape[2]
    ):
        raise ValueError(
            f"Non-time dimensions differ: {tuple(reference.shape)} vs "
            f"{tuple(current.shape)}"
        )

    # Slice the valid horizontal/time region. Tensor layouts:
    # CNN: [B, C, H, W]; sequence: [B, T, F].
    if reference.ndim == 4:
        reference_valid = reference[..., :valid_length]
        current_valid = current[..., :valid_length]
    elif reference.ndim == 3:
        reference_valid = reference[:, :valid_length, :]
        current_valid = current[:, :valid_length, :]
    else:
        return {
            "mean_absolute_difference": 0.0,
            "max_absolute_difference": 0.0,
            "changed_positions": 0,
            "valid_length": valid_length,
        }

    difference = (current_valid - reference_valid).abs()

    # A position is changed if any channel/height feature differs there.
    if difference.ndim == 4:
        changed = difference.amax(dim=(0, 1, 2)) > 1e-7
    else:
        changed = difference.amax(dim=(0, 2)) > 1e-7

    return {
        "mean_absolute_difference": float(difference.mean().item()),
        "max_absolute_difference": float(difference.max().item()),
        "changed_positions": int(changed.sum().item()),
        "valid_length": int(valid_length),
    }


def position_difference_map(
    reference: torch.Tensor,
    current: torch.Tensor,
    valid_length: int,
):
    if reference.ndim == 4:
        difference = (
            current[..., :valid_length] - reference[..., :valid_length]
        ).abs()
        # Average batch and channels, retaining height and horizontal position.
        return difference.mean(dim=(0, 1)).numpy()

    if reference.ndim == 3:
        difference = (
            current[:, :valid_length, :] - reference[:, :valid_length, :]
        ).abs()
        # Average batch and feature dimensions, retaining time.
        return difference.mean(dim=(0, 2)).numpy()[None, :]

    return None


# ============================================================
# Plotting
# ============================================================

def save_sample_plot(
    sample_index: int,
    layer_names: list[str],
    condition_maps: dict[int, dict[str, Any]],
    output_path: Path,
):
    deltas = [delta for delta in PADDING_DELTAS if delta in condition_maps]
    rows = len(layer_names)
    cols = len(deltas)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.0 * cols, max(2.0, 1.55 * rows)),
        squeeze=False,
    )

    for row, layer_name in enumerate(layer_names):
        for col, delta in enumerate(deltas):
            ax = axes[row][col]
            map_data = condition_maps[delta].get(layer_name)

            if map_data is None:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_axis_off()
                continue

            ax.imshow(map_data, aspect="auto", interpolation="nearest")
            if row == 0:
                ax.set_title(f"+{delta}px", fontsize=9)
            if col == 0:
                ax.set_ylabel(layer_name, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"Sample {sample_index}: absolute activation difference vs. no padding",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Experiment
# ============================================================

def run_experiment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
    )
    model = load_model()

    for index in SAMPLE_INDICES:
        if index < 0 or index >= len(dataset):
            raise IndexError(
                f"Sample index {index} outside dataset of length {len(dataset)}"
            )

    all_results = {
        "experiment": "padding_feature_map_analysis",
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(LABELS_PATH),
        "sample_indices": SAMPLE_INDICES,
        "padding_deltas": PADDING_DELTAS,
        "padding_value": 1.0,
        "device": str(DEVICE),
        "samples": [],
    }

    for sample_index in SAMPLE_INDICES:
        sample = dataset[sample_index]
        image = sample["image"].unsqueeze(0).to(DEVICE)
        original_width = int(sample["width"])

        valid_sequence_length = original_width // 4
        reference_activations = None
        layer_names = []
        condition_maps: dict[int, dict[str, Any]] = {}
        sample_result = {
            "sample_index": sample_index,
            "raw_text": sample.get("raw_text", ""),
            "normalized_text": sample["text"],
            "original_width": original_width,
            "valid_sequence_length": valid_sequence_length,
            "conditions": [],
        }

        print("\n" + "=" * 76)
        print(
            f"Sample {sample_index} | width={original_width} | "
            f"valid T={valid_sequence_length}"
        )
        print("Reference:", repr(sample["text"]))

        for delta in PADDING_DELTAS:
            padded_image = pad_image(image, delta)
            widths = torch.tensor(
                [original_width],
                dtype=torch.long,
                device=DEVICE,
            )

            captured, handles = register_capture_hooks(model)
            try:
                with torch.inference_mode():
                    log_probs = model(padded_image, widths)
            finally:
                for handle in handles:
                    handle.remove()

            prediction = ctc_greedy_decode(
                log_probs,
                torch.tensor([valid_sequence_length], dtype=torch.long),
            )[0]

            if reference_activations is None:
                reference_activations = {
                    name: tensor.clone()
                    for name, tensor in captured.items()
                }
                layer_names = list(reference_activations.keys())
                condition_maps[delta] = {
                    name: None for name in layer_names
                }
                layer_metrics = {
                    name: {
                        "mean_absolute_difference": 0.0,
                        "max_absolute_difference": 0.0,
                        "changed_positions": 0,
                        "valid_length": valid_axis_length(name, original_width),
                    }
                    for name in layer_names
                }
                reference_prediction = prediction
            else:
                layer_metrics = {}
                maps = {}

                for name in layer_names:
                    valid_length = valid_axis_length(name, original_width)
                    if valid_length is None:
                        continue

                    metrics = compare_activations(
                        reference_activations[name],
                        captured[name],
                        valid_length,
                    )
                    layer_metrics[name] = metrics
                    maps[name] = position_difference_map(
                        reference_activations[name],
                        captured[name],
                        valid_length,
                    )

                condition_maps[delta] = maps

            condition_result = {
                "padding_pixels": delta,
                "padded_width": int(padded_image.shape[-1]),
                "prediction": prediction,
                "prediction_changed": prediction != reference_prediction,
                "layers": layer_metrics,
            }
            sample_result["conditions"].append(condition_result)

            print(
                f"\nPadding +{delta:3d}px | prediction changed: "
                f"{prediction != reference_prediction}"
            )
            for name, metrics in layer_metrics.items():
                print(
                    f"  {name:42s} "
                    f"mean={metrics['mean_absolute_difference']:.8e} "
                    f"max={metrics['max_absolute_difference']:.8e} "
                    f"changed positions={metrics['changed_positions']}"
                )

        plot_path = OUTPUT_DIR / f"sample_{sample_index}_heatmaps.png"
        save_sample_plot(
            sample_index,
            layer_names,
            condition_maps,
            plot_path,
        )
        sample_result["heatmap"] = str(plot_path)
        all_results["samples"].append(sample_result)

    with JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print("Analysis complete.")
    print("JSON:", JSON_PATH)
    print("Heatmaps:", OUTPUT_DIR)


if __name__ == "__main__":
    run_experiment()
