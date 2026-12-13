from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

RENDERED_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = RENDERED_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"
    / "normalization_ab" / "layer_norm" / "best_model.pt"
)

INPUT_JSON = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "padding_guard_sweep.json"
)

OUTPUT_JSON = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "padding_stage_diagnostic.json"
)

# Compare the two conditions that produced different outputs:
# original image width (0 px guard) vs 8 px white guard.
GUARDS = (0, 8)

# Include every sample with at least one changed argmax timestep,
# plus a small set of unaffected controls.
NUM_CONTROL_SAMPLES = 8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Helpers
# ============================================================

def load_model() -> CRNNLayerNorm:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Device:", DEVICE)
    return model


def pad_right(image: torch.Tensor, pixels: int) -> torch.Tensor:
    if pixels == 0:
        return image
    return F.pad(image, (0, pixels, 0, 0), mode="constant", value=1.0)


def mean_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    return float((a - b).abs().mean().item())


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    return float((a - b).abs().max().item())


def per_timestep_mean_abs(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """Inputs have shape [T, features] or [T, C, H]."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    dims = tuple(range(1, a.ndim))
    return (a - b).abs().mean(dim=dims).detach().cpu().tolist()


def capture_forward(model, image: torch.Tensor, original_width: int) -> dict:
    """
    Capture intermediate tensors for one image.

    The model receives the ORIGINAL width in both conditions. This keeps
    the packed LSTM sequence length fixed while only the CNN input width
    changes.
    """
    captured: dict[str, torch.Tensor] = {}
    hooks = []

    def save_tensor(name):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                captured[name] = output.detach().clone()
            else:
                raise TypeError(
                    f"{name} returned {type(output).__name__}, expected Tensor"
                )
        return hook

    def save_lstm_directions(_module, _inputs, output):
        # nn.LSTM returns (sequence_output, (h_n, c_n)).
        # With pack_padded_sequence, sequence_output is a PackedSequence.
        sequence_output = output[0]
        if not isinstance(sequence_output, PackedSequence):
            raise TypeError(
                "Expected PackedSequence from LSTM; model packing behavior changed."
            )

        unpacked, lengths = pad_packed_sequence(
            sequence_output,
            batch_first=True,
            total_length=valid_length,
        )
        captured["lstm_combined"] = unpacked.detach().clone()
        captured["lstm_lengths"] = lengths.detach().clone()

        # Bidirectional LSTM output is [B, T, 2 * hidden_size].
        hidden_size = unpacked.shape[-1] // 2
        captured["lstm_forward"] = unpacked[:, :, :hidden_size].detach().clone()
        captured["lstm_backward"] = unpacked[:, :, hidden_size:].detach().clone()

    widths = torch.tensor([original_width], dtype=torch.long)
    valid_length = int(model.output_lengths(widths).item())

    hooks.extend([
        model.cnn.register_forward_hook(save_tensor("cnn")),
        model.projection.register_forward_hook(save_tensor("projection")),
        model.projection_activation.register_forward_hook(
            save_tensor("projection_activation")
        ),
        model.sequence_norm.register_forward_hook(save_tensor("sequence_norm")),
        model.lstm.register_forward_hook(save_lstm_directions),
    ])

    try:
        with torch.inference_mode():
            log_probs = model(
                image.unsqueeze(0).to(DEVICE),
                widths,
            )
    finally:
        for hook in hooks:
            hook.remove()

    captured["log_probs"] = (
        log_probs[:valid_length, 0, :].detach().cpu().clone()
    )

    # Convert all captured tensors to CPU after the forward pass.
    for key, value in list(captured.items()):
        if isinstance(value, torch.Tensor):
            captured[key] = value.detach().cpu()

    return captured


def stage_metrics(a: torch.Tensor, b: torch.Tensor, time_axis: int) -> dict:
    """
    Compare tensors. time_axis identifies the sequence/time dimension.
    The returned profile is the mean absolute difference per timestep.
    """
    result = {
        "shape": list(a.shape),
        "mean_abs_diff": mean_abs_diff(a, b),
        "max_abs_diff": max_abs_diff(a, b),
    }

    if time_axis == 0:
        result["per_timestep_mean_abs_diff"] = per_timestep_mean_abs(a, b)
    elif time_axis == 1:
        # Sequence tensors [B, T, features] -> profile over T.
        profile = (a - b).abs().mean(dim=(0, 2))
        result["per_timestep_mean_abs_diff"] = profile.tolist()
    elif time_axis == 3:
        # CNN/projection maps [B, C, H, T] -> profile over T.
        profile = (a - b).abs().mean(dim=(0, 1, 2))
        result["per_timestep_mean_abs_diff"] = profile.tolist()
    else:
        raise ValueError(f"Unsupported time axis: {time_axis}")

    return result


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    if not INPUT_JSON.exists():
        raise FileNotFoundError(
            f"Missing input JSON: {INPUT_JSON}\n"
            "Copy the uploaded padding_guard_sweep.json to this path."
        )

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    sweep = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
        image_height=64,
    )
    model = load_model()

    changed_samples = [
        sample for sample in sweep["samples"]
        if sample.get("num_argmax_changes_0px_vs_8px", 0) > 0
    ]
    changed_indices = [sample["dataset_index"] for sample in changed_samples]

    # Controls are selected from the same random sample set, but have no
    # argmax change between 0 and 8 px. They help detect whether the
    # intermediate tensors change even when the final argmax does not.
    control_candidates = [
        sample["dataset_index"]
        for sample in sweep["samples"]
        if sample.get("num_argmax_changes_0px_vs_8px", 0) == 0
    ]
    control_indices = control_candidates[:NUM_CONTROL_SAMPLES]

    selected_indices = changed_indices + control_indices

    print("=" * 78)
    print("NURSERY OCR - PADDING STAGE DIAGNOSTIC")
    print("=" * 78)
    print(f"Changed samples: {len(changed_indices)}")
    print(f"Control samples: {len(control_indices)}")
    print(f"Total samples:   {len(selected_indices)}")
    print("Conditions:      0 px vs 8 px white right guard")
    print("LSTM width:      original unpadded width")
    print()

    results = []

    for position, sample_index in enumerate(selected_indices, start=1):
        sample = dataset[sample_index]
        image = sample["image"].to(DEVICE)
        original_width = int(sample["width"])

        captured = {}
        for guard in GUARDS:
            padded = pad_right(image, guard)
            captured[guard] = capture_forward(
                model,
                padded,
                original_width,
            )

        zero = captured[0]
        eight = captured[8]

        # The extra input guard can increase the CNN feature-map width
        # because the two pooling operations round the spatial dimensions.
        # Compare only the original valid sequence positions in CNN and
        # projection tensors. The LSTM itself is packed to this same length.
        valid_length = int(model.output_lengths(
            torch.tensor([original_width], dtype=torch.long)
        ).item())

        def crop_time(tensor: torch.Tensor, time_axis: int) -> torch.Tensor:
            slices = [slice(None)] * tensor.ndim
            slices[time_axis] = slice(0, valid_length)
            return tensor[tuple(slices)]

        zero_cnn = crop_time(zero["cnn"], time_axis=3)
        eight_cnn = crop_time(eight["cnn"], time_axis=3)
        zero_projection = crop_time(zero["projection"], time_axis=3)
        eight_projection = crop_time(eight["projection"], time_axis=3)
        zero_projection_activation = crop_time(
            zero["projection_activation"], time_axis=3
        )
        eight_projection_activation = crop_time(
            eight["projection_activation"], time_axis=3
        )

        # CNN/projection maps are [B, C, H, T]. Sequence norm and LSTM
        # outputs are [B, T, features]. All are now aligned to valid_length.
        stages = {
            "cnn": stage_metrics(zero_cnn, eight_cnn, time_axis=3),
            "projection": stage_metrics(
                zero_projection, eight_projection, time_axis=3
            ),
            "projection_activation": stage_metrics(
                zero_projection_activation,
                eight_projection_activation,
                time_axis=3,
            ),
            "sequence_norm": stage_metrics(
                crop_time(zero["sequence_norm"], time_axis=1),
                crop_time(eight["sequence_norm"], time_axis=1),
                time_axis=1,
            ),
            "lstm_forward": stage_metrics(
                zero["lstm_forward"][0],
                eight["lstm_forward"][0],
                time_axis=0,
            ),
            "lstm_backward": stage_metrics(
                zero["lstm_backward"][0],
                eight["lstm_backward"][0],
                time_axis=0,
            ),
            "lstm_combined": stage_metrics(
                zero["lstm_combined"][0],
                eight["lstm_combined"][0],
                time_axis=0,
            ),
            "log_probs": stage_metrics(
                zero["log_probs"],
                eight["log_probs"],
                time_axis=0,
            ),
        }

        # For each stage, identify where the largest local difference occurs.
        for stage_name, stage in stages.items():
            profile = stage.get("per_timestep_mean_abs_diff", [])
            if profile:
                peak_t = max(range(len(profile)), key=profile.__getitem__)
                stage["peak_timestep"] = peak_t
                stage["peak_diff"] = profile[peak_t]
                stage["peak_approx_pixels_from_right"] = (
                    max(0, (len(profile) - 1 - peak_t) * 4)
                )

        result = {
            "dataset_index": sample_index,
            "sample_role": "changed" if sample_index in changed_indices else "control",
            "original_width": original_width,
            "valid_sequence_length": int(model.output_lengths(
                torch.tensor([original_width], dtype=torch.long)
            ).item()),
            "reference_text": sample["text"],
            "stages": stages,
        }
        results.append(result)

        print(
            f"[{position:02d}/{len(selected_indices):02d}] "
            f"sample={sample_index:4d} "
            f"role={result['sample_role']:7s} "
            f"CNN={stages['cnn']['mean_abs_diff']:.6g} "
            f"Norm={stages['sequence_norm']['mean_abs_diff']:.6g} "
            f"BiLSTM-F={stages['lstm_forward']['mean_abs_diff']:.6g} "
            f"BiLSTM-B={stages['lstm_backward']['mean_abs_diff']:.6g} "
            f"LogP={stages['log_probs']['mean_abs_diff']:.6g}"
        )

    output = {
        "experiment": "padding_stage_diagnostic",
        "checkpoint_step": sweep.get("checkpoint_step"),
        "source_experiment": sweep.get("experiment"),
        "guards_compared": list(GUARDS),
        "padding_value": 1.0,
        "width_passed_to_model": "original_unpadded_width",
        "changed_sample_count": len(changed_indices),
        "control_sample_count": len(control_indices),
        "samples": results,
        "interpretation_note": (
            "CNN and projection time profiles use output stride 4. "
            "The approximate distance from the right edge is a feature-map "
            "index conversion, not the exact CNN receptive-field center. "
            "A difference in the backward LSTM direction may propagate "
            "toward earlier sequence positions; this diagnostic measures "
            "that propagation but does not by itself establish causality."
        ),
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("Saved:", OUTPUT_JSON)
    print("Diagnostic completed.")


if __name__ == "__main__":
    main()
