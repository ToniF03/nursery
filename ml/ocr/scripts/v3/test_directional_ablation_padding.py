from __future__ import annotations

"""
Directional ablation diagnostic for Nursery OCR CRNNLayerNorm.

Compares 0px vs 8px right guards while keeping the original image width
as the packed LSTM length. After the trained BiLSTM, the final 256-dim
representation is split into forward/backward halves:

  full          = [forward, backward]
  forward_only  = [forward, zeros]
  backward_only = [zeros, backward]

This is an inference-time diagnostic, not a model-quality benchmark:
the checkpoint was trained bidirectionally, so zeroing one half is an
out-of-distribution intervention.
"""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = DATASET_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "v3_3_2" / "normalization_ab"
    / "layer_norm" / "best_model.pt"
)

PADDING_SWEEP_PATH = (
    ROOT / "results" / "v3_3_2" / "padding_guard_sweep.json"
)

OUTPUT_PATH = (
    ROOT / "results" / "v3_3_2" / "directional_ablation_diagnostic.json"
)

GUARDS = (0, 8)
MODES = ("full", "forward_only", "backward_only")
NUM_CONTROL_SAMPLES = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model() -> tuple[CRNNLayerNorm, dict[str, Any]]:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_selected_indices() -> tuple[list[int], list[int]]:
    if not PADDING_SWEEP_PATH.exists():
        raise FileNotFoundError(
            f"Missing padding sweep result: {PADDING_SWEEP_PATH}\n"
            "Run test_padding_guard_sweep.py first."
        )

    with PADDING_SWEEP_PATH.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    samples = report.get("samples", report.get("results", []))
    if not samples:
        raise ValueError("No sample records found in padding_guard_sweep.json")

    changed = []
    unchanged = []
    for item in samples:
        index = item.get("dataset_index", item.get("sample_index"))
        if index is None:
            continue

        changed_count = item.get(
            "num_argmax_changes_0px_vs_8px",
            item.get("changed_argmax_steps_0_vs_8", 0),
        )
        prediction_changed = item.get(
            "prediction_changed_0px_vs_8px",
            item.get("prediction_changed", False),
        )

        if changed_count or prediction_changed:
            changed.append(int(index))
        else:
            unchanged.append(int(index))

    changed = sorted(set(changed))
    unchanged = sorted(set(unchanged))[:NUM_CONTROL_SAMPLES]

    if not changed:
        raise ValueError(
            "Could not identify changed samples. Inspect the field names "
            "in padding_guard_sweep.json and adapt load_selected_indices()."
        )

    return changed, unchanged


def run_model_mode(
    model: CRNNLayerNorm,
    images: torch.Tensor,
    original_width: int,
    mode: str,
) -> torch.Tensor:
    """
    Reproduce CRNNLayerNorm.forward, then ablate one final LSTM direction.
    Returns [T, 1, C] log probabilities.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")

    features = model.cnn(images)
    features = model.projection(features)
    features = model.projection_activation(features)
    features = features.squeeze(2)
    sequence = features.permute(0, 2, 1)
    sequence = model.sequence_norm(sequence)

    widths = torch.tensor([original_width], dtype=torch.long, device="cpu")
    sequence_lengths = model.output_lengths(widths)

    packed = pack_padded_sequence(
        sequence,
        sequence_lengths,
        batch_first=True,
        enforce_sorted=False,
    )

    packed_output, _ = model.lstm(packed)
    packed_data = packed_output.data

    hidden_size = model.lstm.hidden_size
    forward = packed_data[:, :hidden_size]
    backward = packed_data[:, hidden_size:]

    if mode == "forward_only":
        packed_data = torch.cat(
            [forward, torch.zeros_like(backward)],
            dim=1,
        )
    elif mode == "backward_only":
        packed_data = torch.cat(
            [torch.zeros_like(forward), backward],
            dim=1,
        )

    packed_output = packed_output._replace(data=packed_data)

    sequence, _ = pad_packed_sequence(
        packed_output,
        batch_first=True,
        total_length=sequence.size(1),
    )

    logits = model.classifier(sequence)
    logits = logits.permute(1, 0, 2)
    return F.log_softmax(logits, dim=2)


def compare_pair(
    output_zero: torch.Tensor,
    output_eight: torch.Tensor,
    valid_length: int,
) -> dict[str, Any]:
    zero = output_zero[:valid_length, 0]
    eight = output_eight[:valid_length, 0]
    diff = (zero - eight).abs()

    zero_argmax = zero.argmax(dim=1)
    eight_argmax = eight.argmax(dim=1)

    zero_text = ctc_greedy_decode(
        output_zero,
        torch.tensor([valid_length]),
    )[0]
    eight_text = ctc_greedy_decode(
        output_eight,
        torch.tensor([valid_length]),
    )[0]

    return {
        "mean_abs_log_prob_diff": float(diff.mean().item()),
        "max_abs_log_prob_diff": float(diff.max().item()),
        "changed_argmax_steps": int((zero_argmax != eight_argmax).sum().item()),
        "valid_steps": int(valid_length),
        "decoded_equal": zero_text == eight_text,
        "prediction_0px": zero_text,
        "prediction_8px": eight_text,
    }


def main() -> None:
    print("=" * 76)
    print("NURSERY OCR - DIRECTIONAL ABLATION / PADDING SENSITIVITY")
    print("=" * 76)
    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)
    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    changed_indices, control_indices = load_selected_indices()
    selected = [(i, "changed") for i in changed_indices]
    selected += [(i, "control") for i in control_indices]

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    model, checkpoint = load_model()
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Changed samples:", len(changed_indices))
    print("Control samples:", len(control_indices))
    print("Total samples:", len(selected))
    print("Guards:", GUARDS)
    print("Modes:", MODES)

    results = []

    with torch.inference_mode():
        for position, (dataset_index, role) in enumerate(selected, start=1):
            sample = dataset[dataset_index]
            batch = collate_ocr_batch([sample])

            base_images = batch["images"].to(DEVICE)
            original_width = int(batch["widths"][0].item())
            valid_length = int(
                model.output_lengths(
                    torch.tensor([original_width], dtype=torch.long)
                ).item()
            )

            mode_results = {}

            for mode in MODES:
                outputs = {}

                for guard in GUARDS:
                    images = (
                        F.pad(base_images, (0, guard, 0, 0), value=1.0)
                        if guard
                        else base_images
                    )

                    outputs[guard] = run_model_mode(
                        model=model,
                        images=images,
                        original_width=original_width,
                        mode=mode,
                    )

                mode_results[mode] = compare_pair(
                    outputs[0],
                    outputs[8],
                    valid_length,
                )

            result = {
                "dataset_index": dataset_index,
                "role": role,
                "original_width": original_width,
                "valid_sequence_length": valid_length,
                "reference": sample.get("text", ""),
                "modes": mode_results,
            }
            results.append(result)

            print(
                f"[{position:02d}/{len(selected)}] "
                f"sample={dataset_index:4d} role={role:7s} "
                + " | ".join(
                    f"{mode}: Δ={mode_results[mode]['mean_abs_log_prob_diff']:.6g}, "
                    f"argmax={mode_results[mode]['changed_argmax_steps']}, "
                    f"text_changed={not mode_results[mode]['decoded_equal']}"
                    for mode in MODES
                )
            )

    summary = {}
    for mode in MODES:
        mode_rows = [item["modes"][mode] for item in results]
        total_steps = sum(row["valid_steps"] for row in mode_rows)
        summary[mode] = {
            "samples": len(mode_rows),
            "mean_abs_log_prob_diff": sum(
                row["mean_abs_log_prob_diff"] for row in mode_rows
            ) / max(len(mode_rows), 1),
            "max_abs_log_prob_diff": max(
                row["max_abs_log_prob_diff"] for row in mode_rows
            ),
            "total_changed_argmax_steps": sum(
                row["changed_argmax_steps"] for row in mode_rows
            ),
            "total_valid_steps": total_steps,
            "changed_decoded_predictions": sum(
                not row["decoded_equal"] for row in mode_rows
            ),
        }

    output = {
        "experiment": "directional_ablation_padding_sensitivity",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step"),
        "dataset": str(LABELS_PATH),
        "guards": list(GUARDS),
        "modes": list(MODES),
        "ablation_definition": (
            "After the trained bidirectional LSTM, zero either the forward "
            "or backward half of the concatenated final representation "
            "before the unchanged classifier. This is inference-time "
            "ablation, not a separately trained unidirectional model."
        ),
        "summary": summary,
        "samples": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print("SUMMARY")
    print("=" * 76)
    for mode in MODES:
        row = summary[mode]
        print(
            f"{mode:15s} | mean Δ={row['mean_abs_log_prob_diff']:.8f} "
            f"| argmax changes={row['total_changed_argmax_steps']}/"
            f"{row['total_valid_steps']} "
            f"| decoded changes={row['changed_decoded_predictions']}/"
            f"{row['samples']}"
        )

    print("\nSaved:", OUTPUT_PATH)
    print("Diagnostic completed.")


if __name__ == "__main__":
    main()
