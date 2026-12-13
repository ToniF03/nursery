from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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

STAGE_JSON = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "padding_stage_diagnostic.json"
)

OUTPUT_JSON = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2"
    / "padding_causality_diagnostic.json"
)

# Replace the final K valid normalized feature vectors with those from
# the other padding condition. K is measured in CNN/LSTM timesteps.
TAIL_WINDOWS = (1, 2, 4, 8, 16, 32)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Helpers
# ============================================================

def pad_right(image: torch.Tensor, pixels: int) -> torch.Tensor:
    if pixels == 0:
        return image
    return F.pad(image, (0, pixels, 0, 0), value=1.0)


def mean_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().mean().item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def profile(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    # Inputs [T, features].
    return (a - b).abs().mean(dim=1).detach().cpu().tolist()


def decode_greedy(log_probs: torch.Tensor) -> list[int]:
    # log_probs [T, classes]; CTC collapse, blank id 0.
    path = log_probs.argmax(dim=-1).tolist()
    result = []
    previous = None
    for token in path:
        if token != previous and token != 0:
            result.append(token)
        previous = token
    return result


def capture_normalized_sequence(
    model: CRNNLayerNorm,
    image: torch.Tensor,
    original_width: int,
) -> torch.Tensor:
    captured = {}

    def save_sequence(_module, _inputs, output):
        # Store a detached copy without returning anything from the hook.
        # Returning a value from a forward hook would replace module output.
        captured["sequence"] = output.detach().clone()

    handle = model.sequence_norm.register_forward_hook(save_sequence)
    widths = torch.tensor([original_width], dtype=torch.long, device=DEVICE)
    try:
        with torch.inference_mode():
            _ = model(image.unsqueeze(0).to(DEVICE), widths)
    finally:
        handle.remove()

    if "sequence" not in captured:
        raise RuntimeError("Could not capture sequence_norm output.")

    valid_length = int(model.output_lengths(widths).item())
    sequence = captured["sequence"][0, :valid_length].detach()
    return sequence


def run_bilstm(
    model: CRNNLayerNorm,
    sequence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the existing BiLSTM on one unpadded normalized sequence.

    Returns:
      forward output [T, H],
      backward output [T, H],
      log probabilities [T, classes].

    This does not modify weights or the model. The same trained bidirectional
    LSTM is evaluated for every intervention.
    """
    length = sequence.shape[0]
    packed = pack_padded_sequence(
        sequence.unsqueeze(0),
        torch.tensor([length], dtype=torch.long),
        batch_first=True,
        enforce_sorted=True,
    )

    with torch.inference_mode():
        packed_output, _ = model.lstm(packed)
        output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=length,
        )
        output = output[0]

        hidden_size = output.shape[-1] // 2
        forward_output = output[:, :hidden_size]
        backward_output = output[:, hidden_size:]

        logits = model.classifier(output)
        log_probs = F.log_softmax(logits, dim=-1)

    return forward_output, backward_output, log_probs


def direction_metrics(
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> dict:
    diff = (reference - candidate).abs()
    per_t = diff.mean(dim=1)
    return {
        "mean_abs_diff": float(diff.mean().item()),
        "max_abs_diff": float(diff.max().item()),
        "changed_timesteps_gt_1e-6": int((per_t > 1e-6).sum().item()),
        "first_changed_timestep": (
            int(torch.nonzero(per_t > 1e-6, as_tuple=False)[0].item())
            if bool((per_t > 1e-6).any())
            else None
        ),
        "last_changed_timestep": (
            int(torch.nonzero(per_t > 1e-6, as_tuple=False)[-1].item())
            if bool((per_t > 1e-6).any())
            else None
        ),
        "per_timestep_mean_abs_diff": per_t.detach().cpu().tolist(),
    }


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    for path in (LABELS_PATH, CHECKPOINT_PATH, STAGE_JSON):
        if not path.exists():
            raise FileNotFoundError(path)

    stage_data = json.loads(STAGE_JSON.read_text(encoding="utf-8"))
    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=RENDERED_DIR,
        image_height=64,
    )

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

    selected = stage_data["samples"]
    print(f"Samples: {len(selected)}")
    print(f"Tail windows: {TAIL_WINDOWS}")

    sample_results = []

    for sample_number, entry in enumerate(selected, start=1):
        index = int(entry["dataset_index"])
        original_width = int(entry["original_width"])
        sample = dataset[index]
        image = sample["image"]

        sequence_0 = capture_normalized_sequence(
            model, image, original_width
        )
        sequence_8 = capture_normalized_sequence(
            model, pad_right(image, 8), original_width
        )

        if sequence_0.shape != sequence_8.shape:
            raise RuntimeError(
                f"Sample {index}: normalized sequence shape mismatch "
                f"{tuple(sequence_0.shape)} vs {tuple(sequence_8.shape)}"
            )

        length = sequence_0.shape[0]
        if length != int(entry["valid_sequence_length"]):
            raise RuntimeError(
                f"Sample {index}: expected length "
                f"{entry['valid_sequence_length']}, got {length}"
            )

        f0, b0, lp0 = run_bilstm(model, sequence_0)
        f8, b8, lp8 = run_bilstm(model, sequence_8)

        item = {
            "dataset_index": index,
            "sample_role": entry.get("sample_role", "unknown"),
            "original_width": original_width,
            "valid_sequence_length": length,
            "input_sequence": {
                "mean_abs_diff_0_vs_8": mean_abs(sequence_0, sequence_8),
                "max_abs_diff_0_vs_8": max_abs(sequence_0, sequence_8),
                "changed_timesteps_gt_1e-6": int(
                    (((sequence_0 - sequence_8).abs().mean(dim=1)) > 1e-6)
                    .sum().item()
                ),
            },
            "baseline": {
                "forward_mean_abs_diff_0_vs_8": mean_abs(f0, f8),
                "backward_mean_abs_diff_0_vs_8": mean_abs(b0, b8),
                "log_probs_mean_abs_diff_0_vs_8": mean_abs(lp0, lp8),
                "decoded_equal_0_vs_8": decode_greedy(lp0) == decode_greedy(lp8),
            },
            "tail_interventions": [],
        }

        for window in TAIL_WINDOWS:
            k = min(window, length)

            # Intervention 1: start from no-guard features and replace only
            # the final K valid time steps with the 8px-guard features.
            zero_to_eight = sequence_0.clone()
            zero_to_eight[-k:] = sequence_8[-k:]

            # Intervention 2: start from 8px-guard features and replace only
            # the final K valid time steps with the no-guard features.
            eight_to_zero = sequence_8.clone()
            eight_to_zero[-k:] = sequence_0[-k:]

            f_0e, b_0e, lp_0e = run_bilstm(model, zero_to_eight)
            f_8z, b_8z, lp_8z = run_bilstm(model, eight_to_zero)

            item["tail_interventions"].append({
                "tail_timesteps_replaced": k,
                "zero_to_eight": {
                    "forward": direction_metrics(f0, f_0e),
                    "backward": direction_metrics(b0, b_0e),
                    "log_probs": direction_metrics(lp0, lp_0e),
                    "decoded_equal_to_zero_baseline": (
                        decode_greedy(lp0) == decode_greedy(lp_0e)
                    ),
                },
                "eight_to_zero": {
                    "forward": direction_metrics(f8, f_8z),
                    "backward": direction_metrics(b8, b_8z),
                    "log_probs": direction_metrics(lp8, lp_8z),
                    "decoded_equal_to_eight_baseline": (
                        decode_greedy(lp8) == decode_greedy(lp_8z)
                    ),
                },
            })

        sample_results.append(item)
        print(
            f"[{sample_number:02d}/{len(selected)}] "
            f"sample={index:4d} role={item['sample_role']:<7} "
            f"seq={item['input_sequence']['mean_abs_diff_0_vs_8']:.6g} "
            f"F={item['baseline']['forward_mean_abs_diff_0_vs_8']:.6g} "
            f"B={item['baseline']['backward_mean_abs_diff_0_vs_8']:.6g} "
            f"LogP={item['baseline']['log_probs_mean_abs_diff_0_vs_8']:.6g}"
        )

    # Aggregate intervention effects by role and tail window.
    summary = {}
    for role in ("changed", "control"):
        role_items = [x for x in sample_results if x["sample_role"] == role]
        summary[role] = {}
        for window in TAIL_WINDOWS:
            rows = [
                next(
                    y for y in x["tail_interventions"]
                    if y["tail_timesteps_replaced"] == min(window, x["valid_sequence_length"])
                )
                for x in role_items
            ]
            summary[role][str(window)] = {
                "samples": len(rows),
                "zero_to_eight_forward_mean": sum(
                    r["zero_to_eight"]["forward"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
                "zero_to_eight_backward_mean": sum(
                    r["zero_to_eight"]["backward"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
                "zero_to_eight_log_probs_mean": sum(
                    r["zero_to_eight"]["log_probs"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
                "eight_to_zero_forward_mean": sum(
                    r["eight_to_zero"]["forward"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
                "eight_to_zero_backward_mean": sum(
                    r["eight_to_zero"]["backward"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
                "eight_to_zero_log_probs_mean": sum(
                    r["eight_to_zero"]["log_probs"]["mean_abs_diff"] for r in rows
                ) / max(len(rows), 1),
            }

    output = {
        "experiment": "padding_tail_intervention_causality",
        "checkpoint_step": checkpoint.get("step", None),
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(LABELS_PATH),
        "guards_compared": [0, 8],
        "padding_value": 1.0,
        "lstm_width": "original_unpadded_width",
        "tail_windows": list(TAIL_WINDOWS),
        "intervention_description": (
            "Capture sequence_norm features for 0px and 8px guards. "
            "Replace only the final K valid normalized feature vectors "
            "from one condition with the corresponding vectors from the "
            "other condition, then rerun the unchanged packed BiLSTM and "
            "classifier. This measures sensitivity to right-tail feature "
            "changes; it is an intervention on LSTM inputs, not a change "
            "to model weights."
        ),
        "summary": summary,
        "samples": sample_results,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nSaved:", OUTPUT_JSON)
    print("Diagnostic completed.")


if __name__ == "__main__":
    main()
