from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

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

OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/padding_lstm_propagation"

SAMPLE_INDICES = [162, 271, 54]
PADDING_DELTAS = [0, 32, 64, 128, 256, 512]

# Numerical difference threshold. This is deliberately separate from argmax changes.
ACTIVATION_EPSILON = 1e-7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Loading
# ============================================================

def load_model() -> tuple[CRNNLayerNorm, dict[str, Any]]:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint step:", checkpoint.get("step", "unknown"))
    print("Device:", DEVICE)

    return model, checkpoint


def pad_image(image: torch.Tensor, padding_pixels: int) -> torch.Tensor:
    # Preserve the CNN's stride-4 alignment.
    padding_pixels = ((padding_pixels + 3) // 4) * 4
    if padding_pixels == 0:
        return image

    return F.pad(image, (0, padding_pixels, 0, 0), value=1.0)


# ============================================================
# Capture the actual internal tensors
# ============================================================

def capture_forward(model: CRNNLayerNorm, image: torch.Tensor, valid_width: int):
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def save_tensor(name: str):
        def hook(_module, _inputs, output):
            # Most modules return a Tensor. nn.LSTM is different:
            # it returns (output, (hidden_state, cell_state)).
            # When its input is packed, output[0] is a PackedSequence.
            value = output

            if isinstance(output, tuple) and len(output) > 0:
                value = output[0]

            if isinstance(value, PackedSequence):
                unpacked, _ = pad_packed_sequence(
                    value,
                    batch_first=True,
                    total_length=valid_width // 4,
                )
                captured[name] = unpacked.detach().clone()
            elif torch.is_tensor(value):
                captured[name] = value.detach().clone()
        return hook

    handles.append(model.cnn.register_forward_hook(save_tensor("cnn")))
    handles.append(model.projection.register_forward_hook(save_tensor("projection")))
    handles.append(
        model.projection_activation.register_forward_hook(
            save_tensor("projection_activation")
        )
    )
    handles.append(model.sequence_norm.register_forward_hook(save_tensor("sequence_norm")))
    handles.append(model.lstm.register_forward_hook(save_tensor("lstm_bidir")))
    handles.append(model.classifier.register_forward_hook(save_tensor("classifier_logits")))

    widths = torch.tensor([valid_width], dtype=torch.long, device=DEVICE)

    try:
        with torch.inference_mode():
            log_probs = model(image, widths, right_padding=32)
    finally:
        for handle in handles:
            handle.remove()

    # Model output is [T, B, C]; captured classifier output is [B, T, C].
    captured["log_probs"] = log_probs.detach().permute(1, 0, 2).clone()

    if "lstm_bidir" not in captured:
        raise RuntimeError(
            "LSTM hook did not capture a PackedSequence. "
            "Check whether CRNNLayerNorm still uses pack_padded_sequence."
        )

    bidirectional = captured["lstm_bidir"]
    if bidirectional.shape[-1] % 2:
        raise RuntimeError(f"Unexpected bidirectional LSTM width: {bidirectional.shape}")

    hidden_size = bidirectional.shape[-1] // 2
    captured["lstm_forward"] = bidirectional[..., :hidden_size].clone()
    captured["lstm_backward"] = bidirectional[..., hidden_size:].clone()

    return captured


# ============================================================
# Per-time-step comparison
# ============================================================

def to_sequence_features(
    tensor: torch.Tensor,
    stage: str,
    valid_length: int,
) -> torch.Tensor:
    """Convert captured stage output to [B, valid_T, F]."""
    if stage == "cnn":
        # [B, C, H, W] -> [B, W, 1], averaging channel and height.
        return tensor[..., :valid_length].mean(dim=(1, 2)).unsqueeze(-1)
    if stage == "projection":
        # [B, C, 1, T] -> [B, T, C]
        return tensor.squeeze(2).permute(0, 2, 1)[:, :valid_length, :]
    if tensor.ndim == 3:
        return tensor[:, :valid_length, :]
    raise ValueError(f"Unsupported tensor shape for {stage}: {tuple(tensor.shape)}")


def feature_profile(reference: torch.Tensor, current: torch.Tensor) -> dict[str, Any]:
    """
    Both inputs are [1, T, F]. Returns one mean-absolute-difference value per T.
    """
    if reference.shape != current.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(reference.shape)} vs {tuple(current.shape)}"
        )

    diff = (current - reference).abs()[0]
    per_timestep = diff.mean(dim=-1)
    changed = per_timestep > ACTIVATION_EPSILON

    changed_indices = torch.nonzero(changed, as_tuple=False).flatten().tolist()

    return {
        "mean_absolute_difference": float(diff.mean().item()),
        "max_absolute_difference": float(diff.max().item()),
        "changed_timesteps": int(changed.sum().item()),
        "changed_timestep_indices": changed_indices,
        "per_timestep_mean_abs": per_timestep.cpu().tolist(),
    }


def classifier_metrics(
    reference: torch.Tensor,
    current: torch.Tensor,
    valid_length: int,
) -> dict[str, Any]:
    """
    Classifier tensors are [1, T, C]. Distinguishes score movement from
    an actual change in the winning class.
    """
    reference = reference[:, :valid_length, :]
    current = current[:, :valid_length, :]
    if reference.shape != current.shape:
        raise ValueError(
            f"Classifier shape mismatch: {tuple(reference.shape)} vs {tuple(current.shape)}"
        )

    diff = (current - reference).abs()[0]
    ref_argmax = reference[0].argmax(dim=-1)
    cur_argmax = current[0].argmax(dim=-1)
    changed_argmax = ref_argmax != cur_argmax

    return {
        "logit_mean_absolute_difference": float(diff.mean().item()),
        "logit_max_absolute_difference": float(diff.max().item()),
        "changed_logit_timesteps": int((diff.mean(dim=-1) > ACTIVATION_EPSILON).sum().item()),
        "argmax_changed_timesteps": int(changed_argmax.sum().item()),
        "argmax_changed_indices": torch.nonzero(
            changed_argmax, as_tuple=False
        ).flatten().tolist(),
    }


def save_plot(
    sample_index: int,
    valid_length: int,
    conditions: list[dict[str, Any]],
    output_path: Path,
):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    for condition in conditions:
        delta = condition["padding_pixels"]
        profiles = condition.get("profiles")
        if profiles is None:
            continue

        x = range(valid_length)
        axes[0].plot(x, profiles["cnn"], label=f"+{delta}px")
        axes[1].plot(x, profiles["lstm_forward"], label=f"+{delta}px")
        axes[2].plot(x, profiles["lstm_backward"], label=f"+{delta}px")

    axes[0].set_title("CNN output: mean absolute difference per timestep")
    axes[1].set_title("LSTM forward direction: mean absolute difference per timestep")
    axes[2].set_title("LSTM backward direction: mean absolute difference per timestep")

    for ax in axes:
        ax.set_ylabel("Mean |Δ|")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=3, fontsize=8)

    axes[-1].set_xlabel("Valid timestep")
    fig.suptitle(f"Sample {sample_index}: padding propagation (T={valid_length})")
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
        image_height=64,
    )
    model, checkpoint = load_model()

    results: dict[str, Any] = {
        "experiment": "padding_lstm_propagation",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_step": checkpoint.get("step"),
        "samples": [],
        "padding_deltas": PADDING_DELTAS,
        "activation_epsilon": ACTIVATION_EPSILON,
        "interpretation_note": (
            "LSTM output is unpacked from PackedSequence. The bidirectional "
            "output is split into forward and backward halves. Directional "
            "profiles measure mean absolute feature differences per valid timestep."
        ),
    }

    for sample_index in SAMPLE_INDICES:
        sample = dataset[sample_index]
        image = sample["image"].unsqueeze(0).to(DEVICE)
        original_width = int(sample["width"])
        valid_length = original_width // 4

        print("\n" + "=" * 78)
        print(f"Sample {sample_index} | width={original_width} | T={valid_length}")
        print("Ground truth:", repr(sample["text"]))

        baseline = None
        baseline_prediction = None
        condition_records = []

        for delta in PADDING_DELTAS:
            padded = pad_image(image, delta)
            captured = capture_forward(model, padded, original_width)

            prediction = ctc_greedy_decode(
                captured["log_probs"].permute(1, 0, 2),
                torch.tensor([valid_length], dtype=torch.long),
            )[0]

            if baseline is None:
                baseline = {key: value.clone() for key, value in captured.items()}
                baseline_prediction = prediction

                record = {
                    "padding_pixels": delta,
                    "padded_image_width": int(padded.shape[-1]),
                    "prediction": prediction,
                    "prediction_changed": False,
                    "profiles": None,
                    "metrics": {
                        "cnn": feature_profile(
                            to_sequence_features(baseline["cnn"], "cnn", valid_length),
                            to_sequence_features(baseline["cnn"], "cnn", valid_length),
                        ),
                        "projection": feature_profile(
                            to_sequence_features(baseline["projection"], "projection", valid_length),
                            to_sequence_features(baseline["projection"], "projection", valid_length),
                        ),
                        "sequence_norm": feature_profile(
                            to_sequence_features(baseline["sequence_norm"], "sequence_norm", valid_length),
                            to_sequence_features(baseline["sequence_norm"], "sequence_norm", valid_length),
                        ),
                        "lstm_forward": feature_profile(
                            baseline["lstm_forward"], baseline["lstm_forward"]
                        ),
                        "lstm_backward": feature_profile(
                            baseline["lstm_backward"], baseline["lstm_backward"]
                        ),
                        "classifier": classifier_metrics(
                            baseline["classifier_logits"], baseline["classifier_logits"], valid_length
                        ),
                        "log_probs": classifier_metrics(
                            baseline["log_probs"], baseline["log_probs"], valid_length
                        ),
                    },
                }
            else:
                cnn_ref = to_sequence_features(baseline["cnn"], "cnn", valid_length)
                cnn_cur = to_sequence_features(captured["cnn"], "cnn", valid_length)

                profiles = {
                    "cnn": feature_profile(cnn_ref, cnn_cur)["per_timestep_mean_abs"],
                    "lstm_forward": feature_profile(
                        baseline["lstm_forward"], captured["lstm_forward"]
                    )["per_timestep_mean_abs"],
                    "lstm_backward": feature_profile(
                        baseline["lstm_backward"], captured["lstm_backward"]
                    )["per_timestep_mean_abs"],
                }

                record = {
                    "padding_pixels": delta,
                    "padded_image_width": int(padded.shape[-1]),
                    "prediction": prediction,
                    "prediction_changed": prediction != baseline_prediction,
                    "profiles": profiles,
                    "metrics": {
                        "cnn": feature_profile(cnn_ref, cnn_cur),
                        "projection": feature_profile(
                            to_sequence_features(baseline["projection"], "projection", valid_length),
                            to_sequence_features(captured["projection"], "projection", valid_length),
                        ),
                        "sequence_norm": feature_profile(
                            to_sequence_features(
                                baseline["sequence_norm"], 
                                "sequence_norm", 
                                valid_length
                                ),
                            to_sequence_features(
                                captured["sequence_norm"], 
                                "sequence_norm", 
                                valid_length
                                ),
                        ),
                        "lstm_forward": feature_profile(
                            baseline["lstm_forward"], 
                            captured["lstm_forward"]
                        ),
                        "lstm_backward": feature_profile(
                            baseline["lstm_backward"], 
                            captured["lstm_backward"]
                        ),
                        "lstm_bidirectional": feature_profile(
                            baseline["lstm_bidir"], 
                            captured["lstm_bidir"]
                        ),
                        "classifier": classifier_metrics(
                            baseline["classifier_logits"], 
                            captured["classifier_logits"], 
                            valid_length
                        ),
                        "log_probs": classifier_metrics(
                            baseline["log_probs"], 
                            captured["log_probs"], 
                            valid_length
                        ),
                    },
                }

            condition_records.append(record)

            print(
                f"\n+{delta:3d}px | prediction changed={record['prediction_changed']} "
                f"| prediction={prediction!r}"
            )
            for stage in (
                "cnn",
                "projection",
                "sequence_norm",
                "lstm_forward",
                "lstm_backward",
                "lstm_bidirectional",
            ):
                metric = record["metrics"].get(stage)
                if metric:
                    print(
                        f"  {stage:22s}: "
                        f"changed T={metric['changed_timesteps']:3d}/{valid_length}, "
                        f"mean Δ={metric['mean_absolute_difference']:.6e}, "
                        f"max Δ={metric['max_absolute_difference']:.6e}"
                    )

            classifier = record["metrics"]["classifier"]
            print(
                "  classifier logits: "
                f"changed T={classifier['changed_logit_timesteps']}/{valid_length}, "
                f"argmax changes={classifier['argmax_changed_timesteps']}"
            )

        plot_path = OUTPUT_DIR / f"sample_{sample_index}_lstm_propagation.png"
        save_plot(sample_index, valid_length, condition_records, plot_path)

        results["samples"].append({
            "sample_index": sample_index,
            "ground_truth": sample["text"],
            "original_width": original_width,
            "valid_sequence_length": valid_length,
            "baseline_prediction": baseline_prediction,
            "conditions": condition_records,
            "plot": str(plot_path),
        })

    json_path = OUTPUT_DIR / "analysis.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("Analysis complete.")
    print("JSON:", json_path)
    print("Plots:", OUTPUT_DIR)


if __name__ == "__main__":
    run_experiment()
