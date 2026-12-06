
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN


# ==================================================
# Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"

LABELS_PATH = DATASET_DIR / "splits" / "train.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "overfit_test"
    / "best_model.pt"
)

SAMPLE_INDICES = [
    20952,
    3648,
    819,
    24299,
    9012,
    8024,
    7314,
    4572,
]

BATCH_SIZE = 8

GATE_NAMES = ["input", "forget", "candidate", "output"]


# ==================================================
# Helpers
# ==================================================

def load_checkpoint(path, device):

    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def print_stats(name, tensor):

    tensor = tensor.detach().float().reshape(-1)

    print(f"\n{name}")

    print(f"  Mean: {tensor.mean().item():.6f}")
    print(f"  Std:  {tensor.std().item():.6f}")
    print(f"  Min:  {tensor.min().item():.6f}")
    print(f"  Max:  {tensor.max().item():.6f}")

    print(
        f"  Non-finite: "
        f"{(~torch.isfinite(tensor)).sum().item()}"
    )


def print_gate_stats(name, preactivation, activation):

    pre = preactivation.detach().float().reshape(-1)
    act = activation.detach().float().reshape(-1)

    print(f"\n  {name.upper()} GATE")

    print(
        f"    Pre-activation mean: "
        f"{pre.mean().item():.6f}"
    )

    print(
        f"    Pre-activation std:  "
        f"{pre.std().item():.6f}"
    )

    print(
        f"    Activation mean:     "
        f"{act.mean().item():.6f}"
    )

    print(
        f"    Activation std:      "
        f"{act.std().item():.6f}"
    )

    if name in ("input", "forget", "output"):

        near_zero = (act < 0.01).float().mean() * 100
        near_one = (act > 0.99).float().mean() * 100

        print(
            f"    Near 0 (<0.01):      "
            f"{near_zero.item():.2f}%"
        )

        print(
            f"    Near 1 (>0.99):      "
            f"{near_one.item():.2f}%"
        )

    else:

        saturated = (act.abs() > 0.99).float().mean() * 100

        print(
            f"    Near ±1 (>0.99):     "
            f"{saturated.item():.2f}%"
        )


# ==================================================
# Manual LSTM computation
# ==================================================


def inspect_lstm_layer(
    lstm,
    sequence,
    lengths,
    layer_index,
    reverse,
):
    """
    Reconstructs one PyTorch LSTM direction manually.

    Only valid sequence positions are processed.
    This matches pack_padded_sequence behavior.
    """

    suffix = "_reverse" if reverse else ""

    weight_ih = getattr(
        lstm,
        f"weight_ih_l{layer_index}{suffix}",
    )

    weight_hh = getattr(
        lstm,
        f"weight_hh_l{layer_index}{suffix}",
    )

    bias_ih = getattr(
        lstm,
        f"bias_ih_l{layer_index}{suffix}",
    )

    bias_hh = getattr(
        lstm,
        f"bias_hh_l{layer_index}{suffix}",
    )

    batch_size, sequence_length, _ = sequence.shape

    hidden_size = lstm.hidden_size

    output = sequence.new_zeros(
        batch_size,
        sequence_length,
        hidden_size,
    )

    all_pre = {
        name: []
        for name in GATE_NAMES
    }

    all_act = {
        name: []
        for name in GATE_NAMES
    }

    all_cell = []
    all_hidden = []

    for batch_index in range(batch_size):

        valid_length = int(lengths[batch_index])

        x = sequence[batch_index, :valid_length]

        h = x.new_zeros(hidden_size)
        c = x.new_zeros(hidden_size)

        if reverse:
            time_indices = reversed(range(valid_length))
        else:
            time_indices = range(valid_length)

        for t in time_indices:

            gates = (
                F.linear(x[t], weight_ih, bias_ih)
                +
                F.linear(h, weight_hh, bias_hh)
            )

            input_gate, forget_gate, candidate, output_gate = (
                gates.chunk(4, dim=0)
            )

            input_activation = torch.sigmoid(input_gate)
            forget_activation = torch.sigmoid(forget_gate)
            candidate_activation = torch.tanh(candidate)
            output_activation = torch.sigmoid(output_gate)

            c = (
                forget_activation * c
                +
                input_activation * candidate_activation
            )

            h = output_activation * torch.tanh(c)

            output[batch_index, t] = h

            pre_values = {
                "input": input_gate,
                "forget": forget_gate,
                "candidate": candidate,
                "output": output_gate,
            }

            act_values = {
                "input": input_activation,
                "forget": forget_activation,
                "candidate": candidate_activation,
                "output": output_activation,
            }

            for name in GATE_NAMES:

                all_pre[name].append(
                    pre_values[name].detach()
                )

                all_act[name].append(
                    act_values[name].detach()
                )

            all_cell.append(c.detach())
            all_hidden.append(h.detach())

    statistics = {
        "pre": {
            name: torch.stack(values)
            for name, values in all_pre.items()
        },
        "act": {
            name: torch.stack(values)
            for name, values in all_act.items()
        },
        "cell": torch.stack(all_cell),
        "hidden": torch.stack(all_hidden),
    }

    return output, statistics



def inspect_complete_lstm(model, sequence, lengths):

    lstm = model.lstm

    current_sequence = sequence

    all_statistics = {}

    for layer_index in range(lstm.num_layers):

        print("\n" + "=" * 60)
        print(f"LSTM LAYER {layer_index + 1}")
        print("=" * 60)

        forward_output, forward_stats = inspect_lstm_layer(
            lstm,
            current_sequence,
            lengths,
            layer_index,
            reverse=False,
        )

        backward_output, backward_stats = inspect_lstm_layer(
            lstm,
            current_sequence,
            lengths,
            layer_index,
            reverse=True,
        )

        current_sequence = torch.cat(
            [forward_output, backward_output],
            dim=2,
        )

        all_statistics[layer_index] = {
            "forward": forward_stats,
            "backward": backward_stats,
        }

        for direction, stats in [
            ("FORWARD", forward_stats),
            ("BACKWARD", backward_stats),
        ]:

            print(f"\n--- {direction} ---")

            for gate_name in GATE_NAMES:

                print_gate_stats(
                    gate_name,
                    stats["pre"][gate_name],
                    stats["act"][gate_name],
                )

            print_stats(
                "Cell State",
                stats["cell"],
            )

            print_stats(
                "Hidden State",
                stats["hidden"],
            )

    return current_sequence, all_statistics


# ==================================================
# Main
# ==================================================

def main():

    random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("Dataset:", LABELS_PATH)
    print("Checkpoint:", CHECKPOINT_PATH)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # --------------------------------------------------
    # Load samples
    # --------------------------------------------------

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
    )

    subset = Subset(
        dataset,
        SAMPLE_INDICES,
    )

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    widths = batch["widths"]
    texts = batch["texts"]

    lengths = CRNN.output_lengths(widths)

    print("\n--- Samples ---")

    for index, text in enumerate(texts):

        print(
            f"Sample {index}: "
            f"Width={widths[index].item()}, "
            f"Length={lengths[index].item()}, "
            f"Text={text!r}"
        )

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        device,
    )

    model = CRNN().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\n--- Checkpoint ---")
    print("Epoch:", checkpoint.get("epoch", "unknown"))
    print("CER:", checkpoint.get("cer", "unknown"))

    # --------------------------------------------------
    # Extract CNN and projection features
    # --------------------------------------------------

    with torch.no_grad():

        features = model.cnn(images)

        features = model.projection(features)

        features = model.projection_activation(features)

        sequence = features.squeeze(2).permute(0, 2, 1)

        # --------------------------------------------------
        # Actual PyTorch LSTM output
        # --------------------------------------------------

        packed = pack_padded_sequence(
            sequence,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = model.lstm(packed)

        actual_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sequence.size(1),
        )

        # --------------------------------------------------
        # Manual gate inspection
        # --------------------------------------------------

        manual_output, statistics = inspect_complete_lstm(
            model,
            sequence,
            lengths,
        )

        # --------------------------------------------------
        # Verify manual implementation
        # --------------------------------------------------

        print("\n" + "=" * 60)
        print("MANUAL IMPLEMENTATION VALIDATION")
        print("=" * 60)

        for index, length in enumerate(lengths.tolist()):

            difference = (
                actual_output[index, :length]
                -
                manual_output[index, :length]
            ).abs()

            print(
                f"Sample {index}: "
                f"Mean difference={difference.mean().item():.10f}, "
                f"Max difference={difference.max().item():.10f}"
            )

        # --------------------------------------------------
        # Compare the two suspicious samples
        # --------------------------------------------------

        print("\n" + "=" * 60)
        print("SAMPLE 1 VS SAMPLE 4 - GATE COMPARISON")
        print("=" * 60)

        sample_a = 1
        sample_b = 4

        for layer_index, layer_stats in statistics.items():

            print(f"\nLAYER {layer_index + 1}")

            for direction, stats in layer_stats.items():

                print(f"\n{direction.upper()}")

                for gate_name in GATE_NAMES:

                    # The stored values are ordered sample by sample.
                    # Each sample contributes its own valid sequence.
                    offset_a = sum(lengths[:sample_a]).item()
                    offset_b = sum(lengths[:sample_b]).item()

                    length_a = lengths[sample_a].item()
                    length_b = lengths[sample_b].item()

                    a = stats["act"][gate_name][
                        offset_a:offset_a + length_a
                    ]

                    b = stats["act"][gate_name][
                        offset_b:offset_b + length_b
                    ]

                    common_length = min(len(a), len(b))

                    difference = (
                        a[:common_length] - b[:common_length]
                    ).abs()

                    print(
                        f"  {gate_name:10s} "
                        f"Mean difference: "
                        f"{difference.mean().item():.8f}"
                    )


        output_difference = (
            actual_output[sample_a, :common_length]
            -
            actual_output[sample_b, :common_length]
        ).abs()

        print("\nActual LSTM output difference:")

        print(
            "Mean:",
            output_difference.mean().item(),
        )

        print(
            "Max:",
            output_difference.max().item(),
        )

    print("\nDiagnostics completed successfully.")


if __name__ == "__main__":
    main()
