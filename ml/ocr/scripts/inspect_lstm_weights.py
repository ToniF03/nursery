
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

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

GATE_NAMES = [
    "input",
    "forget",
    "candidate",
    "output",
]


# ==================================================
# Loading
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


# ==================================================
# Statistics
# ==================================================

def tensor_statistics(tensor):

    tensor = tensor.detach().float().reshape(-1)

    return {
        "mean": tensor.mean().item(),
        "std": tensor.std(unbiased=False).item(),
        "rms": tensor.square().mean().sqrt().item(),
        "mean_abs": tensor.abs().mean().item(),
        "max_abs": tensor.abs().max().item(),
        "p95_abs": torch.quantile(
            tensor.abs(), 0.95
        ).item(),
        "p99_abs": torch.quantile(
            tensor.abs(), 0.99
        ).item(),
    }


def print_statistics(name, tensor):

    stats = tensor_statistics(tensor)

    print(f"\n{name}")

    print(f"  Mean:       {stats['mean']:.6f}")
    print(f"  Std:        {stats['std']:.6f}")
    print(f"  RMS:        {stats['rms']:.6f}")
    print(f"  Mean |x|:   {stats['mean_abs']:.6f}")
    print(f"  Max |x|:    {stats['max_abs']:.6f}")
    print(f"  P95 |x|:    {stats['p95_abs']:.6f}")
    print(f"  P99 |x|:    {stats['p99_abs']:.6f}")


# ==================================================
# Weight inspection
# ==================================================

def inspect_weights(lstm, layer_index):

    print("\n" + "=" * 70)
    print(f"LSTM WEIGHTS - LAYER {layer_index + 1}")
    print("=" * 70)

    hidden_size = lstm.hidden_size

    for direction in ["forward", "backward"]:

        suffix = "_reverse" if direction == "backward" else ""

        print(f"\n--- {direction.upper()} ---")

        parameter_names = [
            f"weight_ih_l{layer_index}{suffix}",
            f"weight_hh_l{layer_index}{suffix}",
            f"bias_ih_l{layer_index}{suffix}",
            f"bias_hh_l{layer_index}{suffix}",
        ]

        parameters = {}

        for name in parameter_names:

            parameter = getattr(lstm, name).detach()

            parameters[name] = parameter

            print_statistics(name, parameter)

        # Each gate occupies hidden_size consecutive rows.
        for gate_index, gate_name in enumerate(GATE_NAMES):

            start = gate_index * hidden_size
            end = start + hidden_size

            print(f"\n  GATE: {gate_name.upper()}")

            for parameter_name, parameter in parameters.items():

                if parameter.ndim == 2:
                    gate_weights = parameter[start:end]
                else:
                    gate_weights = parameter[start:end]

                stats = tensor_statistics(gate_weights)

                print(
                    f"    {parameter_name.split('_')[0]:10s} "
                    f"Mean={stats['mean']:.6f} "
                    f"Std={stats['std']:.6f} "
                    f"RMS={stats['rms']:.6f} "
                    f"Max|x|={stats['max_abs']:.6f}"
                )


# ==================================================
# Contribution analysis
# ==================================================

def analyze_direction(
    lstm,
    sequence,
    lengths,
    layer_index,
    reverse,
):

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

    hidden_size = lstm.hidden_size

    batch_size = sequence.size(0)

    # Store contributions separately for each gate.
    contributions = {
        gate: {
            "input": [],
            "recurrent": [],
            "bias_ih": [],
            "bias_hh": [],
            "total": [],
            "activation": [],
        }
        for gate in GATE_NAMES
    }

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

            # Calculate each contribution independently.
            input_term = F.linear(
                x[t],
                weight_ih,
                None,
            )

            recurrent_term = F.linear(
                h,
                weight_hh,
                None,
            )

            bias_term_ih = bias_ih
            bias_term_hh = bias_hh

            total = (
                input_term
                + recurrent_term
                + bias_term_ih
                + bias_term_hh
            )

            input_gate, forget_gate, candidate, output_gate = (
                total.chunk(4, dim=0)
            )

            input_activation = torch.sigmoid(input_gate)
            forget_activation = torch.sigmoid(forget_gate)
            candidate_activation = torch.tanh(candidate)
            output_activation = torch.sigmoid(output_gate)

            c = (
                forget_activation * c
                + input_activation * candidate_activation
            )

            h = output_activation * torch.tanh(c)

            gate_terms = {
                "input": input_term,
                "recurrent": recurrent_term,
                "bias_ih": bias_term_ih,
                "bias_hh": bias_term_hh,
            }

            gate_activations = {
                "input": input_activation,
                "forget": forget_activation,
                "candidate": candidate_activation,
                "output": output_activation,
            }

            for gate_index, gate_name in enumerate(GATE_NAMES):

                start = gate_index * hidden_size
                end = start + hidden_size

                for term_name, term in gate_terms.items():

                    contributions[gate_name][term_name].append(
                        term[start:end].detach()
                    )

                contributions[gate_name]["total"].append(
                    total[start:end].detach()
                )

                contributions[gate_name]["activation"].append(
                    gate_activations[gate_name].detach()
                )

    # Concatenate all valid time steps and samples.
    for gate_name in GATE_NAMES:

        for term_name in contributions[gate_name]:

            contributions[gate_name][term_name] = torch.cat(
                contributions[gate_name][term_name],
                dim=0,
            )

    return contributions


def print_contribution_analysis(contributions, direction):

    print("\n" + "=" * 70)
    print(f"CONTRIBUTION ANALYSIS - {direction.upper()}")
    print("=" * 70)

    for gate_name in GATE_NAMES:

        print(f"\n--- {gate_name.upper()} GATE ---")

        gate_data = contributions[gate_name]

        for term_name in [
            "input",
            "recurrent",
            "bias_ih",
            "bias_hh",
            "total",
        ]:

            stats = tensor_statistics(
                gate_data[term_name]
            )

            print(
                f"\n  {term_name.upper()}"
            )

            print(
                f"    Mean:     {stats['mean']:.6f}"
            )

            print(
                f"    Std:      {stats['std']:.6f}"
            )

            print(
                f"    RMS:      {stats['rms']:.6f}"
            )

            print(
                f"    Mean |x|: {stats['mean_abs']:.6f}"
            )

            print(
                f"    Max |x|:  {stats['max_abs']:.6f}"
            )

        activation = gate_data["activation"]

        print("\n  ACTIVATION")

        print(
            "    Mean:",
            activation.mean().item(),
        )

        if gate_name == "candidate":

            saturation = (
                activation.abs() > 0.99
            ).float().mean() * 100

            print(
                f"    Near ±1: {saturation.item():.2f}%"
            )

        else:

            near_zero = (
                activation < 0.01
            ).float().mean() * 100

            near_one = (
                activation > 0.99
            ).float().mean() * 100

            print(
                f"    Near 0: {near_zero.item():.2f}%"
            )

            print(
                f"    Near 1: {near_one.item():.2f}%"
            )


# ==================================================
# Main
# ==================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # --------------------------------------------------
    # Load dataset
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
        batch_size=len(SAMPLE_INDICES),
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    widths = batch["widths"]

    lengths = CRNN.output_lengths(widths)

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

    print("\nCheckpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint CER:", checkpoint.get("cer"))

    # --------------------------------------------------
    # Extract first LSTM layer input
    # --------------------------------------------------

    with torch.no_grad():

        features = model.cnn(images)

        projected = model.projection(features)

        projected = model.projection_activation(projected)

        sequence = projected.squeeze(2).permute(0, 2, 1)

        print_statistics(
            "LSTM INPUT",
            sequence,
        )

        # --------------------------------------------------
        # Inspect layer 1 weights
        # --------------------------------------------------

        inspect_weights(
            model.lstm,
            layer_index=0,
        )

        # --------------------------------------------------
        # Analyze forward and backward contributions
        # --------------------------------------------------

        for reverse in [False, True]:

            direction = (
                "backward" if reverse else "forward"
            )

            contributions = analyze_direction(
                lstm=model.lstm,
                sequence=sequence,
                lengths=lengths.tolist(),
                layer_index=0,
                reverse=reverse,
            )

            print_contribution_analysis(
                contributions,
                direction,
            )

    print("\nDiagnostics completed successfully.")


if __name__ == "__main__":
    main()
