
from pathlib import Path

import torch

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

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

# Exactly the same samples as in overfit_test.py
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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Statistics
# --------------------------------------------------

def print_tensor_statistics(name, tensor):

    tensor = tensor.detach().float()

    total_elements = tensor.numel()

    zero_ratio = (
        (tensor == 0).sum().item() / total_elements
    )

    negative_ratio = (
        (tensor < 0).sum().item() / total_elements
    )

    non_finite = (
        ~torch.isfinite(tensor)
    ).sum().item()

    print(f"\n--- {name} ---")
    print(f"Shape:        {tuple(tensor.shape)}")
    print(f"Mean:         {tensor.mean().item():.6f}")
    print(f"Std:          {tensor.std().item():.6f}")
    print(f"Min:          {tensor.min().item():.6f}")
    print(f"Max:          {tensor.max().item():.6f}")
    print(f"Zero ratio:   {zero_ratio * 100:.2f}%")
    print(f"Negative:     {negative_ratio * 100:.2f}%")
    print(f"Non-finite:   {non_finite}")


def print_sample_norms(name, tensor):

    print(f"\n--- {name}: Per-Sample Norms ---")

    for index in range(tensor.shape[0]):

        sample = tensor[index]

        norm = torch.linalg.vector_norm(sample).item()
        mean = sample.mean().item()
        std = sample.std().item()

        print(
            f"Sample {index}: "
            f"Norm={norm:.6f}, "
            f"Mean={mean:.6f}, "
            f"Std={std:.6f}"
        )


# --------------------------------------------------
# Activation hooks
# --------------------------------------------------

def register_activation_hooks(model):

    activations = {}

    def save_activation(name):

        def hook(module, inputs, output):

            activations[name] = output.detach().clone()

        return hook

    def save_lstm_output(module, inputs):

        # The classifier receives the output of the LSTM.
        # Shape: [batch, time_steps, hidden_size * 2]

        activations["lstm_output"] = (
            inputs[0].detach().clone()
        )

    hooks = [

        model.cnn.register_forward_hook(
            save_activation("cnn")
        ),

        model.projection.register_forward_hook(
            save_activation("projection")
        ),

        model.projection_activation.register_forward_hook(
            save_activation("projection_activation")
        ),

        model.classifier.register_forward_pre_hook(
            save_lstm_output
        ),

        model.classifier.register_forward_hook(
            save_activation("classifier_logits")
        ),
    ]

    return activations, hooks


# --------------------------------------------------
# Valid sequence positions
# --------------------------------------------------

def get_valid_sequence_outputs(tensor, sequence_lengths):

    """
    Extract only valid time steps from a padded batch.

    Input:
        tensor: [batch, time_steps, features]
        sequence_lengths: [batch]

    Output:
        [total_valid_time_steps, features]
    """

    valid_outputs = []

    for index, length in enumerate(sequence_lengths):

        valid_outputs.append(
            tensor[index, :length]
        )

    return torch.cat(valid_outputs, dim=0)


# --------------------------------------------------
# Class distribution
# --------------------------------------------------

def print_class_distribution(logits, sequence_lengths):

    """
    Count predicted classes only at valid time steps.

    logits shape:
        [batch, time_steps, num_classes]
    """

    print("\n========== CLASS DISTRIBUTION ==========")

    predicted_classes = logits.argmax(dim=2)

    all_predictions = []

    for index, length in enumerate(sequence_lengths):

        valid_predictions = predicted_classes[
            index, :length
        ]

        all_predictions.extend(
            valid_predictions.tolist()
        )

    predictions = torch.tensor(all_predictions)

    unique_classes, counts = torch.unique(
        predictions,
        return_counts=True
    )

    total = counts.sum().item()

    sorted_indices = torch.argsort(
        counts,
        descending=True
    )

    print(f"Total valid time steps: {total}\n")

    for position in sorted_indices:

        class_id = unique_classes[position].item()
        count = counts[position].item()

        if class_id == BLANK_ID:
            character = "<BLANK>"
        else:
            character = repr(ID_TO_CHAR.get(class_id, "?"))

        percentage = count / total * 100

        print(
            f"Class {class_id:3d} "
            f"{character:12s}: "
            f"{count:6d} "
            f"({percentage:6.2f}%)"
        )


# --------------------------------------------------
# Feature similarity
# --------------------------------------------------

def print_feature_similarity(activations):

    print("\n========== FEATURE SIMILARITY ==========")

    feature_names = [
        "cnn",
        "projection_activation",
        "lstm_output",
    ]

    for feature_name in feature_names:

        tensor = activations[feature_name]

        print(f"\n--- {feature_name} ---")

        for i in range(tensor.shape[0]):

            for j in range(i + 1, tensor.shape[0]):

                # Compare only the overlapping sequence positions.
                min_length = min(
                    tensor[i].shape[0],
                    tensor[j].shape[0]
                )

                difference = (
                    tensor[i, :min_length]
                    - tensor[j, :min_length]
                ).abs().mean().item()

                print(
                    f"Sample {i} vs {j}: "
                    f"Mean difference={difference:.6f}"
                )


def diagnose_lstm_batch_consistency(model, activations, sequence_lengths):

    print("\n========== LSTM BATCH CONSISTENCY ==========")

    features = activations["projection_activation"]

    # [B, C, 1, T] -> [B, T, C]
    sequence = features.squeeze(2).permute(0, 2, 1)

    lengths = sequence_lengths.tolist()

    # ------------------------------------------
    # LSTM processing as a packed batch
    # ------------------------------------------

    packed = torch.nn.utils.rnn.pack_padded_sequence(
        sequence,
        lengths,
        batch_first=True,
        enforce_sorted=False,
    )

    packed_output, _ = model.lstm(packed)

    batch_output, _ = torch.nn.utils.rnn.pad_packed_sequence(
        packed_output,
        batch_first=True,
        total_length=sequence.size(1),
    )

    # ------------------------------------------
    # LSTM processing sample by sample
    # ------------------------------------------

    print("\n--- Batch vs Individual ---")

    for index, length in enumerate(lengths):

        individual_input = sequence[index:index + 1, :length]

        individual_output, _ = model.lstm(individual_input)

        batch_valid = batch_output[index, :length]
        individual_valid = individual_output[0]

        difference = (
            batch_valid - individual_valid
        ).abs()

        print(
            f"Sample {index}: "
            f"Mean difference={difference.mean().item():.8f}, "
            f"Max difference={difference.max().item():.8f}"
        )

    # ------------------------------------------
    # Hidden state saturation
    # ------------------------------------------

    valid_outputs = torch.cat([
        batch_output[index, :length]
        for index, length in enumerate(lengths)
    ], dim=0)

    print("\n--- LSTM Saturation ---")

    for threshold in [0.90, 0.95, 0.99, 0.999]:

        ratio = (
            valid_outputs.abs() > threshold
        ).float().mean().item()

        print(
            f"|h| > {threshold}: "
            f"{ratio * 100:.2f}%"
        )


def compare_lstm_inputs(activations, sample_a=1, sample_b=4):

    print("\n========== LSTM INPUT COMPARISON ==========")

    features = activations["projection_activation"]

    # [B, C, 1, T] -> [B, T, C]
    sequence = features.squeeze(2).permute(0, 2, 1)

    a = sequence[sample_a]
    b = sequence[sample_b]

    # Compare only the common valid sequence length.
    common_length = min(a.shape[0], b.shape[0])

    a = a[:common_length]
    b = b[:common_length]

    difference = (a - b).abs()

    print(f"Sample A: {sample_a}")
    print(f"Sample B: {sample_b}")
    print(f"Sequence shape: {tuple(a.shape)}")

    print("\n--- Absolute Differences ---")

    print(f"Mean:   {difference.mean().item():.8f}")
    print(f"Std:    {difference.std().item():.8f}")
    print(f"Max:    {difference.max().item():.8f}")

    # Compare each time step individually.
    timestep_differences = difference.mean(dim=1)

    print("\n--- Differences per Time Step ---")

    print(
        f"Mean: {timestep_differences.mean().item():.8f}"
    )

    print(
        f"Min:  {timestep_differences.min().item():.8f}"
    )

    print(
        f"Max:  {timestep_differences.max().item():.8f}"
    )

    print(
        f"Identical time steps: "
        f"{(timestep_differences == 0).sum().item()}"
        f"/{common_length}"
    )

    # Compare the feature magnitudes.
    print("\n--- Input Magnitudes ---")

    for name, tensor in [
        ("Sample A", a),
        ("Sample B", b),
    ]:

        print(
            f"{name}: "
            f"Mean={tensor.mean().item():.6f}, "
            f"Std={tensor.std().item():.6f}, "
            f"Min={tensor.min().item():.6f}, "
            f"Max={tensor.max().item():.6f}"
        )
        

# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print(f"Using device: {DEVICE}")

    # ----------------------------------------------
    # Load dataset
    # ----------------------------------------------

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if max(SAMPLE_INDICES) >= len(dataset):

        raise IndexError(
            "Sample index exceeds dataset size."
        )

    samples = [
        dataset[index]
        for index in SAMPLE_INDICES
    ]

    batch = collate_ocr_batch(samples)

    images = batch["images"].to(DEVICE)
    widths = batch["widths"].to(DEVICE)
    texts = batch["texts"]

    print("\n--- Input Diagnostics ---")

    print(f"Image shape: {tuple(images.shape)}")
    print(f"Widths: {widths.tolist()}")

    print_tensor_statistics(
        "Input Images",
        images
    )

    # ----------------------------------------------
    # Load model
    # ----------------------------------------------

    model = CRNN().to(DEVICE)

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded checkpoint:")
    print(
        f"Epoch: {checkpoint.get('epoch', 'Unknown')}"
    )

    # ----------------------------------------------
    # Calculate valid sequence lengths
    # ----------------------------------------------

    sequence_lengths = model.output_lengths(widths)

    print("\n--- Sequence Lengths ---")
    print(sequence_lengths.tolist())

    # ----------------------------------------------
    # Register hooks
    # ----------------------------------------------

    activations, hooks = register_activation_hooks(model)

    # ----------------------------------------------
    # Forward pass
    # ----------------------------------------------

    try:

        with torch.no_grad():

            log_probs = model(
                images,
                widths
            )

    finally:

        for hook in hooks:
            hook.remove()
            
    diagnose_lstm_batch_consistency(
        model,
        activations,
        sequence_lengths,
    )
    
    compare_lstm_inputs(
        activations,
        sample_a=1,
        sample_b=4,
    )

    # ----------------------------------------------
    # CNN and Projection
    # ----------------------------------------------

    for name in [
        "cnn",
        "projection",
        "projection_activation",
    ]:

        activation = activations[name]

        print_tensor_statistics(
            name,
            activation
        )

        print_sample_norms(
            name,
            activation
        )

    # ----------------------------------------------
    # LSTM output
    # ----------------------------------------------

    lstm_output = activations["lstm_output"]

    print("\n========== LSTM DIAGNOSTICS ==========")

    print_tensor_statistics(
        "LSTM Output (including padding)",
        lstm_output
    )

    valid_lstm_output = get_valid_sequence_outputs(
        lstm_output,
        sequence_lengths.tolist()
    )

    print_tensor_statistics(
        "LSTM Output (valid positions only)",
        valid_lstm_output
    )

    print_sample_norms(
        "LSTM Output",
        lstm_output
    )

    # ----------------------------------------------
    # Classifier
    # ----------------------------------------------

    classifier_logits = activations["classifier_logits"]

    print("\n========== CLASSIFIER DIAGNOSTICS ==========")

    print_tensor_statistics(
        "Classifier Logits (including padding)",
        classifier_logits
    )

    valid_logits = get_valid_sequence_outputs(
        classifier_logits,
        sequence_lengths.tolist()
    )

    print_tensor_statistics(
        "Classifier Logits (valid positions only)",
        valid_logits
    )

    print_sample_norms(
        "Classifier Logits",
        classifier_logits
    )

    # ----------------------------------------------
    # Class distribution
    # ----------------------------------------------

    print_class_distribution(
        classifier_logits,
        sequence_lengths.tolist()
    )

    # ----------------------------------------------
    # CTC diagnostics
    # ----------------------------------------------

    print("\n========== CTC DIAGNOSTICS ==========")

    probabilities = log_probs.exp()

    blank_probabilities = probabilities[:, :, BLANK_ID]

    valid_blank_probabilities = []

    predicted_classes = log_probs.argmax(dim=2)

    blank_count = 0
    total_valid_steps = 0

    for index, length in enumerate(sequence_lengths):

        length = length.item()

        valid_blank_probabilities.append(
            blank_probabilities[:length, index]
        )

        blank_count += (
            predicted_classes[:length, index] == BLANK_ID
        ).sum().item()

        total_valid_steps += length

    valid_blank_probabilities = torch.cat(
        valid_blank_probabilities
    )

    print(
        f"Mean blank probability: "
        f"{valid_blank_probabilities.mean().item() * 100:.2f}%"
    )

    print(
        f"Blank argmax ratio: "
        f"{blank_count / total_valid_steps * 100:.2f}%"
    )

    # ----------------------------------------------
    # Feature similarity
    # ----------------------------------------------

    print_feature_similarity(activations)

    # ----------------------------------------------
    # Sample information
    # ----------------------------------------------

    print("\n========== SAMPLE INFORMATION ==========")

    for index, text in enumerate(texts):

        print(
            f"Sample {index}: "
            f"Width={widths[index].item()}, "
            f"Sequence length={sequence_lengths[index].item()}, "
            f"Text={repr(text)}"
        )

    # ----------------------------------------------
    # Final output shape
    # ----------------------------------------------

    print("\n========== FINAL OUTPUT ==========")

    print(
        f"Log probabilities shape: "
        f"{tuple(log_probs.shape)}"
    )

    print("\nDiagnostics completed successfully.")


if __name__ == "__main__":
    main()
