
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.config.charset import decode_text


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

SCALE_FACTORS = [1.0, 0.3, 0.1, 0.03, 0.01]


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


def greedy_decode(log_probs, lengths, model):

    predictions = log_probs.argmax(dim=2).transpose(0, 1)

    decoded = []

    for index, length in enumerate(lengths):

        sequence = predictions[index, :length].tolist()

        decoded.append(
            decode_text(sequence)
        )

    return decoded


def run_scaled_lstm(model, sequence, lengths, scale):

    scaled_sequence = sequence * scale

    packed = pack_padded_sequence(
        scaled_sequence,
        lengths.cpu(),
        batch_first=True,
        enforce_sorted=False,
    )

    packed_output, _ = model.lstm(packed)

    lstm_output, _ = pad_packed_sequence(
        packed_output,
        batch_first=True,
        total_length=sequence.size(1),
    )

    logits = model.classifier(lstm_output)

    log_probs = F.log_softmax(
        logits,
        dim=2,
    ).transpose(0, 1)

    return lstm_output, logits, log_probs


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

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
        batch_size=8,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    widths = batch["widths"]
    texts = batch["texts"]

    lengths = CRNN.output_lengths(widths)

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        device,
    )

    model = CRNN().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        features = model.cnn(images)
        features = model.projection(features)
        features = model.projection_activation(features)

        sequence = features.squeeze(2).permute(0, 2, 1)

        print("\nProjection statistics:")
        print("Mean:", sequence.mean().item())
        print("Std:", sequence.std().item())
        print("Min:", sequence.min().item())
        print("Max:", sequence.max().item())

        print("\nOriginal texts:")

        for index, text in enumerate(texts):
            print(f"{index}: {text}")

        for scale in SCALE_FACTORS:

            print("\n" + "=" * 65)
            print(f"SCALE FACTOR: {scale}")
            print("=" * 65)

            lstm_output, logits, log_probs = run_scaled_lstm(
                model,
                sequence,
                lengths,
                scale,
            )

            valid_outputs = torch.cat([
                lstm_output[index, :length]
                for index, length in enumerate(lengths.tolist())
            ])

            print("\n--- LSTM Output ---")

            print(
                "Mean:",
                valid_outputs.mean().item(),
            )

            print(
                "Std:",
                valid_outputs.std().item(),
            )

            print(
                "|h| > 0.9:",
                (valid_outputs.abs() > 0.9).float().mean().item() * 100,
                "%",
            )

            print(
                "|h| > 0.99:",
                (valid_outputs.abs() > 0.99).float().mean().item() * 100,
                "%",
            )

            # Compare the suspicious samples.
            difference = (
                lstm_output[1, :77]
                -
                lstm_output[4, :77]
            ).abs()

            print("\n--- Sample 1 vs Sample 4 ---")

            print(
                "Mean difference:",
                difference.mean().item(),
            )

            print(
                "Max difference:",
                difference.max().item(),
            )

            # CTC statistics over valid time steps.
            valid_log_probs = torch.cat([
                log_probs[:length, index]
                for index, length in enumerate(lengths.tolist())
            ])

            probabilities = valid_log_probs.exp()

            blank_probability = probabilities[:, 0].mean()

            predictions = valid_log_probs.argmax(dim=1)

            blank_ratio = (
                predictions == 0
            ).float().mean()

            print("\n--- CTC Statistics ---")

            print(
                "Mean blank probability:",
                blank_probability.item() * 100,
                "%",
            )

            print(
                "Blank argmax ratio:",
                blank_ratio.item() * 100,
                "%",
            )

            decoded = greedy_decode(
                log_probs,
                lengths.tolist(),
                model,
            )

            print("\n--- Predictions ---")

            for index, prediction in enumerate(decoded):

                print(f"\nSample {index}")
                print("Expected:", texts[index])
                print("Predicted:", prediction)


if __name__ == "__main__":
    main()
