
import torch

from ml.ocr.config.charset import decode_text
from ml.ocr.data_loader import create_dataloader

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

LABELS = BASE_DIR / "dataset" / "splits" / "labels.jsonl"

IMAGES = BASE_DIR / "dataset"


def main():
    loader = create_dataloader(
        labels_path=LABELS,
        images_dir=IMAGES,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    print("\n--- OCR Batch Inspection ---")

    print(
        "Images shape:",
        batch["images"].shape
    )

    print(
        "Targets shape:",
        batch["targets"].shape
    )

    print(
        "Widths:",
        batch["widths"]
    )

    print(
        "Target lengths:",
        batch["target_lengths"]
    )
    
    print("\nUnique texts:")

    print(len(set(batch["texts"])), "of",  len(batch["texts"]))

    print("\nDecoded samples:")

    offset = 0

    for length in batch["target_lengths"]:
        length = length.item()

        encoded = batch["targets"][
            offset:offset + length
        ]

        decoded = decode_text(
            encoded.tolist()
        )

        print(decoded)

        offset += length

    print("\nPixel range:")

    print(
        "Minimum:",
        batch["images"].min().item()
    )

    print(
        "Maximum:",
        batch["images"].max().item()
    )


if __name__ == "__main__":
    main()
