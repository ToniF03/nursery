"""
This script inspects a batch of data from the OCR dataset. 
It loads a batch of images and their corresponding labels, 
and prints out various details about the batch, including the shapes of the images and targets, 
the widths of the images, the lengths of the targets, unique texts, 
decoded samples, and pixel range.

The script uses the `create_dataloader` function from the `ml.ocr.data_loader` module to 
create a dataloader for the OCR dataset. It then retrieves a batch of data from the 
dataloader and prints out the relevant information.

The script is intended for debugging and inspection purposes, 
allowing developers to verify the integrity and structure of 
the OCR dataset and ensure that the data is being loaded correctly.

Usage: 
    python inspect_batch.py
"""

from pathlib import Path

from ml.ocr.config.charset import decode_text
from ml.ocr.data_loader import create_dataloader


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
