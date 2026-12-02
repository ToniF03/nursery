"""
Test the OCR CNN model.
This script loads a batch of images from the training dataset 
and passes them through the OCR CNN model
"""

from pathlib import Path

import torch


from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.cnn import OCR_CNN


BASE_DIR = Path(__file__).resolve().parents[1]

LABELS = BASE_DIR / "dataset" / "splits" / "train.jsonl"
IMAGES = BASE_DIR / "dataset"


def main():
    """
    Test the OCR CNN model.
    This script loads a batch of images from the training dataset 
    and passes them through the OCR CNN model. 
    It prints the input and output shapes, 
    as well as the number of trainable parameters in the model.
    """
    # Load a real training batch.
    loader = create_dataloader(
        labels_path=LABELS,
        images_dir=IMAGES,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    images = batch["images"]

    print("\n--- CNN Input ---")
    print("Shape:", images.shape)

    # Initialize CNN.
    model = OCR_CNN()

    # Evaluation mode for this shape test.
    model.eval()

    # Disable gradient calculation.
    with torch.no_grad():
        features = model(images)

    print("\n--- CNN Output ---")
    print("Shape:", features.shape)

    # Inspect individual dimensions.
    batch_size, channels, height, width = features.shape

    print("\n--- Dimension Analysis ---")
    print("Batch size:", batch_size)
    print("Feature channels:", channels)
    print("Feature height:", height)
    print("Feature width:", width)

    # Count trainable parameters.
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)


if __name__ == "__main__":
    main()
