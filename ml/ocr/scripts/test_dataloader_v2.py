
from pathlib import Path

import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.config.charset import NUM_CLASSES, CHAR_TO_ID


ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
SPLITS_DIR = DATASET_DIR / "splits"


def main():
    print("Testing V2 DataLoader...")

    train_loader = create_dataloader(
        labels_path=SPLITS_DIR / "train.jsonl",
        images_dir=DATASET_DIR,
        batch_size=16,
        shuffle=True,
    )

    print(f"Number of batches: {len(train_loader)}")

    batch = next(iter(train_loader))

    images = batch["images"]
    targets = batch["targets"]
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]
    texts = batch["texts"]

    print("\n--- Batch Information ---")
    print(f"Images:         {images.shape}")
    print(f"Targets:        {targets.shape}")
    print(f"Widths:         {widths.shape}")
    print(f"Target lengths: {target_lengths.shape}")

    print("\n--- Tensor Validation ---")

    assert images.ndim == 4
    assert images.shape[1] == 1
    assert images.shape[2] == 64
    assert images.shape[0] == len(texts)

    assert targets.ndim == 1
    assert widths.shape[0] == images.shape[0]
    assert target_lengths.shape[0] == images.shape[0]

    assert torch.all(widths > 0)
    assert torch.all(target_lengths > 0)

    assert torch.all(images >= 0.0)
    assert torch.all(images <= 1.0)

    # Every image must be padded to the batch's maximum width.
    assert torch.all(widths <= images.shape[3])

    print("Tensor validation: PASSED")

    print("\n--- Vocabulary Validation ---")

    used_characters = set(
        character
        for text in texts
        for character in text
    )

    unsupported = used_characters - set(CHAR_TO_ID)

    assert not unsupported, (
        f"Unsupported characters: {unsupported}"
    )

    print(f"Model output classes: {NUM_CLASSES}")
    print(f"Characters in batch: {len(used_characters)}")
    print("Vocabulary validation: PASSED")

    print("\n--- Example Samples ---")

    for index in range(min(5, len(texts))):
        print(f"\nText:   {texts[index]}")
        print(f"Width:  {widths[index].item()}")
        print(f"Length: {target_lengths[index].item()}")

    print("\nDataLoader V2 test completed successfully.")


if __name__ == "__main__":
    main()
