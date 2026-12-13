
import torch

from ml.ocr.data_loader import (
    create_dataloader,
    GUARD_PADDING_PIXELS,
)

# Adjust these paths if your dataset is stored elsewhere.
LABELS_PATH = "ml/ocr/dataset/v3_3_2/rendered/validation.jsonl"
IMAGES_DIR = "ml/ocr/dataset/v3_3_2/rendered"

dataloader = create_dataloader(
    labels_path=LABELS_PATH,
    images_dir=IMAGES_DIR,
    batch_size=8,
    shuffle=False,
)

print("\n--- Guard Padding Diagnostics ---")

for batch_index, batch in enumerate(dataloader):
    images = batch["images"]
    widths = batch["widths"]

    print(f"\nBatch {batch_index}")
    print("Tensor shape:", tuple(images.shape))

    for i, width_tensor in enumerate(widths):
        width = width_tensor.item()

        guard = images[
            i, :, :, width:width + GUARD_PADDING_PIXELS
        ]

        is_white = torch.all(guard == 1.0).item()

        print(
            f"Sample {i}: "
            f"Original width={width}, "
            f"Guard white={is_white}"
        )

        assert guard.shape[-1] == GUARD_PADDING_PIXELS
        assert is_white, (
            f"Guard padding is not white in batch {batch_index}, "
            f"sample {i}"
        )

    if batch_index == 2:
        break

print("\nAll guard padding checks passed.")
