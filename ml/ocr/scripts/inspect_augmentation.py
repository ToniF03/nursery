
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

DATASET_DIR = Path("ml/ocr/dataset")

ORIGINAL_LABELS = DATASET_DIR / "generated" / "labels.jsonl"
AUGMENTED_LABELS = (
    DATASET_DIR / "generated" / "augmented" / "labels.jsonl"
)

ORIGINAL_DIR = DATASET_DIR / "generated"
AUGMENTED_DIR = DATASET_DIR / "generated" / "augmented"

IMAGE_HEIGHT = 64


def load_labels(path):
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def resize_like_dataloader(image):
    width, height = image.size

    scale = IMAGE_HEIGHT / height
    new_width = max(1, round(width * scale))

    return image.resize(
        (new_width, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )


def main():

    originals = load_labels(ORIGINAL_LABELS)
    augmented = load_labels(AUGMENTED_LABELS)

    # Select one original sample.
    original_sample = originals[0]
    group_id = original_sample["group_id"]

    # Find only augmentations belonging to this sample.
    matching_augmentations = [
        sample
        for sample in augmented
        if sample["group_id"] == group_id
    ]

    print(f"Group ID: {group_id}")
    print(f"Text: {original_sample['text']}")

    # Load original image.
    original_path = ORIGINAL_DIR / original_sample["image"]

    original = Image.open(original_path).convert("L")

    images = [("Original", original)]

    # Load matching augmentations.
    for index, sample in enumerate(matching_augmentations):

        path = AUGMENTED_DIR / sample["image"]

        image = Image.open(path).convert("L")

        images.append((f"Augmentation {index + 1}", image))

    # Display images before and after DataLoader resizing.
    fig, axes = plt.subplots(
        2,
        len(images),
        figsize=(4 * len(images), 6),
        squeeze=False
    )

    for index, (name, image) in enumerate(images):

        print(f"{name}: {image.size}")

        axes[0, index].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, index].set_title(
            f"{name}\n{image.size}"
        )

        axes[0, index].axis("off")

        resized = resize_like_dataloader(image)

        print(f"  After resizing: {resized.size}")

        axes[1, index].imshow(
            resized,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[1, index].set_title(
            f"After DataLoader\n{resized.size}"
        )

        axes[1, index].axis("off")

    axes[0, 0].set_ylabel("Before resizing")
    axes[1, 0].set_ylabel("After resizing")

    fig.suptitle(
        f"Augmentation inspection: {original_sample['text']}"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
