
import random
from pathlib import Path

import matplotlib.pyplot as plt

from ml.ocr.data_loader import OCRDataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"

LABELS_PATH = DATASET_DIR / "splits" / "train.jsonl"

IMAGES_DIR = DATASET_DIR

NUM_SAMPLES = 8
RANDOM_SEED = 42


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading training dataset...")

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=IMAGES_DIR,
    )

    print(f"Dataset size: {len(dataset)}")

    # Select reproducible random samples.
    random_generator = random.Random(RANDOM_SEED)

    indices = random_generator.sample(
        range(len(dataset)),
        min(NUM_SAMPLES, len(dataset)),
    )

    print(f"\nSelected indices: {indices}")

    # Create visualization.
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(18, 12),
    )

    axes = axes.flatten()

    print("\n--- Sample Diagnostics ---")

    for plot_index, dataset_index in enumerate(indices):

        sample = dataset[dataset_index]

        image = sample["image"].squeeze(0).numpy()
        text = sample["text"]
        width = sample["width"]
        height = image.shape[0]

        # Basic image statistics.
        print(f"\nSample {dataset_index}")
        print(f"  Label: {text!r}")
        print(f"  Image dimensions: {width} x {height}")
        print(f"  Pixel minimum: {image.min():.4f}")
        print(f"  Pixel maximum: {image.max():.4f}")
        print(f"  Pixel mean:    {image.mean():.4f}")

        # Display image.
        ax = axes[plot_index]

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto",
        )

        ax.set_title(
            f"Index: {dataset_index}\n{text}",
            fontsize=10,
        )

        ax.axis("off")

    fig.suptitle(
        "Nursery OCR - Training Dataset Inspection",
        fontsize=16,
    )

    plt.tight_layout()

    output_path = ROOT_DIR / "dataset_inspection.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    print(f"\nVisualization saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
