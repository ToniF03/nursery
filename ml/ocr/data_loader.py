
import json

import numpy as np
import torch

from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset, DataLoader

from ml.ocr.config.charset import encode_text


class OCRDataset(Dataset):
    """
    Loads OCR images and their corresponding text labels.
    """

    def __init__(
        self,
        labels_path: str | Path,
        images_dir: str | Path,
        image_height: int = 64,
    ):
        self.labels_path = Path(labels_path)
        self.images_dir = Path(images_dir)
        self.image_height = image_height

        if not self.labels_path.exists():
            raise FileNotFoundError(self.labels_path)

        self.samples = []

        with self.labels_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:
                if not line.strip():
                    continue

                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        image_path = self.images_dir / sample["image"]

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        text = sample["text"]

        # Load image as grayscale.
        with Image.open(image_path) as source:
            image = source.convert("L")

        # Preserve aspect ratio while normalizing height.
        original_width, original_height = image.size

        scale = self.image_height / original_height

        new_width = max(
            1,
            round(original_width * scale)
        )

        image = image.resize(
            (new_width, self.image_height),
            Image.Resampling.LANCZOS
        )

        # Convert image to a NumPy array.
        pixels = np.array(
            image,
            dtype=np.float32,
            copy=True
        )

        # Normalize pixel values to [0, 1].
        pixels /= 255.0

        # Convert to PyTorch tensor.
        # Shape: [1, height, width]
        image_tensor = torch.from_numpy(
            pixels
        ).unsqueeze(0)

        # Encode text into character IDs.
        target = torch.tensor(
            encode_text(text),
            dtype=torch.long
        )

        return {
            "image": image_tensor,
            "target": target,
            "text": text,
            "width": new_width,
        }


def collate_ocr_batch(batch):
    """
    Combines samples with different widths into one batch.

    Images are padded with white pixels.
    Targets are concatenated for CTC training.
    """

    batch_size = len(batch)

    height = batch[0]["image"].shape[1]

    max_width = max(
        sample["width"]
        for sample in batch
    )

    # White padding because white pixels = 1.0.
    images = torch.ones(
        (batch_size, 1, height, max_width),
        dtype=torch.float32
    )

    widths = []
    targets = []
    texts = []

    for index, sample in enumerate(batch):
        width = sample["width"]

        images[
            index,
            :,
            :,
            :width
        ] = sample["image"]

        widths.append(width)
        targets.append(sample["target"])
        texts.append(sample["text"])

    # CTC expects concatenated target sequences.
    targets = torch.cat(targets)

    target_lengths = torch.tensor(
        [len(sample["target"]) for sample in batch],
        dtype=torch.long
    )

    return {
        "images": images,
        "targets": targets,
        "widths": torch.tensor(widths),
        "target_lengths": target_lengths,
        "texts": texts,
    }


def create_dataloader(
    labels_path: str | Path,
    images_dir: str | Path,
    batch_size: int = 16,
    shuffle: bool = True,
):
    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=images_dir,
        image_height=64,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
