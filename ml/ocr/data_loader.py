
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.ocr.config.charset import encode_text, normalize_ocr_text


# Additional white padding to stabilize CNN boundary features.
GUARD_PADDING_PIXELS = 8


class OCRDataset(Dataset):
    """Load OCR line images and canonically normalized text labels."""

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
        if image_height <= 0:
            raise ValueError(f"image_height must be positive, got {image_height}")

        self.samples: list[dict] = []

        with self.labels_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {self.labels_path}, "
                        f"line {line_number}: {exc}"
                    ) from exc

                if not isinstance(sample, dict):
                    raise ValueError(
                        f"Expected a JSON object in {self.labels_path}, "
                        f"line {line_number}."
                    )

                if "image" not in sample or "text" not in sample:
                    raise KeyError(
                        f"Missing 'image' or 'text' in {self.labels_path}, "
                        f"line {line_number}."
                    )

                if not isinstance(sample["image"], str) or not isinstance(
                    sample["text"], str
                ):
                    raise TypeError(
                        f"'image' and 'text' must be strings in "
                        f"{self.labels_path}, line {line_number}."
                    )

                # Preserve the source record.
                # Normalized text is generated per item below.
                self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image_path = self.images_dir / sample["image"]

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        raw_text = sample["text"]
        text = normalize_ocr_text(raw_text)

        if not text:
            raise ValueError(
                f"Empty OCR target at dataset index {index}: "
                f"{sample['image']!r}"
            )

        # encode_text performs the same normalization
        # and rejects unsupported symbols.
        target_ids = encode_text(text)

        with Image.open(image_path) as source:
            image = source.convert("L")

        original_width, original_height = image.size

        if original_width <= 0 or original_height <= 0:
            raise ValueError(
                f"Invalid image dimensions at {image_path}: {image.size}"
            )

        scale = self.image_height / original_height
        new_width = max(1, round(original_width * scale))

        image = image.resize(
            (new_width, self.image_height),
            Image.Resampling.LANCZOS,
        )

        pixels = np.array(image, dtype=np.float32, copy=True)
        pixels /= 255.0

        image_tensor = torch.from_numpy(pixels).unsqueeze(0)

        return {
            "image": image_tensor,
            "target": torch.tensor(target_ids, dtype=torch.long),
            "text": text,
            "raw_text": raw_text,
            "width": new_width,
        }


def collate_ocr_batch(batch: list[dict]) -> dict:
    """Pad line images with white pixels and concatenate CTC targets."""

    if not batch:
        raise ValueError("Cannot collate an empty OCR batch.")

    heights = {sample["image"].shape[1] for sample in batch}

    if len(heights) != 1:
        raise ValueError(
            f"All images must have equal height, got {sorted(heights)}"
        )

    batch_size = len(batch)
    height = batch[0]["image"].shape[1]

    # Reserve additional white pixels to the right of every image.
    # The original widths are still used for CTC/LSTM sequence lengths.
    max_width = (
        max(sample["width"] for sample in batch)
        + GUARD_PADDING_PIXELS
    )

    # White background is 1.0 after [0, 1] normalization.
    images = torch.ones(
        (batch_size, 1, height, max_width),
        dtype=torch.float32,
    )

    widths: list[int] = []
    targets: list[torch.Tensor] = []
    texts: list[str] = []
    raw_texts: list[str] = []

    for index, sample in enumerate(batch):
        width = sample["width"]

        images[index, :, :, :width] = sample["image"]

        # IMPORTANT:
        # Keep the original width, excluding guard padding.
        widths.append(width)

        targets.append(sample["target"])
        texts.append(sample["text"])
        raw_texts.append(sample["raw_text"])

    concatenated_targets = torch.cat(targets)

    target_lengths = torch.tensor(
        [target.numel() for target in targets],
        dtype=torch.long,
    )

    return {
        "images": images,
        "targets": concatenated_targets,
        "widths": torch.tensor(widths, dtype=torch.long),
        "target_lengths": target_lengths,
        "texts": texts,
        "raw_texts": raw_texts,
    }


def create_dataloader(
    labels_path: str | Path,
    images_dir: str | Path,
    batch_size: int = 16,
    shuffle: bool = True,
) -> DataLoader:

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
