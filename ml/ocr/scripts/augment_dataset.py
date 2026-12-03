import json
import random

from pathlib import Path

import numpy as np
from PIL import (
    Image,
    ImageEnhance,
    ImageFilter,
    ImageOps,
)


BASE_DIR = Path(__file__).resolve().parents[1]

SOURCE_DIR = BASE_DIR / "dataset" / "generated"
OUTPUT_DIR = SOURCE_DIR / "augmented"

SOURCE_IMAGES = SOURCE_DIR / "images"
SOURCE_LABELS = SOURCE_DIR / "labels.jsonl"

OUTPUT_IMAGES = OUTPUT_DIR / "images"
OUTPUT_LABELS = OUTPUT_DIR / "labels.jsonl"

AUGMENTATIONS_PER_IMAGE = 3

IMAGE_HEIGHT = 64

random.seed(42)


def rotate_image(image: Image.Image) -> Image.Image:
    """Rotate the image slightly without clipping its content."""

    angle = random.uniform(-1.5, 1.5)

    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255,
    )
    
    
def translate_image(image):
    tx = random.randint(-3, 3)
    ty = random.randint(-2, 2)

    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, -tx, 0, 1, -ty),
        resample=Image.Resampling.BICUBIC,
        fillcolor=255
    )


def augment_image(image):
    original_size = image.size

    transformations = [
        rotate_image,
        translate_image,
        blur_image,
        change_brightness,
        change_contrast,
        add_gaussian_noise
    ]

    count = random.randint(1, 4)
    selected = random.sample(transformations, count)

    print(
        f"Original size: {original_size}"
    )

    print(
        "Selected transformations:",
        [func.__name__ for func in selected]
    )

    for transformation in selected:
        image = transformation(image)

    if image.size != original_size:
        raise ValueError(
            f"Image dimensions changed: "
            f"{original_size} -> {image.size}"
        )

    return image


def blur_image(image: Image.Image) -> Image.Image:
    """Apply Gaussian blur."""

    radius = random.uniform(0.2, 1.0)

    return image.filter(
        ImageFilter.GaussianBlur(radius)
    )


def change_brightness(image: Image.Image) -> Image.Image:
    """Randomly change image brightness."""

    factor = random.uniform(0.65, 1.35)

    return ImageEnhance.Brightness(image).enhance(factor)


def change_contrast(image: Image.Image) -> Image.Image:
    """Randomly change image contrast."""

    factor = random.uniform(0.6, 1.4)

    return ImageEnhance.Contrast(image).enhance(factor)


def add_gaussian_noise(image: Image.Image) -> Image.Image:
    """Add Gaussian noise to the image."""

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    sigma = random.uniform(2.0, 12.0)

    noise = np.random.normal(
        loc=0.0,
        scale=sigma,
        size=pixels.shape,
    )

    noisy_pixels = np.clip(
        pixels + noise,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(noisy_pixels, mode="L")


def main():
    """
    Generate augmented images from the source dataset.
    """
    
    OUTPUT_IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    if not SOURCE_LABELS.exists():
        raise FileNotFoundError(SOURCE_LABELS)

    with (
        SOURCE_LABELS.open(
            "r",
            encoding="utf-8"
        ) as source,
        OUTPUT_LABELS.open(
            "w",
            encoding="utf-8"
        ) as output
    ):

        sample_index = 0

        for line in source:
            entry = json.loads(line)

            original_path = SOURCE_IMAGES / Path(
                entry["image"]
            ).name

            if not original_path.exists():
                raise FileNotFoundError(original_path)

            with Image.open(original_path) as source_image:
                original = source_image.convert("L")

            for _ in range(AUGMENTATIONS_PER_IMAGE):
                augmented = augment_image(original.copy())

                filename = f"{sample_index:07d}.png"

                output_path = OUTPUT_IMAGES / filename

                augmented.save(output_path)

                output_entry = {
                    "image": f"images/{filename}",
                    "text": entry["text"],
                    "group_id": entry.get(
                        "group_id",
                        Path(entry["image"]).stem
                    ),
                }

                output.write(
                    json.dumps(
                        output_entry,
                        ensure_ascii=False
                    ) + "\n"
                )

                sample_index += 1

    print(f"Generated {sample_index} augmented images.")
    print(f"Labels saved to: {OUTPUT_LABELS}")


if __name__ == "__main__":
    main()
