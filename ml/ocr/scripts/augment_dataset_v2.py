
import json
import random

import numpy as np

from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 43
AUGMENTATIONS_PER_IMAGE = 3

random.seed(SEED)
np.random.seed(SEED)

ROOT_DIR = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2" / "generated"
SOURCE_IMAGE_DIR = SOURCE_DIR / "images"
SOURCE_LABELS = SOURCE_DIR / "labels.jsonl"

OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2" / "augmented"
OUTPUT_IMAGE_DIR = OUTPUT_DIR / "images"
OUTPUT_LABELS = OUTPUT_DIR / "labels.jsonl"


# --------------------------------------------------
# Augmentation functions
# All transformations preserve image dimensions.
# --------------------------------------------------

def rotate_image(image):
    angle = random.uniform(-1.5, 1.5)

    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255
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


def blur_image(image):
    radius = random.uniform(0.2, 0.8)

    return image.filter(
        ImageFilter.GaussianBlur(radius=radius)
    )


def change_brightness(image):
    factor = random.uniform(0.75, 1.25)

    return ImageEnhance.Brightness(image).enhance(factor)


def change_contrast(image):
    factor = random.uniform(0.75, 1.25)

    return ImageEnhance.Contrast(image).enhance(factor)


def add_noise(image):
    pixels = np.asarray(image, dtype=np.float32)

    sigma = random.uniform(2.0, 8.0)
    noise = np.random.normal(
        loc=0.0,
        scale=sigma,
        size=pixels.shape
    )

    noisy_pixels = np.clip(
        pixels + noise,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(noisy_pixels, mode="L")


# --------------------------------------------------
# Apply random transformations
# --------------------------------------------------

TRANSFORMATIONS = [
    rotate_image,
    translate_image,
    blur_image,
    change_brightness,
    change_contrast,
    add_noise,
]


def augment_image(image):
    original_size = image.size

    number_of_transformations = random.randint(1, 4)

    selected = random.sample(
        TRANSFORMATIONS,
        number_of_transformations
    )

    for transformation in selected:
        image = transformation(image)

    if image.size != original_size:
        raise ValueError(
            f"Image dimensions changed: "
            f"{original_size} -> {image.size}"
        )

    return image


# --------------------------------------------------
# Dataset generation
# --------------------------------------------------

def load_labels():
    with SOURCE_LABELS.open(
        "r",
        encoding="utf-8"
    ) as file:
        return [
            json.loads(line)
            for line in file
        ]


def main():
    OUTPUT_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = load_labels()

    print(f"Loaded {len(samples)} original images.")
    print(
        f"Generating {AUGMENTATIONS_PER_IMAGE} "
        f"augmentations per image..."
    )

    augmented_labels = []

    for index, sample in enumerate(samples):
        source_path = SOURCE_IMAGE_DIR / Path(sample["image"]).name

        original = Image.open(source_path).convert("L")

        for augmentation_index in range(
            AUGMENTATIONS_PER_IMAGE
        ):
            augmented = augment_image(original.copy())

            filename = (
                f"sample_{index:06d}_aug_"
                f"{augmentation_index + 1}.png"
            )

            augmented.save(
                OUTPUT_IMAGE_DIR / filename
            )

            augmented_labels.append({
                "image": f"images/{filename}",
                "text": sample["text"],
                "group_id": sample["group_id"],
            })

        if (index + 1) % 1000 == 0:
            print(
                f"Processed {index + 1}/{len(samples)} "
                f"original images"
            )

    with OUTPUT_LABELS.open(
        "w",
        encoding="utf-8"
    ) as file:
        for entry in augmented_labels:
            file.write(
                json.dumps(entry, ensure_ascii=False)
                + "\n"
            )

    print("\n--- Augmentation Report ---")
    print(f"Original images:   {len(samples)}")
    print(f"Augmented images:  {len(augmented_labels)}")
    print(
        f"Total images:      "
        f"{len(samples) + len(augmented_labels)}"
    )
    print(f"Output directory:  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
