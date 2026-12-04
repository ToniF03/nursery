
import json
import random

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"
TEST_LABELS = DATASET_DIR / "splits" / "test.jsonl"

OUTPUT_DIR = DATASET_DIR / "inspection"

SAMPLES_TO_INSPECT = 30
SEED = 42


def load_samples():
    with TEST_LABELS.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():
    random.seed(SEED)

    samples = load_samples()
    selected = random.sample(
        samples,
        min(SAMPLES_TO_INSPECT, len(samples))
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for index, sample in enumerate(selected):
        image_path = DATASET_DIR / sample["image"]

        image = Image.open(image_path).convert("L")

        # Enlarge image for easier visual inspection.
        scale = 2

        enlarged = image.resize(
            (image.width * scale, image.height * scale),
            Image.Resampling.NEAREST
        )

        header_height = 42

        canvas = Image.new(
            "RGB",
            (
                enlarged.width,
                enlarged.height + header_height
            ),
            "white"
        )

        canvas.paste(enlarged.convert("RGB"), (0, header_height))

        draw = ImageDraw.Draw(canvas)

        draw.text(
            (5, 5),
            f"Sample {index + 1}",
            fill="black",
            font=font
        )

        draw.text(
            (5, 22),
            sample["text"],
            fill="black",
            font=font
        )

        output_path = (
            OUTPUT_DIR / f"sample_{index + 1:02d}.png"
        )

        canvas.save(output_path)

    print(f"Inspected samples: {len(selected)}")
    print(f"Images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
