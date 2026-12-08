import hashlib
import json
import random

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
SAMPLES = 10_000

IMAGE_HEIGHT = 64
PADDING_X = 12

MIN_FONT_SIZE = 22
MAX_FONT_SIZE = 34

ROOT_DIR = Path(__file__).resolve().parents[3]

FONT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "fonts"

OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2" / "generated"
IMAGE_DIR = OUTPUT_DIR / "images"
LABELS_FILE = OUTPUT_DIR / "labels.jsonl"

random.seed(SEED)


# --------------------------------------------------
# Random data pools
# --------------------------------------------------

FIRST_NAMES = [
    "Anna", "Max", "Maria", "Thomas", "Peter",
    "Laura", "Michael", "Julia", "Andreas", "Sarah",
    "Stefan", "Lisa", "Martin", "Sophie", "Daniel",
    "Monika", "Paul", "Nina", "Markus", "Emma",
]

LAST_NAMES = [
    "Müller", "Schmidt", "Schneider", "Fischer",
    "Weber", "Meyer", "Wagner", "Becker",
    "Hoffmann", "Schulz", "Koch", "Richter",
    "Klein", "Wolf", "Neumann", "Schwarz",
]

MEDICATIONS = [
    "Metformin", "Ibuprofen", "Paracetamol",
    "Ramipril", "Amlodipin", "Pantoprazol",
    "Bisoprolol", "Simvastatin", "Novaminsulfon",
    "Omeprazol", "Amoxicillin", "ASS",
]

DOSAGES = [
    "1-0-0", "1-0-1", "1-1-1", "0-0-1",
    "0-1-0", "1-0-0-1", "2-0-0", "0-0-2",
]

# --------------------------------------------------
# Text generation
# --------------------------------------------------

def random_date():
    day = random.randint(1, 28)
    month = random.randint(1, 12)
    year = random.randint(1930, 2025)

    return f"{day:02d}.{month:02d}.{year}"


def random_decimal(minimum, maximum, decimals=1):
    value = random.uniform(minimum, maximum)
    return f"{value:.{decimals}f}".replace(".", ",")


def generate_text():
    first_name = random.choice(FIRST_NAMES)
    last_name = random.choice(LAST_NAMES)

    templates = [
        lambda: f"Patient: {first_name} {last_name}",

        lambda: f"Geburtsdatum: {random_date()}",

        lambda: (
            f"Hämoglobin: "
            f"{random_decimal(8.0, 18.0)} g/dl"
        ),

        lambda: (
            f"Leukozyten: "
            f"{random.randint(3000, 18000)} /µl"
        ),

        lambda: (
            f"Thrombozyten: "
            f"{random.randint(100, 450)} /µl"
        ),

        lambda: (
            f"CRP: "
            f"{random_decimal(0.1, 150.0)} mg/l"
        ),

        lambda: (
            f"Glukose: "
            f"{random_decimal(3.0, 15.0)} mmol/L"
        ),

        lambda: (
            f"Temperatur: "
            f"{random_decimal(35.0, 41.0)} °C"
        ),

        lambda: (
            f"Blutdruck: "
            f"{random.randint(90, 180)}/"
            f"{random.randint(50, 110)} mmHg"
        ),

        lambda: (
            f"Puls: "
            f"{random.randint(45, 130)} /min"
        ),

        lambda: (
            f"Sauerstoffsättigung: "
            f"{random.randint(85, 100)} %"
        ),

        lambda: (
            f"Gewicht: "
            f"{random_decimal(45.0, 150.0)} kg"
        ),

        lambda: (
            f"Größe: "
            f"{random.randint(145, 205)} cm"
        ),

        lambda: (
            f"Medikament: "
            f"{random.choice(MEDICATIONS)} "
            f"{random.choice([250, 500, 750, 850, 1000])} mg"
        ),

        lambda: (
            f"Dosierung: "
            f"{random.choice(DOSAGES)}"
        ),
        
        lambda: (
            f"BZ: "
            f"{random.randint(1, 400)} mg/dl"
        ),
        
        lambda: (
            f"Cholesterin: "
            f"{random.randint(30, 300)} mg/dl"
        ),
        
        lambda: (
            f"Blutzucker: "
            f"{random.randint(30, 300)} mg/dl"
        ),
    ]

    text = random.choice(templates)()

    return normalize_ocr_text(text)


# --------------------------------------------------
# Font handling
# --------------------------------------------------

def load_fonts():
    font_files = (
        list(FONT_DIR.glob("*.ttf"))
        + list(FONT_DIR.glob("*.otf"))
    )

    if not font_files:
        raise FileNotFoundError(
            f"No fonts found in: {FONT_DIR}"
        )

    return font_files


def get_font_characters(font_path):
    font = TTFont(font_path)

    characters = set()

    for table in font["cmap"].tables:
        if table.isUnicode():
            characters.update(
                chr(codepoint)
                for codepoint in table.cmap
                if codepoint <= 0x10FFFF
            )

    font.close()

    return characters


# --------------------------------------------------
# Image generation
# --------------------------------------------------

def render_text(text, font_coverage):
    required_characters = set(text)

    compatible_fonts = [
        font_path
        for font_path, supported in font_coverage.items()
        if required_characters.issubset(supported)
    ]

    if not compatible_fonts:
        raise ValueError(
            f"No compatible font found for text: {text}"
        )

    font_path = random.choice(compatible_fonts)

    font_size = random.randint(
        MIN_FONT_SIZE,
        MAX_FONT_SIZE
    )

    font = ImageFont.truetype(
        str(font_path),
        font_size
    )

    temporary_image = Image.new("L", (1, 1))
    draw = ImageDraw.Draw(temporary_image)
    bbox = draw.textbbox((0, 0), text, font=font)

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    image = Image.new(
        "L",
        (text_width + 2 * PADDING_X, IMAGE_HEIGHT),
        color=255
    )

    draw = ImageDraw.Draw(image)

    x = PADDING_X - bbox[0]
    y = (IMAGE_HEIGHT - text_height) // 2 - bbox[1]

    draw.text((x, y), text, font=font, fill=0)

    return image


def load_font_coverage(font_files):
    return {
        font_path: get_font_characters(font_path)
        for font_path in font_files
    }


# --------------------------------------------------
# Dataset generation
# --------------------------------------------------

def create_group_id(text):
    """
    Identical text always receives the same group ID.
    This prevents identical labels from crossing splits.
    """
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:16]


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    font_files = load_fonts()
    font_coverage = load_font_coverage(font_files)

    print(f"Found {len(font_files)} fonts.")
    print(f"Generating {SAMPLES} unique text samples...")

    used_texts = set()
    labels = []

    attempts = 0
    max_attempts = SAMPLES * 20

    while len(labels) < SAMPLES:
        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                "Could not generate enough unique texts."
            )

        # Normalize before duplicate detection, validation and rendering.
        text = normalize_ocr_text(generate_text())

        # Do not generate duplicate text samples.
        if text in used_texts:
            continue

        # Validate against the OCR vocabulary.
        try:
            encode_text(text)
        except ValueError as error:
            raise ValueError(
                f"Generated unsupported text: {text}"
            ) from error

        used_texts.add(text)

        index = len(labels)
        filename = f"sample_{index:06d}.png"

        image = render_text(text, font_coverage)

        image.save(IMAGE_DIR / filename)

        labels.append({
            "image": f"images/{filename}",
            "text": text,
            "group_id": create_group_id(text),
        })

        if (index + 1) % 1000 == 0:
            print(
                f"Generated {index + 1}/{SAMPLES} images"
            )

    with LABELS_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        for entry in labels:
            file.write(
                json.dumps(entry, ensure_ascii=False)
                + "\n"
            )

    print("\n--- Dataset Report ---")
    print(f"Images generated: {len(labels)}")
    print(f"Unique texts:     {len(used_texts)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Labels file:      {LABELS_FILE}")

    print("\nExample samples:")

    for entry in random.sample(labels, 10):
        print(f"- {entry['text']}")


if __name__ == "__main__":
    main()
