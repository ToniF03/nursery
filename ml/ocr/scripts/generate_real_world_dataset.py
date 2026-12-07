
import json
import random
import textwrap
import unicodedata
import uuid

from pathlib import Path
from datetime import date, timedelta

from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.config.charset import (
    CHARACTERS,
    normalize_ocr_text,
    encode_text,
)


# ==================================================
# Configuration
# ==================================================

SEED = 42

DOCUMENTS_PER_CATEGORY = 25

PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754

MARGIN_X = 100
MARGIN_TOP = 100

BACKGROUND = 255
TEXT_COLOR = 20
LINE_COLOR = 160

ROOT_DIR = Path(__file__).resolve().parents[3]

FONT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "fonts"

OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"

IMAGE_DIR = OUTPUT_DIR / "images"
ANNOTATION_DIR = OUTPUT_DIR / "annotations"

GROUND_TRUTH_PATH = ANNOTATION_DIR / "ground_truth.jsonl"

random.seed(SEED)


# ==================================================
# Fonts
# ==================================================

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


def load_fonts():
    font_files = (
        list(FONT_DIR.glob("*.ttf"))
        + list(FONT_DIR.glob("*.otf"))
    )

    if not font_files:
        raise FileNotFoundError(
            f"No fonts found in {FONT_DIR}"
        )

    font_coverage = {
        path: get_font_characters(path)
        for path in font_files
    }

    print(f"Loaded {len(font_files)} fonts.")

    return font_coverage


def get_compatible_font(text, font_coverage, size):
    required = set(text)

    compatible = [
        path
        for path, supported in font_coverage.items()
        if required.issubset(supported)
    ]

    if not compatible:
        raise ValueError(
            f"No font supports all characters in: {text}"
        )

    font_path = random.choice(compatible)

    return ImageFont.truetype(
        str(font_path),
        size
    )


# ==================================================
# Synthetic data
# ==================================================

FIRST_NAMES = [
    "Anna", "Max", "Maria", "Thomas",
    "Peter", "Laura", "Michael", "Julia",
    "Sarah", "Stefan", "Lisa", "Martin",
]

LAST_NAMES = [
    "Müller", "Schmidt", "Schneider",
    "Fischer", "Weber", "Meyer",
    "Wagner", "Becker", "Hoffmann",
]

MEDICATIONS = [
    "Metformin", "Ibuprofen", "Paracetamol",
    "Ramipril", "Amlodipin", "Pantoprazol",
    "Bisoprolol", "Simvastatin", "Amoxicillin",
]

LAB_VALUES = [
    ("Hämoglobin", "13,2", "g/dl"),
    ("Leukozyten", "8400", "/µl"),
    ("Thrombozyten", "245", "/µl"),
    ("CRP", "12,4", "mg/l"),
    ("Glukose", "5,8", "mmol/L"),
    ("Kreatinin", "0,9", "mg/dl"),
    ("Natrium", "140", "mmol/L"),
    ("Kalium", "4,2", "mmol/L"),
]


def random_patient():
    return (
        f"{random.choice(FIRST_NAMES)} "
        f"{random.choice(LAST_NAMES)}"
    )


def random_date():
    start = date(2024, 1, 1)
    offset = random.randint(0, 730)

    return (
        start + timedelta(days=offset)
    ).strftime("%d.%m.%Y")


def random_medication():
    medication = random.choice(MEDICATIONS)
    dosage = random.choice([250, 500, 750, 850, 1000])
    frequency = random.choice([
        "1-0-0",
        "1-0-1",
        "1-1-1",
        "0-0-1",
    ])

    return (
        f"{medication} {dosage} mg "
        f"Dosierung: {frequency}"
    )


# ==================================================
# Document templates
# ==================================================

def medication_document():
    patient = random_patient()

    lines = [
        ("title", "Medikamentenplan"),
        ("body", f"Patient: {patient}"),
        ("body", f"Geburtsdatum: {random_date()}"),
        ("body", f"Erstellt am: {random_date()}"),
        ("section", "Medikamentenübersicht"),
        ("table", "Medikament - Stärke - Dosierung"),
    ]

    for _ in range(random.randint(4, 7)):
        medication = random.choice(MEDICATIONS)
        strength = random.choice([250, 500, 750, 1000])
        dosage = random.choice([
            "1-0-0", "1-0-1", "1-1-1", "0-0-1"
        ])

        lines.append((
            "table",
            f"{medication} - {strength} mg - {dosage}"
        ))

    lines.extend([
        ("section", "Hinweise"),
        ("body", "Einnahme gemäß ärztlicher Anordnung."),
        ("body", "Änderungen bitte dokumentieren."),
        ("body", f"Dokumentdatum: {random_date()}"),
    ])

    return lines


def laboratory_document():
    patient = random_patient()

    lines = [
        ("title", "Laborbefund"),
        ("body", f"Patient: {patient}"),
        ("body", f"Untersuchungsdatum: {random_date()}"),
        ("section", "Laborwerte"),
        ("table", "Parameter - Ergebnis - Einheit"),
    ]

    selected_values = random.sample(
        LAB_VALUES,
        k=random.randint(5, len(LAB_VALUES))
    )

    for name, value, unit in selected_values:
        lines.append((
            "table",
            f"{name} - {value} - {unit}"
        ))

    lines.extend([
        ("section", "Befund"),
        ("body", "Die Ergebnisse sind im klinischen Kontext"),
        ("body", "zu beurteilen."),
        ("body", "Elektronisch erstellter Laborbericht."),
    ])

    return lines


def medical_letter_document():
    patient = random_patient()

    paragraphs = [
        "Die Aufnahme erfolgte zur weiteren diagnostischen "
        "Abklärung und Behandlung.",

        "Bei der Untersuchung zeigte sich ein stabiler "
        "Allgemeinzustand ohne akute Auffälligkeiten.",

        "Die weitere Behandlung erfolgt gemäß dem "
        "individuellen Therapieplan.",

        "Eine ambulante Verlaufskontrolle wird empfohlen.",
    ]

    lines = [
        ("title", "Ärztlicher Bericht"),
        ("body", f"Patient: {patient}"),
        ("body", f"Datum: {random_date()}"),
        ("section", "Anamnese"),
    ]

    lines.extend([
        ("paragraph", paragraph)
        for paragraph in random.sample(
            paragraphs,
            k=random.randint(2, 4)
        )
    ])

    lines.extend([
        ("section", "Diagnostik"),
        ("paragraph", "Die erhobenen Befunde wurden ausgewertet."),
        ("section", "Therapie und Empfehlung"),
        ("paragraph", "Die Behandlung wird planmäßig fortgesetzt."),
        ("paragraph", "Eine erneute Kontrolle ist vorgesehen."),
    ])

    return lines


def nursing_document():
    patient = random_patient()

    entries = [
        "Patient mobil und ansprechbar.",
        "Unterstützung bei der Körperpflege durchgeführt.",
        "Nahrungsaufnahme vollständig erfolgt.",
        "Flüssigkeitsaufnahme dokumentiert.",
        "Keine besonderen Vorkommnisse.",
        "Mobilisation mit Unterstützung durchgeführt.",
        "Patient äußert keine akuten Beschwerden.",
    ]

    lines = [
        ("title", "Pflegebericht"),
        ("body", f"Patient: {patient}"),
        ("body", f"Datum: {random_date()}"),
        ("section", "Pflegeverlauf"),
    ]

    for index, entry in enumerate(
        random.sample(entries, k=5),
        start=1
    ):
        lines.append((
            "paragraph",
            f"{index}. {entry}"
        ))

    lines.extend([
        ("section", "Weitere Hinweise"),
        ("body", "Verlaufskontrolle gemäß Pflegeplanung."),
        ("body", "Dokumentation abgeschlossen."),
    ])

    return lines


DOCUMENT_GENERATORS = {
    "medication": medication_document,
    "laboratory": laboratory_document,
    "medical_letters": medical_letter_document,
    "nursing": nursing_document,
}


# ==================================================
# Text wrapping
# ==================================================

def wrap_text(text, font, max_width, draw):
    words = text.split()

    result = []
    current = ""

    for word in words:
        candidate = (
            f"{current} {word}".strip()
        )

        if draw.textlength(
            candidate,
            font=font
        ) <= max_width:
            current = candidate
        else:
            if current:
                result.append(current)

            current = word

    if current:
        result.append(current)

    return result


# ==================================================
# Rendering
# ==================================================

def render_document(document_id, category, content, font_coverage):
    image = Image.new(
        "L",
        (PAGE_WIDTH, PAGE_HEIGHT),
        color=BACKGROUND
    )

    draw = ImageDraw.Draw(image)

    annotations = []

    y = MARGIN_TOP

    # Decorative document header
    draw.line(
        (MARGIN_X, y, PAGE_WIDTH - MARGIN_X, y),
        fill=LINE_COLOR,
        width=2
    )

    y += 40

    for role, original_text in content:

        text = normalize_ocr_text(original_text)

        # Validate against the existing OCR charset.
        encode_text(text)

        if role == "title":
            font_size = 38
            spacing = 65

        elif role == "section":
            font_size = 27
            spacing = 48

        elif role == "table":
            font_size = 22
            spacing = 38

        elif role == "paragraph":
            font_size = 23
            spacing = 38

        else:
            font_size = 22
            spacing = 38

        font = get_compatible_font(
            text,
            font_coverage,
            font_size
        )

        wrapped_lines = wrap_text(
            text,
            font,
            PAGE_WIDTH - 2 * MARGIN_X,
            draw
        )

        if role == "section":
            y += 15

        for line_text in wrapped_lines:
            bbox = draw.textbbox(
                (0, 0),
                line_text,
                font=font
            )

            text_height = bbox[3] - bbox[1]

            x = MARGIN_X

            draw.text(
                (x, y - bbox[1]),
                line_text,
                font=font,
                fill=TEXT_COLOR
            )

            annotations.append({
                "text": line_text,
                "bbox": [
                    x + bbox[0],
                    y,
                    x + bbox[2],
                    y + text_height,
                ],
                "role": role,
            })

            y += spacing

        if role == "section":
            draw.line(
                (
                    MARGIN_X,
                    y - 10,
                    PAGE_WIDTH - MARGIN_X,
                    y - 10,
                ),
                fill=LINE_COLOR,
                width=1
            )

        y += 5

    if y > PAGE_HEIGHT - 100:
        raise ValueError(
            f"Document {document_id} exceeds page height."
        )

    # Footer
    draw.line(
        (
            MARGIN_X,
            PAGE_HEIGHT - 100,
            PAGE_WIDTH - MARGIN_X,
            PAGE_HEIGHT - 100,
        ),
        fill=LINE_COLOR,
        width=1
    )

    return image, annotations


# ==================================================
# Dataset generation
# ==================================================

def main():
    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ANNOTATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    font_coverage = load_fonts()

    generated = 0

    with GROUND_TRUTH_PATH.open(
        "w",
        encoding="utf-8"
    ) as annotation_file:

        for category, generator in DOCUMENT_GENERATORS.items():

            category_dir = IMAGE_DIR / category

            category_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            print(f"\nGenerating {category} documents...")

            for index in range(DOCUMENTS_PER_CATEGORY):

                document_id = (
                    f"{category}_{index:04d}_"
                    f"{uuid.uuid4().hex[:8]}"
                )

                content = generator()

                image, annotations = render_document(
                    document_id,
                    category,
                    content,
                    font_coverage
                )

                filename = f"{document_id}.png"

                image_path = category_dir / filename

                image.save(image_path)

                full_text = "\n".join(
                    annotation["text"]
                    for annotation in annotations
                )

                entry = {
                    "document_id": document_id,
                    "category": category,
                    "image": str(
                        image_path.relative_to(OUTPUT_DIR)
                    ).replace("\\", "/"),
                    "width": PAGE_WIDTH,
                    "height": PAGE_HEIGHT,
                    "text": full_text,
                    "lines": annotations,
                }

                annotation_file.write(
                    json.dumps(
                        entry,
                        ensure_ascii=False
                    ) + "\n"
                )

                generated += 1

    print("\n" + "=" * 55)
    print("REAL-WORLD DATASET GENERATION COMPLETE")
    print("=" * 55)
    print(f"Documents generated: {generated}")
    print(f"Images directory: {IMAGE_DIR}")
    print(f"Annotations: {GROUND_TRUTH_PATH}")


if __name__ == "__main__":
    main()
