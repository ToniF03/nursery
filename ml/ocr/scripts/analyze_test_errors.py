
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

DEFAULT_RENDERED_DIR = (
    ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
)

DEFAULT_TEST_JSONL = DEFAULT_RENDERED_DIR / "test.jsonl"

DEFAULT_PREDICTIONS = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_2"
    / "test_evaluation_layer_norm"
    / "predictions.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_2"
    / "error_audit"
)

# Number of examples selected from each group.
TOP_WORST = 10
PER_CATEGORY = 4
PER_SMALL_FONT = 4
PER_FONT = 3
PER_SHORT_TEXT = 4

# Contact sheet layout.
COLUMNS = 2
PANEL_WIDTH = 1100
PANEL_HEIGHT = 210
IMAGE_SCALE = 2


# ============================================================
# JSONL
# ============================================================

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from error

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ============================================================
# Path handling
# ============================================================

def normalize_image_key(value: str) -> str:
    """
    Prediction paths may contain absolute Windows paths,
    while test.jsonl contains relative paths.
    The filename is unique within this rendered test split.
    """
    return Path(value.replace("\\", "/")).name


# ============================================================
# Metrics
# ============================================================

def edit_distance(reference: str, prediction: str) -> int:
    previous = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]

        for j, pred_char in enumerate(prediction, start=1):
            substitution = (
                previous[j - 1] + (ref_char != pred_char)
            )

            deletion = previous[j] + 1
            insertion = current[j - 1] + 1

            current.append(
                min(substitution, deletion, insertion)
            )

        previous = current

    return previous[-1]


def calculate_cer(reference: str, prediction: str) -> float:
    if not reference:
        return 0.0 if not prediction else 1.0

    return edit_distance(reference, prediction) / len(reference)


# ============================================================
# Data merging
# ============================================================

def merge_records(
    test_records: list[dict[str, Any]],
    prediction_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    test_by_image = {}

    for record in test_records:
        key = normalize_image_key(record["image"])

        if key in test_by_image:
            raise ValueError(f"Duplicate test image: {key}")

        test_by_image[key] = record

    predictions_by_image = {}

    for record in prediction_records:
        key = normalize_image_key(record["image"])

        if key in predictions_by_image:
            raise ValueError(f"Duplicate prediction image: {key}")

        predictions_by_image[key] = record

    missing_predictions = (
        test_by_image.keys() - predictions_by_image.keys()
    )

    missing_metadata = (
        predictions_by_image.keys() - test_by_image.keys()
    )

    if missing_predictions:
        raise ValueError(
            f"{len(missing_predictions)} test images have no prediction. "
            f"Examples: {list(missing_predictions)[:5]}"
        )

    if missing_metadata:
        raise ValueError(
            f"{len(missing_metadata)} predictions have no test metadata. "
            f"Examples: {list(missing_metadata)[:5]}"
        )

    merged = []

    for key, metadata in test_by_image.items():
        prediction = predictions_by_image[key]

        reference = metadata["text"]
        hypothesis = prediction["prediction"]

        distance = edit_distance(reference, hypothesis)

        item = {
            **metadata,
            "prediction": hypothesis,
            "edit_distance": distance,
            "cer": calculate_cer(reference, hypothesis),
            "exact_match": reference == hypothesis,
            "prediction_blank_ratio": prediction.get(
                "blank_ratio"
            ),
            "prediction_input_length": prediction.get(
                "input_length"
            ),
        }

        merged.append(item)

    return merged


# ============================================================
# Selection
# ============================================================

def select_examples(
    records: list[dict[str, Any]]
) -> list[dict[str, Any]]:

    selected: dict[str, dict[str, Any]] = {}

    def add(records_to_add: list[dict[str, Any]]) -> None:
        for record in records_to_add:
            selected[record["sample_id"]] = record

    sorted_records = sorted(
        records,
        key=lambda item: item["cer"],
        reverse=True,
    )

    # Worst overall examples.
    add(sorted_records[:TOP_WORST])

    # Worst examples from each category.
    categories = defaultdict(list)

    for record in records:
        categories[record.get("text_type", "unknown")].append(record)

    for category_records in categories.values():
        category_records.sort(
            key=lambda item: item["cer"],
            reverse=True,
        )
        add(category_records[:PER_CATEGORY])

    # Small font sizes.
    small_fonts = [
        record for record in records
        if int(record.get("font_size", 999)) <= 19
    ]

    small_fonts.sort(
        key=lambda item: item["cer"],
        reverse=True,
    )

    add(small_fonts[:PER_SMALL_FONT])

    # Worst examples per font.
    fonts = defaultdict(list)

    for record in records:
        fonts[record.get("font", "unknown")].append(record)

    font_results = []

    for font, font_records in fonts.items():
        font_records.sort(
            key=lambda item: item["cer"],
            reverse=True,
        )

        font_results.append(
            (font, font_records[:PER_FONT])
        )

    # Select examples from the most problematic fonts.
    font_results.sort(
        key=lambda item: sum(
            record["cer"] for record in item[1]
        ) / max(len(item[1]), 1),
        reverse=True,
    )

    for _, font_records in font_results[:5]:
        add(font_records)

    # Short texts.
    short_records = [
        record for record in records
        if len(record["text"]) < 40
    ]

    short_records.sort(
        key=lambda item: item["cer"],
        reverse=True,
    )

    add(short_records[:PER_SHORT_TEXT])

    return sorted(
        selected.values(),
        key=lambda item: item["cer"],
        reverse=True,
    )


# ============================================================
# Contact sheet
# ============================================================

def load_font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def shorten(text: str, limit: int = 150) -> str:
    if len(text) <= limit:
        return text

    return text[:limit - 3] + "..."


def draw_panel(
    canvas: Image.Image,
    record: dict[str, Any],
    image_path: Path,
    position: tuple[int, int],
) -> None:

    draw = ImageDraw.Draw(canvas)

    x, y = position

    title_font = load_font(20)
    text_font = load_font(16)

    # Metadata.
    title = (
        f"{record.get('text_type', 'unknown')} | "
        f"{record.get('font', 'unknown')} | "
        f"{record.get('font_size', '?')} px | "
        f"CER: {record['cer']:.1%}"
    )

    draw.text(
        (x + 12, y + 8),
        title,
        fill="black",
        font=title_font,
    )

    # Original image.
    with Image.open(image_path) as source:
        source = source.convert("L")

        new_width = source.width * IMAGE_SCALE
        new_height = source.height * IMAGE_SCALE

        source = source.resize(
            (new_width, new_height),
            Image.Resampling.NEAREST,
        )

        source = source.convert("RGB")

    max_width = PANEL_WIDTH - 24
    max_height = 75

    scale = min(
        max_width / source.width,
        max_height / source.height,
    )

    source = source.resize(
        (
            max(1, int(source.width * scale)),
            max(1, int(source.height * scale)),
        )
    )

    canvas.paste(source, (x + 12, y + 38))

    text_y = y + 122

    draw.text(
        (x + 12, text_y),
        "GROUND TRUTH: " + shorten(record["text"], 140),
        fill="black",
        font=text_font,
    )

    draw.text(
        (x + 12, text_y + 27),
        "PREDICTION: " + shorten(record["prediction"], 140),
        fill="darkred",
        font=text_font,
    )

    draw.text(
        (x + 12, text_y + 54),
        (
            f"Edit distance: {record['edit_distance']} | "
            f"Characters: {len(record['text'])} | "
            f"Image: {record['image']}"
        ),
        fill="gray",
        font=text_font,
    )

    draw.rectangle(
        (
            x,
            y,
            x + PANEL_WIDTH - 1,
            y + PANEL_HEIGHT - 1,
        ),
        outline="gray",
        width=2,
    )


def create_contact_sheets(
    records: list[dict[str, Any]],
    rendered_dir: Path,
    output_dir: Path,
) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)

    rows_per_sheet = 5
    panels_per_sheet = COLUMNS * rows_per_sheet

    for start in range(0, len(records), panels_per_sheet):
        batch = records[start:start + panels_per_sheet]

        sheet = Image.new(
            "RGB",
            (
                COLUMNS * PANEL_WIDTH,
                rows_per_sheet * PANEL_HEIGHT,
            ),
            "white",
        )

        for index, record in enumerate(batch):
            row = index // COLUMNS
            column = index % COLUMNS

            image_path = rendered_dir / record["image"]

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            draw_panel(
                sheet,
                record,
                image_path,
                (
                    column * PANEL_WIDTH,
                    row * PANEL_HEIGHT,
                ),
            )

        sheet_number = start // panels_per_sheet + 1

        output_path = (
            output_dir
            / f"contact_sheet_{sheet_number:02d}.png"
        )

        sheet.save(output_path)

        print(f"Created: {output_path}")


# ============================================================
# CSV report
# ============================================================

def write_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:

    fields = [
        "sample_id",
        "image",
        "text_type",
        "template_family_id",
        "template_id",
        "font",
        "font_size",
        "width",
        "height",
        "fragment_index",
        "fragment_count",
        "text",
        "prediction",
        "edit_distance",
        "cer",
        "exact_match",
        "prediction_blank_ratio",
        "prediction_input_length",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)


# ============================================================
# Summary
# ============================================================

def print_summary(records: list[dict[str, Any]]) -> None:

    total_chars = sum(len(r["text"]) for r in records)
    total_errors = sum(r["edit_distance"] for r in records)

    overall_cer = (
        total_errors / total_chars
        if total_chars else 0
    )

    print("\n" + "=" * 65)
    print("OCR ERROR AUDIT")
    print("=" * 65)

    print(f"Samples: {len(records)}")
    print(f"Reference characters: {total_chars}")
    print(f"Character errors: {total_errors}")
    print(f"Overall CER: {overall_cer:.2%}")

    print("\nCER BY CATEGORY")

    categories = defaultdict(list)

    for record in records:
        categories[record["text_type"]].append(record)

    for category, category_records in sorted(categories.items()):
        chars = sum(len(r["text"]) for r in category_records)
        errors = sum(r["edit_distance"] for r in category_records)

        cer = errors / chars if chars else 0

        print(
            f"{category:22s} "
            f"{len(category_records):5d} samples "
            f"CER {cer:7.2%}"
        )

    print("\nCER BY FONT SIZE")

    sizes = defaultdict(list)

    for record in records:
        sizes[record["font_size"]].append(record)

    for size, size_records in sorted(sizes.items()):
        chars = sum(len(r["text"]) for r in size_records)
        errors = sum(r["edit_distance"] for r in size_records)

        cer = errors / chars if chars else 0

        print(
            f"{str(size):>3s} px "
            f"{len(size_records):5d} samples "
            f"CER {cer:7.2%}"
        )

    print("=" * 65)


# ============================================================
# Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Analyze OCR test errors."
    )

    parser.add_argument(
        "--test",
        type=Path,
        default=DEFAULT_TEST_JSONL,
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )

    parser.add_argument(
        "--rendered-dir",
        type=Path,
        default=DEFAULT_RENDERED_DIR,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    args = parser.parse_args()

    print("Loading test metadata...")
    test_records = read_jsonl(args.test)

    print("Loading predictions...")
    prediction_records = read_jsonl(args.predictions)

    print("Merging metadata and predictions...")
    merged = merge_records(
        test_records,
        prediction_records,
    )

    print(f"Successfully merged {len(merged)} samples.")

    print_summary(merged)

    print("\nSelecting representative error examples...")
    selected = select_examples(merged)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_jsonl(
        args.output / "selected_examples.jsonl",
        selected,
    )

    write_csv(
        args.output / "all_predictions_with_metadata.csv",
        merged,
    )

    write_csv(
        args.output / "selected_examples.csv",
        selected,
    )

    create_contact_sheets(
        selected,
        args.rendered_dir,
        args.output,
    )

    print("\n" + "=" * 65)
    print("ERROR AUDIT COMPLETE")
    print("=" * 65)

    print(f"Selected examples: {len(selected)}")
    print(f"Output directory: {args.output}")


if __name__ == "__main__":
    main()
