from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


SEED = 42
SAMPLES_PER_SPLIT = 12

# Distinct colors for the three annotation levels.
LINE_COLOR = (0, 170, 70)
WORD_COLOR = (230, 55, 55)
CHAR_COLOR = (35, 105, 235)
TEXT_COLOR = (20, 20, 20)
PANEL_BG = (245, 245, 245)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {path}: {exc}"
                ) from exc
    return rows


def pixel_bbox(
    bbox: list[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox with 4 values, got {bbox!r}")

    x1, y1, x2, y2 = (float(value) for value in bbox)
    values = (x1, y1, x2, y2)

    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"Bounding box is not normalized: {bbox!r}")
    if x2 < x1 or y2 < y1:
        raise ValueError(f"Bounding box has inverted coordinates: {bbox!r}")

    return (
        round(x1 * width),
        round(y1 * height),
        round(x2 * width),
        round(y2 * height),
    )


def iter_annotation(annotation: dict[str, Any]):
    for block in annotation.get("blocks", []):
        for line in block.get("lines", []):
            yield line


def draw_boxes(
    image: Image.Image,
    annotation: dict[str, Any],
    level: str,
) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size

    for line in iter_annotation(annotation):
        if level == "line":
            box = pixel_bbox(line["bbox"], width, height)
            draw.rectangle(box, outline=LINE_COLOR, width=2)

        elif level == "word":
            for word in line.get("words", []):
                box = pixel_bbox(word["bbox"], width, height)
                draw.rectangle(box, outline=WORD_COLOR, width=2)

        elif level == "character":
            for word in line.get("words", []):
                for character in word.get("characters", []):
                    box = pixel_bbox(character["bbox"], width, height)
                    draw.rectangle(box, outline=CHAR_COLOR, width=1)

        elif level == "all":
            line_box = pixel_bbox(line["bbox"], width, height)
            draw.rectangle(line_box, outline=LINE_COLOR, width=2)

            for word in line.get("words", []):
                word_box = pixel_bbox(word["bbox"], width, height)
                draw.rectangle(word_box, outline=WORD_COLOR, width=2)

                for character in word.get("characters", []):
                    char_box = pixel_bbox(character["bbox"], width, height)
                    draw.rectangle(char_box, outline=CHAR_COLOR, width=1)
        else:
            raise ValueError(f"Unknown annotation level: {level}")

    return result


def safe_stem(row: dict[str, Any], index: int) -> str:
    return str(
        row.get("sample_id")
        or row.get("line_id")
        or row.get("source_sample_id")
        or f"sample_{index:06d}"
    ).replace("/", "_").replace("\\", "_")


def save_contact_sheet(
    image_paths: list[Path],
    output_path: Path,
    title: str,
    columns: int = 2,
    thumb_width: int = 1000,
) -> None:
    if not image_paths:
        return

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    panels: list[Image.Image] = []
    panel_width = thumb_width + 24

    for path in image_paths:
        with Image.open(path) as source:
            thumb = source.convert("RGB")
            scale = min(1.0, thumb_width / thumb.width)
            if scale < 1.0:
                thumb = thumb.resize(
                    (round(thumb.width * scale), round(thumb.height * scale)),
                    Image.Resampling.LANCZOS,
                )

        panel_height = thumb.height + 48
        panel = Image.new("RGB", (panel_width, panel_height), PANEL_BG)
        panel_draw = ImageDraw.Draw(panel)
        panel_draw.text((12, 8), path.stem, fill=TEXT_COLOR, font=font)
        panel.paste(thumb, (12, 36))
        panels.append(panel)

    rows = (len(panels) + columns - 1) // columns
    cell_height = max(panel.height for panel in panels)
    sheet = Image.new(
        "RGB",
        (columns * panel_width, rows * cell_height + 56),
        "white",
    )
    sheet_draw = ImageDraw.Draw(sheet)
    sheet_draw.text((12, 12), title, fill=TEXT_COLOR, font=font)

    for index, panel in enumerate(panels):
        x = (index % columns) * panel_width
        y = 56 + (index // columns) * cell_height
        sheet.paste(panel, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create visual overlays for V3.3.2 line, word and character "
            "bounding boxes."
        )
    )
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Path to train.jsonl, validation.jsonl or test.jsonl.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=None,
        help=(
            "Root used to resolve each JSONL 'image' path. "
            "Defaults to the parent directory of --labels."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Defaults to <labels-parent>/annotation_visualization.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=SAMPLES_PER_SPLIT,
        help=f"Number of deterministic random samples (default: {SAMPLES_PER_SPLIT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED}).",
    )
    args = parser.parse_args()

    labels_path = args.labels.resolve()
    images_root = (args.images_root or labels_path.parent).resolve()
    output_dir = (
        args.output
        or labels_path.parent / "annotation_visualization"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(labels_path)
    if not rows:
        raise RuntimeError(f"No samples found in {labels_path}")

    sample_count = min(args.samples, len(rows))
    rng = random.Random(args.seed)
    selected_indices = sorted(rng.sample(range(len(rows)), sample_count))

    print(f"Labels:      {labels_path}")
    print(f"Image root:  {images_root}")
    print(f"Samples:     {sample_count} / {len(rows)}")
    print(f"Output:      {output_dir}")

    outputs: dict[str, list[Path]] = {
        "line": [],
        "word": [],
        "character": [],
        "all": [],
    }

    for index in selected_indices:
        row = rows[index]
        image_relative = Path(row["image"])
        image_path = (images_root / image_relative).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image for sample {row.get('sample_id', index)} not found:\n"
                f"  {image_path}\n"
                "Check --images-root. For paths like 'images/train/name.png', "
                "--images-root must point to the rendered dataset directory."
            )

        annotation = row.get("annotation")
        if not isinstance(annotation, dict):
            raise ValueError(
                f"Sample {row.get('sample_id', index)} has no annotation object."
            )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        expected_width = int(annotation["width"])
        expected_height = int(annotation["height"])
        if image.size != (expected_width, expected_height):
            raise ValueError(
                f"Dimension mismatch for {image_path}: image={image.size}, "
                f"annotation={(expected_width, expected_height)}"
            )

        stem = safe_stem(row, index)

        for level in outputs:
            overlay = draw_boxes(image, annotation, level)
            output_path = output_dir / level / f"{stem}_{level}.png"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            overlay.save(output_path)
            outputs[level].append(output_path)

        print(f"[{len(outputs['all']):02d}/{sample_count:02d}] {stem}")

    for level, paths in outputs.items():
        save_contact_sheet(
            paths,
            output_dir / f"contact_sheet_{level}.png",
            title=f"V3.3.2 — {level.upper()} bounding boxes",
            columns=2,
        )

    print("\nDone.")
    print("Created:")
    for level in outputs:
        print(f"  {level:10}: {len(outputs[level])} overlays")
        print(f"              {output_dir / f'contact_sheet_{level}.png'}")


if __name__ == "__main__":
    main()
