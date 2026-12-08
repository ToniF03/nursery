from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.scripts.real_world.medication.annotation import HierarchicalAnnotationBuilder

# Run from the Nursery repository root:
# python -m ml.ocr.scripts.synthetic.render_synthetic_lines
SEED = 42
IMAGE_HEIGHT = 64
PADDING_X = 12
MIN_FONT_SIZE = 18
MAX_FONT_SIZE = 34
MAX_IMAGE_WIDTH = 1600
SPLIT_NAMES = ("train", "validation", "test")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc

            required = {
                "sample_id", "group_id", "template_family_id",
                "template_id", "text_type", "text",
            }
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"{path}, line {line_number}: missing fields {sorted(missing)}"
                )
            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def validate_source_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Fail fast if source split files contain leakage or duplicate samples."""
    family_owner: dict[str, str] = {}
    group_owner: dict[str, str] = {}
    sample_ids: set[str] = set()
    texts: set[str] = set()

    for split_name, records in splits.items():
        for record in records:
            family = record["template_family_id"]
            group_id = record["group_id"]
            sample_id = record["sample_id"]
            text = record["text"]

            if family in family_owner and family_owner[family] != split_name:
                raise RuntimeError(
                    f"Template-family leakage: {family} appears in "
                    f"{family_owner[family]} and {split_name}."
                )
            family_owner[family] = split_name

            if group_id in group_owner and group_owner[group_id] != split_name:
                raise RuntimeError(
                    f"group_id leakage: {group_id} appears in "
                    f"{group_owner[group_id]} and {split_name}."
                )
            group_owner[group_id] = split_name

            if sample_id in sample_ids:
                raise RuntimeError(f"Duplicate sample_id across splits: {sample_id}")
            sample_ids.add(sample_id)

            if text in texts:
                raise RuntimeError(f"Duplicate source text across splits: {text!r}")
            texts.add(text)

    if set(splits) != set(SPLIT_NAMES):
        raise RuntimeError(f"Expected splits {SPLIT_NAMES}, got {tuple(splits)}")


def font_character_coverage(font_path: Path) -> set[str]:
    font = TTFont(font_path, lazy=True)
    try:
        characters: set[str] = set()
        for table in font["cmap"].tables:
            if table.isUnicode():
                characters.update(
                    chr(codepoint)
                    for codepoint in table.cmap
                    if 0 <= codepoint <= 0x10FFFF
                )
        return characters
    finally:
        font.close()


def load_fonts(font_dir: Path) -> dict[Path, set[str]]:
    font_paths = sorted(
        list(font_dir.glob("*.ttf")) + list(font_dir.glob("*.otf"))
    )
    if not font_paths:
        raise FileNotFoundError(f"No .ttf or .otf fonts found in {font_dir}")

    coverage: dict[Path, set[str]] = {}
    for font_path in font_paths:
        try:
            supported = font_character_coverage(font_path)
            if supported:
                coverage[font_path] = supported
        except Exception as exc:
            print(f"Skipping unreadable font {font_path.name}: {exc}")

    if not coverage:
        raise RuntimeError(f"No readable fonts found in {font_dir}")
    return coverage


def choose_font(
    text: str,
    coverage: dict[Path, set[str]],
    rng: random.Random,
) -> Path:
    required = set(text)
    compatible = [
        path for path, supported in coverage.items()
        if required.issubset(supported)
    ]
    if not compatible:
        all_supported = set().union(*coverage.values())
        missing = sorted(required - all_supported)
        raise ValueError(
            f"No installed font can render characters {missing!r} in {text!r}"
        )
    return rng.choice(compatible)


def measure_text(
    text: str,
    font: ImageFont.FreeTypeFont,
) -> tuple[int, int, tuple[int, int, int, int]]:
    probe = Image.new("L", (1, 1), 255)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1], bbox


def wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """
    Wrap at whitespace without changing it.

    Whitespace runs stay attached to the following word. Therefore,
    concatenating the returned fragments reproduces the original text
    exactly, including repeated spaces.
    """
    import re

    if not text:
        return []

    tokens = re.findall(r"\s*\S+", text)
    if not tokens:
        return []

    draw = ImageDraw.Draw(Image.new("L", (1, 1), 255))
    fragments: list[str] = []
    current = ""

    for token in tokens:
        candidate = current + token
        bbox = draw.textbbox((0, 0), candidate, font=font)
        width = bbox[2] - bbox[0]

        if width <= max_width:
            current = candidate
            continue

        if current:
            fragments.append(current)
            current = token
            token_bbox = draw.textbbox((0, 0), token, font=font)
            if token_bbox[2] - token_bbox[0] > max_width:
                raise ValueError(
                    f"Single word exceeds maximum width: {token.strip()!r}"
                )
        else:
            raise ValueError(
                f"Single word exceeds maximum width: {token.strip()!r}"
            )

    if current:
        fragments.append(current)

    if "".join(fragments) != text:
        raise RuntimeError("Internal wrapping error: source whitespace changed.")

    return fragments


def render_line(
    text: str,
    font_path: Path,
    font_size: int,
    image_ref: str,
    document_id: str,
) -> tuple[Image.Image, dict[str, Any]]:
    font = ImageFont.truetype(str(font_path), font_size)
    text_width, text_height, text_bbox = measure_text(text, font)
    image_width = text_width + 2 * PADDING_X

    if image_width > MAX_IMAGE_WIDTH:
        raise ValueError(f"Rendered line exceeds {MAX_IMAGE_WIDTH}px: {text!r}")
    if text_height > IMAGE_HEIGHT:
        raise ValueError(
            f"Text height {text_height}px exceeds image height {IMAGE_HEIGHT}px; "
            f"font={font_path.name}, size={font_size}, text={text!r}"
        )

    image = Image.new("L", (image_width, IMAGE_HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    x = PADDING_X - text_bbox[0]
    y = (IMAGE_HEIGHT - text_height) // 2 - text_bbox[1]
    draw.text((x, y), text, font=font, fill=0)

    builder = HierarchicalAnnotationBuilder(
        document_id=document_id,
        image_name=image_ref,
        width=image.width,
        height=image.height,
    )
    builder.add_line(
        text=text,
        role="ocr_text_line",
        bbox=draw.textbbox((x, y), text, font=font),
        origin=(x, y),
        font=font,
        draw=draw,
        block_key="text_line",
        block_type="text_line",
    )
    return image, builder.build().to_dict()


def render_split(
    split_name: str,
    records: list[dict[str, Any]],
    coverage: dict[Path, set[str]],
    output_dir: Path,
    rng: random.Random,
) -> dict[str, Any]:
    image_dir = output_dir / "images" / split_name
    image_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / f"{split_name}.jsonl"
    rendered_records: list[dict[str, Any]] = []

    for record_index, source in enumerate(records, 1):
        source_text = normalize_ocr_text(source["text"]).strip()
        if not source_text:
            raise ValueError(f"Empty normalized text in {source['sample_id']}")
        encode_text(source_text)

        font_path = choose_font(source_text, coverage, rng)
        font_size = rng.randint(MIN_FONT_SIZE, MAX_FONT_SIZE)
        font = ImageFont.truetype(str(font_path), font_size)
        fragments = wrap_text(source_text, font, MAX_IMAGE_WIDTH - 2 * PADDING_X)
        if not fragments:
            raise ValueError(f"No fragments produced for {source['sample_id']}")
        if "".join(fragments) != source_text:
            raise RuntimeError(
                f"Wrapping changed source text for {source['sample_id']}: "
                f"{source_text!r} -> {fragments!r}"
            )

        for fragment_index, fragment in enumerate(fragments):
            # Keep fragments verbatim so whitespace at line boundaries
            # remains consistent with the original source text.
            encode_text(fragment)

            line_id = f"{source['sample_id']}_line_{fragment_index:03d}"
            filename = f"{line_id}.png"
            image_ref = f"images/{split_name}/{filename}"
            image, annotation = render_line(
                fragment, font_path, font_size, image_ref, line_id
            )
            image.save(image_dir / filename, format="PNG")

            rendered_records.append({
                # Fields consumed by OCRDataset:
                "image": image_ref,
                "text": fragment,
                # Provenance and grouping metadata:
                "sample_id": line_id,
                "source_sample_id": source["sample_id"],
                "group_id": source["group_id"],
                "template_family_id": source["template_family_id"],
                "template_id": source["template_id"],
                "text_type": source["text_type"],
                "line_id": line_id,
                "fragment_index": fragment_index,
                "fragment_count": len(fragments),
                "source_text": source_text,
                "font": font_path.name,
                "font_size": font_size,
                "width": image.width,
                "height": image.height,
                "annotation": annotation,
            })

        if record_index % 1000 == 0:
            print(f"  {split_name}: {record_index:,}/{len(records):,} source samples")

    with labels_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in rendered_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "source_samples": len(records),
        "rendered_lines": len(rendered_records),
        "categories": dict(sorted(
            Counter(item["text_type"] for item in rendered_records).items()
        )),
        "labels_file": str(labels_path),
        "images_dir": str(image_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render existing V3.3.2 family splits as grayscale OCR line images."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("ml/ocr/dataset/v3_3_2/splits"),
        help="Directory containing train.jsonl, validation.jsonl and test.jsonl.",
    )
    parser.add_argument(
        "--fonts-dir",
        type=Path,
        default=Path("ml/ocr/dataset/fonts"),
        help="Directory containing TTF/OTF fonts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/ocr/dataset/v3_3_2/rendered"),
        help="Output directory for line images, labels and manifest.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print("=" * 72)
    print("NURSERY OCR – V3.3.2 SYNTHETIC LINE RENDERING")
    print("=" * 72)

    source_splits = {
        name: read_jsonl(args.splits_dir / f"{name}.jsonl")
        for name in SPLIT_NAMES
    }
    validate_source_splits(source_splits)

    source_count = sum(len(rows) for rows in source_splits.values())
    family_count = len({
        row["template_family_id"]
        for rows in source_splits.values()
        for row in rows
    })
    print(f"Source samples: {source_count:,}")
    print(f"Template families: {family_count}")
    print("Split integrity: passed (no family/group/sample/text leakage)")

    coverage = load_fonts(args.fonts_dir)
    print(f"Fonts with readable character maps: {len(coverage)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset_version": "v3_3_2",
        "seed": args.seed,
        "image_mode": "L",
        "image_height": IMAGE_HEIGHT,
        "max_image_width": MAX_IMAGE_WIDTH,
        "font_size_range": [MIN_FONT_SIZE, MAX_FONT_SIZE],
        "source_samples": source_count,
        "template_families": family_count,
        "split_integrity": "validated_before_rendering",
        "annotation_format": "Document->Block->Line->Word->Character",
        "splits": {},
    }

    for split_name in SPLIT_NAMES:
        print(f"\nRendering {split_name}...")
        manifest["splits"][split_name] = render_split(
            split_name,
            source_splits[split_name],
            coverage,
            args.output_dir,
            rng,
        )

    manifest_path = args.output_dir / "render_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_lines = sum(
        entry["rendered_lines"] for entry in manifest["splits"].values()
    )
    print("\n" + "=" * 72)
    print("RENDERING COMPLETE")
    print("=" * 72)
    print(f"Source samples: {source_count:,}")
    print(f"Rendered line images: {total_lines:,}")
    for split_name in SPLIT_NAMES:
        item = manifest["splits"][split_name]
        print(
            f"  {split_name:<12} {item['rendered_lines']:>6,} images "
            f"from {item['source_samples']:,} source samples"
        )
    print(f"Output directory: {args.output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
