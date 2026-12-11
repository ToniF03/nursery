from __future__ import annotations

import json
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import torch

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.models.crnn import CRNN


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
TRAIN_JSONL = DATASET_DIR / "train.jsonl"
VALIDATION_JSONL = DATASET_DIR / "validation.jsonl"

OUTPUT_DIR = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_2" / "generalization_32"
)

SEED = 20261210
TRAIN_SAMPLE_COUNT = 32
VALIDATION_SAMPLE_COUNT = 64
IMAGE_HEIGHT = 64

# Indices used in the previous 16-sample memorization experiment.
# They are positional indices in rendered/train.jsonl.
PREVIOUS_16_INDICES = {
    4, 2, 3, 6, 0, 12, 3805, 6177,
    1503, 1170, 3867, 3572, 6066, 7071, 2588, 2724,
}

CATEGORY_KEYS = ("category", "text_type", "category_id", "type")
GROUP_KEYS = ("group_id", "sample_group_id")
FAMILY_KEYS = ("template_family_id", "family_id")


# ---------------------------------------------------------------------------
# Dataset loading and metadata
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc

            if not isinstance(item, dict):
                raise TypeError(f"{path}:{line_number}: expected a JSON object")
            if not isinstance(item.get("image"), str):
                raise TypeError(f"{path}:{line_number}: missing/invalid 'image'")
            if not isinstance(item.get("text"), str):
                raise TypeError(f"{path}:{line_number}: missing/invalid 'text'")
            records.append(item)

    return records


def first_string(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def category_of(record: dict[str, Any]) -> str:
    return first_string(record, CATEGORY_KEYS) or "unknown"


def group_of(record: dict[str, Any]) -> str | None:
    return first_string(record, GROUP_KEYS)


def family_of(record: dict[str, Any]) -> str | None:
    return first_string(record, FAMILY_KEYS)


def image_path_for(record: dict[str, Any]) -> Path:
    relative = Path(record["image"])
    if relative.is_absolute():
        raise ValueError(f"Expected a relative image path, got: {relative}")
    return DATASET_DIR / relative


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def required_ctc_steps(encoded: list[int]) -> int:
    adjacent_repeats = sum(a == b for a, b in zip(encoded, encoded[1:]))
    return len(encoded) + adjacent_repeats


def inspect_split(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    categories: Counter[str] = Counter()
    fonts: Counter[str] = Counter()
    normalized_texts: dict[str, list[int]] = defaultdict(list)
    image_paths: dict[str, list[int]] = defaultdict(list)
    group_ids: dict[str, list[int]] = defaultdict(list)
    family_ids: dict[str, list[int]] = defaultdict(list)

    widths: list[int] = []
    text_lengths: list[int] = []
    ctc_margins: list[int] = []
    blank_or_uniform_images: list[int] = []

    for index, record in enumerate(records):
        categories[category_of(record)] += 1
        font = first_string(record, ("font", "font_name"))
        if font:
            fonts[font] += 1

        raw_text = record["text"]
        normalized = normalize_ocr_text(raw_text)
        if not normalized:
            errors.append(f"[{index}] empty normalized label")
            continue

        try:
            encoded = encode_text(normalized)
        except Exception as exc:
            errors.append(f"[{index}] unsupported label character(s): {exc}")
            continue

        normalized_texts[normalized].append(index)
        image_paths[record["image"]].append(index)

        group_id = group_of(record)
        family_id = family_of(record)
        if group_id:
            group_ids[group_id].append(index)
        if family_id:
            family_ids[family_id].append(index)

        path = image_path_for(record)
        if not path.exists():
            errors.append(f"[{index}] missing image: {path}")
            continue

        try:
            with Image.open(path) as source:
                source.verify()
            with Image.open(path) as source:
                gray = source.convert("L")
                original_width, original_height = gray.size
                if original_width <= 0 or original_height <= 0:
                    errors.append(f"[{index}] invalid image dimensions: {gray.size}")
                    continue

                resized_width = max(
                    1, round(original_width * IMAGE_HEIGHT / original_height)
                )
                resized = gray.resize(
                    (resized_width, IMAGE_HEIGHT),
                    Image.Resampling.LANCZOS,
                )
                extrema = resized.getextrema()
                if extrema[0] == extrema[1]:
                    blank_or_uniform_images.append(index)

        except Exception as exc:
            errors.append(f"[{index}] unreadable image {path}: {exc}")
            continue

        output_steps = int(
            CRNN.output_lengths(
                torch.tensor([resized_width], dtype=torch.long)
            )[0].item()
        )
        minimum_steps = required_ctc_steps(encoded)
        margin = output_steps - minimum_steps

        widths.append(resized_width)
        text_lengths.append(len(encoded))
        ctc_margins.append(margin)

        if margin < 0:
            errors.append(
                f"[{index}] CTC-infeasible: {output_steps} output steps, "
                f"{minimum_steps} required"
            )

    duplicate_texts = {
        text: indices for text, indices in normalized_texts.items() if len(indices) > 1
    }
    duplicate_images = {
        path: indices for path, indices in image_paths.items() if len(indices) > 1
    }

    if duplicate_texts:
        warnings.append(
            f"{len(duplicate_texts)} normalized text(s) occur more than once"
        )
    if duplicate_images:
        errors.append(f"{len(duplicate_images)} image path(s) are referenced more than once")
    if blank_or_uniform_images:
        warnings.append(
            f"{len(blank_or_uniform_images)} image(s) are completely uniform: "
            f"{blank_or_uniform_images[:20]}"
        )

    return {
        "name": name,
        "count": len(records),
        "errors": errors,
        "warnings": warnings,
        "categories": dict(categories),
        "fonts": dict(fonts),
        "width_min": min(widths) if widths else None,
        "width_median": sorted(widths)[len(widths) // 2] if widths else None,
        "width_max": max(widths) if widths else None,
        "text_length_min": min(text_lengths) if text_lengths else None,
        "text_length_median": sorted(text_lengths)[len(text_lengths) // 2] if text_lengths else None,
        "text_length_max": max(text_lengths) if text_lengths else None,
        "ctc_margin_min": min(ctc_margins) if ctc_margins else None,
        "ctc_margin_median": sorted(ctc_margins)[len(ctc_margins) // 2] if ctc_margins else None,
        "duplicate_texts": {
            text: indices for text, indices in list(duplicate_texts.items())[:50]
        },
        "duplicate_images": duplicate_images,
        "group_ids": set(group_ids),
        "family_ids": set(family_ids),
        "normalized_texts": set(normalized_texts),
    }


# ---------------------------------------------------------------------------
# Balanced, reproducible selection
# ---------------------------------------------------------------------------

def balanced_selection(
    records: list[dict[str, Any]],
    count: int,
    seed: int,
    excluded_indices: set[int] | None = None,
    excluded_texts: set[str] | None = None,
    excluded_groups: set[str] | None = None,
) -> list[int]:
    excluded_indices = excluded_indices or set()
    excluded_texts = excluded_texts or set()
    excluded_groups = excluded_groups or set()

    buckets: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if index in excluded_indices:
            continue
        normalized = normalize_ocr_text(record["text"])
        if normalized in excluded_texts:
            continue
        group_id = group_of(record)
        if group_id and group_id in excluded_groups:
            continue
        buckets[category_of(record)].append(index)

    rng = random.Random(seed)
    for indices in buckets.values():
        rng.shuffle(indices)

    categories = sorted(buckets)
    rng.shuffle(categories)

    selected: list[int] = []
    selected_texts: set[str] = set()
    selected_groups: set[str] = set()

    # Round-robin across categories so one large category cannot dominate.
    while len(selected) < count:
        progress = False
        for category in categories:
            bucket = buckets[category]
            while bucket:
                index = bucket.pop()
                record = records[index]
                normalized = normalize_ocr_text(record["text"])
                group_id = group_of(record)
                if normalized in selected_texts:
                    continue
                if group_id and group_id in selected_groups:
                    continue

                selected.append(index)
                selected_texts.add(normalized)
                if group_id:
                    selected_groups.add(group_id)
                progress = True
                break

            if len(selected) >= count:
                break

        if not progress:
            break

    if len(selected) != count:
        counts = {category: len(values) for category, values in buckets.items()}
        raise RuntimeError(
            f"Could select only {len(selected)}/{count} samples while enforcing "
            "category balance and unique text/group constraints. "
            f"Remaining bucket sizes: {counts}. Check metadata or relax constraints."
        )

    return selected


# ---------------------------------------------------------------------------
# Preview and output
# ---------------------------------------------------------------------------

def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def save_training_contact_sheet(records: list[dict[str, Any]], indices: list[int], path: Path) -> None:
    card_width = 420
    card_height = 142
    columns = 2
    rows = (len(indices) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * card_width, rows * card_height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()

    for position, index in enumerate(indices):
        record = records[index]
        x = (position % columns) * card_width
        y = (position // columns) * card_height

        draw.rectangle((x + 5, y + 5, x + card_width - 5, y + card_height - 5), outline="#999999")
        title = (
            f"#{index} | {category_of(record)} | "
            f"family={family_of(record) or '-'}"
        )
        draw.text((x + 12, y + 10), title, fill="black", font=font)

        image_path = image_path_for(record)
        with Image.open(image_path) as source:
            gray = source.convert("L")
            preview_width = min(390, gray.width)
            preview_height = max(1, round(gray.height * preview_width / gray.width))
            preview = gray.resize((preview_width, preview_height), Image.Resampling.LANCZOS)
            canvas.paste(preview.convert("RGB"), (x + 12, y + 30))

        label = normalize_ocr_text(record["text"])
        wrapped = textwrap.wrap(label, width=58)
        draw.multiline_text(
            (x + 12, y + 82),
            "\n".join(wrapped[:3]),
            fill="black",
            font=font,
            spacing=2,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def serialize_selection(records: list[dict[str, Any]], indices: list[int]) -> list[dict[str, Any]]:
    output = []
    for index in indices:
        record = records[index]
        output.append({
            "dataset_index": index,
            "category": category_of(record),
            "image": record["image"],
            "text": normalize_ocr_text(record["text"]),
            "group_id": group_of(record),
            "template_family_id": family_of(record),
            "font": first_string(record, ("font", "font_name")),
        })
    return output


def main() -> None:
    print("=" * 76)
    print("NURSERY OCR - DATA PREFLIGHT AND GENERALIZATION SAMPLE SELECTION")
    print("=" * 76)
    print(f"Dataset: {DATASET_DIR}")

    train_records = read_jsonl(TRAIN_JSONL)
    validation_records = read_jsonl(VALIDATION_JSONL)

    print(f"Train records:      {len(train_records)}")
    print(f"Validation records: {len(validation_records)}")

    print("\n--- Inspecting training split ---")
    train_report = inspect_split("train", train_records)

    print("\n--- Inspecting validation split ---")
    validation_report = inspect_split("validation", validation_records)

    for report in (train_report, validation_report):
        print(f"\n[{report['name'].upper()}]")
        print(f"Samples:       {report['count']}")
        print(f"Categories:    {report['categories']}")
        print(f"Fonts:         {len(report['fonts'])}")
        print(
            "Image widths:  "
            f"{report['width_min']} / {report['width_median']} / {report['width_max']}"
        )
        print(
            "Text lengths:  "
            f"{report['text_length_min']} / {report['text_length_median']} / "
            f"{report['text_length_max']}"
        )
        print(
            "CTC margin:    "
            f"{report['ctc_margin_min']} / {report['ctc_margin_median']}"
        )
        print(f"Errors:        {len(report['errors'])}")
        for error in report["errors"][:30]:
            print(f"  ERROR: {error}")
        print(f"Warnings:      {len(report['warnings'])}")
        for warning in report["warnings"]:
            print(f"  WARNING: {warning}")

    group_overlap = train_report["group_ids"] & validation_report["group_ids"]
    family_overlap = train_report["family_ids"] & validation_report["family_ids"]
    text_overlap = train_report["normalized_texts"] & validation_report["normalized_texts"]

    print("\n--- Train/validation leakage checks ---")
    print(f"Shared group IDs:       {len(group_overlap)}")
    print(f"Shared template families: {len(family_overlap)}")
    print(f"Shared normalized texts: {len(text_overlap)}")

    if group_overlap:
        print(f"  WARNING shared groups: {list(group_overlap)[:20]}")
    if family_overlap:
        print(f"  WARNING shared families: {list(family_overlap)[:20]}")
    if text_overlap:
        print(f"  WARNING shared texts (first 10): {list(text_overlap)[:10]}")

    if train_report["errors"] or validation_report["errors"]:
        raise RuntimeError(
            "Preflight found errors. Fix them before starting another training run."
        )

    # Exclude previous indices, exact texts and groups. Family IDs are reported
    # separately; we do not require 32 different families because the dataset
    # may contain fewer template families than individual samples.
    previous_texts = {
        normalize_ocr_text(train_records[index]["text"])
        for index in PREVIOUS_16_INDICES
        if index < len(train_records)
    }
    previous_groups = {
        group_of(train_records[index])
        for index in PREVIOUS_16_INDICES
        if index < len(train_records) and group_of(train_records[index])
    }
    train_indices = balanced_selection(
        train_records,
        TRAIN_SAMPLE_COUNT,
        seed=SEED,
        excluded_indices=PREVIOUS_16_INDICES,
        excluded_texts=previous_texts,
        excluded_groups=previous_groups,
    )

    selected_train_groups = {
        group_of(train_records[index])
        for index in train_indices
        if group_of(train_records[index])
    }
    validation_indices = balanced_selection(
        validation_records,
        VALIDATION_SAMPLE_COUNT,
        seed=SEED + 1,
        excluded_groups=selected_train_groups,
    )

    selection_payload = {
        "dataset_version": "v3_3_2",
        "seed": SEED,
        "previous_16_indices_excluded": sorted(PREVIOUS_16_INDICES),
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "train_samples": serialize_selection(train_records, train_indices),
        "validation_samples": serialize_selection(validation_records, validation_indices),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT_DIR / "selection.json", selection_payload)
    save_json(
        OUTPUT_DIR / "preflight_report.json",
        {
            "train": {k: v for k, v in train_report.items()
                      if k not in {"group_ids", "family_ids", "normalized_texts"}},
            "validation": {k: v for k, v in validation_report.items()
                          if k not in {"group_ids", "family_ids", "normalized_texts"}},
            "leakage": {
                "shared_group_ids": sorted(group_overlap),
                "shared_template_families": sorted(family_overlap),
                "shared_normalized_text_count": len(text_overlap),
            },
        },
    )
    save_training_contact_sheet(
        train_records,
        train_indices,
        OUTPUT_DIR / "train_32_contact_sheet.png",
    )

    print("\n--- Selected training samples ---")
    for index in train_indices:
        record = train_records[index]
        print(
            f"[{index:5d}] {category_of(record):18s} "
            f"family={family_of(record) or '-'} | "
            f"{normalize_ocr_text(record['text'])}"
        )

    print("\n--- Selected validation distribution ---")
    print(dict(Counter(category_of(validation_records[i]) for i in validation_indices)))

    print("\nFiles written:")
    print(f"  {OUTPUT_DIR / 'preflight_report.json'}")
    print(f"  {OUTPUT_DIR / 'selection.json'}")
    print(f"  {OUTPUT_DIR / 'train_32_contact_sheet.png'}")
    print("\nNo model was trained and no checkpoint was modified.")


if __name__ == "__main__":
    main()
