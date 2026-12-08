from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from ml.ocr.config.charset import encode_text
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch


SPLITS = ("train", "validation", "test")
BBOX_KEYS = ("bbox",)


class ValidationReport:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checked_images = 0
        self.checked_annotations = 0
        self.checked_characters = 0
        self.checked_words = 0
        self.checked_lines = 0

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Labels file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object in {path}, line {line_number}."
                )
            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def validate_bbox(
    bbox: Any,
    *,
    context: str,
    report: ValidationReport,
    tolerance: float = 1e-6,
) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        report.error(f"{context}: bbox must be a list of four numbers.")
        return False

    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        report.error(f"{context}: bbox contains non-numeric values.")
        return False

    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        report.error(f"{context}: bbox contains NaN or infinity.")
        return False

    if (
        x1 < -tolerance or y1 < -tolerance
        or x2 > 1.0 + tolerance or y2 > 1.0 + tolerance
    ):
        report.error(f"{context}: bbox outside normalized image bounds: {bbox}")
        return False

    if x2 < x1 or y2 < y1:
        report.error(f"{context}: bbox has inverted coordinates: {bbox}")
        return False

    return True


def validate_annotation(
    record: dict[str, Any],
    image_size: tuple[int, int],
    report: ValidationReport,
) -> None:
    context = str(record.get("sample_id", record.get("image", "<unknown>")))
    annotation = record.get("annotation")

    if not isinstance(annotation, dict):
        report.error(f"{context}: missing annotation object.")
        return

    report.checked_annotations += 1
    image_width, image_height = image_size

    if annotation.get("coordinate_system") != "normalized":
        report.error(
            f"{context}: expected normalized coordinates, got "
            f"{annotation.get('coordinate_system')!r}."
        )

    if annotation.get("width") != image_width or annotation.get("height") != image_height:
        report.error(
            f"{context}: annotation dimensions "
            f"{annotation.get('width')}x{annotation.get('height')} do not match "
            f"image dimensions {image_width}x{image_height}."
        )

    if annotation.get("image") != record.get("image"):
        report.error(
            f"{context}: annotation image path differs from JSONL image path."
        )

    label_text = record.get("text")
    if annotation.get("text") != label_text:
        report.error(f"{context}: document annotation text differs from label text.")

    blocks = annotation.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        report.error(f"{context}: annotation has no blocks.")
        return

    all_lines: list[dict[str, Any]] = []

    for block_index, block in enumerate(blocks):
        block_context = f"{context}/block[{block_index}]"
        if not isinstance(block, dict):
            report.error(f"{block_context}: block is not an object.")
            continue

        validate_bbox(
            block.get("bbox"),
            context=block_context,
            report=report,
        )

        lines = block.get("lines")
        if not isinstance(lines, list) or not lines:
            report.error(f"{block_context}: block has no lines.")
            continue

        for line_index, line in enumerate(lines):
            line_context = f"{block_context}/line[{line_index}]"
            if not isinstance(line, dict):
                report.error(f"{line_context}: line is not an object.")
                continue

            all_lines.append(line)
            report.checked_lines += 1

            if not isinstance(line.get("text"), str) or not line["text"]:
                report.error(f"{line_context}: line text is empty or invalid.")
                continue

            validate_bbox(
                line.get("bbox"),
                context=line_context,
                report=report,
            )

            words = line.get("words")
            if not isinstance(words, list):
                report.error(f"{line_context}: words must be a list.")
                continue

            expected_words = [m.group(0) for m in re.finditer(r"\S+", line["text"])]
            actual_words: list[str] = []

            for word_index, word in enumerate(words):
                word_context = f"{line_context}/word[{word_index}]"
                if not isinstance(word, dict):
                    report.error(f"{word_context}: word is not an object.")
                    continue

                word_text = word.get("text")
                if not isinstance(word_text, str) or not word_text:
                    report.error(f"{word_context}: word text is empty or invalid.")
                    continue

                actual_words.append(word_text)
                report.checked_words += 1

                validate_bbox(
                    word.get("bbox"),
                    context=word_context,
                    report=report,
                )

                characters = word.get("characters")
                if not isinstance(characters, list):
                    report.error(f"{word_context}: characters must be a list.")
                    continue

                actual_characters: list[str] = []
                for char_index, character in enumerate(characters):
                    char_context = f"{word_context}/char[{char_index}]"
                    if not isinstance(character, dict):
                        report.error(f"{char_context}: character is not an object.")
                        continue

                    char_text = character.get("text")
                    if not isinstance(char_text, str) or len(char_text) != 1:
                        report.error(
                            f"{char_context}: expected exactly one character, "
                            f"got {char_text!r}."
                        )
                        continue

                    actual_characters.append(char_text)
                    report.checked_characters += 1
                    validate_bbox(
                        character.get("bbox"),
                        context=char_context,
                        report=report,
                    )

                if "".join(actual_characters) != word_text:
                    report.error(
                        f"{word_context}: character annotations "
                        f"{''.join(actual_characters)!r} do not reconstruct "
                        f"word {word_text!r}."
                    )

            if actual_words != expected_words:
                report.error(
                    f"{line_context}: word annotations {actual_words!r} "
                    f"do not match text tokens {expected_words!r}."
                )

    if len(all_lines) != 1:
        report.error(
            f"{context}: expected exactly one line annotation per rendered "
            f"image, found {len(all_lines)}."
        )
    elif all_lines[0].get("text") != label_text:
        report.error(f"{context}: line annotation text differs from JSONL label.")


def validate_split(
    split_name: str,
    rendered_dir: Path,
    report: ValidationReport,
    limit: int | None,
) -> tuple[list[dict[str, Any]], OCRDataset]:
    labels_path = rendered_dir / f"{split_name}.jsonl"
    records = read_jsonl(labels_path)

    if limit is not None:
        records_to_check = records[:limit]
    else:
        records_to_check = records

    seen_ids: set[str] = set()
    seen_images: set[str] = set()

    for index, record in enumerate(records_to_check):
        context = f"{split_name}[{index}]"
        for field in ("image", "text", "sample_id", "source_sample_id",
                      "group_id", "template_family_id"):
            if field not in record:
                report.error(f"{context}: missing required field {field!r}.")

        sample_id = record.get("sample_id")
        if sample_id:
            if sample_id in seen_ids:
                report.error(f"{context}: duplicate sample_id {sample_id!r}.")
            seen_ids.add(sample_id)

        image_ref = record.get("image")
        if not isinstance(image_ref, str) or not image_ref:
            report.error(f"{context}: invalid image path.")
            continue

        if image_ref in seen_images:
            report.error(f"{context}: duplicate image path {image_ref!r}.")
        seen_images.add(image_ref)

        # JSONL image references are relative to rendered_dir, e.g.
        # images/train/example.png. This is the same joining behavior as
        # OCRDataset.__getitem__.
        image_path = rendered_dir / image_ref
        if not image_path.is_file():
            report.error(f"{context}: image file does not exist: {image_path}")
            continue

        try:
            with Image.open(image_path) as image:
                image.load()
                image_size = image.size
                image_mode = image.mode

                if image_mode != "L":
                    report.error(
                        f"{context}: expected grayscale mode 'L', got {image_mode!r}."
                    )
                if image.height != 64:
                    report.error(
                        f"{context}: expected image height 64, got {image.height}."
                    )
                if image.width <= 0 or image.width > 1600:
                    report.error(
                        f"{context}: invalid image width {image.width}."
                    )

                # Check that the image actually contains some dark ink.
                extrema = image.getextrema()
                if extrema is None or extrema[0] == 255:
                    report.error(f"{context}: image appears completely white.")

            report.checked_images += 1
            validate_annotation(record, image_size, report)

        except Exception as exc:
            report.error(f"{context}: cannot decode image {image_path}: {exc}")

        text = record.get("text")
        if not isinstance(text, str) or not text:
            report.error(f"{context}: text label is empty or invalid.")
        else:
            try:
                encode_text(text)
            except Exception as exc:
                report.error(f"{context}: encode_text failed: {exc}")

        if record.get("fragment_count", 0) < 1:
            report.error(f"{context}: invalid fragment_count.")
        if not isinstance(record.get("fragment_index"), int):
            report.error(f"{context}: fragment_index must be an integer.")

    # Use the actual project Dataset implementation, with rendered_dir as
    # images_dir because JSONL paths already begin with images/<split>/.
    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=rendered_dir,
        image_height=64,
    )

    dataset_indices = range(len(dataset)) if limit is None else range(
        min(limit, len(dataset))
    )
    for index in dataset_indices:
        try:
            item = dataset[index]
            image_tensor = item["image"]
            target = item["target"]

            if image_tensor.ndim != 3 or image_tensor.shape[0] != 1:
                report.error(
                    f"{split_name}[{index}]: unexpected tensor shape "
                    f"{tuple(image_tensor.shape)}."
                )
            if image_tensor.shape[1] != 64:
                report.error(
                    f"{split_name}[{index}]: Dataset returned height "
                    f"{image_tensor.shape[1]}, expected 64."
                )
            if not torch.isfinite(image_tensor).all():
                report.error(f"{split_name}[{index}]: image tensor is non-finite.")
            if image_tensor.min() < 0 or image_tensor.max() > 1:
                report.error(
                    f"{split_name}[{index}]: tensor values outside [0, 1]."
                )
            if target.numel() == 0:
                report.error(f"{split_name}[{index}]: encoded target is empty.")
        except Exception as exc:
            report.error(f"{split_name}[{index}]: OCRDataset failed: {exc}")

    # Exercise the existing collate function on a small real batch.
    batch_count = min(4, len(dataset))
    if batch_count:
        try:
            batch = collate_ocr_batch([dataset[i] for i in range(batch_count)])
            if batch["images"].ndim != 4:
                report.error(f"{split_name}: collated images must be 4D.")
            if batch["images"].shape[0] != batch_count:
                report.error(f"{split_name}: collated batch size mismatch.")
            if batch["targets"].numel() == 0:
                report.error(f"{split_name}: collated targets are empty.")
        except Exception as exc:
            report.error(f"{split_name}: collate_ocr_batch failed: {exc}")

    return records, dataset


def validate_cross_split(records_by_split: dict[str, list[dict[str, Any]]],
                         report: ValidationReport) -> None:
    owners: dict[str, str] = {}
    for split_name, records in records_by_split.items():
        for record in records:
            for field in ("template_family_id", "group_id", "source_sample_id"):
                value = record.get(field)
                if value is None:
                    continue
                key = f"{field}:{value}"
                if key in owners and owners[key] != split_name:
                    report.error(
                        f"Cross-split leakage: {key} appears in "
                        f"{owners[key]} and {split_name}."
                    )
                owners[key] = split_name


def validate_fragment_reconstruction(
    records_by_split: dict[str, list[dict[str, Any]]],
    report: ValidationReport,
) -> None:
    """
    Verify that multiple rendered line fragments reconstruct their source text
    exactly and that fragment indices/counts are complete and consistent.
    """
    for split_name, records in records_by_split.items():
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            source_id = record.get("source_sample_id")
            if source_id is not None:
                grouped[str(source_id)].append(record)

        for source_id, fragments in grouped.items():
            context = f"{split_name}/{source_id}"
            source_texts = {item.get("source_text") for item in fragments}
            counts = {item.get("fragment_count") for item in fragments}

            if len(source_texts) != 1:
                report.error(f"{context}: fragments disagree on source_text.")
                continue
            if len(counts) != 1:
                report.error(f"{context}: fragments disagree on fragment_count.")
                continue

            expected_count = next(iter(counts))
            if not isinstance(expected_count, int) or expected_count < 1:
                report.error(f"{context}: invalid fragment_count {expected_count!r}.")
                continue

            ordered = sorted(
                fragments,
                key=lambda item: item.get("fragment_index", -1)
                if isinstance(item.get("fragment_index"), int) else -1,
            )
            indices = [item.get("fragment_index") for item in ordered]
            if indices != list(range(expected_count)):
                report.error(
                    f"{context}: expected fragment indices "
                    f"{list(range(expected_count))}, got {indices!r}."
                )
                continue

            reconstructed = "".join(
                item.get("text", "") for item in ordered
                if isinstance(item.get("text"), str)
            )
            source_text = next(iter(source_texts))
            if reconstructed != source_text:
                report.error(
                    f"{context}: fragments do not reconstruct source_text exactly."
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate rendered V3.3.2 line images, annotations and OCRDataset."
    )
    parser.add_argument(
        "--rendered-dir",
        type=Path,
        default=Path("ml/ocr/dataset/v3_3_2/rendered"),
        help="Rendered dataset root containing split JSONL and images/.",
    )
    parser.add_argument(
        "--split",
        choices=(*SPLITS, "all"),
        default="all",
        help="Which split to validate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of records per split (smoke test).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report output path.",
    )
    args = parser.parse_args()

    rendered_dir = args.rendered_dir
    if not rendered_dir.is_dir():
        raise FileNotFoundError(f"Rendered directory not found: {rendered_dir}")

    manifest_path = rendered_dir / "render_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = ValidationReport()

    split_names = SPLITS if args.split == "all" else (args.split,)
    records_by_split: dict[str, list[dict[str, Any]]] = {}

    print("=" * 72)
    print("NURSERY OCR – V3.3.2 SYNTHETIC DATASET VALIDATION")
    print("=" * 72)
    print(f"Rendered directory: {rendered_dir}")
    print(f"Validation mode: {'all records' if args.limit is None else f'first {args.limit} per split'}")

    for split_name in split_names:
        print(f"\nValidating {split_name}...")
        records, _dataset = validate_split(
            split_name,
            rendered_dir,
            report,
            args.limit,
        )
        records_by_split[split_name] = records

        manifest_split = manifest.get("splits", {}).get(split_name, {})
        if args.limit is None and manifest_split:
            expected = manifest_split.get("rendered_lines")
            if expected != len(records):
                report.error(
                    f"{split_name}: manifest says {expected} lines, "
                    f"JSONL contains {len(records)}."
                )

        print(f"  JSONL records: {len(records):,}")

    if args.split == "all" and args.limit is None:
        validate_cross_split(records_by_split, report)
        validate_fragment_reconstruction(records_by_split, report)

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY")
    print("=" * 72)
    print(f"Images checked:       {report.checked_images:,}")
    print(f"Annotations checked:  {report.checked_annotations:,}")
    print(f"Lines checked:        {report.checked_lines:,}")
    print(f"Words checked:        {report.checked_words:,}")
    print(f"Characters checked:   {report.checked_characters:,}")
    print(f"Errors:               {len(report.errors):,}")
    print(f"Warnings:             {len(report.warnings):,}")

    for warning in report.warnings[:30]:
        print(f"WARNING: {warning}")
    for error in report.errors[:100]:
        print(f"ERROR: {error}")
    if len(report.errors) > 100:
        print(f"... {len(report.errors) - 100} further errors omitted.")

    result = {
        "dataset_version": manifest.get("dataset_version"),
        "rendered_dir": str(rendered_dir),
        "splits_checked": list(split_names),
        "limit_per_split": args.limit,
        "images_checked": report.checked_images,
        "annotations_checked": report.checked_annotations,
        "lines_checked": report.checked_lines,
        "words_checked": report.checked_words,
        "characters_checked": report.checked_characters,
        "error_count": len(report.errors),
        "warning_count": len(report.warnings),
        "errors": report.errors,
        "warnings": report.warnings,
        "status": "passed" if not report.errors else "failed",
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Report written to: {args.report}")

    print(f"\nSTATUS: {result['status'].upper()}")
    return 0 if not report.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
