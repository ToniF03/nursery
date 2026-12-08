import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from ml.ocr.config.charset import encode_text, normalize_ocr_text


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[5]

IMAGE_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "real_world"
    / "images"
    / "medication_v2"
)

ANNOTATION_PATH = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "real_world"
    / "annotations"
    / "medication_v2.jsonl"
)

OUTPUT_IMAGE_DIR = IMAGE_DIR / "line_crops"

OUTPUT_ANNOTATION_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "real_world"
    / "annotations"
    / "medication_v2_lines"
)

SPLIT_RATIOS = {
    "train": 0.80,
    "validation": 0.10,
    "test": 0.10,
}

RANDOM_SEED = 42

# Small safety margin around the annotated line box.
CROP_PADDING_X = 5
CROP_PADDING_Y = 4

# Reject crops that are too small to be useful.
MIN_CROP_WIDTH = 2
MIN_CROP_HEIGHT = 2


# --------------------------------------------------
# Loading and validation
# --------------------------------------------------

def load_documents():
    if not ANNOTATION_PATH.exists():
        raise FileNotFoundError(
            f"Hierarchical annotation file not found: {ANNOTATION_PATH}"
        )

    documents = []

    with ANNOTATION_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

    if not documents:
        raise RuntimeError("No documents found in annotation file.")

    return documents


def validate_bbox(bbox, document_id, line_id):
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(
            f"Invalid bbox format in document {document_id}, line {line_id}."
        )

    if not all(isinstance(value, (int, float)) for value in bbox):
        raise ValueError(
            f"Non-numeric bbox in document {document_id}, line {line_id}."
        )

    x1, y1, x2, y2 = bbox

    if not (
        0.0 <= x1 < x2 <= 1.0
        and 0.0 <= y1 < y2 <= 1.0
    ):
        raise ValueError(
            f"Out-of-range normalized bbox in document "
            f"{document_id}, line {line_id}: {bbox}"
        )


# --------------------------------------------------
# Document-level split
# --------------------------------------------------

def create_document_splits(documents):
    """
    Split complete documents, never individual lines.

    This prevents lines from the same source document from appearing
    in more than one dataset split.
    """
    document_ids = sorted({
        document["document_id"]
        for document in documents
    })

    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(document_ids)

    total = len(document_ids)

    train_count = int(total * SPLIT_RATIOS["train"])
    validation_count = int(total * SPLIT_RATIOS["validation"])

    # With small datasets, ensure that all splits receive at least one
    # document whenever there are at least three documents.
    if total >= 3:
        train_count = max(1, train_count)
        validation_count = max(1, validation_count)

        if train_count + validation_count >= total:
            train_count = total - 2
            validation_count = 1

    train_ids = set(document_ids[:train_count])
    validation_ids = set(
        document_ids[train_count:train_count + validation_count]
    )
    test_ids = set(
        document_ids[train_count + validation_count:]
    )

    return {
        "train": train_ids,
        "validation": validation_ids,
        "test": test_ids,
    }


# --------------------------------------------------
# Line extraction
# --------------------------------------------------

def iter_document_lines(document):
    """
    Yield all lines from the nested structure:

    Document -> Block -> Line -> Word -> Character
    """
    for block in document.get("blocks", []):
        for line in block.get("lines", []):
            yield block, line


def normalized_bbox_to_pixels(bbox, width, height):
    x1, y1, x2, y2 = bbox

    # Floor the upper-left corner and ceil the lower-right corner.
    # This avoids accidentally cutting off edge pixels.
    return (
        int(x1 * width),
        int(y1 * height),
        int(x2 * width + 0.999999),
        int(y2 * height + 0.999999),
    )


def create_line_crop(
    source_image,
    bbox,
    document_id,
    line_id,
):
    image_width, image_height = source_image.size

    x1, y1, x2, y2 = normalized_bbox_to_pixels(
        bbox,
        image_width,
        image_height,
    )

    x1 = max(0, x1 - CROP_PADDING_X)
    y1 = max(0, y1 - CROP_PADDING_Y)
    x2 = min(image_width, x2 + CROP_PADDING_X)
    y2 = min(image_height, y2 + CROP_PADDING_Y)

    if x2 - x1 < MIN_CROP_WIDTH or y2 - y1 < MIN_CROP_HEIGHT:
        raise ValueError(
            f"Crop too small in document {document_id}, line {line_id}: "
            f"{(x1, y1, x2, y2)}"
        )

    return source_image.crop((x1, y1, x2, y2)).convert("L")


# --------------------------------------------------
# Export
# --------------------------------------------------

def export():
    print("=" * 60)
    print("MEDICATION LINE-CROP EXPORT")
    print("=" * 60)

    documents = load_documents()

    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

    splits = create_document_splits(documents)

    document_to_split = {}
    for split_name, document_ids in splits.items():
        for document_id in document_ids:
            document_to_split[document_id] = split_name

    # Remove stale JSONL files so a rerun cannot silently retain
    # labels from an older export.
    for split_name in SPLIT_RATIOS:
        labels_path = OUTPUT_ANNOTATION_DIR / f"{split_name}.jsonl"
        if labels_path.exists():
            labels_path.unlink()

    split_counts = Counter()
    layout_counts = Counter()
    skipped_empty_lines = 0
    exported_documents = set()
    exported_images = set()

    output_files = {
        split_name: (
            OUTPUT_ANNOTATION_DIR / f"{split_name}.jsonl"
        ).open("w", encoding="utf-8")
        for split_name in SPLIT_RATIOS
    }

    try:
        for document_index, document in enumerate(documents, start=1):
            document_id = document.get("document_id")
            image_filename = document.get("image")
            width = document.get("width")
            height = document.get("height")
            layout = document.get("layout")

            if not document_id or not image_filename:
                raise ValueError(
                    f"Document {document_index} is missing its ID or image."
                )

            if not isinstance(width, int) or not isinstance(height, int):
                raise ValueError(
                    f"Invalid dimensions in document {document_id}."
                )

            split_name = document_to_split[document_id]
            source_path = IMAGE_DIR / image_filename

            if not source_path.exists():
                raise FileNotFoundError(source_path)

            with Image.open(source_path) as source:
                source_image = source.convert("L")

            if source_image.size != (width, height):
                raise ValueError(
                    f"Image dimensions do not match annotations for "
                    f"{document_id}: expected {(width, height)}, "
                    f"got {source_image.size}."
                )

            line_index = 0

            for block, line in iter_document_lines(document):
                text = normalize_ocr_text(line.get("text", ""))

                if not text.strip():
                    skipped_empty_lines += 1
                    continue

                # Verify that every exported target is supported by
                # the current OCR character set.
                encode_text(text)

                line_id = line.get("id")
                bbox = line.get("bbox")

                if not line_id:
                    raise ValueError(
                        f"Line without ID in document {document_id}."
                    )

                validate_bbox(bbox, document_id, line_id)

                crop = create_line_crop(
                    source_image=source_image,
                    bbox=bbox,
                    document_id=document_id,
                    line_id=line_id,
                )

                crop_filename = (
                    f"{document_id}_{line_index:04d}.png"
                )
                crop_path = OUTPUT_IMAGE_DIR / crop_filename

                crop.save(crop_path, format="PNG")

                if crop_filename in exported_images:
                    raise RuntimeError(
                        f"Duplicate crop filename: {crop_filename}"
                    )

                exported_images.add(crop_filename)

                sample = {
                    "image": crop_filename,
                    "text": text,
                    "group_id": document_id,
                    "document_id": document_id,
                    "line_id": line_id,
                    "block_id": block.get("id"),
                    "block_type": block.get("type"),
                    "role": line.get("role"),
                    "layout": layout,
                }

                output_files[split_name].write(
                    json.dumps(sample, ensure_ascii=False) + "\n"
                )

                split_counts[split_name] += 1
                layout_counts[layout] += 1
                exported_documents.add(document_id)
                line_index += 1

    finally:
        for file in output_files.values():
            file.close()

    # --------------------------------------------------
    # Split integrity checks
    # --------------------------------------------------

    split_document_ids = {
        split_name: set(document_ids)
        for split_name, document_ids in splits.items()
    }

    overlap_train_validation = (
        split_document_ids["train"]
        & split_document_ids["validation"]
    )
    overlap_train_test = (
        split_document_ids["train"]
        & split_document_ids["test"]
    )
    overlap_validation_test = (
        split_document_ids["validation"]
        & split_document_ids["test"]
    )

    if (
        overlap_train_validation
        or overlap_train_test
        or overlap_validation_test
    ):
        raise RuntimeError(
            "Document leakage detected between dataset splits."
        )

    if exported_documents != set(document_to_split):
        missing = set(document_to_split) - exported_documents
        raise RuntimeError(
            f"Some documents produced no line crops: {sorted(missing)}"
        )

    # --------------------------------------------------
    # Report
    # --------------------------------------------------

    print(f"\nDocuments loaded:       {len(documents)}")
    print(f"Documents exported:    {len(exported_documents)}")
    print(f"Line crops exported:   {sum(split_counts.values())}")
    print(f"Empty lines skipped:   {skipped_empty_lines}")

    print("\nDataset splits:")
    for split_name in ("train", "validation", "test"):
        print(
            f"  {split_name:12}: "
            f"{len(split_document_ids[split_name]):3} documents, "
            f"{split_counts[split_name]:5} lines"
        )

    print("\nLayouts:")
    for layout, count in sorted(layout_counts.items()):
        print(f"  {layout:30}: {count:5} lines")

    print("\nOutput:")
    print(f"  Images:      {OUTPUT_IMAGE_DIR}")
    print(f"  Annotations: {OUTPUT_ANNOTATION_DIR}")

    print("\nSplit integrity: PASSED")
    print("Export complete.")


if __name__ == "__main__":
    export()
