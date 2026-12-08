import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[5]
IMAGE_DIR = ROOT_DIR / "ml/ocr/dataset/real_world/images/medication_v2"
ANNOTATION_FILE = ROOT_DIR / "ml/ocr/dataset/real_world/annotations/medication_v2.jsonl"
OVERLAY_DIR = IMAGE_DIR / "audit_overlays"
EXPECTED_DOCUMENTS = 40
VALID_LAYOUTS = {"classic", "administration", "overview", "structured_medication_plan"}


def load_documents():
    with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def valid_bbox(bbox):
    return (
        isinstance(bbox, list) and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
        and 0 <= bbox[0] < bbox[2] <= 1
        and 0 <= bbox[1] < bbox[3] <= 1
    )


def walk_annotations(document, errors, counts):
    width, height = document.get("width"), document.get("height")
    if document.get("coordinate_system") != "normalized":
        errors["coordinate_system_not_normalized"] += 1
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        errors["invalid_image_dimensions"] += 1
        return

    blocks = document.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        errors["missing_or_invalid_blocks"] += 1
        return

    for block in blocks:
        counts["blocks"] += 1
        if not valid_bbox(block.get("bbox")):
            errors["invalid_block_bbox"] += 1
        lines = block.get("lines")
        if not isinstance(lines, list) or not lines:
            errors["block_without_lines"] += 1
            continue
        for line in lines:
            counts["lines"] += 1
            if not valid_bbox(line.get("bbox")):
                errors["invalid_line_bbox"] += 1
            if not isinstance(line.get("text"), str) or not line["text"].strip():
                errors["empty_line_text"] += 1
            words = line.get("words")
            if not isinstance(words, list) or not words:
                errors["line_without_words"] += 1
                continue
            reconstructed = []
            for word in words:
                counts["words"] += 1
                if not valid_bbox(word.get("bbox")):
                    errors["invalid_word_bbox"] += 1
                text = word.get("text")
                if not isinstance(text, str) or not text:
                    errors["empty_word_text"] += 1
                    continue
                reconstructed.append(text)
                chars = word.get("characters")
                if not isinstance(chars, list) or "".join(c.get("text", "") for c in chars) != text:
                    errors["character_text_mismatch"] += 1
                    continue
                for char in chars:
                    counts["characters"] += 1
                    if not valid_bbox(char.get("bbox")):
                        errors["invalid_character_bbox"] += 1
            if " ".join(reconstructed) != line.get("text"):
                errors["word_text_mismatch"] += 1


def create_overlay(image_path, document, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size
    colors = {"block": (255, 0, 0), "line": (0, 80, 255), "word": (0, 160, 0), "char": (180, 0, 180)}
    for block in document.get("blocks", []):
        for level, bbox in [("block", block.get("bbox"))]:
            if valid_bbox(bbox):
                x1,y1,x2,y2 = bbox
                draw.rectangle((int(x1*width),int(y1*height),int(x2*width),int(y2*height)), outline=colors[level], width=2)
        for line in block.get("lines", []):
            for level, bbox in [("line", line.get("bbox"))]:
                if valid_bbox(bbox):
                    x1,y1,x2,y2=bbox
                    draw.rectangle((int(x1*width),int(y1*height),int(x2*width),int(y2*height)), outline=colors[level], width=1)
            for word in line.get("words", []):
                bbox=word.get("bbox")
                if valid_bbox(bbox):
                    x1,y1,x2,y2=bbox
                    draw.rectangle((int(x1*width),int(y1*height),int(x2*width),int(y2*height)), outline=colors["word"], width=1)
    image.save(output_path)


def audit():
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(ANNOTATION_FILE)
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    documents = load_documents()
    errors, counts = Counter(), Counter()
    seen_ids, seen_images = set(), set()
    layouts = Counter()
    for doc in documents:
        doc_id, filename, layout = doc.get("document_id"), doc.get("image"), doc.get("layout")
        if not doc_id or doc_id in seen_ids: errors["missing_or_duplicate_document_id"] += 1
        seen_ids.add(doc_id)
        if not filename or filename in seen_images: errors["missing_or_duplicate_image"] += 1
        seen_images.add(filename)
        if layout not in VALID_LAYOUTS: errors["invalid_layout"] += 1
        layouts[layout] += 1
        image_path = IMAGE_DIR / (filename or "")
        if not image_path.is_file():
            errors["missing_image_file"] += 1
            continue
        with Image.open(image_path) as image:
            if image.size != (doc.get("width"), doc.get("height")):
                errors["image_dimension_mismatch"] += 1
        walk_annotations(doc, errors, counts)
        create_overlay(image_path, doc, OVERLAY_DIR / f"{doc_id}.png")

    print("=" * 60)
    print("HIERARCHICAL MEDICATION DATASET AUDIT")
    print("=" * 60)
    print(f"Documents:   {len(documents)}")
    print(f"Blocks:      {counts['blocks']}")
    print(f"Lines:       {counts['lines']}")
    print(f"Words:       {counts['words']}")
    print(f"Characters:  {counts['characters']}")
    print("Layouts:")
    for layout in sorted(VALID_LAYOUTS): print(f"  {layout:16}: {layouts[layout]}")
    print("Errors:")
    if errors:
        for key, value in sorted(errors.items()): print(f"  {key:35}: {value}")
    else:
        print("  None")
    passed = len(documents) == EXPECTED_DOCUMENTS and not errors
    print("RESULT:", "PASSED" if passed else "FAILED")
    print("Overlays:", OVERLAY_DIR)
    return passed


if __name__ == "__main__":
    audit()
