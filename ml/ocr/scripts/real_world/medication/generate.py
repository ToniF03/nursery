
import json
import random

from pathlib import Path
from fontTools.ttLib import TTFont

from ml.ocr.scripts.real_world.medication.generator import (
    generate_document,
)

from ml.ocr.scripts.real_world.medication.renderer import (
    MedicationRenderer,
)


ROOT_DIR = Path(__file__).resolve().parents[5]

FONT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "fonts"

OUTPUT_DIR = (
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

DOCUMENTS_PER_LAYOUT = 10

SEED = 42


def load_fonts():

    paths = (
        list(FONT_DIR.glob("*.ttf"))
        + list(FONT_DIR.glob("*.otf"))
    )

    compatible = []

    for path in paths:

        font = TTFont(path)

        characters = set()

        for table in font["cmap"].tables:

            if table.isUnicode():

                characters.update(
                    chr(codepoint)
                    for codepoint in table.cmap
                )

        font.close()

        compatible.append(path)

    if not compatible:
        raise RuntimeError("No fonts found.")

    return compatible


def main():

    random.seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ANNOTATION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fonts = load_fonts()

    renderer = MedicationRenderer(fonts)

    layouts = [
        "classic",
        "administration",
        "overview",
        "structured_medication_plan",
    ]

    generated = 0

    with ANNOTATION_PATH.open(
        "w",
        encoding="utf-8",
    ) as annotation_file:

        for layout in layouts:

            print(f"\nGenerating layout: {layout}")

            for index in range(DOCUMENTS_PER_LAYOUT):

                document = generate_document()

                document["layout"] = layout

                filename = (
                    f"{layout}_{index:04d}_"
                    f"{document['document_id'][:8]}.png"
                )

                image, annotation_document = renderer.render(
                    document,
                    image_name=filename,
                )

                image_path = OUTPUT_DIR / filename

                image.save(image_path)

                entry = {
                    **annotation_document.to_dict(),
                    "category": "medication",
                    "layout": layout,
                    "source_data": document,
                }

                annotation_file.write(
                    json.dumps(
                        entry,
                        ensure_ascii=False,
                    ) + "\n"
                )

                generated += 1

    print("\n" + "=" * 50)
    print("MEDICATION DATASET COMPLETE")
    print("=" * 50)
    print(f"Generated: {generated}")
    print(f"Images: {OUTPUT_DIR}")
    print(f"Annotations: {ANNOTATION_PATH}")


if __name__ == "__main__":
    main()
