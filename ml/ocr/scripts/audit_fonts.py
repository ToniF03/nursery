
import json

from pathlib import Path
from fontTools.ttLib import TTFont

ROOT_DIR = Path(__file__).resolve().parents[3]

FONT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "fonts"

LABELS_FILE = (
    ROOT_DIR
    / "ml" / "ocr" / "dataset"
    / "v2" / "generated" / "labels.jsonl"
)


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


def load_required_characters():
    required = set()

    with LABELS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        for line in file:
            sample = json.loads(line)
            required.update(sample["text"])

    return required


def main():
    font_files = (
        list(FONT_DIR.glob("*.ttf"))
        + list(FONT_DIR.glob("*.otf"))
    )

    required = load_required_characters()

    print(f"Found fonts: {len(font_files)}")
    print(f"Required characters: {len(required)}")

    print("\n--- Font Coverage Report ---")

    fonts_with_missing_characters = []

    for font_path in sorted(font_files):
        supported = get_font_characters(font_path)

        missing = required - supported

        if missing:
            fonts_with_missing_characters.append(
                font_path
            )

        print(f"\nFont: {font_path.name}")
        print(f"Supported: {len(required & supported)}/{len(required)}")

        if missing:
            print(
                "Missing:",
                " ".join(sorted(missing))
            )
        else:
            print("Coverage: COMPLETE")

    print("\n--- Summary ---")
    print(f"Total fonts: {len(font_files)}")
    print(
        "Fonts with missing characters:",
        len(fonts_with_missing_characters)
    )

    for font_path in fonts_with_missing_characters:
        print(f"- {font_path.name}")


if __name__ == "__main__":
    main()
