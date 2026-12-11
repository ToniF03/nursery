import unicodedata

"""Character vocabulary and canonical text normalization for Nursery OCR."""

NORMALIZATION_VERSION = "ocr-text-nfc-v2"

# Supported characters for Nursery OCR.
# The micro sign (µ, U+00B5) is intentionally excluded.
# We use only the Greek small letter mu (μ, U+03BC).
CHARACTERS = list(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "ÄÖÜäöüß"
    "0123456789"
    " .,;:!?'\"()[]{}#@&_€%§•"
    "+-=<>≤≥±μ°×÷²³‰"
    "*·"
    "→/\\"
)

# Normalize Unicode characters and visually equivalent symbols.
CHARACTERS = [
    unicodedata.normalize("NFC", char)
    for char in CHARACTERS
]

# Remove duplicates while preserving order.
CHARACTERS = list(dict.fromkeys(CHARACTERS))

# CTC blank token is always ID 0.
BLANK_ID = 0

CHAR_TO_ID = {
    char: index + 1
    for index, char in enumerate(CHARACTERS)
}

ID_TO_CHAR = {
    index: char
    for char, index in CHAR_TO_ID.items()
}

NUM_CLASSES = len(CHARACTERS) + 1


def normalize_ocr_text(text: str) -> str:
    """
    Normalize OCR text to a canonical Unicode representation.

    The micro sign (µ, U+00B5) is mapped to the Greek small letter mu
    (μ, U+03BC). NFC normalization is then applied consistently.
    """
    replacements = {
        "\u00B5": "\u03BC",  # µ → μ
        "\u2013": "-",       # – → -
        "\u2014": "-",       # — → -
        "\u2212": "-",       # − → -
        "\u2018": "'",       # ‘ → '
        "\u2019": "'",       # ’ → '
        "\u201A": "'",       # ‚ → ' 
        "\u201C": '"',       # “ → "
        "\u201D": '"',       # ” → "
        "\u201E": '"',       # „ → " 
        "\u00A0": " ",       # non-breaking space → space 
        "\u2026": "...",     # … → ...
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    return unicodedata.normalize("NFC", text)


def encode_text(text: str) -> list[int]:
    """Convert normalized text into character IDs."""
    text = normalize_ocr_text(text)

    unknown = set(text) - set(CHAR_TO_ID)

    if unknown:
        raise ValueError(
            f"Unsupported characters: {unknown}"
        )

    return [CHAR_TO_ID[char] for char in text]


def decode_text(ids: list[int]) -> str:
    """Convert character IDs back into normalized text."""
    text = "".join(
        ID_TO_CHAR[token]
        for token in ids
        if token != BLANK_ID
    )

    return normalize_ocr_text(text)


def main():
    print("Number of characters:", len(CHARACTERS))
    print("Number of classes:", NUM_CLASSES)
    print("Character mapping:")
    for char, idx in CHAR_TO_ID.items():
        print(repr(char), "->", idx)
    
if __name__ == "__main__":
    main()
