
import unicodedata

# Supported characters for Nursery OCR.
CHARACTERS = list(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "ÄÖÜäöüß"
    "0123456789"
    " .,;:!?\"'"
    "+-=<>≤≥±"
    "µμ°%×"
    "/\\()[]\{\}"
    "#@&_€"
)

# Normalize Unicode characters.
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


def encode_text(text: str) -> list[int]:
    """Convert text into character IDs."""
    text = unicodedata.normalize("NFC", text)

    unknown = set(text) - set(CHAR_TO_ID)

    if unknown:
        raise ValueError(
            f"Unsupported characters: {unknown}"
        )

    return [CHAR_TO_ID[char] for char in text]


def decode_text(ids: list[int]) -> str:
    """Convert character IDs back into text."""
    return "".join(
        ID_TO_CHAR[token]
        for token in ids
        if token != BLANK_ID
    )
