import json

from pathlib import Path
from ml.ocr.config.charset import CHARACTERS, normalize_ocr_text

labels_path = Path(
    "ml/ocr/dataset/v2/generated/labels.jsonl"
)

texts = []

with labels_path.open(encoding="utf-8") as file:
    for line in file:
        entry = json.loads(line)
        texts.append(entry["text"])

all_text = "".join(texts)

print("Samples:", len(texts))
print("Unique texts:", len(set(texts)))
print("Contains µ:", "\u00B5" in all_text)
print("Contains μ:", "\u03BC" in all_text)

unsupported = set(all_text) - set(CHARACTERS)

print("Unsupported characters:", unsupported)

assert len(texts) == 10_000
assert len(set(texts)) == 10_000
assert "\u00B5" not in all_text
assert not unsupported

print("\nDataset validation successful!")