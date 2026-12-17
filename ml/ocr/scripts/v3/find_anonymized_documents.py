import json
from pathlib import Path

jsonl = Path(
    "ml/ocr/dataset/real_world/annotations/"
    "medication_v2_lines/test.jsonl"
)

documents = {}

with jsonl.open("r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        doc_id = item.get("document_id", "UNKNOWN")

        documents.setdefault(doc_id, []).append(item)

# Gleiche Sortierung wie bei einer alphabetischen Anonymisierung
for index, (doc_id, samples) in enumerate(
    sorted(documents.items()), start=1
):
    print(f"\nDOCUMENT_{index:02d}: {doc_id}")
    print(f"Samples: {len(samples)}")

    for sample in samples[:3]:
        print(
            f"  Image: {sample.get('image')}"
            f" | Label: {sample.get('text')}"
        )
