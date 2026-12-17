
import json
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()

ANNOTATIONS = (
    ROOT / "ml/ocr/dataset/real_world/annotations/"
    "medication_v2_lines"
)

SPLITS = ["train", "validation", "test"]

def load_split(name):
    path = ANNOTATIONS / f"{name}.jsonl"

    if not path.exists():
        print(f"[MISSING] {path}")
        return []

    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

datasets = {
    name: load_split(name)
    for name in SPLITS
}

print("=" * 65)
print("MEDICATION V2 - DATASET AUDIT")
print("=" * 65)

# 1. Split sizes
print("\n--- Split Sizes ---")

for name, records in datasets.items():
    print(f"{name:<12}: {len(records)}")

# 2. Metadata distributions
for name, records in datasets.items():
    if not records:
        continue

    print(f"\n--- {name.upper()} METADATA ---")

    for field in ("block_type", "role", "layout"):
        values = Counter(
            str(r.get(field, "missing"))
            for r in records
        )

        print(f"\n{field}:")
        for value, count in values.most_common():
            print(f"  {value:<30} {count}")

    document_ids = {
        r.get("document_id")
        for r in records
        if r.get("document_id")
    }

    group_ids = {
        r.get("group_id")
        for r in records
        if r.get("group_id")
    }

    print(f"\nUnique documents: {len(document_ids)}")
    print(f"Unique groups:    {len(group_ids)}")

# 3. Document-level leakage check
print("\n--- DOCUMENT LEAKAGE CHECK ---")

document_sets = {
    name: {
        r.get("document_id")
        for r in records
        if r.get("document_id")
    }
    for name, records in datasets.items()
}

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]

leakage_found = False

for first, second in pairs:
    overlap = document_sets[first] & document_sets[second]

    print(f"{first} <-> {second}: {len(overlap)} overlapping documents")

    if overlap:
        leakage_found = True

if leakage_found:
    print("\nWARNING: Document-level leakage detected!")
else:
    print("\nNo document-level leakage detected.")

# 4. Group-level leakage check
print("\n--- GROUP LEAKAGE CHECK ---")

group_sets = {
    name: {
        r.get("group_id")
        for r in records
        if r.get("group_id")
    }
    for name, records in datasets.items()
}

for first, second in pairs:
    overlap = group_sets[first] & group_sets[second]
    print(f"{first} <-> {second}: {len(overlap)} overlapping groups")

# 5. Text length statistics without printing text
print("\n--- TEXT LENGTHS ---")

for name, records in datasets.items():
    lengths = [
        len(r.get("text", ""))
        for r in records
    ]

    if lengths:
        print(
            f"{name:<12}: "
            f"min={min(lengths)}, "
            f"max={max(lengths)}, "
            f"avg={sum(lengths)/len(lengths):.1f}"
        )

print("\nAudit completed.")
