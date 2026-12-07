
import json
import sys
from pathlib import Path
from collections import defaultdict


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT_DIR = PROJECT_ROOT / "ml" / "ocr" / "dataset" / "v2" / "splits"

SPLITS = {
    "train": SPLIT_DIR / "train.jsonl",
    "validation": SPLIT_DIR / "validation.jsonl",
    "test": SPLIT_DIR / "test.jsonl",
}


# --------------------------------------------------
# Loading
# --------------------------------------------------

def load_split(name: str, path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")

    entries = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {name}, line {line_number}: {error}"
                )

            entries.append(entry)

    print(f"{name:12}: {len(entries):>6} samples")

    return entries


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def values(entries: list[dict], key: str) -> set:
    return {
        entry[key]
        for entry in entries
        if entry.get(key) is not None
    }


def duplicates_between(
    first: list[dict],
    second: list[dict],
    key: str,
) -> set:
    return values(first, key) & values(second, key)


# --------------------------------------------------
# Audit
# --------------------------------------------------

def main():
    print("=" * 60)
    print("OCR DATASET SPLIT AUDIT")
    print("=" * 60)

    splits = {
        name: load_split(name, path)
        for name, path in SPLITS.items()
    }

    print("\n" + "=" * 60)
    print("1. GROUP ID CHECK")
    print("=" * 60)

    missing_group_ids = {}

    for name, entries in splits.items():
        missing = sum(
            1 for entry in entries
            if not entry.get("group_id")
        )

        missing_group_ids[name] = missing

        print(f"{name:12}: {missing} samples without group_id")

    if any(missing_group_ids.values()):
        print("\nERROR: Some samples have no group_id.")
        print("A reliable group-based split check is not possible.")
        sys.exit(1)

    group_sets = {
        name: values(entries, "group_id")
        for name, entries in splits.items()
    }

    group_overlaps = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    group_leakage = False

    for first_name, second_name in group_overlaps:
        overlap = group_sets[first_name] & group_sets[second_name]

        print(
            f"{first_name:12} vs {second_name:12}: "
            f"{len(overlap)} overlapping groups"
        )

        if overlap:
            group_leakage = True
            print("  Examples:", list(overlap)[:5])

    print("\n" + "=" * 60)
    print("2. TEXT OVERLAP CHECK")
    print("=" * 60)

    text_leakage = False

    for first_name, second_name in group_overlaps:
        overlap = duplicates_between(
            splits[first_name],
            splits[second_name],
            "text",
        )

        print(
            f"{first_name:12} vs {second_name:12}: "
            f"{len(overlap)} identical texts"
        )

        if overlap:
            text_leakage = True
            print("  Examples:", list(overlap)[:5])

    print("\n" + "=" * 60)
    print("3. IMAGE PATH OVERLAP CHECK")
    print("=" * 60)

    image_leakage = False

    for first_name, second_name in group_overlaps:
        overlap = duplicates_between(
            splits[first_name],
            splits[second_name],
            "image",
        )

        print(
            f"{first_name:12} vs {second_name:12}: "
            f"{len(overlap)} identical image paths"
        )

        if overlap:
            image_leakage = True
            print("  Examples:", list(overlap)[:5])

    print("\n" + "=" * 60)
    print("4. GROUP ID CONSISTENCY")
    print("=" * 60)

    group_to_texts = defaultdict(set)

    for entries in splits.values():
        for entry in entries:
            group_id = entry.get("group_id")
            text = entry.get("text")

            if group_id is not None and text is not None:
                group_to_texts[group_id].add(text)

    inconsistent_groups = {
        group_id: texts
        for group_id, texts in group_to_texts.items()
        if len(texts) > 1
    }

    print(
        f"Groups associated with multiple texts: "
        f"{len(inconsistent_groups)}"
    )

    if inconsistent_groups:
        for group_id, texts in list(inconsistent_groups.items())[:5]:
            print(f"  {group_id}: {texts}")

    # --------------------------------------------------
    # Final result
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)

    failed = (
        group_leakage
        or text_leakage
        or image_leakage
        or bool(inconsistent_groups)
    )

    if failed:
        print("FAILED: Dataset split integrity problems detected.")
        sys.exit(1)

    print("PASSED: No split leakage detected.")
    print("All group IDs, texts and image paths are separated.")


if __name__ == "__main__":
    main()
