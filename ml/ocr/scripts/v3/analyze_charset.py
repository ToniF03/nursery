from __future__ import annotations

import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3"
INPUT_FILE = DATASET_DIR / "generated" / "texts.jsonl"
REPORT_DIR = DATASET_DIR / "reports"

CSV_OUTPUT = REPORT_DIR / "charset_analysis.csv"
JSON_OUTPUT = REPORT_DIR / "charset_analysis.json"

from ml.ocr.config.charset import CHARACTERS


# --------------------------------------------------
# Analysis
# --------------------------------------------------

def describe_character(character: str) -> str:
    """Return a readable Unicode name for a character."""
    if character == " ":
        return "SPACE"

    try:
        return unicodedata.name(character)
    except ValueError:
        return "UNKNOWN"


def analyze_dataset() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Run the V3 text generator first."
        )

    charset = list(dict.fromkeys(CHARACTERS))
    charset_set = set(charset)

    occurrence_counts = Counter()
    sample_counts = Counter()
    category_occurrences = defaultdict(Counter)
    category_samples = defaultdict(Counter)

    total_samples = 0
    unknown_characters = Counter()
    unknown_sample_counts = Counter()
    family_counts = Counter()

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            text = sample.get("text")
            category = sample.get("text_type", "unknown")
            family = sample.get("template_family_id", "unknown")

            if not isinstance(text, str) or not text:
                raise ValueError(
                    f"Missing or invalid 'text' on line {line_number}."
                )

            total_samples += 1
            family_counts[family] += 1

            counts_in_sample = Counter(text)
            for character, count in counts_in_sample.items():
                occurrence_counts[character] += count
                sample_counts[character] += 1
                category_occurrences[category][character] += count
                category_samples[category][character] += 1

                if character not in charset_set:
                    unknown_characters[character] += count
                    unknown_sample_counts[character] += 1

    if total_samples == 0:
        raise RuntimeError("The dataset contains no samples.")

    rows = []
    for character in charset:
        rows.append({
            "character": character,
            "unicode": f"U+{ord(character):04X}",
            "unicode_name": describe_character(character),
            "total_occurrences": occurrence_counts[character],
            "sample_count": sample_counts[character],
            "sample_percentage": round(
                sample_counts[character] / total_samples * 100, 4
            ),
            "category_occurrences": {
                category: category_occurrences[category][character]
                for category in sorted(category_occurrences)
            },
            "category_samples": {
                category: category_samples[category][character]
                for category in sorted(category_samples)
            },
        })

    rows.sort(
        key=lambda item: (
            item["total_occurrences"],
            item["character"],
        )
    )

    unused = [
        item for item in rows
        if item["total_occurrences"] == 0
    ]

    rare = [
        item for item in rows
        if 0 < item["sample_count"] <= 10
    ]

    report = {
        "dataset": str(INPUT_FILE),
        "total_samples": total_samples,
        "unique_template_families": len(family_counts),
        "charset_size": len(charset),
        "unique_characters_in_dataset": len(occurrence_counts),
        "unused_charset_characters": [
            {
                "character": item["character"],
                "unicode": item["unicode"],
                "unicode_name": item["unicode_name"],
            }
            for item in unused
        ],
        "rare_charset_characters_max_10_samples": [
            {
                "character": item["character"],
                "unicode": item["unicode"],
                "unicode_name": item["unicode_name"],
                "total_occurrences": item["total_occurrences"],
                "sample_count": item["sample_count"],
            }
            for item in rare
        ],
        "characters_not_in_charset": [
            {
                "character": character,
                "unicode": f"U+{ord(character):04X}",
                "unicode_name": describe_character(character),
                "total_occurrences": count,
                "sample_count": unknown_sample_counts[character],
            }
            for character, count in sorted(
                unknown_characters.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ],
        "category_sample_counts": {},
        "family_sample_counts": dict(sorted(family_counts.items())),
        "characters": rows,
    }

    # Compute category sample counts independently of character frequencies.
    category_sample_counts = Counter()
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                sample = json.loads(line)
                category_sample_counts[sample.get("text_type", "unknown")] += 1

    report["category_sample_counts"] = dict(sorted(category_sample_counts.items()))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "character",
            "unicode",
            "unicode_name",
            "total_occurrences",
            "sample_count",
            "sample_percentage",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for item in rows:
            writer.writerow({
                key: item[key]
                for key in fieldnames
            })

    with JSON_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print("OCR DATASET V3 - CHARSET ANALYSIS")
    print("=" * 68)
    print(f"Samples:                    {total_samples:,}")
    print(f"Template families:          {len(family_counts)}")
    print(f"Charset characters:         {len(charset)}")
    print(f"Characters used:            {len(occurrence_counts)}")
    print(f"Unused charset characters:  {len(unused)}")
    print(f"Rare characters (<=10 samples): {len(rare)}")
    print(f"Characters outside charset: {len(unknown_characters)}")

    print("\nCategory sample counts:")
    for category, count in sorted(category_sample_counts.items()):
        print(f"  {category:<22} {count:>6,}")

    print("\nUnused charset characters:")
    if unused:
        print("  " + " ".join(
            f"{item['character']!r} ({item['unicode']})"
            for item in unused
        ))
    else:
        print("  None")

    print("\nRare charset characters (up to 10 samples):")
    if rare:
        for item in rare:
            print(
                f"  {item['character']!r:<6} "
                f"{item['unicode']:<8} "
                f"{item['sample_count']:>5} samples, "
                f"{item['total_occurrences']:>6} occurrences"
            )
    else:
        print("  None")

    print("\nCharacters found in texts but missing from charset:")
    if unknown_characters:
        for character, count in unknown_characters.most_common():
            print(
                f"  {character!r:<6} U+{ord(character):04X} "
                f"{describe_character(character):<24} "
                f"{count:>6} occurrences"
            )
    else:
        print("  None")

    print("\nLeast frequent characters:")
    for item in rows[:20]:
        print(
            f"  {item['character']!r:<6} "
            f"{item['unicode']:<8} "
            f"{item['total_occurrences']:>7,} occurrences "
            f"in {item['sample_count']:>5,} samples"
        )

    print("\nReports saved:")
    print(f"  CSV:  {CSV_OUTPUT}")
    print(f"  JSON: {JSON_OUTPUT}")


def main() -> None:
    analyze_dataset()


if __name__ == "__main__":
    main()
