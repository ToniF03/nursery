from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ml.ocr.config.charset import normalize_ocr_text

DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
SPLITS = ("train", "validation")
OUTPUT_DIR = Path("ml/ocr/results/v3_3_2/character_distribution")
FOCUS_CHARS = ("Ü", "Ä", "Ö", "ẞ", "ß", "I", "G")


def read_manifest(split: str) -> list[dict[str, Any]]:
    path = DATASET_DIR / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    samples = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not isinstance(sample, dict) or not isinstance(sample.get("text"), str):
                raise ValueError(f"Expected object with string 'text' at {path}:{line_number}")
            samples.append(sample)
    return samples


def metadata_value(sample: dict, key: str) -> str:
    value = sample.get(key)
    return str(value) if value is not None else "<missing>"


def position_of(text: str, index: int) -> str:
    if not text[:index].strip():
        return "line_initial"
    if not text[index + 1:].strip():
        return "line_final"
    if index == 0 or text[index - 1].isspace():
        return "word_initial"
    if index == len(text) - 1 or text[index + 1].isspace():
        return "word_final"
    return "word_middle"


def analyze_split(split: str, samples: list[dict]) -> dict:
    chars = Counter()
    line_initial = Counter()
    samples_with = Counter()
    positions = defaultdict(Counter)
    templates = Counter()
    fonts = Counter()
    sizes = Counter()
    contexts = defaultdict(Counter)
    total_chars = 0

    for sample in samples:
        text = normalize_ocr_text(sample["text"])
        total_chars += len(text)
        template = metadata_value(sample, "template_family_id")
        font = metadata_value(sample, "font")
        size = metadata_value(sample, "font_size")
        first = next((c for c in text if not c.isspace()), None)
        if first:
            line_initial[first] += 1

        seen = set()
        for i, char in enumerate(text):
            if char.isspace():
                continue
            chars[char] += 1
            positions[char][position_of(text, i)] += 1
            templates[(template, char)] += 1
            fonts[(font, char)] += 1
            sizes[(size, char)] += 1
            before = text[i - 1] if i else "<BOS>"
            after = text[i + 1] if i + 1 < len(text) else "<EOS>"
            contexts[char][f"{before}·{char}·{after}"] += 1
            seen.add(char)
        samples_with.update(seen)

    return {
        "samples": len(samples),
        "total_chars": total_chars,
        "chars": chars,
        "line_initial": line_initial,
        "samples_with": samples_with,
        "positions": positions,
        "templates": templates,
        "fonts": fonts,
        "sizes": sizes,
        "contexts": contexts,
    }


def write_counter(path: Path, counter: Counter, header: str = "character") -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([header, "count"])
        writer.writerows(counter.most_common())


def write_grouped(path: Path, counter: Counter, group_name: str) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([group_name, "character", "count"])
        rows = [(group, char, count) for (group, char), count in counter.items()]
        rows.sort(key=lambda x: (-x[2], x[0], x[1]))
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {split: analyze_split(split, read_manifest(split)) for split in SPLITS}
    summary = {"dataset_version": "v3_3_2", "splits": {}, "focus_characters": {}}

    for split, result in results.items():
        summary["splits"][split] = {
            "samples": result["samples"],
            "text_characters_including_whitespace": result["total_chars"],
            "unique_non_whitespace_characters": len(result["chars"]),
            "character_counts": dict(result["chars"]),
            "line_initial_counts": dict(result["line_initial"]),
        }
        write_counter(OUTPUT_DIR / f"{split}_character_counts.csv", result["chars"])
        write_counter(OUTPUT_DIR / f"{split}_line_initial_counts.csv", result["line_initial"])
        write_grouped(OUTPUT_DIR / f"{split}_by_template.csv", result["templates"], "template_family_id")
        write_grouped(OUTPUT_DIR / f"{split}_by_font.csv", result["fonts"], "font")
        write_grouped(OUTPUT_DIR / f"{split}_by_font_size.csv", result["sizes"], "font_size")

        with (OUTPUT_DIR / f"{split}_by_position.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["character", "position", "count"])
            for char, counts in sorted(result["positions"].items()):
                for position, count in counts.items():
                    writer.writerow([char, position, count])

        with (OUTPUT_DIR / f"{split}_top_contexts.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["character", "context", "count"])
            for char, counts in sorted(result["contexts"].items()):
                for context, count in counts.most_common(100):
                    writer.writerow([char, context, count])

        for char in FOCUS_CHARS:
            summary["focus_characters"].setdefault(char, {})[split] = {
                "total_occurrences": result["chars"][char],
                "samples_containing_character": result["samples_with"][char],
                "line_initial_occurrences": result["line_initial"][char],
                "positions": dict(result["positions"][char]),
                "top_contexts": result["contexts"][char].most_common(20),
            }

    with (OUTPUT_DIR / "character_distribution_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("NURSERY OCR - CHARACTER DISTRIBUTION ANALYSIS")
    print("=" * 72)
    for split, result in results.items():
        print(f"\n{split.upper()}: {result['samples']:,} samples")
        print(f"{'Char':<6}{'Total':>10}{'Line initial':>15}{'Samples':>10}")
        for char in FOCUS_CHARS:
            print(f"{char:<6}{result['chars'][char]:>10,}{result['line_initial'][char]:>15,}{result['samples_with'][char]:>10,}")
    print(f"\nReports written to: {OUTPUT_DIR}")
    print("Main report: character_distribution_summary.json")


if __name__ == "__main__":
    main()
