from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

OUTPUT_DIR = Path("ml/ocr/results/v3_3_2/error_analysis/seed_456_layer_norm")
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.jsonl"

def write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

METADATA_FIELDS = ("font", "font_size", "template_family_id")
MIN_SAMPLES_FOR_RANKING = 10


def metadata_group_value(record: dict, field: str) -> str:
    """Return a stable CSV/JSON grouping key, including missing values."""
    value = record.get("metadata", {}).get(field)
    if value is None or value == "":
        return "<MISSING>"
    return str(value)


def build_metadata_aggregates(records: list[dict]) -> dict[str, dict[str, dict]]:
    """Aggregate sample-weighted CER/WER and edit operations by metadata value."""
    aggregates: dict[str, dict[str, dict]] = {}
    for field in METADATA_FIELDS:
        groups: dict[str, dict] = {}
        for record in records:
            value = metadata_group_value(record, field)
            group = groups.setdefault(value, {
                "metadata_field": field,
                "metadata_value": value,
                "samples": 0,
                "reference_characters": 0,
                "character_errors": 0,
                "reference_words": 0,
                "word_errors": 0,
                "exact_matches": 0,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
            })
            group["samples"] += 1
            group["reference_characters"] += record["reference_characters"]
            group["character_errors"] += record["character_errors"]
            group["reference_words"] += record["reference_words"]
            group["word_errors"] += record["word_errors"]
            group["exact_matches"] += int(record["exact_match"])
            for operation in ("substitution", "deletion", "insertion"):
                group[operation + "s"] += record["operations"].get(operation, 0)

        for group in groups.values():
            group["cer"] = (
                group["character_errors"] / group["reference_characters"]
                if group["reference_characters"] else 0.0
            )
            group["wer"] = (
                group["word_errors"] / group["reference_words"]
                if group["reference_words"] else 0.0
            )
            group["exact_match_rate"] = (
                group["exact_matches"] / group["samples"]
                if group["samples"] else 0.0
            )
        aggregates[field] = groups
    return aggregates


def write_metadata_outputs(output_dir: Path, records: list[dict]) -> None:
    aggregates = build_metadata_aggregates(records)

    summary_path = output_dir / "metadata_summary.json"
    write_json(summary_path, {
        "description": (
            "Aggregated validation metrics grouped independently by font, "
            "font_size, and template_family_id. CER/WER are sample-weighted "
            "from total errors divided by total reference units."
        ),
        "metadata_coverage": {
            field: {
                "present": sum(
                    metadata_group_value(record, field) != "<MISSING>"
                    for record in records
                ),
                "missing": sum(
                    metadata_group_value(record, field) == "<MISSING>"
                    for record in records
                ),
            }
            for field in METADATA_FIELDS
        },
        "groups": {
            field: sorted(
                groups.values(),
                key=lambda item: (-item["cer"], -item["samples"], item["metadata_value"]),
            )
            for field, groups in aggregates.items()
        },
    })

    summary_csv_path = output_dir / "metadata_summary.csv"
    columns = [
        "metadata_field", "metadata_value", "samples",
        "reference_characters", "character_errors", "cer",
        "reference_words", "word_errors", "wer",
        "exact_matches", "exact_match_rate",
        "substitutions", "deletions", "insertions",
    ]
    with summary_csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for field in METADATA_FIELDS:
            groups = sorted(
                aggregates[field].values(),
                key=lambda item: (-item["cer"], -item["samples"], item["metadata_value"]),
            )
            writer.writerows(groups)

    # Long-form confusion table: one row per metadata group and edit type.
    confusion_counts: Counter[tuple[str, str, str, str]] = Counter()
    for record in records:
        for item in record.get("substitutions", []):
            key = (
                record["metadata"].get("font") or "<MISSING>",
                str(record["metadata"].get("font_size", "<MISSING>")),
                str(record["metadata"].get("template_family_id", "<MISSING>")),
                f'{item["reference"]} -> {item["prediction"]}',
            )
            confusion_counts[key] += item["count"]

    confusion_csv_path = output_dir / "metadata_character_confusions.csv"
    with confusion_csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "font", "font_size", "template_family_id",
            "substitution", "count",
        ])
        for key, count in sorted(
            confusion_counts.items(), key=lambda item: (-item[1], item[0])
        ):
            writer.writerow([*key, count])

    print("\nMETADATA COVERAGE")
    for field in METADATA_FIELDS:
        coverage = {
            "present": sum(
                metadata_group_value(record, field) != "<MISSING>"
                for record in records
            ),
            "missing": sum(
                metadata_group_value(record, field) == "<MISSING>"
                for record in records
            ),
        }
        print(
            f"  {field}: {coverage['present']}/{len(records)} present, "
            f"{coverage['missing']} missing"
        )

    print("\nWORST METADATA GROUPS (minimum "
          f"{MIN_SAMPLES_FOR_RANKING} samples)")
    for field in METADATA_FIELDS:
        ranked = [
            group for group in aggregates[field].values()
            if group["samples"] >= MIN_SAMPLES_FOR_RANKING
        ]
        ranked.sort(key=lambda item: (-item["cer"], -item["samples"]))
        print(f"\n  {field}:")
        if not ranked:
            print("    No groups meet the minimum sample count.")
            continue
        for group in ranked[:5]:
            print(
                f"    {group['metadata_value']}: "
                f"CER={group['cer']:.3%}, WER={group['wer']:.3%}, "
                f"exact={group['exact_match_rate']:.1%}, "
                f"samples={group['samples']}"
            )

    print(f"\nMetadata summary: {summary_path}")
    print(f"Metadata CSV: {summary_csv_path}")
    print(f"Metadata confusions: {confusion_csv_path}")



def main() -> None:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Predictions file not found: {PREDICTIONS_PATH}")

    records = []
    with PREDICTIONS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {PREDICTIONS_PATH}, line {line_number}"
                    ) from exc

    if not records:
        raise RuntimeError("Predictions file contains no records.")

    write_metadata_outputs(OUTPUT_DIR, records)
    print(f"Processed existing predictions: {len(records):,} samples")


if __name__ == "__main__":
    main()
