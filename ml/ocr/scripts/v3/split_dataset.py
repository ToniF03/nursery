from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Reproducible, category-stratified group split.
# Families are assigned as indivisible groups: no template_family_id can
# appear in more than one split.
SEED = 42
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            required = {
                "sample_id", "group_id", "template_family_id",
                "template_id", "text_type", "text",
            }
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number} is missing fields: {sorted(missing)}"
                )
            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def assign_families(
    records: list[dict[str, Any]],
    seed: int,
) -> dict[str, str]:
    families_by_category: dict[str, set[str]] = defaultdict(set)
    family_to_category: dict[str, str] = {}

    for record in records:
        family = record["template_family_id"]
        category = record["text_type"]

        previous = family_to_category.setdefault(family, category)
        if previous != category:
            raise ValueError(
                f"Family {family!r} belongs to multiple categories: "
                f"{previous!r} and {category!r}"
            )
        families_by_category[category].add(family)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}

    for category in sorted(families_by_category):
        families = sorted(families_by_category[category])
        rng.shuffle(families)

        n = len(families)
        n_train = round(n * SPLIT_RATIOS["train"])
        n_validation = round(n * SPLIT_RATIOS["validation"])

        # Keep at least one family in every split when a category has
        # three or more families.
        if n >= 3:
            n_train = min(max(n_train, 1), n - 2)
            n_validation = min(max(n_validation, 1), n - n_train - 1)
        elif n == 2:
            n_train, n_validation = 1, 0
        else:
            n_train, n_validation = n, 0

        for family in families[:n_train]:
            assignment[family] = "train"
        for family in families[n_train:n_train + n_validation]:
            assignment[family] = "validation"
        for family in families[n_train + n_validation:]:
            assignment[family] = "test"

    return assignment


def validate_splits(
    splits: dict[str, list[dict[str, Any]]],
) -> None:
    family_sets = {
        name: {r["template_family_id"] for r in rows}
        for name, rows in splits.items()
    }

    names = list(family_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = family_sets[left] & family_sets[right]
            if overlap:
                raise RuntimeError(
                    f"Family leakage between {left} and {right}: "
                    f"{sorted(overlap)}"
                )

    all_rows = [r for rows in splits.values() for r in rows]
    texts = [r["text"] for r in all_rows]
    if len(texts) != len(set(texts)):
        raise RuntimeError("Duplicate text detected across or within splits.")

    group_ids = [r["group_id"] for r in all_rows]
    if len(group_ids) != len(set(group_ids)):
        raise RuntimeError("Duplicate group_id detected in the source dataset.")

    total = sum(len(rows) for rows in splits.values())
    if total != len(all_rows):
        raise RuntimeError("Split sample counts do not add up.")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split Nursery OCR JSONL by template family."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("ml/ocr/dataset/v3_3_2/generated/texts.jsonl"),
        help="Input JSONL dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/ocr/dataset/v3_3_2/splits"),
        help="Directory for train/validation/test JSONL and manifest.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    records = load_jsonl(args.input)
    assignment = assign_families(records, args.seed)

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [], "validation": [], "test": []
    }
    for record in records:
        split_name = assignment[record["template_family_id"]]
        splits[split_name].append(record)

    # Stable row order within each output file.
    for rows in splits.values():
        rows.sort(key=lambda r: r["sample_id"])

    validate_splits(splits)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", rows)

    family_to_category = {}
    for record in records:
        family_to_category[record["template_family_id"]] = record["text_type"]

    manifest = {
        "source_file": str(args.input),
        "seed": args.seed,
        "strategy": "stratified_group_split_by_template_family",
        "ratios_requested": SPLIT_RATIOS,
        "ratios_actual_by_samples": {
            name: len(rows) / len(records) for name, rows in splits.items()
        },
        "total_samples": len(records),
        "total_families": len(family_to_category),
        "split_summary": {},
        "family_assignments": [
            {
                "template_family_id": family,
                "text_type": family_to_category[family],
                "split": split_name,
            }
            for family, split_name in sorted(assignment.items())
        ],
    }

    for name, rows in splits.items():
        manifest["split_summary"][name] = {
            "samples": len(rows),
            "families": len({
                r["template_family_id"] for r in rows
            }),
            "categories": dict(sorted(Counter(
                r["text_type"] for r in rows
            ).items())),
        }

    with (args.output_dir / "split_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print("=" * 68)
    print("NURSERY OCR – FAMILY-BASED DATASET SPLIT")
    print("=" * 68)
    print(f"Source:           {args.input}")
    print(f"Output directory: {args.output_dir}")
    print(f"Seed:             {args.seed}")
    print(f"Total samples:    {len(records):,}")
    print(f"Total families:   {len(family_to_category)}")
    print("\nSplit summary:")
    for name, rows in splits.items():
        family_count = len({r["template_family_id"] for r in rows})
        print(
            f"  {name:12s} {len(rows):5,d} samples | "
            f"{family_count:3d} families"
        )
    print("\nValidation:")
    print("  Family leakage: 0")
    print("  Duplicate texts: 0")
    print("  Duplicate group IDs: 0")
    print("\nCreated:")
    for name in ("train", "validation", "test", "split_manifest"):
        suffix = ".json" if name == "split_manifest" else ".jsonl"
        print(f"  {args.output_dir / (name + suffix)}")


if __name__ == "__main__":
    main()
