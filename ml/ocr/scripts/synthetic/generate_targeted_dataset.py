from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.scripts.synthetic.render_synthetic_lines import (
    IMAGE_HEIGHT,
    MAX_IMAGE_WIDTH,
    MAX_FONT_SIZE,
    MIN_FONT_SIZE,
    PADDING_X,
    SPLIT_NAMES,
    load_fonts,
    render_split,
    validate_source_splits,
)

# Run from repository root:
# python -m ml.ocr.scripts.synthetic.generate_targeted_dataset

DEFAULT_BASE_SPLITS = Path("ml/ocr/dataset/v3_3_2/splits")
DEFAULT_FONT_DIR = Path("ml/ocr/dataset/fonts")
DEFAULT_OUTPUT_ROOT = Path("ml/ocr/dataset/v3_3_3")
DEFAULT_SEED = 33342

# Exact number of new source text samples per target class.
TARGET_COUNTS = {
    "Ü": 300,
    "Ä": 200,
    "Ö": 200,
    "I": 100,
    "G": 100,
    "CONTROL": 300,
}

# ẞ is intentionally excluded: it is not part of CHARACTERS in charset.py.
# Adding it changes NUM_CLASSES and therefore requires a separate vocabulary /
# checkpoint migration and a full model retrain.

DETAILS = [
    "Allgemeinzustand unverändert",
    "Atmung ruhig und regelmäßig",
    "Kreislauf stabil",
    "Mobilität mit Unterstützung möglich",
    "keine akuten Beschwerden",
    "Haut intakt und trocken",
    "Flüssigkeitsaufnahme ausreichend",
    "Schmerzen aktuell verneint",
    "Vitalwerte im dokumentierten Bereich",
    "weitere Beobachtung erforderlich",
    "Rücksprache mit dem ärztlichen Dienst erfolgt",
    "Medikation nach Plan dokumentiert",
    "Patientin über die Maßnahme informiert",
    "Patient über den Ablauf informiert",
    "Dokumentation vollständig",
    "Kontrolle im Spätdienst vorgesehen",
]

TIMES = ["07:15", "08:30", "09:45", "11:20", "13:45", "15:10", "18:30", "21:00"]
DATES = ["12.03.2025", "24.04.2025", "06.05.2025", "18.06.2025",
         "02.08.2025", "14.09.2025", "27.10.2025", "09.11.2025"]

PREFIXES = {
    "Ü": [
        ("ue_handover", "Übergabe"),
        ("ue_monitoring", "Überwachung"),
        ("ue_review", "Überprüfung"),
        ("ue_takeover", "Übernahme"),
        ("ue_overview", "Übersicht"),
        ("ue_transfer", "Überleitung"),
        ("ue_referral", "Überweisung"),
        ("ue_load", "Überlastung"),
    ],
    "Ä": [
        ("ae_change", "Änderung"),
        ("ae_medical", "Ärztliche Rücksprache"),
        ("ae_findings", "Äußere Auffälligkeiten"),
        ("ae_assessment", "Ärztliche Einschätzung"),
        ("ae_documentation", "Änderung der Dokumentation"),
    ],
    "Ö": [
        ("oe_edema", "Ödem"),
        ("oe_local", "Örtliche Kontrolle"),
        ("oe_observation", "Öffnung der Wundversorgung"),
        ("oe_exam", "Ösophageale Beschwerden"),
        ("oe_overview", "Ökonomische Hilfsmittelversorgung"),
    ],
    "I": [
        ("i_information", "Information"),
        ("i_infusion", "Infusion"),
        ("i_insulin", "Insulin"),
        ("i_intake", "Intakte Haut"),
        ("i_intervention", "Intervention"),
    ],
    "G": [
        ("g_weight", "Gewicht"),
        ("g_conversation", "Gespräch"),
        ("g_condition", "Gesundheitszustand"),
        ("g_mobility", "Gehfähigkeit"),
        ("g_documentation", "Gesamtdokumentation"),
    ],
}

CONTROL_PREFIXES = [
    ("control_d", "Dokumentation"),
    ("control_v", "Vitalwerte"),
    ("control_r", "Rücksprache"),
    ("control_a", "Allgemeinzustand"),
    ("control_n", "Nachkontrolle"),
    ("control_p", "Patienteninformation"),
    ("control_b", "Beobachtung"),
    ("control_s", "Schmerzassessment"),
    ("control_t", "Tagesverlauf"),
    ("control_m", "Medikation"),
    ("control_f", "Flüssigkeitsaufnahme"),
    ("control_k", "Kreislauf"),
]


def sha_id(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required source split not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(record)
    if not rows:
        raise ValueError(f"Source split is empty: {path}")
    return rows


def make_text(prefix: str, rng: random.Random, index: int) -> str:
    detail = rng.choice(DETAILS)
    mode = index % 5
    if mode == 0:
        text = f"{prefix}: {detail}."
    elif mode == 1:
        text = f"{prefix} am {rng.choice(DATES)} um {rng.choice(TIMES)} Uhr: {detail}."
    elif mode == 2:
        text = f"{prefix}; {detail}, Kontrolle um {rng.choice(TIMES)} Uhr."
    elif mode == 3:
        text = f"{prefix} dokumentiert. {detail.capitalize()}."
    else:
        text = f"{prefix}: {detail}; erneute Kontrolle am {rng.choice(DATES)}."
    return normalize_ocr_text(text).strip()


def generate_target_records(
    existing_texts: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    generated_texts: set[str] = set()
    actual_counts: Counter[str] = Counter()
    attempts_by_category: Counter[str] = Counter()

    for category, requested_count in TARGET_COUNTS.items():
        if category == "CONTROL":
            prefix_specs = CONTROL_PREFIXES
        else:
            prefix_specs = PREFIXES[category]

        category_index = 0
        max_attempts = requested_count * 100
        while category_index < requested_count:
            attempts_by_category[category] += 1
            if attempts_by_category[category] > max_attempts:
                raise RuntimeError(
                    f"Could not generate {requested_count} unique samples "
                    f"for category {category!r}."
                )

            family_id, prefix = rng.choice(prefix_specs)
            text = make_text(prefix, rng, category_index)
            if text in existing_texts or text in generated_texts:
                continue

            try:
                encode_text(text)
            except ValueError as exc:
                raise ValueError(
                    f"Generated text is not supported by the OCR charset: {text!r}"
                ) from exc

            generated_texts.add(text)
            sample_id = f"v333_{category.lower()}_{category_index:04d}_{sha_id(text, 8)}"
            group_id = sha_id(f"v3_3_3|{text}")
            template_family_id = f"v3_3_3_{family_id}"
            template_id = f"{template_family_id}_pattern"

            records.append({
                "sample_id": sample_id,
                "group_id": group_id,
                "template_family_id": template_family_id,
                "template_id": template_id,
                "text_type": f"targeted_initial_{category.lower()}",
                "text": text,
                "generation_version": "v3_3_3_targeted_character_coverage",
                "target_character": category if category != "CONTROL" else None,
            })
            category_index += 1
            actual_counts[category] += 1

    rng.shuffle(records)
    return records, dict(actual_counts)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def verify_generated_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    first_char_counts: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    seen_texts: set[str] = set()
    seen_ids: set[str] = set()

    for record in records:
        text = normalize_ocr_text(record["text"])
        first = next((char for char in text if not char.isspace()), None)
        if first is None:
            raise RuntimeError(f"Empty text generated: {record['sample_id']}")
        first_char_counts[first] += 1

        target = record.get("target_character")
        if target:
            target_counts[target] += 1
            if first != target:
                raise RuntimeError(
                    f"Target {target!r} is not at line start in {text!r}"
                )

        if text in seen_texts:
            raise RuntimeError(f"Duplicate generated text: {text!r}")
        seen_texts.add(text)

        sample_id = record["sample_id"]
        if sample_id in seen_ids:
            raise RuntimeError(f"Duplicate generated sample_id: {sample_id}")
        seen_ids.add(sample_id)

        encode_text(text)

    return {
        "generated_samples": len(records),
        "first_character_counts": dict(first_char_counts),
        "target_character_counts": dict(target_counts),
        "unique_texts": len(seen_texts),
        "unique_sample_ids": len(seen_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create V3.3.3 targeted character-coverage source data, then render "
            "all splits with Nursery's existing synthetic line renderer."
        )
    )
    parser.add_argument("--base-splits-dir", type=Path, default=DEFAULT_BASE_SPLITS)
    parser.add_argument("--fonts-dir", type=Path, default=DEFAULT_FONT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Only create source split files; do not render images.",
    )
    args = parser.parse_args()

    source_dir = args.output_root / "source_splits"
    rendered_dir = args.output_root / "rendered"
    reports_dir = args.output_root / "reports"

    print("=" * 76)
    print("NURSERY OCR - V3.3.3 TARGETED CHARACTER DATASET")
    print("=" * 76)
    print(f"Base source splits: {args.base_splits_dir}")
    print(f"Output root:        {args.output_root}")
    print(f"Seed:               {args.seed}")

    base_splits = {
        name: read_jsonl(args.base_splits_dir / f"{name}.jsonl")
        for name in SPLIT_NAMES
    }
    validate_source_splits(base_splits)

    existing_texts = {
        normalize_ocr_text(record["text"]).strip()
        for split_records in base_splits.values()
        for record in split_records
    }

    print("\nBase dataset:")
    for name in SPLIT_NAMES:
        print(f"  {name:<12} {len(base_splits[name]):>7,} source samples")

    generated_records, generated_counts = generate_target_records(
        existing_texts=existing_texts,
        seed=args.seed,
    )
    generated_report = verify_generated_records(generated_records)

    # Recreate only the generated source-split directory. The original V3.3.2
    # source and rendered directories are never modified.
    if source_dir.exists():
        shutil.rmtree(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)

    for split_name in SPLIT_NAMES:
        records = list(base_splits[split_name])
        if split_name == "train":
            records.extend(generated_records)
        write_jsonl(source_dir / f"{split_name}.jsonl", records)

    combined_splits = {
        name: read_jsonl(source_dir / f"{name}.jsonl")
        for name in SPLIT_NAMES
    }
    validate_source_splits(combined_splits)

    # Ensure no generated template family or group accidentally overlaps
    # validation/test or any pre-existing source family/group.
    base_families = {
        record["template_family_id"]
        for rows in base_splits.values()
        for record in rows
    }
    base_groups = {
        record["group_id"]
        for rows in base_splits.values()
        for record in rows
    }
    generated_families = {r["template_family_id"] for r in generated_records}
    generated_groups = {r["group_id"] for r in generated_records}
    if generated_families & base_families:
        raise RuntimeError("Generated template_family_id collides with base data.")
    if generated_groups & base_groups:
        raise RuntimeError("Generated group_id collides with base data.")

    print("\nGenerated targeted examples:")
    for category, count in sorted(generated_counts.items()):
        print(f"  {category:<12} {count:>6,}")
    print(f"  {'TOTAL':<12} {len(generated_records):>6,}")
    print("\nFirst-character coverage:")
    for char, count in sorted(generated_report["first_character_counts"].items()):
        print(f"  {char!r:<12} {count:>6,}")

    print("\nSplit integrity: PASSED")
    print("  - No template-family leakage")
    print("  - No group leakage")
    print("  - No duplicate source text")
    print("  - No duplicate sample IDs")
    print("  - All labels accepted by the current OCR charset")

    # Persist a source-level report before rendering.
    source_report = {
        "dataset_version": "v3_3_3",
        "seed": args.seed,
        "base_dataset_version": "v3_3_2",
        "base_splits_dir": str(args.base_splits_dir),
        "source_splits_dir": str(source_dir),
        "requested_target_counts": TARGET_COUNTS,
        "generated_target_counts": generated_counts,
        "generated_data_checks": generated_report,
        "excluded_characters": {
            "ẞ": (
                "Not included: uppercase sharp S is absent from the current "
                "CHARACTERS vocabulary in ml/ocr/config/charset.py. Adding it "
                "requires a separate vocabulary migration and model retraining."
            )
        },
        "splits": {
            name: len(rows) for name, rows in combined_splits.items()
        },
        "split_integrity": "passed",
        "rendering": "not_run" if args.skip_render else "pending",
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "source_generation_report.json").write_text(
        json.dumps(source_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.skip_render:
        print(f"\nSource splits written to: {source_dir}")
        print("Rendering skipped by request.")
        return

    print("\nLoading fonts and rendering all splits with existing renderer...")
    coverage = load_fonts(args.fonts_dir)
    print(f"Fonts with readable character maps: {len(coverage)}")

    if rendered_dir.exists():
        shutil.rmtree(rendered_dir)
    rendered_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    render_manifest: dict[str, Any] = {
        "dataset_version": "v3_3_3",
        "seed": args.seed,
        "base_dataset_version": "v3_3_2",
        "image_mode": "L",
        "image_height": IMAGE_HEIGHT,
        "max_image_width": MAX_IMAGE_WIDTH,
        "horizontal_padding": PADDING_X,
        "source_samples": sum(len(rows) for rows in combined_splits.values()),
        "targeted_train_samples": len(generated_records),
        "split_integrity": "validated_before_rendering",
        "annotation_format": "Document->Block->Line->Word->Character",
        "splits": {},
    }

    for split_name in SPLIT_NAMES:
        print(f"\nRendering {split_name}...")
        render_manifest["splits"][split_name] = render_split(
            split_name=split_name,
            records=combined_splits[split_name],
            coverage=coverage,
            output_dir=rendered_dir,
            rng=rng,
        )

    # Verify targeted source samples and their rendered fragments.
    rendered_train = read_jsonl(rendered_dir / "train.jsonl")

    generated_sample_ids = {
        record["sample_id"]
        for record in generated_records
    }

    targeted_rendered = [
        record
        for record in rendered_train
        if record.get("source_sample_id") in generated_sample_ids
    ]

    rendered_source_ids = {
        record["source_sample_id"]
        for record in targeted_rendered
    }

    missing_sample_ids = generated_sample_ids - rendered_source_ids

    # Count rendered fragments per source sample.
    fragment_counts = {}

    for record in targeted_rendered:
        source_id = record["source_sample_id"]
        fragment_counts[source_id] = fragment_counts.get(source_id, 0) + 1

    if missing_sample_ids:
        raise RuntimeError(
            f"Targeted rendering verification failed: "
            f"{len(missing_sample_ids)} source samples are missing."
        )

    print("\nTargeted rendering verification passed:")
    print(f"  Source samples:       {len(generated_sample_ids)}")
    print(f"  Rendered fragments:   {len(targeted_rendered)}")
    print(f"  Multi-line samples:   {sum(1 for n in fragment_counts.values() if n > 1)}")
    print(f"  Missing samples:      {len(missing_sample_ids)}")

    # Persist the render manifest. The renderer's render_split() function only
    # writes image files and split JSONL; it does not write a dataset manifest.
    render_manifest["font_size_range"] = [MIN_FONT_SIZE, MAX_FONT_SIZE]
    render_manifest["fonts_with_readable_character_maps"] = len(coverage)
    render_manifest["total_rendered_lines"] = sum(
        item["rendered_lines"] for item in render_manifest["splits"].values()
    )
    render_manifest["targeted_rendering_verification"] = {
        "source_samples": len(generated_sample_ids),
        "rendered_fragments": len(targeted_rendered),
        "multi_line_samples": sum(1 for count in fragment_counts.values() if count > 1),
        "missing_samples": len(missing_sample_ids),
        "status": "passed",
    }
    manifest_path = rendered_dir / "render_manifest.json"
    manifest_path.write_text(
        json.dumps(render_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Update the source-level report now that rendering has completed.
    source_report["rendering"] = "completed"
    source_report["rendered_splits"] = {
        name: {
            "source_samples": item["source_samples"],
            "rendered_lines": item["rendered_lines"],
        }
        for name, item in render_manifest["splits"].items()
    }
    source_report["render_manifest"] = str(manifest_path)
    (reports_dir / "source_generation_report.json").write_text(
        json.dumps(source_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nRender manifest written to: {manifest_path}")

    print("\n" + "=" * 76)
    print("V3.3.3 DATASET GENERATION COMPLETE")
    print("=" * 76)
    print(f"Source splits: {source_dir}")
    print(f"Rendered data: {rendered_dir}")
    print(f"Reports:       {reports_dir}")
    print(f"Targeted train images: {len(targeted_rendered):,}")
    print("Original V3.3.2 files were not modified.")


if __name__ == "__main__":
    main()
