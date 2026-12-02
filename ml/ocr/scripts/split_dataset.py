
import json
import random

from collections import Counter, defaultdict
from pathlib import Path

from ml.ocr.config.charset import encode_text


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"

GENERATED_DIR = DATASET_DIR / "generated"
SPLIT_DIR = DATASET_DIR / "splits"

SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


def load_samples():
    """Load original and augmented samples."""

    sources = [
        (
            GENERATED_DIR / "labels.jsonl",
            "generated",
        ),
        (
            GENERATED_DIR / "augmented" / "labels.jsonl",
            "generated/augmented",
        ),
    ]

    samples = []

    for label_path, image_prefix in sources:
        if not label_path.exists():
            raise FileNotFoundError(label_path)

        with label_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                entry = json.loads(line)

                group_id = entry.get("group_id")

                if not group_id:
                    raise ValueError(
                        f"Missing group_id in {label_path}, "
                        f"line {line_number}"
                    )

                image_path = (
                    image_prefix
                    + "/"
                    + entry["image"].replace("\\", "/")
                )

                samples.append({
                    "image": image_path,
                    "text": entry["text"],
                    "group_id": group_id,
                })

    return samples


def validate_samples(samples):
    """Check images, labels and duplicate references."""

    seen_images = set()
    character_counts = Counter()

    for sample in samples:
        image_path = DATASET_DIR / sample["image"]
        text = sample["text"]

        if not text.strip():
            raise ValueError(
                f"Empty text label: {sample['image']}"
            )

        if sample["image"] in seen_images:
            raise ValueError(
                f"Duplicate image reference: {sample['image']}"
            )

        seen_images.add(sample["image"])

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        # Verify that every character exists
        # in our configured vocabulary.
        try:
            encode_text(text)
        except ValueError as error:
            raise ValueError(
                f"Invalid label in {sample['image']}: {error}"
            ) from error

        character_counts.update(text)

    return character_counts


def split_groups(samples):
    """Split complete image groups into datasets."""

    groups = defaultdict(list)

    for sample in samples:
        groups[sample["group_id"]].append(sample)

    group_ids = list(groups.keys())

    random.Random(SEED).shuffle(group_ids)

    total_groups = len(group_ids)

    if total_groups < 3:
        raise ValueError(
            "At least three independent groups are required."
        )

    train_count = int(total_groups * TRAIN_RATIO)
    validation_count = int(total_groups * VALIDATION_RATIO)

    test_count = (
        total_groups
        - train_count
        - validation_count
    )

    # Ensure all three splits receive at least one group.
    if train_count == 0:
        train_count = 1
        test_count -= 1

    if validation_count == 0:
        validation_count = 1
        train_count -= 1

    if test_count == 0:
        test_count = 1
        train_count -= 1

    train_ids = group_ids[:train_count]

    validation_ids = group_ids[
        train_count:train_count + validation_count
    ]

    test_ids = group_ids[
        train_count + validation_count:
    ]

    return {
        "train": [
            sample
            for group_id in train_ids
            for sample in groups[group_id]
        ],
        "validation": [
            sample
            for group_id in validation_ids
            for sample in groups[group_id]
        ],
        "test": [
            sample
            for group_id in test_ids
            for sample in groups[group_id]
        ],
    }


def save_splits(splits):
    """Save each split as a separate JSONL file."""

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name, samples in splits.items():
        output_path = SPLIT_DIR / f"{split_name}.jsonl"

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for sample in samples:
                file.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False
                    ) + "\n"
                )


def verify_splits(splits):
    """Ensure no group occurs in multiple splits."""

    group_sets = {
        name: {
            sample["group_id"]
            for sample in samples
        }
        for name, samples in splits.items()
    }

    names = list(group_sets.keys())

    for index, first in enumerate(names):
        for second in names[index + 1:]:
            overlap = (
                group_sets[first]
                & group_sets[second]
            )

            if overlap:
                raise RuntimeError(
                    f"Data leakage between {first} "
                    f"and {second}: {overlap}"
                )

    print("\nGroup verification: PASSED")


def print_report(splits, character_counts):
    """Print dataset statistics."""

    print("\n--- Dataset Report ---")

    total = sum(
        len(samples)
        for samples in splits.values()
    )

    for name, samples in splits.items():
        group_count = len({
            sample["group_id"]
            for sample in samples
        })

        percentage = len(samples) / total * 100

        print(
            f"{name.capitalize():12} "
            f"{len(samples):6} images "
            f"{group_count:5} groups "
            f"({percentage:.1f}%)"
        )

    print("\nUnique characters:", len(character_counts))
    print("Total characters:", sum(character_counts.values()))

    print("\nMost common characters:")

    for character, count in character_counts.most_common(15):
        print(f"{character!r}: {count}")


def main():
    print("Loading samples...")

    samples = load_samples()

    print(f"Loaded {len(samples)} images.")

    print("\nValidating samples...")

    character_counts = validate_samples(samples)

    print("Validation: PASSED")

    print("\nSplitting dataset...")

    splits = split_groups(samples)

    verify_splits(splits)

    save_splits(splits)

    print_report(splits, character_counts)

    print(f"\nSplits saved to: {SPLIT_DIR}")


if __name__ == "__main__":
    main()
