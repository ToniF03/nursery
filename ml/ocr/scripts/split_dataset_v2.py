
import json
import random

from collections import Counter, defaultdict
from pathlib import Path

from ml.ocr.config.charset import encode_text


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v2"

GENERATED_DIR = DATASET_DIR / "generated"
AUGMENTED_DIR = DATASET_DIR / "augmented"

OUTPUT_DIR = DATASET_DIR / "splits"


# --------------------------------------------------
# Load labels
# --------------------------------------------------

def load_labels(labels_path, image_prefix):
    samples = []

    with labels_path.open("r", encoding="utf-8") as file:
        for line in file:
            sample = json.loads(line)

            # Prefix the image path so that all images
            # can be loaded relative to DATASET_DIR.
            sample["image"] = (
                f"{image_prefix}/{sample['image']}"
            )

            samples.append(sample)

    return samples


# --------------------------------------------------
# Validate samples
# --------------------------------------------------

def validate_samples(samples):
    print("Validating samples...")

    seen_image_paths = set()
    group_texts = {}

    for index, sample in enumerate(samples):
        image_path = DATASET_DIR / sample["image"]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )

        if sample["image"] in seen_image_paths:
            raise ValueError(
                f"Duplicate image path: {sample['image']}"
            )

        seen_image_paths.add(sample["image"])

        text = sample["text"]
        group_id = sample["group_id"]

        if not text:
            raise ValueError(
                f"Empty text at sample {index}"
            )

        if not group_id:
            raise ValueError(
                f"Missing group_id at sample {index}"
            )

        # Every group must represent exactly one text.
        if group_id in group_texts:
            if group_texts[group_id] != text:
                raise ValueError(
                    f"Group ID {group_id} contains "
                    f"different texts."
                )
        else:
            group_texts[group_id] = text

        try:
            encode_text(text)
        except ValueError as error:
            raise ValueError(
                f"Unsupported characters in: {text}"
            ) from error

    print("Validation: PASSED")

    return group_texts


# --------------------------------------------------
# Group samples
# --------------------------------------------------

def group_samples(samples):
    groups = defaultdict(list)

    for sample in samples:
        groups[sample["group_id"]].append(sample)

    return groups


# --------------------------------------------------
# Split groups
# --------------------------------------------------

def split_groups(groups):
    group_ids = list(groups.keys())

    random.seed(SEED)
    random.shuffle(group_ids)

    total_groups = len(group_ids)

    train_count = int(total_groups * TRAIN_RATIO)
    validation_count = int(
        total_groups * VALIDATION_RATIO
    )

    train_ids = group_ids[:train_count]

    validation_start = train_count
    validation_end = (
        validation_start + validation_count
    )

    validation_ids = group_ids[
        validation_start:validation_end
    ]

    test_ids = group_ids[validation_end:]

    return {
        "train": train_ids,
        "validation": validation_ids,
        "test": test_ids,
    }


# --------------------------------------------------
# Verify split integrity
# --------------------------------------------------

def verify_splits(splits):
    train_ids = set(splits["train"])
    validation_ids = set(splits["validation"])
    test_ids = set(splits["test"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    print("Group verification: PASSED")


# --------------------------------------------------
# Save splits
# --------------------------------------------------

def save_splits(splits, groups):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, group_ids in splits.items():
        samples = []

        for group_id in group_ids:
            samples.extend(groups[group_id])

        random.Random(SEED).shuffle(samples)

        output_path = (
            OUTPUT_DIR / f"{split_name}.jsonl"
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:
            for sample in samples:
                file.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False
                    )
                    + "\n"
                )

        print(
            f"{split_name.capitalize():12} "
            f"{len(samples):6} images "
            f"{len(group_ids):6} groups"
        )


# --------------------------------------------------
# Dataset report
# --------------------------------------------------

def print_report(samples, groups, splits):
    print("\n--- Dataset Report ---")

    print(f"Total images:       {len(samples)}")
    print(f"Unique text groups: {len(groups)}")

    print("\nSplit distribution:")

    for split_name, group_ids in splits.items():
        image_count = sum(
            len(groups[group_id])
            for group_id in group_ids
        )

        print(
            f"{split_name.capitalize():12} "
            f"{image_count:6} images "
            f"{len(group_ids):6} groups "
            f"({len(group_ids) / len(groups) * 100:.1f}%)"
        )

    character_counts = Counter(
        char
        for sample in samples
        for char in sample["text"]
    )

    print(
        f"\nUnique characters: {len(character_counts)}"
    )

    print("Most common characters:")

    for char, count in character_counts.most_common(15):
        print(f"{repr(char):8} {count}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("Loading V2 dataset...")

    original_samples = load_labels(
        GENERATED_DIR / "labels.jsonl",
        "generated"
    )

    augmented_samples = load_labels(
        AUGMENTED_DIR / "labels.jsonl",
        "augmented"
    )

    samples = original_samples + augmented_samples

    print(f"Original images:  {len(original_samples)}")
    print(f"Augmented images: {len(augmented_samples)}")
    print(f"Total images:     {len(samples)}")

    print("\nValidating dataset...")

    group_texts = validate_samples(samples)

    print("\nGrouping samples...")

    groups = group_samples(samples)

    if len(groups) != len(group_texts):
        raise ValueError(
            "Number of groups does not match group IDs."
        )

    print(f"Unique groups: {len(groups)}")

    print("\nSplitting dataset...")

    splits = split_groups(groups)

    verify_splits(splits)

    print("\nSaving splits...")

    save_splits(splits, groups)

    print_report(samples, groups, splits)

    print("\nDataset splitting completed.")


if __name__ == "__main__":
    main()
