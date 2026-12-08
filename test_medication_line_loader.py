from pathlib import Path

import torch

from ml.ocr.data_loader import create_dataloader


ROOT = Path(__file__).resolve().parent

IMAGE_DIR = (
    ROOT
    / "ml"
    / "ocr"
    / "dataset"
    / "real_world"
    / "images"
    / "medication_v2"
    / "line_crops"
)

ANNOTATION_DIR = (
    ROOT
    / "ml"
    / "ocr"
    / "dataset"
    / "real_world"
    / "annotations"
    / "medication_v2_lines"
)

SPLITS = ("train", "validation", "test")
BATCH_SIZE = 16
IMAGE_HEIGHT = 64


def ctc_required_length(target: torch.Tensor) -> int:
    """
    CTC needs one extra timestep for every pair of adjacent equal labels.
    """
    target_length = int(target.numel())

    if target_length <= 1:
        return target_length

    adjacent_repeats = int(
        (target[1:] == target[:-1]).sum().item()
    )

    return target_length + adjacent_repeats


def test_split(split: str) -> dict:
    labels_path = ANNOTATION_DIR / f"{split}.jsonl"

    if not labels_path.exists():
        raise FileNotFoundError(labels_path)

    loader = create_dataloader(
        labels_path=labels_path,
        images_dir=IMAGE_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    samples = 0
    batches = 0
    min_width = None
    max_width = 0
    min_target_length = None
    max_target_length = 0
    min_ctc_margin = None
    pixel_min = float("inf")
    pixel_max = float("-inf")

    for batch in loader:
        batches += 1

        images = batch["images"]
        targets = batch["targets"]
        widths = batch["widths"]
        target_lengths = batch["target_lengths"]

        assert images.ndim == 4, (
            f"Expected [B, 1, H, W], got {tuple(images.shape)}"
        )
        assert images.shape[1] == 1
        assert images.shape[2] == IMAGE_HEIGHT
        assert images.dtype == torch.float32
        assert torch.isfinite(images).all(), "Non-finite image values"
        assert images.min().item() >= 0.0, "Pixel value below 0"
        assert images.max().item() <= 1.0, "Pixel value above 1"

        pixel_min = min(pixel_min, images.min().item())
        pixel_max = max(pixel_max, images.max().item())

        batch_size = images.shape[0]
        assert len(batch["texts"]) == batch_size
        assert len(widths) == batch_size
        assert len(target_lengths) == batch_size
        assert int(target_lengths.sum().item()) == int(targets.numel())

        offset = 0

        for index in range(batch_size):
            width = int(widths[index].item())
            target_length = int(target_lengths[index].item())

            target = targets[offset:offset + target_length]
            offset += target_length

            # This matches the current CRNN's horizontal downsampling
            # by a factor of four.
            input_length = width // 4
            required_length = ctc_required_length(target)
            margin = input_length - required_length

            if margin < 0:
                raise ValueError(
                    f"CTC sequence too short in {split}: "
                    f"text={batch['texts'][index]!r}, "
                    f"width={width}, input_length={input_length}, "
                    f"target_length={target_length}, "
                    f"required_length={required_length}"
                )

            if target.numel() == 0:
                raise ValueError(
                    f"Empty encoded target in {split}: "
                    f"{batch['texts'][index]!r}"
                )

            min_width = width if min_width is None else min(min_width, width)
            max_width = max(max_width, width)

            min_target_length = (
                target_length
                if min_target_length is None
                else min(min_target_length, target_length)
            )
            max_target_length = max(max_target_length, target_length)

            min_ctc_margin = (
                margin
                if min_ctc_margin is None
                else min(min_ctc_margin, margin)
            )

            samples += 1

        assert offset == targets.numel()

    if samples == 0:
        raise ValueError(f"No samples found in split: {split}")

    return {
        "split": split,
        "samples": samples,
        "batches": batches,
        "min_width": min_width,
        "max_width": max_width,
        "min_target_length": min_target_length,
        "max_target_length": max_target_length,
        "min_ctc_margin": min_ctc_margin,
        "pixel_min": pixel_min,
        "pixel_max": pixel_max,
    }


def main():
    print("=" * 64)
    print("MEDICATION LINE-CROP DATALOADER TEST")
    print("=" * 64)
    print(f"Image directory:      {IMAGE_DIR}")
    print(f"Annotation directory: {ANNOTATION_DIR}")
    print(f"Batch size:           {BATCH_SIZE}")
    print()

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    results = []

    for split in SPLITS:
        result = test_split(split)
        results.append(result)

        print(f"[{split.upper()}] PASSED")
        print(f"  Samples:             {result['samples']}")
        print(f"  Batches:             {result['batches']}")
        print(
            f"  Image width:         "
            f"{result['min_width']} - {result['max_width']} px"
        )
        print(
            f"  Target length:       "
            f"{result['min_target_length']} - "
            f"{result['max_target_length']} characters"
        )
        print(f"  Minimum CTC margin:  {result['min_ctc_margin']}")
        print(
            f"  Pixel range:         "
            f"{result['pixel_min']:.4f} - {result['pixel_max']:.4f}"
        )
        print()

    total = sum(result["samples"] for result in results)

    print("-" * 64)
    print(f"Total samples tested: {total}")
    print("All DataLoader and CTC compatibility checks passed.")
    print("=" * 64)


if __name__ == "__main__":
    main()
