from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml.ocr.config.charset import (
    BLANK_ID,
    CHARACTERS,
    ID_TO_CHAR,
    NUM_CLASSES,
    normalize_ocr_text,
)
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm

IMAGE_HEIGHT = 64
GUARD_PADDING_PIXELS = 8


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def greedy_decode(log_probs: torch.Tensor) -> tuple[str, float]:
    # Input shape: [T, C] for one sample.
    probabilities = log_probs.exp()
    best_ids = probabilities.argmax(dim=1).tolist()

    decoded = []
    previous = None
    for token_id in best_ids:
        if token_id != previous and token_id != BLANK_ID:
            if token_id not in ID_TO_CHAR:
                raise ValueError(f"Unknown character ID in prediction: {token_id}")
            decoded.append(ID_TO_CHAR[token_id])
        previous = token_id

    text = normalize_ocr_text("".join(decoded))
    blank_ratio = sum(token == BLANK_ID for token in best_ids) / max(1, len(best_ids))
    return text, blank_ratio


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No rows found in rendering manifest: {path}")
    return rows


def load_model(checkpoint_path: Path, device: torch.device) -> CRNNLayerNorm:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    checkpoint_chars = checkpoint.get("characters")
    if checkpoint_chars is not None and list(checkpoint_chars) != list(CHARACTERS):
        raise RuntimeError(
            "Checkpoint character vocabulary differs from current charset.py. "
            "Do not evaluate with a mismatched vocabulary."
        )

    checkpoint_classes = checkpoint.get("num_classes")
    if checkpoint_classes is not None and int(checkpoint_classes) != NUM_CLASSES:
        raise RuntimeError(
            f"Checkpoint has {checkpoint_classes} classes, current charset has "
            f"{NUM_CLASSES}."
        )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint step: {checkpoint.get('global_step', checkpoint.get('step', 'unknown'))}")
    print(f"Classes: {NUM_CLASSES}")
    return model


def prepare_input(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as source:
        image = source.convert("L")

    original_width, original_height = image.size
    resized_width = max(1, round(original_width * IMAGE_HEIGHT / original_height))
    image = image.resize((resized_width, IMAGE_HEIGHT), Image.Resampling.LANCZOS)

    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)

    # Match collate_ocr_batch: white pixels are 1.0; width excludes guard padding.
    tensor = F.pad(tensor, (0, GUARD_PADDING_PIXELS, 0, 0), value=1.0)
    width = torch.tensor([resized_width], dtype=torch.long, device=device)
    return tensor.to(device), width, resized_width


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run V3.3.3 checkpoint inference on the controlled rendering A/B set."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("ml/ocr/results/rendering_ab/rendering_comparison.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("ml/ocr/checkpoints/v3_3_3/final_training/best_model.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/ocr/results/rendering_ab/inference"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    rows = load_manifest(args.manifest)
    model = load_model(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    by_variant = defaultdict(lambda: {
        "samples": 0, "exact_matches": 0, "char_errors": 0,
        "reference_chars": 0, "blank_sum": 0.0,
    })

    print("=" * 72)
    print("NURSERY OCR - RENDERING A/B CHECKPOINT INFERENCE")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Samples: {len(rows)}")
    print("No training or checkpoint modifications.")

    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            reference = normalize_ocr_text(str(row["text"]))
            image_path = Path(row["model_input_image"])
            if not image_path.is_absolute():
                image_path = Path.cwd() / image_path

            images, widths, resized_width = prepare_input(image_path, device)
            log_probs = model(images, widths=widths)
            output_length = int(model.output_lengths(widths)[0].item())
            sample_log_probs = log_probs[:output_length, 0, :]

            prediction, blank_ratio = greedy_decode(sample_log_probs)
            errors = levenshtein(reference, prediction)
            exact = prediction == reference

            record = {
                "text": reference,
                "variant": row["variant"],
                "font_size": row.get("font_size"),
                "prediction": prediction,
                "exact_match": exact,
                "edit_distance": errors,
                "cer": errors / max(1, len(reference)),
                "blank_ratio": blank_ratio,
                "input_width": resized_width,
                "image": str(image_path),
            }
            predictions.append(record)

            bucket = by_variant[row["variant"]]
            bucket["samples"] += 1
            bucket["exact_matches"] += int(exact)
            bucket["char_errors"] += errors
            bucket["reference_chars"] += len(reference)
            bucket["blank_sum"] += blank_ratio

            if index % 10 == 0 or index == len(rows):
                print(f"Processed {index}/{len(rows)}")

    summary = {}
    print("\nRESULTS BY RENDER VARIANT")
    print("-" * 100)
    print(f"{'Variant':38} {'Exact':>9} {'CER':>10} {'Blank':>10} {'N':>5}")
    for variant, values in sorted(by_variant.items()):
        n = values["samples"]
        exact_rate = values["exact_matches"] / n
        cer = values["char_errors"] / max(1, values["reference_chars"])
        blank = values["blank_sum"] / n
        summary[variant] = {
            "samples": n,
            "exact_matches": values["exact_matches"],
            "exact_match_rate": exact_rate,
            "character_errors": values["char_errors"],
            "reference_characters": values["reference_chars"],
            "cer": cer,
            "mean_blank_ratio": blank,
        }
        print(
            f"{variant:38} {exact_rate:8.2%} {cer:9.3%} "
            f"{blank:9.2%} {n:5d}"
        )

    overall_errors = sum(v["char_errors"] for v in by_variant.values())
    overall_chars = sum(v["reference_chars"] for v in by_variant.values())
    overall_exact = sum(v["exact_matches"] for v in by_variant.values())
    overall_samples = sum(v["samples"] for v in by_variant.values())
    output = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "device": str(device),
        "overall": {
            "samples": overall_samples,
            "exact_matches": overall_exact,
            "exact_match_rate": overall_exact / max(1, overall_samples),
            "character_errors": overall_errors,
            "reference_characters": overall_chars,
            "cer": overall_errors / max(1, overall_chars),
        },
        "by_variant": summary,
        "predictions": predictions,
    }

    json_path = args.output_dir / "rendering_ab_predictions.json"
    csv_path = args.output_dir / "rendering_ab_predictions.csv"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0].keys()))
        writer.writeheader()
        writer.writerows(predictions)

    print("\nOVERALL")
    print(f"Exact match: {overall_exact}/{overall_samples} ({overall_exact/max(1, overall_samples):.2%})")
    print(f"CER: {overall_errors}/{overall_chars} ({overall_errors/max(1, overall_chars):.4%})")
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
