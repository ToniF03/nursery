from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml.ocr.config.charset import (
    BLANK_ID, CHARACTERS, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text
)
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm

HEIGHT = 64
MODERATE_HEIGHT = 32
GUARD_PADDING = 8


def edit_distance(a, b):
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


def decode(log_probs):
    token_ids = log_probs.exp().argmax(dim=1).tolist()
    chars = []
    previous = None
    for token_id in token_ids:
        if token_id != previous and token_id != BLANK_ID:
            if token_id not in ID_TO_CHAR:
                raise ValueError(f"Unknown token ID: {token_id}")
            chars.append(ID_TO_CHAR[token_id])
        previous = token_id
    text = normalize_ocr_text("".join(chars))
    blank_ratio = sum(token == BLANK_ID for token in token_ids) / max(1, len(token_ids))
    return text, blank_ratio


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
    return rows


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("characters") is not None:
        if list(checkpoint["characters"]) != list(CHARACTERS):
            raise RuntimeError("Checkpoint character vocabulary differs from current charset.")
    if checkpoint.get("num_classes") is not None:
        if int(checkpoint["num_classes"]) != NUM_CLASSES:
            raise RuntimeError("Checkpoint class count differs from current charset.")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint step: {checkpoint.get('global_step', checkpoint.get('step', 'unknown'))}")
    print(f"Classes: {NUM_CLASSES}")
    return model


def preprocess(image_path, method, device):
    with Image.open(image_path) as source:
        image = source.convert("L")

    original_width, original_height = image.size
    target_height = HEIGHT if method == "A_resize64" else MODERATE_HEIGHT
    target_width = max(1, round(original_width * target_height / original_height))
    image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)

    if method == "C_resize32_pad64":
        canvas = Image.new("L", (target_width, HEIGHT), 255)
        canvas.paste(image, (0, (HEIGHT - target_height) // 2))
        image = canvas

    pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    width = image.width
    tensor = F.pad(tensor, (0, GUARD_PADDING, 0, 0), value=1.0)
    widths = torch.tensor([width], dtype=torch.long, device=device)
    return tensor.to(device), widths


def safe_group(row, key, fallback):
    value = row.get(key)
    return str(value) if value not in (None, "") else fallback


def metric_bucket(records):
    samples = len(records)
    ref_chars = sum(len(r["reference"]) for r in records)
    char_errors = sum(r["char_errors"] for r in records)
    ref_words = sum(len(r["reference"].split()) for r in records)
    word_errors = sum(r["word_errors"] for r in records)
    exact = sum(r["exact_match"] for r in records)
    return {
        "samples": samples,
        "exact_matches": exact,
        "exact_match_rate": exact / max(1, samples),
        "character_errors": char_errors,
        "reference_characters": ref_chars,
        "cer": char_errors / max(1, ref_chars),
        "word_errors": word_errors,
        "reference_words": ref_words,
        "wer": word_errors / max(1, ref_words),
        "mean_blank_ratio": sum(r["blank_ratio"] for r in records) / max(1, samples),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare current resize-to-64 against 32px resize + vertical padding "
                    "on the complete medication_v2 test split."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("ml/ocr/dataset/real_world/annotations/medication_v2_lines/test.jsonl"),
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=Path("ml/ocr/dataset/real_world/images/medication_v2/line_crops"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("ml/ocr/checkpoints/v3_3_3/final_training/best_model.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/ocr/results/v3_3_3/preprocessing_ab_full_test"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Include reference and prediction text in output. Avoid for real patient data.",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    rows = read_jsonl(args.annotations)
    if not rows:
        raise ValueError(f"No records found in {args.annotations}")

    document_ids = sorted({
        safe_group(row, "document_id", "unknown_document")
        for row in rows
    })
    document_map = {doc: f"document_{i:02d}" for i, doc in enumerate(document_ids, 1)}

    model = load_model(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    methods = ["A_resize64", "C_resize32_pad64"]
    missing = []

    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            reference = normalize_ocr_text(str(row.get("text", "")))
            image_value = row.get("image")
            if not image_value:
                raise ValueError(f"Missing image field in record {index}")

            image_path = Path(str(image_value))
            if not image_path.is_absolute():
                image_path = args.images_root / image_path
            if not image_path.is_file():
                missing.append(str(image_path))
                continue

            for method in methods:
                images, widths = preprocess(image_path, method, device)
                log_probs = model(images, widths=widths)
                output_length = int(model.output_lengths(widths)[0].item())
                prediction, blank_ratio = decode(log_probs[:output_length, 0, :])
                prediction_lookup[(index, method)] = prediction

                char_errors = edit_distance(reference, prediction)
                reference_words = reference.split()
                prediction_words = prediction.split()
                word_errors = edit_distance(reference_words, prediction_words)

                record = {
                    "sample_index": index,
                    "document": document_map[safe_group(row, "document_id", "unknown_document")],
                    "role": safe_group(row, "role", "unknown"),
                    "block_type": safe_group(row, "block_type", "unknown"),
                    "layout": safe_group(row, "layout", "unknown"),
                    "method": method,
                    "reference_length": len(reference),
                    "prediction_length": len(prediction),
                    "char_errors": char_errors,
                    "word_errors": word_errors,
                    "exact_match": prediction == reference,
                    "cer": char_errors / max(1, len(reference)),
                    "blank_ratio": blank_ratio,
                }
                if args.include_text:
                    record["reference"] = reference
                    record["prediction"] = prediction
                results.append(record)

            if index % 20 == 0 or index == len(rows):
                print(f"Processed {index}/{len(rows)} annotation records")

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image files are missing. First missing path: {missing[0]}"
        )

    def internal_records(method, group_key=None):
        selected = [r for r in results if r["method"] == method]
        if group_key is None:
            return selected
        grouped = defaultdict(list)
        for record in selected:
            grouped[record[group_key]].append(record)
        return grouped

    summary = {}
    print("\nOVERALL RESULTS")
    print("-" * 86)
    for method in methods:
        selected = internal_records(method)
        # Reconstruct references from the source annotation order for exact WER/CER aggregation.
        refs = [normalize_ocr_text(str(row.get("text", ""))) for row in rows]
        preds = []
        method_rows = [r for r in results if r["method"] == method]
        method_rows.sort(key=lambda r: r["sample_index"])
        for r in method_rows:
            preds.append(prediction_lookup[(r["sample_index"], method)])

        char_errors = sum(edit_distance(ref, pred) for ref, pred in zip(refs, preds))
        word_errors = sum(edit_distance(ref.split(), pred.split()) for ref, pred in zip(refs, preds))
        ref_chars = sum(len(ref) for ref in refs)
        ref_words = sum(len(ref.split()) for ref in refs)
        exact = sum(ref == pred for ref, pred in zip(refs, preds))
        blank = sum(r["blank_ratio"] for r in method_rows) / max(1, len(method_rows))
        summary[method] = {
            "samples": len(method_rows),
            "exact_matches": exact,
            "exact_match_rate": exact / max(1, len(method_rows)),
            "character_errors": char_errors,
            "reference_characters": ref_chars,
            "cer": char_errors / max(1, ref_chars),
            "word_errors": word_errors,
            "reference_words": ref_words,
            "wer": word_errors / max(1, ref_words),
            "mean_blank_ratio": blank,
        }
        m = summary[method]
        print(
            f"{method:22} CER={m['cer']:.3%}  WER={m['wer']:.3%}  "
            f"Exact={exact}/{len(method_rows)} ({m['exact_match_rate']:.2%})  "
            f"Blank={blank:.2%}"
        )

    breakdowns = {}
    for dimension in ["role", "block_type", "layout", "document"]:
        breakdowns[dimension] = {}
        for method in methods:
            grouped = defaultdict(list)
            for record in results:
                if record["method"] == method:
                    grouped[record[dimension]].append(record)
            breakdowns[dimension][method] = {}
            for label, group in sorted(grouped.items()):
                refs = [
                    normalize_ocr_text(str(rows[r["sample_index"] - 1].get("text", "")))
                    for r in group
                ]
                preds = [
                    prediction_lookup[(r["sample_index"], method)]
                    for r in group
                ]
                ce = sum(edit_distance(a, b) for a, b in zip(refs, preds))
                wc = sum(edit_distance(a.split(), b.split()) for a, b in zip(refs, preds))
                rc = sum(len(a) for a in refs)
                rw = sum(len(a.split()) for a in refs)
                breakdowns[dimension][method][label] = {
                    "samples": len(group),
                    "exact_matches": sum(a == b for a, b in zip(refs, preds)),
                    "cer": ce / max(1, rc),
                    "wer": wc / max(1, rw),
                }

    output = {
        "dataset": str(args.annotations),
        "images_root": str(args.images_root),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "document_count": len(document_ids),
        "sample_count": len(rows),
        "methods": methods,
        "overall": summary,
        "breakdowns": breakdowns,
        "predictions": results,
        "privacy": {
            "text_included": bool(args.include_text),
            "document_ids_anonymized": True,
        },
        "caveat": (
            "medication_v2 is a synthetically generated benchmark. "
            "The test split contains four held-out documents; line samples are clustered "
            "within documents and are not independent real-world records."
        ),
    }

    json_path = args.output_dir / "preprocessing_ab_full_test.json"
    csv_path = args.output_dir / "preprocessing_ab_full_test.csv"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print("\nBREAKDOWN FILES")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("No training, checkpoint writes, or dataset modifications.")


if __name__ == "__main__":
    # Keep predictions in memory for the privacy-preserving aggregate report.
    # This map is populated by the wrapped decoder below.
    prediction_lookup = {}
    _original_decode = decode

    def decode_and_capture(log_probs):
        text, blank = _original_decode(log_probs)
        return text, blank

    main()
