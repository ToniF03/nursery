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

from ml.ocr.config.charset import BLANK_ID, CHARACTERS, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm

HEIGHT = 64
GUARD_PADDING = 8


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def decode(log_probs: torch.Tensor) -> tuple[str, float]:
    ids = log_probs.exp().argmax(dim=1).tolist()
    result = []
    previous = None
    for token in ids:
        if token != previous and token != BLANK_ID:
            if token not in ID_TO_CHAR:
                raise ValueError(f"Unknown token ID: {token}")
            result.append(ID_TO_CHAR[token])
        previous = token
    return normalize_ocr_text("".join(result)), sum(x == BLANK_ID for x in ids) / max(1, len(ids))


def load_model(checkpoint_path: Path, device: torch.device) -> CRNNLayerNorm:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("characters") is not None and list(checkpoint["characters"]) != list(CHARACTERS):
        raise RuntimeError("Checkpoint character vocabulary differs from current charset.")
    if checkpoint.get("num_classes") is not None and int(checkpoint["num_classes"]) != NUM_CLASSES:
        raise RuntimeError("Checkpoint class count differs from current charset.")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Step: {checkpoint.get('global_step', checkpoint.get('step', 'unknown'))}")
    return model


def make_variant(native: Image.Image, method: str) -> Image.Image:
    native = native.convert("L")
    if method == "A_resize64":
        w, h = native.size
        target_w = max(1, round(w * HEIGHT / h))
        return native.resize((target_w, HEIGHT), Image.Resampling.LANCZOS)

    if method == "B_native_centered":
        # Preserve source pixels; only pad vertically to the model's fixed height.
        if native.height > HEIGHT:
            # Explicitly avoid silently shrinking tall crops in the "native" arm.
            raise ValueError(
                f"Native crop is {native.width}x{native.height}, taller than {HEIGHT}px. "
                "This crop needs a separate policy rather than implicit rescaling."
            )
        canvas = Image.new("L", (native.width, HEIGHT), 255)
        y = (HEIGHT - native.height) // 2
        canvas.paste(native, (0, y))
        return canvas

    if method == "C_resize32_pad64":
        w, h = native.size
        target_h = 32
        target_w = max(1, round(w * target_h / h))
        resized = native.resize((target_w, target_h), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (target_w, HEIGHT), 255)
        canvas.paste(resized, (0, (HEIGHT - target_h) // 2))
        return canvas

    raise ValueError(f"Unknown method: {method}")


def tensorize(image: Image.Image, device: torch.device):
    pixels = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    width = image.width
    tensor = F.pad(tensor, (0, GUARD_PADDING, 0, 0), value=1.0)
    return tensor.to(device), torch.tensor([width], dtype=torch.long, device=device), width


def main():
    parser = argparse.ArgumentParser(description="Compare three OCR input scaling strategies.")
    parser.add_argument("--manifest", type=Path, default=Path("ml/ocr/results/rendering_ab/rendering_comparison.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/ocr/checkpoints/v3_3_3/final_training/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/ocr/results/rendering_ab/preprocessing_test"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = manifest.get("rows", [])
    if not rows:
        raise ValueError("Manifest contains no rows.")

    model = load_model(args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_out = args.output_dir / "inputs"
    image_out.mkdir(parents=True, exist_ok=True)

    methods = ["A_resize64", "B_native_centered", "C_resize32_pad64"]
    results = []
    grouped = defaultdict(lambda: {"n": 0, "exact": 0, "edits": 0, "chars": 0, "blank": 0.0})
    skipped = []

    with torch.inference_mode():
        for idx, row in enumerate(rows, 1):
            reference = normalize_ocr_text(str(row["text"]))
            variant = str(row["variant"])
            native_path = Path(row["native_image"])
            if not native_path.is_absolute():
                native_path = Path.cwd() / native_path
            if not native_path.is_file():
                raise FileNotFoundError(native_path)

            with Image.open(native_path) as source:
                native = source.convert("L")

            # Keep the original synthetic results as a reference using A only.
            selected_methods = methods if variant.startswith("medication_") else ["A_resize64"]
            for method in selected_methods:
                try:
                    prepared = make_variant(native, method)
                except ValueError as exc:
                    skipped.append({"variant": variant, "method": method, "reason": str(exc)})
                    continue

                stem = f"{idx:03d}_{variant}_{method}"
                prepared_path = image_out / f"{stem}.png"
                prepared.save(prepared_path)

                images, widths, actual_width = tensorize(prepared, device)
                log_probs = model(images, widths=widths)
                output_length = int(model.output_lengths(widths)[0].item())
                prediction, blank = decode(log_probs[:output_length, 0, :])
                errors = edit_distance(reference, prediction)
                exact = prediction == reference

                record = {
                    "text": reference,
                    "source_variant": variant,
                    "method": method,
                    "prediction": prediction,
                    "exact_match": exact,
                    "edit_distance": errors,
                    "cer": errors / max(1, len(reference)),
                    "blank_ratio": blank,
                    "native_width": native.width,
                    "native_height": native.height,
                    "model_input_width": actual_width,
                    "model_input_height": prepared.height,
                    "input_image": str(prepared_path),
                }
                results.append(record)

                key = (variant, method)
                agg = grouped[key]
                agg["n"] += 1
                agg["exact"] += int(exact)
                agg["edits"] += errors
                agg["chars"] += len(reference)
                agg["blank"] += blank

            if idx % 6 == 0 or idx == len(rows):
                print(f"Processed manifest rows {idx}/{len(rows)}")

    summary = {}
    print("\nAGGREGATED RESULTS")
    print("-" * 115)
    print(f"{'Source variant':34} {'Method':22} {'Exact':>9} {'CER':>10} {'Blank':>10} {'N':>5}")
    for (variant, method), v in sorted(grouped.items()):
        n = v["n"]
        exact_rate = v["exact"] / n
        cer = v["edits"] / max(1, v["chars"])
        blank = v["blank"] / n
        summary[f"{variant}::{method}"] = {
            "samples": n,
            "exact_matches": v["exact"],
            "exact_match_rate": exact_rate,
            "character_errors": v["edits"],
            "reference_characters": v["chars"],
            "cer": cer,
            "mean_blank_ratio": blank,
        }
        print(f"{variant:34} {method:22} {exact_rate:8.2%} {cer:9.3%} {blank:9.2%} {n:5d}")

    # Macro comparison over all medication crops for each preprocessing method.
    print("\nMEDICATION MACRO SUMMARY (all medication samples pooled)")
    for method in methods:
        selected = [r for r in results if r["source_variant"].startswith("medication_") and r["method"] == method]
        if not selected:
            continue
        edits = sum(r["edit_distance"] for r in selected)
        chars = sum(len(r["text"]) for r in selected)
        exact = sum(r["exact_match"] for r in selected)
        blank = sum(r["blank_ratio"] for r in selected) / len(selected)
        print(f"{method:22} CER={edits/max(1,chars):.3%}  Exact={exact}/{len(selected)} ({exact/len(selected):.2%})  Blank={blank:.2%}")

    output = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "device": str(device),
        "methods": methods,
        "summary": summary,
        "predictions": results,
        "skipped": skipped,
        "notes": [
            "A_resize64 reproduces the current OCRDataset resize-to-64 behavior.",
            "B_native_centered preserves native crop pixels and vertically pads to 64; crops taller than 64 are skipped for B.",
            "C_resize32_pad64 resizes the full crop to 32px high, then vertically pads to 64.",
            "This is a small controlled diagnostic, not a representative benchmark."
        ],
    }
    json_path = args.output_dir / "preprocessing_ab_results.json"
    csv_path = args.output_dir / "preprocessing_ab_results.csv"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"Skipped B variants: {len(skipped)}")
    print("No training, checkpoint writes, or dataset modifications.")


if __name__ == "__main__":
    main()
