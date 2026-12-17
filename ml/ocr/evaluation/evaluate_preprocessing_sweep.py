from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from ml.ocr.config.charset import (
    BLANK_ID, CHARACTERS, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text,
)
from ml.ocr.data_loader import GUARD_PADDING_PIXELS
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


ROOT_DIR = Path(__file__).resolve().parents[3]
REAL_WORLD_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"
DEFAULT_LABELS = REAL_WORLD_DIR / "annotations" / "medication_v2_lines" / "test.jsonl"
DEFAULT_IMAGES = REAL_WORLD_DIR / "images" / "medication_v2" / "line_crops"
DEFAULT_CHECKPOINT = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_3"
    / "final_training" / "best_model.pt"
)
DEFAULT_OUTPUT = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_3"
    / "preprocessing_sweep"
)

CANVAS_HEIGHT = 64
TARGET_HEIGHTS = (64, 48, 40, 32, 24)
BATCH_SIZE = 16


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


def token_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def load_records(labels: Path, images: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not labels.is_file():
        raise FileNotFoundError(labels)
    records = []
    with labels.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("image"), str):
                raise ValueError(f"Invalid record at {labels}:{line_no}")
            if not isinstance(row.get("text"), str):
                raise ValueError(f"Missing text at {labels}:{line_no}")
            image_path = images / row["image"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            normalized = normalize_ocr_text(row["text"])
            if not normalized:
                raise ValueError(f"Empty normalized label at {labels}:{line_no}")
            records.append({
                "image_path": image_path,
                "image_name": row["image"],
                "reference": normalized,
                "role": str(row.get("role", "unknown") or "unknown"),
                "block_type": str(row.get("block_type", "unknown") or "unknown"),
                "layout": str(row.get("layout", "unknown") or "unknown"),
                "document_id": str(row.get("document_id", "unknown") or "unknown"),
            })

    document_ids = sorted({r["document_id"] for r in records})
    document_map = {doc: f"document_{i:02d}" for i, doc in enumerate(document_ids, 1)}
    for r in records:
        r["document"] = document_map[r["document_id"]]
    return records, document_map


def make_variant(original: Image.Image, target_height: int) -> tuple[torch.Tensor, int, Image.Image]:
    """Scale glyphs to target_height, then vertically center on a 64px white canvas."""
    width, height = original.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {original.size}")
    scale = target_height / height
    new_width = max(1, round(width * scale))
    resized = original.resize((new_width, target_height), Image.Resampling.LANCZOS)

    if target_height == CANVAS_HEIGHT:
        canvas = resized
    else:
        canvas = Image.new("L", (new_width, CANVAS_HEIGHT), color=255)
        top = (CANVAS_HEIGHT - target_height) // 2
        canvas.paste(resized, (0, top))

    pixels = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(pixels).unsqueeze(0), new_width, canvas


def collate_variant(batch: list[dict[str, Any]], target_height: int) -> dict[str, Any]:
    max_width = max(item["width"] for item in batch) + GUARD_PADDING_PIXELS
    images = torch.ones((len(batch), 1, CANVAS_HEIGHT, max_width), dtype=torch.float32)
    widths = []
    for i, item in enumerate(batch):
        images[i, :, :, :item["width"]] = item["tensor"]
        widths.append(item["width"])
    return {
        "images": images,
        "widths": torch.tensor(widths, dtype=torch.long),
        "items": batch,
    }


def greedy_decode(log_probs: torch.Tensor, input_lengths: torch.Tensor) -> list[str]:
    ids = log_probs.argmax(dim=2)
    output = []
    for batch_index in range(ids.size(1)):
        previous = None
        chars = []
        for token in ids[:int(input_lengths[batch_index].item()), batch_index].tolist():
            if token != previous and token != BLANK_ID:
                if token not in ID_TO_CHAR:
                    raise ValueError(f"Unknown output token: {token}")
                chars.append(ID_TO_CHAR[token])
            previous = token
        output.append(normalize_ocr_text("".join(chars)))
    return output


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint is missing model_state_dict")
    saved_chars = checkpoint.get("characters")
    if saved_chars is not None and list(saved_chars) != CHARACTERS:
        raise ValueError("Checkpoint character order differs from current charset.")
    saved_classes = checkpoint.get("num_classes")
    if saved_classes is not None and int(saved_classes) != NUM_CLASSES:
        raise ValueError(f"Checkpoint classes={saved_classes}, current classes={NUM_CLASSES}")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    char_errors = sum(r["edit_distance"] for r in rows)
    ref_chars = sum(len(r["reference"]) for r in rows)
    word_errors = sum(r["word_errors"] for r in rows)
    ref_words = sum(len(r["reference"].split()) for r in rows)
    exact = sum(r["exact_match"] for r in rows)
    blank_steps = sum(r["blank_steps"] for r in rows)
    total_steps = sum(r["input_length"] for r in rows)
    return {
        "samples": len(rows),
        "character_errors": char_errors,
        "reference_characters": ref_chars,
        "cer": char_errors / ref_chars if ref_chars else 0.0,
        "word_errors": word_errors,
        "reference_words": ref_words,
        "wer": word_errors / ref_words if ref_words else 0.0,
        "exact_matches": exact,
        "exact_match_rate": exact / len(rows) if rows else 0.0,
        "blank_steps": blank_steps,
        "total_steps": total_steps,
        "blank_ratio": blank_steps / total_steps if total_steps else 0.0,
    }


def grouped_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {name: aggregate(group) for name, group in sorted(groups.items())}


def image_uri(image: Image.Image, max_size=(1100, 250)) -> str:
    preview = image.copy()
    preview.thumbnail(max_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_html(rows_by_variant, summaries, output: Path):
    # Report intentionally contains images and metadata only, never labels or predictions.
    sections = []
    for height in TARGET_HEIGHTS:
        variant = f"H{height}"
        rows = rows_by_variant[variant]
        cards = []
        for row in sorted(rows, key=lambda x: (x["cer"], x["edit_distance"]), reverse=True):
            original_uri = image_uri(row["original_image"])
            input_uri = image_uri(row["model_image"])
            cards.append(f"""
            <article class="sample {'exact' if row['exact_match'] else 'error'}"
                     data-search="{html.escape((row['document']+' '+row['role']+' '+row['layout']+' '+row['image']).lower(), quote=True)}">
              <header><b>{html.escape(row['sample_id'])}</b>
                <span>{html.escape(row['document'])} · {html.escape(row['role'])} · {html.escape(row['layout'])}</span>
                <strong>CER {row['cer']:.2%} · {'Exact' if row['exact_match'] else 'Error'}</strong></header>
              <div class="images">
                <figure><figcaption>Original · {row['original_size'][0]}×{row['original_size'][1]}</figcaption>
                  <img loading="lazy" src="{original_uri}" alt="Original crop"></figure>
                <figure><figcaption>H{height} input · {row['model_size'][0]}×{row['model_size'][1]}</figcaption>
                  <img loading="lazy" src="{input_uri}" alt="Preprocessed input"></figure>
              </div>
              <small>Input steps: {row['input_length']} · Blank ratio: {row['blank_ratio']:.2%} · Edit distance: {row['edit_distance']}</small>
            </article>""")
        metric = summaries[variant]
        sections.append(f"""
        <section class="variant">
          <h2>{variant} <small>text resized to {height}px, canvas 64px</small></h2>
          <div class="kpis">
            <div><label>CER</label><b>{metric['cer']:.3%}</b></div>
            <div><label>WER</label><b>{metric['wer']:.3%}</b></div>
            <div><label>Exact match</label><b>{metric['exact_matches']}/{metric['samples']} ({metric['exact_match_rate']:.1%})</b></div>
            <div><label>Blank ratio</label><b>{metric['blank_ratio']:.1%}</b></div>
          </div>
          <div class="samples">{''.join(cards)}</div>
        </section>""")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>Nursery OCR preprocessing sweep</title>
    <style>
    body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:#f3f5f7;color:#17212b;margin:0}}
    main{{max-width:1450px;margin:auto;padding:24px}}
    h1{{margin-bottom:6px}} .note{{color:#586675}}
    .toolbar{{position:sticky;top:0;background:#f3f5f7;padding:12px 0;z-index:2}}
    input,select{{padding:9px;border:1px solid #cbd4dd;border-radius:7px;background:white}}
    .variant{{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px;margin:22px 0}}
    .variant h2 small{{font-size:14px;color:#637181;font-weight:normal}}
    .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:14px 0}}
    .kpis>div{{border:1px solid #e0e5ea;border-radius:8px;padding:12px}}
    label{{display:block;color:#637181;font-size:12px}} .kpis b{{display:block;font-size:21px;margin-top:5px}}
    .sample{{border:1px solid #e0e5ea;border-left:5px solid #c45b50;border-radius:8px;padding:12px;margin:12px 0}}
    .sample.exact{{border-left-color:#4d9a72}}
    header{{display:flex;gap:12px;justify-content:space-between;flex-wrap:wrap;font-size:13px}}
    header span,small{{color:#637181}}
    .images{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}}
    figure{{margin:0;background:#fafbfc;border:1px solid #e4e9ed;border-radius:7px;padding:8px}}
    figcaption{{font-size:12px;color:#637181;margin-bottom:6px}} img{{width:100%;height:auto;display:block}}
    @media(max-width:700px){{.images{{grid-template-columns:1fr}}}}
    </style></head><body><main>
    <h1>Nursery OCR · Preprocessing sweep</h1>
    <p class="note">Same checkpoint and held-out samples. Images only; labels and predictions are intentionally omitted for privacy.</p>
    <div class="toolbar"><input id="q" type="search" placeholder="Filter document, role, layout…">
    <select id="status"><option value="all">All samples</option><option value="error">Errors only</option><option value="exact">Exact matches</option></select></div>
    {''.join(sections)}
    </main><script>
    const q=document.getElementById('q'),s=document.getElementById('status');
    function filter(){{document.querySelectorAll('.sample').forEach(c=>{{const ok=c.dataset.search.includes(q.value.toLowerCase());const st=s.value==='all'||c.classList.contains(s.value);c.hidden=!(ok&&st);}});}}
    q.addEventListener('input',filter);s.addEventListener('change',filter);
    </script></body></html>"""
    output.write_text(doc, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate vertical OCR preprocessing scales with one fixed checkpoint.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--heights", type=int, nargs="+", default=list(TARGET_HEIGHTS),
                        help="Text heights to test on a 64px canvas; default: 64 48 40 32 24")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if not args.heights or any(h < 8 or h > CANVAS_HEIGHT for h in args.heights):
        parser.error("--heights must contain values between 8 and 64")
    heights = tuple(dict.fromkeys(args.heights))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 68)
    print("NURSERY OCR - PREPROCESSING SWEEP")
    print("=" * 68)
    print("Device:", device)
    print("Labels:", args.labels)
    print("Images:", args.images)
    print("Checkpoint:", args.checkpoint)
    print("Heights:", heights)

    records, document_map = load_records(args.labels, args.images)
    model, checkpoint = load_model(args.checkpoint, device)
    print(f"Samples: {len(records)} | Documents: {len(document_map)}")
    print("Checkpoint step:", checkpoint.get("step", "unknown"))

    all_rows: dict[str, list[dict[str, Any]]] = {}
    summaries = {}
    grouped = {h: {} for h in heights}

    for height in heights:
        variant = f"H{height}"
        print(f"\nEvaluating {variant}...")
        variant_rows = []
        total_edits = total_chars = total_word_errors = total_words = 0
        total_exact = total_blank = total_steps = 0

        for start in range(0, len(records), args.batch_size):
            chunk = records[start:start + args.batch_size]
            batch_items = []
            for index, record in enumerate(chunk, start=start):
                with Image.open(record["image_path"]) as src:
                    original = src.convert("L")
                tensor, width, model_image = make_variant(original, height)
                batch_items.append({
                    **record, "tensor": tensor, "width": width,
                    "original_image": original, "model_image": model_image,
                    "original_size": original.size, "sample_id": f"sample_{index+1:04d}",
                })
            batch = collate_variant(batch_items, height)
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)
            with torch.inference_mode():
                log_probs = model(images, widths)
                input_lengths = model.output_lengths(widths)
                predictions = greedy_decode(log_probs, input_lengths)
                argmax = log_probs.argmax(dim=2)

            for i, item in enumerate(batch_items):
                reference = item["reference"]
                prediction = predictions[i]
                edits = levenshtein(reference, prediction)
                words = token_distance(reference.split(), prediction.split())
                steps = int(input_lengths[i].item())
                blanks = int((argmax[:steps, i] == BLANK_ID).sum().item())
                row = {
                    "sample_id": item["sample_id"],
                    "image": item["image_name"],
                    "document": item["document"],
                    "role": item["role"],
                    "block_type": item["block_type"],
                    "layout": item["layout"],
                    "reference": reference,
                    "prediction": prediction,
                    "edit_distance": edits,
                    "word_errors": words,
                    "exact_match": reference == prediction,
                    "cer": edits / len(reference) if reference else (0.0 if not prediction else float("inf")),
                    "input_length": steps,
                    "blank_steps": blanks,
                    "blank_ratio": blanks / steps if steps else 0.0,
                    "original_size": item["original_size"],
                    "model_size": item["model_image"].size,
                    "original_image": item["original_image"],
                    "model_image": item["model_image"],
                }
                variant_rows.append(row)
                total_edits += edits
                total_chars += len(reference)
                total_word_errors += words
                total_words += len(reference.split())
                total_exact += int(reference == prediction)
                total_blank += blanks
                total_steps += steps

            print(f"  {min(start + len(chunk), len(records))}/{len(records)}")

        all_rows[variant] = variant_rows
        summaries[variant] = {
            "samples": len(variant_rows),
            "character_errors": total_edits,
            "reference_characters": total_chars,
            "cer": total_edits / total_chars if total_chars else 0.0,
            "word_errors": total_word_errors,
            "reference_words": total_words,
            "wer": total_word_errors / total_words if total_words else 0.0,
            "exact_matches": total_exact,
            "exact_match_rate": total_exact / len(variant_rows) if variant_rows else 0.0,
            "blank_steps": total_blank,
            "total_steps": total_steps,
            "blank_ratio": total_blank / total_steps if total_steps else 0.0,
        }
        grouped[height] = {
            "document": grouped_metrics(variant_rows, "document"),
            "role": grouped_metrics(variant_rows, "role"),
            "block_type": grouped_metrics(variant_rows, "block_type"),
            "layout": grouped_metrics(variant_rows, "layout"),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint.get("step", "unknown"),
        "labels": str(args.labels),
        "images": str(args.images),
        "sample_count": len(records),
        "document_count": len(document_map),
        "canvas_height": CANVAS_HEIGHT,
        "tested_text_heights": list(heights),
        "variants": summaries,
        "grouped_metrics": grouped,
        "method": "Aspect-preserving LANCZOS resize to target text height, vertically centered on a white 64px canvas. Original resized width is passed to model.output_lengths; right guard padding is excluded from CTC lengths.",
        "privacy": "JSON/CSV omit reference and prediction text. HTML embeds image crops only.",
        "caveat": "Samples are clustered within documents. Four documents do not constitute 236 independent document-level test cases.",
    }
    (args.output / "preprocessing_sweep.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Long-form sample CSV deliberately excludes OCR text.
    with (args.output / "preprocessing_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["variant", "sample_id", "image", "document", "role", "block_type",
                  "layout", "cer", "edit_distance", "exact_match", "input_length",
                  "blank_ratio", "original_width", "original_height", "model_width", "model_height"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant, rows in all_rows.items():
            for r in rows:
                writer.writerow({
                    "variant": variant, "sample_id": r["sample_id"], "image": r["image"],
                    "document": r["document"], "role": r["role"], "block_type": r["block_type"],
                    "layout": r["layout"], "cer": r["cer"], "edit_distance": r["edit_distance"],
                    "exact_match": r["exact_match"], "input_length": r["input_length"],
                    "blank_ratio": r["blank_ratio"], "original_width": r["original_size"][0],
                    "original_height": r["original_size"][1], "model_width": r["model_size"][0],
                    "model_height": r["model_size"][1],
                })

    # Grouped comparison CSV: one row per variant / grouping / category.
    with (args.output / "document_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["variant", "document", "samples", "cer", "wer", "exact_matches", "exact_match_rate", "blank_ratio"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for height in heights:
            variant = f"H{height}"
            for group, metric in grouped[height]["document"].items():
                writer.writerow({"variant": variant, "document": group, **{
                    k: metric[k] for k in ["samples", "cer", "wer", "exact_matches", "exact_match_rate", "blank_ratio"]
                }})

    with (args.output / "role_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["variant", "role", "samples", "cer", "wer", "exact_matches", "exact_match_rate", "blank_ratio"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for height in heights:
            variant = f"H{height}"
            for group, metric in grouped[height]["role"].items():
                writer.writerow({"variant": variant, "role": group, **{
                    k: metric[k] for k in ["samples", "cer", "wer", "exact_matches", "exact_match_rate", "blank_ratio"]
                }})

    build_html(all_rows, summaries, args.output / "diagnostic_report.html")

    print("\n" + "=" * 68)
    print("OVERALL RESULTS")
    print("=" * 68)
    for height in heights:
        m = summaries[f"H{height}"]
        print(f"H{height:<2} CER={m['cer']:.3%}  WER={m['wer']:.3%}  "
              f"Exact={m['exact_matches']}/{m['samples']} ({m['exact_match_rate']:.2%})  "
              f"Blank={m['blank_ratio']:.2%}")
    print("\nFiles:")
    for name in ["preprocessing_sweep.json", "preprocessing_sweep.csv",
                 "document_comparison.csv", "role_comparison.csv", "diagnostic_report.html"]:
        print(" ", args.output / name)
    print("\nInference only: no training, checkpoint writes, or dataset modifications.")


if __name__ == "__main__":
    main()
