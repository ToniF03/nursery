from __future__ import annotations

import argparse
import base64
import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from ml.ocr.config.charset import (
    BLANK_ID,
    CHARACTERS,
    ID_TO_CHAR,
    NUM_CLASSES,
    normalize_ocr_text,
)
from ml.ocr.data_loader import GUARD_PADDING_PIXELS
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]
REAL_WORLD_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "real_world"
DEFAULT_LABELS = (
    REAL_WORLD_DIR / "annotations" / "medication_v2_lines" / "test.jsonl"
)
DEFAULT_IMAGES = REAL_WORLD_DIR / "images" / "medication_v2" / "line_crops"
DEFAULT_CHECKPOINT = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_3"
    / "final_training" / "best_model.pt"
)
DEFAULT_OUTPUT = (
    ROOT_DIR / "ml" / "ocr" / "results" / "v3_3_3"
    / "real_world_diagnostics"
)

IMAGE_HEIGHT = 64
BATCH_SIZE = 16


# ---------------------------------------------------------------------------
# Dataset: same grayscale -> aspect-preserving LANCZOS resize -> [0, 1]
# preprocessing as OCRDataset, while retaining metadata and original image.
# ---------------------------------------------------------------------------

class MedicationDiagnosticDataset(Dataset):
    def __init__(self, labels_path: Path, images_dir: Path):
        self.labels_path = labels_path
        self.images_dir = images_dir
        if not labels_path.is_file():
            raise FileNotFoundError(labels_path)

        self.samples: list[dict[str, Any]] = []
        with labels_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise TypeError(f"Expected JSON object at line {line_no}")
                if not isinstance(sample.get("image"), str):
                    raise KeyError(f"Missing string 'image' at line {line_no}")
                if not isinstance(sample.get("text"), str):
                    raise KeyError(f"Missing string 'text' at line {line_no}")
                image_path = images_dir / sample["image"]
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                self.samples.append(sample)

        document_ids = sorted({
            str(s.get("document_id", "unknown") or "unknown")
            for s in self.samples
        })
        self.document_labels = {
            doc_id: f"document_{i:02d}"
            for i, doc_id in enumerate(document_ids, start=1)
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record = self.samples[index]
        image_path = self.images_dir / record["image"]
        with Image.open(image_path) as source:
            original = source.convert("L")

        original_size = original.size
        original_width, original_height = original.size
        if original_width <= 0 or original_height <= 0:
            raise ValueError(f"Invalid image dimensions: {image_path}")

        scale = IMAGE_HEIGHT / original_height
        resized_width = max(1, round(original_width * scale))
        model_image = original.resize(
            (resized_width, IMAGE_HEIGHT),
            Image.Resampling.LANCZOS,
        )

        pixels = np.asarray(model_image, dtype=np.float32).copy() / 255.0
        image_tensor = torch.from_numpy(pixels).unsqueeze(0)

        raw_text = record["text"]
        normalized_text = normalize_ocr_text(raw_text)
        if not normalized_text:
            raise ValueError(f"Empty normalized label: {record['image']}")

        document_id = str(record.get("document_id", "unknown") or "unknown")
        return {
            "image": image_tensor,
            "width": resized_width,
            "reference": normalized_text,
            "raw_reference": raw_text,
            "image_path": str(image_path),
            "image_name": str(record["image"]),
            "original_image": original,
            "model_image": model_image,
            "original_size": original_size,
            "role": str(record.get("role", "unknown") or "unknown"),
            "block_type": str(record.get("block_type", "unknown") or "unknown"),
            "layout": str(record.get("layout", "unknown") or "unknown"),
            "document": self.document_labels[document_id],
        }


def collate_diagnostic(samples):
    max_width = max(s["width"] for s in samples) + GUARD_PADDING_PIXELS
    images = torch.ones(
        (len(samples), 1, IMAGE_HEIGHT, max_width),
        dtype=torch.float32,
    )
    widths = []
    for i, sample in enumerate(samples):
        width = sample["width"]
        images[i, :, :, :width] = sample["image"]
        widths.append(width)
    return {
        "images": images,
        "widths": torch.tensor(widths, dtype=torch.long),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# OCR decoding / metrics
# ---------------------------------------------------------------------------

def greedy_decode(log_probs: torch.Tensor, input_lengths: torch.Tensor):
    token_ids = log_probs.argmax(dim=2)
    decoded = []
    for batch_index in range(token_ids.size(1)):
        length = int(input_lengths[batch_index].item())
        previous = None
        chars = []
        for token in token_ids[:length, batch_index].tolist():
            if token != previous and token != BLANK_ID:
                if token not in ID_TO_CHAR:
                    raise ValueError(f"Unknown output token: {token}")
                chars.append(ID_TO_CHAR[token])
            previous = token
        decoded.append(normalize_ocr_text("".join(chars)))
    return decoded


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


def levenshtein_tokens(a: list[str], b: list[str]) -> int:
    """Levenshtein distance over tokens (used for word-level error counts)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, token_a in enumerate(a, 1):
        current = [i]
        for j, token_b in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (token_a != token_b),
            ))
        previous = current
    return previous[-1]


def cer(reference: str, prediction: str) -> float:
    if not reference:
        return 0.0 if not prediction else float("inf")
    return levenshtein(reference, prediction) / len(reference)


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint is missing model_state_dict")

    checkpoint_chars = checkpoint.get("characters")
    if checkpoint_chars is not None and list(checkpoint_chars) != CHARACTERS:
        raise ValueError(
            "Checkpoint character order differs from current CHARACTERS. "
            "Aborting to avoid evaluating with a mismatched vocabulary."
        )
    checkpoint_classes = checkpoint.get("num_classes")
    if checkpoint_classes is not None and int(checkpoint_classes) != NUM_CLASSES:
        raise ValueError(
            f"Checkpoint has {checkpoint_classes} classes, current charset "
            f"has {NUM_CLASSES}."
        )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------------------
# Privacy-safe HTML report
# ---------------------------------------------------------------------------

def image_data_uri(image: Image.Image, max_width: int, max_height: int) -> str:
    preview = image.copy()
    preview.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    # White canvas makes grayscale crops and their borders easier to inspect.
    canvas = Image.new("RGB", preview.size, "white")
    canvas.paste(preview.convert("RGB"))
    import io
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def safe_text(value: str) -> str:
    return html.escape(value, quote=True)


def build_html(rows, summary, output_path: Path, include_text: bool):
    cards = []
    for row in rows:
        original_uri = image_data_uri(row["original_image"], 1100, 420)
        resized_uri = image_data_uri(row["model_image"], 1100, 260)
        cer_pct = "n/a" if math.isinf(row["cer"]) else f'{row["cer"]:.2%}'
        text_panel = ""
        if include_text:
            text_panel = f"""
            <div class="texts">
              <div><b>Ground truth</b><pre>{safe_text(row['reference'])}</pre></div>
              <div><b>Prediction</b><pre>{safe_text(row['prediction'])}</pre></div>
            </div>"""
        status = "exact" if row["exact_match"] else "error"
        cards.append(f"""
        <article class="sample {status}">
          <header>
            <div>
              <strong>{safe_text(row['sample_id'])}</strong>
              <span class="pill">{safe_text(row['document'])}</span>
              <span class="pill">{safe_text(row['role'])}</span>
              <span class="pill">{safe_text(row['layout'])}</span>
            </div>
            <div class="metrics">
              CER: <b>{cer_pct}</b> · Edit distance: {row['edit_distance']}
              · Exact: {'yes' if row['exact_match'] else 'no'}
            </div>
          </header>
          <div class="image-grid">
            <figure><figcaption>Original line crop · {row['original_size'][0]} × {row['original_size'][1]}</figcaption>
              <img src="{original_uri}" loading="lazy" alt="Original line crop"></figure>
            <figure><figcaption>Model input · {row.get('model_size', row['model_image'].size)[0]} × {row.get('model_size', row['model_image'].size)[1]} px, grayscale, normalized to [0, 1]</figcaption>
              <img src="{resized_uri}" loading="lazy" alt="Resized model input"></figure>
          </div>
          {text_panel}
          <details><summary>Technical metadata</summary>
            <code>{safe_text(row['image_name'])}</code><br>
            Block type: {safe_text(row['block_type'])} ·
            Original size: {row['original_size']} ·
            Model size: {row.get('model_size', row['model_image'].size)} ·
            Input steps: {row['input_length']} ·
            Blank ratio: {row['blank_ratio']:.2%}
          </details>
        </article>""")

    privacy_note = (
        "Text display is enabled. This report may contain sensitive patient "
        "or medication information; keep it local and do not share it."
        if include_text else
        "Ground-truth and predicted text are hidden. Enable --include-text "
        "only in a secure environment with appropriately anonymized data."
    )
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nursery OCR · Medication data diagnostic</title>
<style>
:root {{ color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; }}
body {{ margin:0; background:#f4f6f8; color:#17212b; }}
main {{ max-width:1400px; margin:auto; padding:28px 22px 60px; }}
h1 {{ margin:0 0 8px; font-size:26px; }}
.sub {{ color:#526170; margin:0 0 20px; }}
.summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:20px 0; }}
.kpi {{ background:white; border:1px solid #dce2e8; border-radius:10px; padding:14px; }}
.kpi span {{ display:block; color:#637181; font-size:12px; }}
.kpi b {{ display:block; font-size:23px; margin-top:5px; }}
.notice {{ background:#fff8e6; border:1px solid #ead8a8; border-radius:8px; padding:12px 14px; }}
.toolbar {{ display:flex; flex-wrap:wrap; gap:10px; margin:18px 0; align-items:center; }}
input,select {{ padding:9px 10px; border:1px solid #cbd4dd; border-radius:7px; background:white; }}
.sample {{ background:white; border:1px solid #dce2e8; border-radius:10px; padding:16px; margin:14px 0; }}
.sample.error {{ border-left:5px solid #c45b50; }}
.sample.exact {{ border-left:5px solid #4d9a72; }}
header {{ display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; align-items:center; }}
.pill {{ display:inline-block; background:#eef2f5; color:#465361; border-radius:20px; padding:3px 8px; font-size:12px; margin-left:5px; }}
.metrics {{ color:#536170; font-size:13px; }}
.image-grid {{ display:grid; grid-template-columns:1fr; gap:14px; margin-top:14px; }}
figure {{ margin:0; background:#fafbfc; border:1px solid #e3e8ed; border-radius:8px; padding:10px; }}
figcaption {{ font-size:12px; color:#637181; margin-bottom:8px; }}
img {{ display:block; width:100%; height:auto; image-rendering:auto; }}
.texts {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:12px; }}
.texts > div {{ background:#f7f9fa; border:1px solid #e3e8ed; padding:10px; border-radius:8px; min-width:0; }}
pre {{ white-space:pre-wrap; overflow-wrap:anywhere; font-family:ui-monospace,monospace; }}
details {{ margin-top:10px; color:#627080; font-size:12px; }}
@media(min-width:850px) {{ .image-grid {{ grid-template-columns:1fr 1fr; }} }}
@media(max-width:650px) {{ .texts {{ grid-template-columns:1fr; }} }}
</style></head>
<body><main>
<h1>Nursery OCR · Medication document diagnostic</h1>
<p class="sub">Inference-only inspection of held-out medication_v2 line crops. No model or dataset files are modified.</p>
<div class="summary">
<div class="kpi"><span>Samples</span><b>{summary['samples']}</b></div>
<div class="kpi"><span>Documents</span><b>{summary['documents']}</b></div>
<div class="kpi"><span>CER</span><b>{summary['cer']:.2%}</b></div>
<div class="kpi"><span>WER</span><b>{summary['wer']:.2%}</b></div>
<div class="kpi"><span>Exact match</span><b>{summary['exact_match']:.2%}</b></div>
<div class="kpi"><span>Mean blank ratio</span><b>{summary['blank_ratio']:.2%}</b></div>
</div>
<p class="notice"><b>Privacy:</b> {privacy_note}</p>
<div class="toolbar">
<label>Search sample / metadata <input id="search" type="search" placeholder="document_01, table_cell…"></label>
<label>Filter <select id="filter"><option value="all">All samples</option><option value="error">Errors only</option><option value="exact">Exact matches</option></select></label>
<label>Sort <select id="sort"><option value="worst">Worst CER first</option><option value="best">Best CER first</option><option value="document">Document / sample</option></select></label>
<span id="count"></span>
</div>
<section id="samples">{''.join(cards)}</section>
</main>
<script>
const cards=[...document.querySelectorAll('.sample')];
const search=document.getElementById('search'), filter=document.getElementById('filter'), sort=document.getElementById('sort');
function update(){{
 const q=search.value.toLowerCase(), f=filter.value;
 let visible=cards.filter(c=>c.innerText.toLowerCase().includes(q) && (f==='all'||c.classList.contains(f)));
 visible.sort((a,b)=>{{
   const ca=parseFloat((a.querySelector('.metrics')?.innerText.match(/CER:\\s*([\\d.]+)/)||[])[1]||'0');
   const cb=parseFloat((b.querySelector('.metrics')?.innerText.match(/CER:\\s*([\\d.]+)/)||[])[1]||'0');
   if(sort.value==='worst') return cb-ca;
   if(sort.value==='best') return ca-cb;
   return a.innerText.localeCompare(b.innerText);
 }});
 const parent=document.getElementById('samples');
 visible.forEach(c=>parent.appendChild(c));
 cards.filter(c=>!visible.includes(c)).forEach(c=>c.hidden=true);
 visible.forEach(c=>c.hidden=false);
 document.getElementById('count').textContent=visible.length+' / '+cards.length+' samples';
}}
[search,filter,sort].forEach(el=>el.addEventListener('input',update)); update();
</script></body></html>"""
    output_path.write_text(html_doc, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Create a visual, privacy-conscious OCR diagnostic report."
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Show ground truth and predictions in HTML (may expose PHI).",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("NURSERY OCR - MEDICATION VISUAL DIAGNOSTIC")
    print("Device:", device)
    print("Labels:", args.labels)
    print("Images:", args.images)
    print("Checkpoint:", args.checkpoint)
    print("Privacy mode:", "TEXT INCLUDED" if args.include_text else "TEXT HIDDEN")

    dataset = MedicationDiagnosticDataset(args.labels, args.images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_diagnostic,
    )
    model, checkpoint = load_model(args.checkpoint, device)
    print("Samples:", len(dataset), "| Documents:", len(dataset.document_labels))
    print("Checkpoint step:", checkpoint.get("step", "unknown"))

    rows = []
    total_edits = total_chars = total_exact = total_blank = total_steps = 0
    total_word_edits = total_words = 0

    with torch.inference_mode():
        for batch_no, batch in enumerate(loader, start=1):
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)
            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = greedy_decode(log_probs, input_lengths)
            argmax = log_probs.argmax(dim=2)

            for i, sample in enumerate(batch["samples"]):
                reference = sample["reference"]
                prediction = predictions[i]
                distance = levenshtein(reference, prediction)
                sample_cer = distance / len(reference) if reference else 0.0
                valid_length = int(input_lengths[i].item())
                blank_steps = int(
                    (argmax[:valid_length, i] == BLANK_ID).sum().item()
                )
                word_distance = levenshtein_tokens(
                    reference.split(), prediction.split()
                )

                total_edits += distance
                total_chars += len(reference)
                total_exact += int(reference == prediction)
                total_blank += blank_steps
                total_steps += valid_length
                total_word_edits += word_distance
                total_words += len(reference.split())

                sample_id = f"sample_{len(rows)+1:04d}"
                rows.append({
                    **sample,
                    "sample_id": sample_id,
                    "prediction": prediction,
                    "exact_match": reference == prediction,
                    "edit_distance": distance,
                    "cer": sample_cer,
                    # Keep dimensions of the exact resized image shown in the report.
                    "model_size": sample["model_image"].size,
                    "input_length": valid_length,
                    "blank_ratio": blank_steps / valid_length if valid_length else 0.0,
                    "word_errors": word_distance,
                })

            if batch_no % 5 == 0 or batch_no == len(loader):
                print(f"Processed {min(batch_no * args.batch_size, len(dataset))}/{len(dataset)}")

    rows.sort(key=lambda r: (r["cer"], r["edit_distance"]), reverse=True)
    summary = {
        "samples": len(rows),
        "documents": len(dataset.document_labels),
        "cer": total_edits / total_chars if total_chars else 0.0,
        "wer": total_word_edits / total_words if total_words else 0.0,
        "exact_match": total_exact / len(rows) if rows else 0.0,
        "blank_ratio": total_blank / total_steps if total_steps else 0.0,
        "checkpoint_step": checkpoint.get("step", "unknown"),
        "labels": str(args.labels),
        "images": str(args.images),
        "checkpoint": str(args.checkpoint),
        "text_included": args.include_text,
        "note": (
            "Line-level samples are clustered within documents. "
            "The number of documents, not just lines, matters for generalization."
        ),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "diagnostic_report.html"
    build_html(rows, summary, report_path, args.include_text)

    # JSON is text-free by default, including no patient names or OCR strings.
    json_rows = []
    for row in rows:
        json_rows.append({
            "sample_id": row["sample_id"],
            "image": row["image_name"],
            "document": row["document"],
            "role": row["role"],
            "block_type": row["block_type"],
            "layout": row["layout"],
            "original_size": row["original_size"],
            "model_size": row.get("model_size", row["model_image"].size),
            "input_length": row["input_length"],
            "cer": row["cer"],
            "edit_distance": row["edit_distance"],
            "exact_match": row["exact_match"],
            "blank_ratio": row["blank_ratio"],
        })
    (args.output / "diagnostic_summary.json").write_text(
        json.dumps({"summary": summary, "samples": json_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 64)
    print("VISUAL DIAGNOSTIC COMPLETE")
    print("=" * 64)
    print(f"Samples:       {summary['samples']}")
    print(f"Documents:     {summary['documents']}")
    print(f"CER:           {summary['cer']:.4%}")
    print(f"WER:           {summary['wer']:.4%}")
    print(f"Exact match:   {summary['exact_match']:.4%}")
    print(f"Blank ratio:   {summary['blank_ratio']:.2%}")
    print("HTML report:  ", report_path)
    print("JSON summary: ", args.output / "diagnostic_summary.json")
    print("\nNo training was performed. No checkpoint or dataset files were changed.")


if __name__ == "__main__":
    main()
