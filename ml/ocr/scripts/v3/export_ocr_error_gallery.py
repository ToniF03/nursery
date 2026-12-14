from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

# Run from repository root:
# python -m ml.ocr.scripts.v3.export_ocr_error_gallery

DATASET_DIR = Path("ml/ocr/dataset/v3_3_2/rendered")
PREDICTIONS_PATH = Path(
    "ml/ocr/results/v3_3_2/error_analysis/seed_456_layer_norm/predictions.jsonl"
)
OUTPUT_PATH = Path(
    "ml/ocr/results/v3_3_2/error_analysis/seed_456_layer_norm/error_gallery.html"
)

TOP_ABSOLUTE_ERRORS = 25
TOP_NURSING_20 = 15
TOP_NARRATIVE_08 = 10
MAX_IMAGE_WIDTH = 1400


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
    return records


def image_data_uri(path: Path) -> str:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if image.width > MAX_IMAGE_WIDTH:
            new_height = round(image.height * MAX_IMAGE_WIDTH / image.width)
            image = image.resize((MAX_IMAGE_WIDTH, new_height), Image.Resampling.LANCZOS)
        from io import BytesIO
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def select_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: dict[int, dict[str, Any]] = {}

    # Absolute character errors avoid letting tiny one-character lines dominate.
    for record in sorted(
        records,
        key=lambda r: (int(r.get("character_errors", 0)), float(r.get("cer", 0))),
        reverse=True,
    )[:TOP_ABSOLUTE_ERRORS]:
        selected[int(record["dataset_index"])] = record

    for template, limit in (
        ("nursing_20", TOP_NURSING_20),
        ("narrative_08", TOP_NARRATIVE_08),
    ):
        subset = [
            r for r in records
            if (r.get("metadata") or {}).get("template_family_id") == template
        ]
        subset.sort(
            key=lambda r: (int(r.get("character_errors", 0)), float(r.get("cer", 0))),
            reverse=True,
        )
        for record in subset[:limit]:
            selected[int(record["dataset_index"])] = record

    return sorted(
        selected.values(),
        key=lambda r: (
            (r.get("metadata") or {}).get("template_family_id") not in {"nursing_20", "narrative_08"},
            -int(r.get("character_errors", 0)),
            -float(r.get("cer", 0)),
        ),
    )


def card(record: dict[str, Any], dataset_dir: Path) -> str:
    image_rel = Path(record["image"])
    image_path = dataset_dir / image_rel
    metadata = record.get("metadata") or {}
    if not image_path.is_file():
        image_html = (
            f'<div class="missing">Image not found: {html.escape(str(image_path))}</div>'
        )
    else:
        uri = image_data_uri(image_path)
        image_html = f'<img src="{uri}" alt="OCR input image">'

    fields = [
        f"Template: {metadata.get('template_family_id', 'n/a')}",
        f"Font: {metadata.get('font', 'n/a')}",
        f"Size: {metadata.get('font_size', 'n/a')}",
        f"Errors: {record.get('character_errors', 0)}",
        f"CER: {float(record.get('cer', 0)):.2%}",
        f"WER: {float(record.get('wer', 0)):.2%}",
    ]
    reference = html.escape(str(record.get("reference", "")))
    prediction = html.escape(str(record.get("prediction", "")))
    return f"""
    <article class="sample">
      <h2>Sample {record.get('dataset_index')} · {html.escape(str(record.get('image', '')))}</h2>
      <div class="meta">{html.escape(" | ".join(fields))}</div>
      <div class="image">{image_html}</div>
      <h3>Reference</h3><pre>{reference}</pre>
      <h3>Prediction</h3><pre class="prediction">{prediction}</pre>
    </article>
    """


def main() -> None:
    records = load_records(PREDICTIONS_PATH)
    selected = select_records(records)
    cards = "\n".join(card(record, DATASET_DIR) for record in selected)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nursery OCR Error Gallery</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px auto; padding: 0 16px;
       max-width: 1100px; color: #202124; background: #f7f8fa; }}
h1 {{ margin-bottom: 4px; }}
.summary {{ color: #555; margin-bottom: 24px; }}
.sample {{ background: white; border: 1px solid #ddd; border-radius: 10px;
           padding: 18px; margin: 18px 0; break-inside: avoid; }}
h2 {{ font-size: 17px; overflow-wrap: anywhere; }}
.meta {{ color: #555; font-size: 13px; margin-bottom: 12px; }}
.image {{ background: #eee; padding: 10px; text-align: center; }}
img {{ max-width: 100%; height: auto; image-rendering: auto; }}
h3 {{ font-size: 14px; margin: 14px 0 5px; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f2f3f5;
       padding: 10px; border-radius: 6px; font: 14px/1.5 ui-monospace, monospace; }}
.prediction {{ border-left: 4px solid #c33; }}
.missing {{ color: #a00; }}
@media print {{ body {{ background: white; }} .sample {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
<h1>Nursery OCR – Error Gallery</h1>
<div class="summary">
{len(selected)} selected samples from {len(records)} validation predictions.
Selection: highest absolute character errors plus the worst samples from nursing_20 and narrative_08.
Images are embedded; this HTML file is self-contained.
</div>
{cards}
</body>
</html>
"""
    OUTPUT_PATH.write_text(document, encoding="utf-8")
    print("NURSERY OCR - ERROR GALLERY")
    print(f"Predictions: {len(records)}")
    print(f"Selected samples: {len(selected)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
