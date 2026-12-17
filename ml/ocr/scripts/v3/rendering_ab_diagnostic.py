from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HEIGHT = 64
TEXTS = ["MEDIKATIONSPLAN", "Ramipril", "20 mg", "0", "2,5 mg", "Pantoprazol"]
SYNTHETIC_SIZES = [18, 34]
MEDICATION_STYLES = {
    "title": 34,
    "section": 24,
    "body": 19,
    "table": 16,
    "small": 15,
    "table_bold": 14,
    "table_compact": 13,
}


def select_font(font_dir: Path, explicit: Path | None) -> Path:
    if explicit:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit
    fonts = sorted([*font_dir.glob("*.ttf"), *font_dir.glob("*.otf")])
    if not fonts:
        raise FileNotFoundError(f"Keine TTF/OTF-Fonts in {font_dir}")
    return fonts[0]


def render_synthetic(text: str, font_path: Path, size: int) -> Image.Image:
    font = ImageFont.truetype(str(font_path), size)
    probe = Image.new("L", (1, 1), 255)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    image = Image.new("L", (w + 24, HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    x = 12 - bbox[0]
    y = (HEIGHT - h) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=0)
    return image


def render_medication_crop(text: str, font_path: Path, size: int) -> Image.Image:
    # Mirrors MedicationRenderer: RGB page, white background, RGB(25,25,25) text.
    page = Image.new("RGB", (1240, 1754), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(str(font_path), size)
    x, y = 85, 300
    bbox = draw.textbbox((x, y), text, font=font)
    draw.text((x, y), text, font=font, fill=(25, 25, 25))
    # Mirrors export_line_crops.py padding.
    crop = page.crop((
        max(0, bbox[0] - 5), max(0, bbox[1] - 4),
        min(page.width, bbox[2] + 5), min(page.height, bbox[3] + 4),
    ))
    return crop.convert("L")


def resize_for_model(image: Image.Image) -> Image.Image:
    width, height = image.size
    target_width = max(1, round(width * HEIGHT / height))
    return image.convert("L").resize((target_width, HEIGHT), Image.Resampling.LANCZOS)


def stats(image: Image.Image) -> dict:
    pixels = list(image.convert("L").getdata())
    return {
        "width": image.width,
        "height": image.height,
        "ink_ratio_lt_200": round(sum(p < 200 for p in pixels) / len(pixels), 6),
        "mean_intensity": round(sum(pixels) / len(pixels), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A/B-Vergleich der synthetischen OCR-Zeilen und Medikamenten-Renderer-Crops."
    )
    parser.add_argument("--fonts-dir", type=Path, default=Path("ml/ocr/dataset/fonts"))
    parser.add_argument("--font", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/ocr/results/rendering_ab"))
    args = parser.parse_args()

    font_path = select_font(args.fonts_dir, args.font)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    contact_rows = []

    for text_idx, text in enumerate(TEXTS, 1):
        variants = []
        for size in SYNTHETIC_SIZES:
            variants.append((f"synthetic_{size}px", render_synthetic(text, font_path, size), size))
        for style, size in MEDICATION_STYLES.items():
            variants.append((f"medication_{style}_{size}px",
                             render_medication_crop(text, font_path, size), size))

        for variant, native, size in variants:
            model_input = resize_for_model(native)
            stem = f"text_{text_idx:02d}_{variant}"
            native_path = image_dir / f"{stem}_native.png"
            input_path = image_dir / f"{stem}_input64.png"
            native.save(native_path)
            model_input.save(input_path)
            native_stats, input_stats = stats(native), stats(model_input)
            rows.append({
                "text": text,
                "variant": variant,
                "font_size": size,
                "native_width": native_stats["width"],
                "native_height": native_stats["height"],
                "native_ink_ratio": native_stats["ink_ratio_lt_200"],
                "native_mean_intensity": native_stats["mean_intensity"],
                "input_width": input_stats["width"],
                "input_height": input_stats["height"],
                "input_ink_ratio": input_stats["ink_ratio_lt_200"],
                "input_mean_intensity": input_stats["mean_intensity"],
                "native_image": str(native_path),
                "model_input_image": str(input_path),
            })
            contact_rows.append((text, variant, native, model_input))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "rendering_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (args.output_dir / "rendering_comparison.json").write_text(
        json.dumps({"font": str(font_path), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Compact contact sheet: one row per test string; columns are rendering variants.
    variants_per_text = len(SYNTHETIC_SIZES) + len(MEDICATION_STYLES)
    cell_w, cell_h = 210, 125
    sheet = Image.new("RGB", (variants_per_text * cell_w, len(TEXTS) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_small = ImageFont.load_default()
    for i, text in enumerate(TEXTS):
        row_items = contact_rows[i * variants_per_text:(i + 1) * variants_per_text]
        for j, (label, variant, native, model_input) in enumerate(row_items):
            x, y = j * cell_w, i * cell_h
            draw.text((x + 4, y + 3), f"{label} | {variant}", fill="black", font=font_small)
            native.thumbnail((cell_w - 12, 38))
            model_input.thumbnail((cell_w - 12, 64))
            sheet.paste(native.convert("RGB"), (x + 4, y + 20))
            sheet.paste(model_input.convert("RGB"), (x + 4, y + 59))
    sheet_path = args.output_dir / "rendering_contact_sheet.png"
    sheet.save(sheet_path)

    print("=" * 68)
    print("NURSERY OCR - RENDERING A/B DIAGNOSTIC")
    print("=" * 68)
    print(f"Font: {font_path}")
    print(f"Variants: {len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {args.output_dir / 'rendering_comparison.json'}")
    print(f"Contact sheet: {sheet_path}")
    print("No model training, checkpoint writes, or dataset modifications.")
    print("This stage compares renderer outputs; checkpoint inference is a separate next stage.")


if __name__ == "__main__":
    main()
