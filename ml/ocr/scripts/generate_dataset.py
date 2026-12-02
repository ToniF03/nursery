import json
import random

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent

FONT_DIR = BASE_DIR / "dataset" / "fonts"
OUTPUT_DIR = BASE_DIR / "dataset" / "generated"
IMAGE_DIR = OUTPUT_DIR / "images"

IMAGE_HEIGHT = 64
IMAGE_PADDING = 8

SAMPLES = 1000

TEXT_SAMPLES = [
    "Hämoglobin: 12,5 g/dl",
    "Leukozyten: 8400 /µl",
    "CRP: 12 mg/l",
    "Temperatur: 38,5 °C",
    "Blutdruck: 120/80 mmHg",
    "Glukose: 5,6 mmol/L",
    "Patient: Max Mustermann",
    "Geburtsdatum: 12.05.1965",
    "Medikament: Metformin 500 mg",
    "Dosierung: 1-0-1",
]


def generate_sample(text: str, font_path: Path, font_size: int, output_path: Path) -> None:
    font = ImageFont.truetype(str(font_path), font_size)
    
    # Determine the dimensions of the text.
    temporary_image = Image.new("L", (1, 1))
    draw = ImageDraw.Draw(temporary_image)
    
    bbox = draw.textbbox((0, 0), text, font=font)

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Create an image with dynamic width.
    width = text_width + 2 * IMAGE_PADDING
    
    image = Image.new("L", (width, IMAGE_HEIGHT), color=255)
    
    draw = ImageDraw.Draw(image)
    
    # Center text vertically.
    x = IMAGE_PADDING - bbox[0]
    y = (IMAGE_HEIGHT - text_height) // 2 - bbox[1]
    
    draw.text((x, y), text, font=font, fill=0)
    
    image.save(output_path)
    

def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    
    fonts = list(FONT_DIR.glob("*.ttf"))
    
    if not fonts:
        raise RuntimeError(f"No TTF fonts found in {FONT_DIR}")
    
    label_path = OUTPUT_DIR / "labels.jsonl"
    
    with label_path.open("w", encoding="utf-8") as labels:
        for index in range(SAMPLES):
            text = random.choice(TEXT_SAMPLES)
            font_path = random.choice(fonts)
            font_size = random.randint(22, 36)
            
            filename = f"{index:06d}.png"
            image_path = IMAGE_DIR / filename
            
            generate_sample(text, font_path, font_size, image_path)
            
            entry = {
                "image": f"images/{filename}",
                "text": text,
                "group_id": f"sample_{index:06d}"
            }
            
            labels.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    print(f"Generated {SAMPLES} samples.")
    print(f"Labels saved to: {label_path}")


if __name__ == "__main__":
    main()