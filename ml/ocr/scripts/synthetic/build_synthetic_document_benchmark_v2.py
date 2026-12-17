#!/usr/bin/env python3
"""
Nursery OCR - Synthetic Real-World Document Benchmark Generator
Creates fully synthetic A4-like document pages, line-level ground truth,
bounding boxes, and a manifest. No real patient data is used.
Dependencies: Pillow, numpy
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance


PAGE_W, PAGE_H = 1275, 1800  # approx. A4 at 150 dpi
MARGIN_X = 92
INK = (35, 40, 46)
MUTED = (95, 105, 115)
RULE = (190, 198, 205)

FIRST_NAMES = ["Mara", "Jonas", "Nina", "Leon", "Mila", "David", "Lena", "Noah",
               "Emilia", "Ben", "Clara", "Elias", "Sofia", "Finn", "Amira"]
LAST_NAMES = ["Berg", "Klein", "Wagner", "Neumann", "Fischer", "Brandt",
              "Sommer", "Keller", "Hoffmann", "Schubert", "Winter", "Becker"]
MEDS = [
    ("Metformin", "500 mg", "1-0-1"), ("Ramipril", "5 mg", "1-0-0"),
    ("Pantoprazol", "40 mg", "1-0-0"), ("Bisoprolol", "2,5 mg", "1-0-0"),
    ("Ibuprofen", "400 mg", "bei Bedarf"), ("Amoxicillin", "1000 mg", "1-1-1"),
    ("Furosemid", "20 mg", "1-0-0"), ("Vitamin D3", "1000 I.E.", "1-0-0"),
    ("Simvastatin", "20 mg", "0-0-1"), ("Novaminsulfon", "500 mg", "bei Bedarf"),
]
LABS = [
    ("Hämoglobin", "13,4", "g/dl", "12,0–16,0"),
    ("Leukozyten", "7,8", "G/l", "4,0–10,0"),
    ("Thrombozyten", "245", "G/l", "150–400"),
    ("Kreatinin", "0,92", "mg/dl", "0,60–1,10"),
    ("Natrium", "140", "mmol/l", "135–145"),
    ("Kalium", "4,2", "mmol/l", "3,5–5,1"),
    ("CRP", "3,8", "mg/l", "< 5,0"),
    ("Glukose", "104", "mg/dl", "70–110"),
]
NARRATIVE = [
    "Patientin wach und zu allen Qualitäten orientiert.",
    "Mobilisation mit Unterstützung durch eine Pflegekraft.",
    "Nahrungsaufnahme vollständig, Flüssigkeitszufuhr ausreichend.",
    "Haut intakt; keine neu aufgetretenen Druckstellen erkennbar.",
    "Patient berichtet über leichte Schmerzen im Bereich des Rückens.",
    "Maßnahmen wurden erläutert und von der Patientin verstanden.",
    "Ruhephase am Nachmittag, anschließend Teilnahme an der Therapie.",
    "Keine akuten Auffälligkeiten während der Beobachtung festgestellt.",
]
NURSING = [
    "Körperpflege teilweise selbstständig durchgeführt.",
    "Transfer vom Bett in den Stuhl mit Unterstützung.",
    "Lagerung gemäß individuellem Maßnahmenplan durchgeführt.",
    "Trinkmenge dokumentiert und Bilanz aktualisiert.",
    "Mobilität unverändert; Sturzprophylaxe beachtet.",
    "Wundumgebung reizlos, Verband trocken und intakt.",
]
SHORT_FIELDS = [
    ("Körpergröße", "168 cm"), ("Körpergewicht", "72,4 kg"),
    ("Temperatur", "36,8 °C"), ("Puls", "76 /min"),
    ("Blutdruck", "128/82 mmHg"), ("SpO₂", "97 %"),
    ("Geburtsdatum", "14.03.1958"), ("Aufnahmedatum", "07.11.2026"),
]


def font_candidates():
    return [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]


def load_font(size: int, bold: bool = False):
    candidates = font_candidates()
    if bold:
        candidates = [
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/calibrib.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ] + candidates
    for p in candidates:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()


def fake_identity(rng):
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def fake_date(rng):
    start = date(2024, 1, 1)
    return (start + timedelta(days=rng.randrange(0, 1000))).strftime("%d.%m.%Y")


def add_line(draw, text, x, y, font, records, doc_id, line_id, section):
    draw.text((x, y), text, fill=INK, font=font)
    bbox = draw.textbbox((x, y), text, font=font)
    records.append({
        "document_id": doc_id,
        "line_id": line_id,
        "text": text,
        "bbox_xyxy": [int(v) for v in bbox],
        "section": section,
    })
    return max(28, bbox[3] - bbox[1]) + 13


def add_label(draw, text, x, y, font, records, doc_id, line_id, section):
    """Draw and annotate every visible text element, including headings."""
    draw.text((x, y), text, fill=INK, font=font)
    bbox = draw.textbbox((x, y), text, font=font)
    records.append({
        "document_id": doc_id,
        "line_id": line_id,
        "text": text,
        "bbox_xyxy": [int(v) for v in bbox],
        "section": section,
        "annotation_kind": "text_block",
    })
    return max(28, bbox[3] - bbox[1]) + 13


def header(draw, title, doc_id, lines, rng, font_body, font_bold):
    draw.rectangle((0, 0, PAGE_W, 112), fill=(242, 245, 247))
    add_label(draw, "NURSERY SYNTHETIC CLINICAL DOCUMENT", MARGIN_X, 32, font_body, lines, doc_id, -2, "page_header")
    add_label(draw, title, MARGIN_X, 145, font_bold, lines, doc_id, -1, "document_title")
    draw.line((MARGIN_X, 205, PAGE_W-MARGIN_X, 205), fill=RULE, width=2)
    y = 230
    ident = fake_identity(rng)
    y += add_line(draw, f"Name: {ident}", MARGIN_X, y, font_body, lines, doc_id, 0, "identity")
    y += add_line(draw, f"Geburtsdatum: {fake_date(rng)}    Dokumentdatum: {fake_date(rng)}",
                  MARGIN_X, y, font_body, lines, doc_id, 1, "identity")
    y += 14
    return y


def draw_table(draw, x, y, widths, headers, rows, font_body, font_bold, records,
               doc_id, section, line_counter):
    row_h = 47
    xx = x
    for w, h in zip(widths, headers):
        draw.rectangle((xx, y, xx+w, y+row_h), fill=(232, 237, 241), outline=RULE, width=1)
        add_label(draw, h, xx+8, y+10, font_bold, records, doc_id, line_counter[0], section + "_table_header")
        line_counter[0] += 1
        xx += w
    y += row_h
    for row in rows:
        xx = x
        for w, value in zip(widths, row):
            draw.rectangle((xx, y, xx+w, y+row_h), outline=RULE, width=1)
            draw.text((xx+8, y+10), str(value), fill=INK, font=font_body)
            bbox = draw.textbbox((xx+8, y+10), str(value), font=font_body)
            records.append({
                "document_id": doc_id, "line_id": line_counter[0],
                "text": str(value), "bbox_xyxy": [int(v) for v in bbox],
                "section": section, "table_cell": True,
            })
            line_counter[0] += 1
            xx += w
        y += row_h
    return y + 22


def create_document(doc_id, doc_type, rng):
    img = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_body = load_font(rng.choice([23, 24, 25, 26]))
    f_small = load_font(19)
    f_bold = load_font(31, True)
    f_sub = load_font(25, True)
    lines = []
    y = header(draw, {
        "laboratory": "Laborbefund",
        "medication": "Medikationsplan",
        "nursing": "Pflegebericht",
        "vitals": "Vitalwertprotokoll",
        "short_fields": "Aufnahmebogen – Stammdaten",
    }[doc_type], doc_id, lines, rng, f_body, f_bold)
    line_no = 2
    counter = [line_no]

    if doc_type == "laboratory":
        y += add_label(draw, "Klinische Chemie und Hämatologie", MARGIN_X, y, f_sub, lines, doc_id, counter[0], "section_heading"); counter[0] += 1
        rows = [list(x) for x in rng.sample(LABS, 7)]
        y = draw_table(draw, MARGIN_X, y, [390, 160, 180, 350],
                       ["Parameter", "Ergebnis", "Einheit", "Referenzbereich"],
                       rows, f_body, f_sub, lines, doc_id, "laboratory", counter)
        y += 15
        for sentence in ["Probenmaterial: Serum / EDTA-Blut",
                         "Befund ärztlich validiert: Ja",
                         "Hinweis: Werte im klinischen Kontext beurteilen."]:
            y += add_line(draw, sentence, MARGIN_X, y, f_body, lines, doc_id,
                          counter[0], "laboratory_note"); counter[0] += 1

    elif doc_type == "medication":
        y += add_label(draw, "Aktueller Medikationsstatus", MARGIN_X, y, f_sub, lines, doc_id, counter[0], "section_heading"); counter[0] += 1
        meds = rng.sample(MEDS, 7)
        rows = [[a, b, c, rng.choice(["oral", "p.o.", "Tablette"])] for a,b,c in meds]
        y = draw_table(draw, MARGIN_X, y, [390, 180, 230, 280],
                       ["Arzneimittel", "Stärke", "Schema", "Applikation"],
                       rows, f_body, f_sub, lines, doc_id, "medication", counter)
        y += add_line(draw, "Bedarfsmedikation nur nach dokumentierter Indikation.",
                      MARGIN_X, y, f_body, lines, doc_id, counter[0], "medication_note")
        counter[0] += 1

    elif doc_type == "nursing":
        for title, pool in [("Pflegeverlauf", NURSING), ("Beobachtung", NARRATIVE)]:
            y += add_label(draw, title, MARGIN_X, y, f_sub, lines, doc_id, counter[0], "section_heading"); counter[0] += 1
            for sentence in rng.sample(pool, 4):
                y += add_line(draw, "• " + sentence, MARGIN_X, y, f_body, lines,
                              doc_id, counter[0], "nursing"); counter[0] += 1
            y += 18
        y += add_line(draw, f"Dokumentiert um: {rng.choice(['07:15', '10:30', '14:45', '19:20'])} Uhr",
                      MARGIN_X, y, f_body, lines, doc_id, counter[0], "timestamp")
        counter[0] += 1

    elif doc_type == "vitals":
        y += add_label(draw, "Verlaufsdokumentation", MARGIN_X, y, f_sub, lines, doc_id, counter[0], "section_heading"); counter[0] += 1
        rows = []
        for _ in range(6):
            rows.append([
                fake_date(rng),
                rng.choice(["07:00", "09:30", "13:00", "17:45"]),
                f"{rng.randint(112, 148)}/{rng.randint(68, 94)}",
                str(rng.randint(58, 102)),
                f"{rng.choice(['36,4','36,7','36,8','37,1','37,4'])} °C",
                f"{rng.randint(94, 99)} %",
            ])
        y = draw_table(draw, MARGIN_X, y, [210, 135, 205, 130, 210, 190],
                       ["Datum", "Uhrzeit", "RR mmHg", "Puls/min", "Temp.", "SpO₂"],
                       rows, f_body, f_sub, lines, doc_id, "vitals", counter)

    else:  # short fields
        y += add_label(draw, "Aufnahme und Basisdaten", MARGIN_X, y, f_sub, lines, doc_id, counter[0], "section_heading"); counter[0] += 1
        fields = rng.sample(SHORT_FIELDS, 8)
        for label, value in fields:
            value = value if label != "Geburtsdatum" else fake_date(rng)
            y += add_line(draw, f"{label}:  {value}", MARGIN_X, y, f_body, lines,
                          doc_id, counter[0], "short_fields")
            counter[0] += 1

    # Footer
    draw.line((MARGIN_X, PAGE_H-115, PAGE_W-MARGIN_X, PAGE_H-115), fill=RULE, width=2)
    add_label(draw, "SYNTHETISCHES BEISPIELDOKUMENT – KEINE ECHTEN PATIENTENDATEN",
              MARGIN_X, PAGE_H-88, f_small, lines, doc_id, counter[0], "synthetic_footer")
    counter[0] += 1
    return img, lines


def transform_bbox_rotation(bbox, angle_deg, width, height):
    """Forward-transform an axis-aligned bbox with the same PIL rotation."""
    x1, y1, x2, y2 = bbox
    cx, cy = width / 2.0, height / 2.0
    # PIL positive angle is counter-clockwise; image coordinates have +y downward.
    theta = math.radians(angle_deg)
    c, sn = math.cos(theta), math.sin(theta)
    pts = []
    for x, y in ((x1,y1),(x2,y1),(x2,y2),(x1,y2)):
        dx, dy = x-cx, y-cy
        pts.append((cx + c*dx + sn*dy, cy - sn*dx + c*dy))
    xs, ys = zip(*pts)
    return [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))]


def degrade(img: Image.Image, profile: str, rng: random.Random, records):
    """Apply image-only degradations and transform annotations for geometry."""
    width, height = img.size
    if profile == "clean":
        return img, records, {"rotation_deg": 0.0, "jpeg_quality": None}

    angle = 0.0
    if profile == "light":
        angle = rng.uniform(-0.5, 0.5)
    elif profile == "moderate":
        angle = rng.uniform(-1.5, 1.5)
    else:
        angle = rng.uniform(-2.5, 2.5)

    if angle:
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC,
                         expand=False, fillcolor=(245, 245, 245))
        for item in records:
            item["bbox_xyxy"] = transform_bbox_rotation(item["bbox_xyxy"], angle, width, height)

    # Contrast and blur
    if profile == "light":
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.08))
    elif profile == "moderate":
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.72, 0.95))
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 0.65)))
    else:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.62, 0.88))
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 0.9)))

    # Uneven illumination and soft scanner shadow; geometry remains unchanged.
    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    if profile in ("moderate", "strong"):
        strength = rng.uniform(0.08, 0.18) if profile == "moderate" else rng.uniform(0.15, 0.28)
        center_x = rng.uniform(0.15, 0.85) * width
        center_y = rng.uniform(0.15, 0.85) * height
        radius = np.sqrt(((xx-center_x)/(width*0.9))**2 + ((yy-center_y)/(height*0.9))**2)
        illumination = 1.0 - strength * np.clip(radius, 0, 1)
        arr *= illumination[..., None]
    if profile == "strong":
        edge = np.minimum.reduce([xx, width-1-xx, yy, height-1-yy]).astype(np.float32)
        shadow = 1.0 - 0.20 * np.exp(-edge / max(20.0, width*0.035))
        arr *= shadow[..., None]

    sigma = 0.8 if profile == "moderate" else 1.5 if profile == "strong" else 0.25
    if profile != "light":
        noise = np.random.default_rng(rng.randrange(2**32)).normal(0, sigma, arr.shape[:2] + (1,))
        arr += noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    jpeg_quality = None
    if profile == "strong" and rng.random() < 0.65:
        import io
        jpeg_quality = rng.randint(55, 78)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=jpeg_quality)
        buffer.seek(0)
        img = Image.open(buffer).convert("RGB")
    return img, records, {"rotation_deg": round(angle, 4), "jpeg_quality": jpeg_quality}


def main():
    parser = argparse.ArgumentParser(description="Generate Nursery synthetic full-document benchmark V2")
    parser.add_argument("--output", type=Path, default=Path("ml/ocr/dataset/real_world_synthetic_v2"))
    parser.add_argument("--documents-per-type", type=int, default=30)
    parser.add_argument("--seed", type=int, default=481517)
    parser.add_argument("--width", type=int, default=PAGE_W)
    parser.add_argument("--height", type=int, default=PAGE_H)
    args = parser.parse_args()
    if args.documents_per_type < 5:
        raise ValueError("Use at least 5 documents per type to create meaningful stratified splits")

    rng = random.Random(args.seed)
    out = args.output.resolve()
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    types = ["laboratory", "medication", "nursing", "vitals", "short_fields"]
    profiles = ["clean", "light", "moderate", "strong"]
    profile_weights = [0.20, 0.32, 0.30, 0.18]
    all_docs, all_lines = [], []
    counts = Counter()

    for doc_type in types:
        doc_indices = list(range(1, args.documents_per_type + 1))
        rng.shuffle(doc_indices)
        n = len(doc_indices)
        n_train = int(n * 0.70)
        n_val = max(1, int(n * 0.15))
        split_by_index = {}
        for idx in doc_indices[:n_train]: split_by_index[idx] = "train"
        for idx in doc_indices[n_train:n_train+n_val]: split_by_index[idx] = "validation"
        for idx in doc_indices[n_train+n_val:]: split_by_index[idx] = "test"

        for i in range(1, args.documents_per_type + 1):
            doc_id = f"{doc_type}_{i:04d}"
            base, line_records = create_document(doc_id, doc_type, rng)
            if (args.width, args.height) != base.size:
                base = base.resize((args.width, args.height), Image.Resampling.LANCZOS)
                sx, sy = args.width / PAGE_W, args.height / PAGE_H
                for item in line_records:
                    x1, y1, x2, y2 = item["bbox_xyxy"]
                    item["bbox_xyxy"] = [round(x1*sx), round(y1*sy), round(x2*sx), round(y2*sy)]
            profile = rng.choices(profiles, weights=profile_weights, k=1)[0]
            rendered, line_records, transform = degrade(base, profile, rng, line_records)
            split = split_by_index[i]
            filename = f"{doc_id}_{profile}.png"
            rendered.save(image_dir / filename, format="PNG", optimize=False, compress_level=1)
            record = {
                "document_id": doc_id,
                "image": f"images/{filename}",
                "document_type": doc_type,
                "degradation_profile": profile,
                "split": split,
                "width": args.width,
                "height": args.height,
                "line_count": len(line_records),
                "transform": transform,
                "annotations_coordinate_space": "rendered_image_pixels",
                "lines": line_records,
            }
            all_docs.append(record)
            all_lines.extend(line_records)
            counts[(doc_type, profile)] += 1

    # Keep one canonical document manifest and per-split indexes for evaluators.
    (out / "documents.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in all_docs), encoding="utf-8")
    (out / "ground_truth_lines.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in all_lines), encoding="utf-8")
    for split in ("train", "validation", "test"):
        docs = [d for d in all_docs if d["split"] == split]
        lines = [line for d in docs for line in d["lines"]]
        (out / f"documents_{split}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in docs), encoding="utf-8")
        (out / f"ground_truth_lines_{split}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in lines), encoding="utf-8")

    manifest = {
        "dataset": "Nursery Synthetic Document Benchmark V2",
        "version": "2.0.0",
        "synthetic_only": True,
        "seed": args.seed,
        "documents": len(all_docs),
        "line_annotations": len(all_lines),
        "document_types": types,
        "degradation_profiles": profiles,
        "profile_weights": dict(zip(profiles, profile_weights)),
        "image_size": [args.width, args.height],
        "split_policy": "Document-level stratified split within each document type; no document appears in more than one split.",
        "split_counts": {s: sum(d["split"] == s for d in all_docs) for s in ("train", "validation", "test")},
        "annotation_policy": "Every rendered text element is annotated, including page header, title, section headings, table headers, table cells, body text and synthetic footer. Boxes are transformed into rendered-image coordinates after rotation.",
        "geometry": "Rotation is applied to image and all four bbox corners; resulting boxes are enclosing axis-aligned rectangles in rendered-image coordinates.",
        "degradations": ["rotation", "contrast variation", "Gaussian blur", "uneven illumination", "edge shadow", "sensor-like noise", "JPEG compression on a subset of strong pages"],
        "limitations": ["Synthetic layouts and fonts do not fully represent real clinical documents.", "Bounding boxes are axis-aligned enclosing boxes, not polygon masks.", "No handwriting, folds, occlusion, or perspective warp in this version.", "The footer explicitly marks every page as synthetic."],
        "counts_by_type_and_profile": {f"{k[0]}|{k[1]}": v for k,v in sorted(counts.items())},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("="*72)
    print("NURSERY SYNTHETIC DOCUMENT BENCHMARK V2")
    print("="*72)
    print(f"Output:           {out}")
    print(f"Documents:        {len(all_docs)}")
    print(f"Text annotations: {len(all_lines)}")
    print(f"Image size:       {args.width} x {args.height}")
    print(f"Splits:           {manifest['split_counts']}")
    print("By document type:")
    for t in types:
        print(f"  {t:<16} {sum(d['document_type']==t for d in all_docs)}")
    print("No real patient data is used.")


if __name__ == "__main__":
    main()
