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


def header(draw, title, doc_id, lines, rng, font_body, font_bold):
    draw.rectangle((0, 0, PAGE_W, 112), fill=(242, 245, 247))
    draw.text((MARGIN_X, 32), "NURSERY SYNTHETIC CLINICAL DOCUMENT", fill=MUTED, font=font_body)
    draw.text((MARGIN_X, 145), title, fill=INK, font=font_bold)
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
        draw.text((xx+8, y+10), h, fill=INK, font=font_bold)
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
        draw.text((MARGIN_X, y), "Klinische Chemie und Hämatologie", fill=INK, font=f_sub); y += 48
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
        draw.text((MARGIN_X, y), "Aktueller Medikationsstatus", fill=INK, font=f_sub); y += 48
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
            draw.text((MARGIN_X, y), title, fill=INK, font=f_sub); y += 45
            for sentence in rng.sample(pool, 4):
                y += add_line(draw, "• " + sentence, MARGIN_X, y, f_body, lines,
                              doc_id, counter[0], "nursing"); counter[0] += 1
            y += 18
        y += add_line(draw, f"Dokumentiert um: {rng.choice(['07:15', '10:30', '14:45', '19:20'])} Uhr",
                      MARGIN_X, y, f_body, lines, doc_id, counter[0], "timestamp")
        counter[0] += 1

    elif doc_type == "vitals":
        draw.text((MARGIN_X, y), "Verlaufsdokumentation", fill=INK, font=f_sub); y += 48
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
        draw.text((MARGIN_X, y), "Aufnahme und Basisdaten", fill=INK, font=f_sub); y += 52
        fields = rng.sample(SHORT_FIELDS, 8)
        for label, value in fields:
            value = value if label != "Geburtsdatum" else fake_date(rng)
            y += add_line(draw, f"{label}:  {value}", MARGIN_X, y, f_body, lines,
                          doc_id, counter[0], "short_fields")
            counter[0] += 1

    # Footer
    draw.line((MARGIN_X, PAGE_H-115, PAGE_W-MARGIN_X, PAGE_H-115), fill=RULE, width=2)
    draw.text((MARGIN_X, PAGE_H-88), "SYNTHETISCHES BEISPIELDOKUMENT – KEINE ECHTEN PATIENTENDATEN",
              fill=MUTED, font=f_small)
    return img, lines


def degrade(img: Image.Image, profile: str, rng: random.Random) -> Image.Image:
    if profile == "clean":
        return img
    if profile == "light":
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.08))
        img = img.rotate(rng.uniform(-0.5, 0.5), resample=Image.Resampling.BICUBIC,
                         expand=False, fillcolor=(248, 248, 248))
        return img
    if profile == "moderate":
        img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.Resampling.BICUBIC,
                         expand=False, fillcolor=(242, 242, 242))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.72, 0.95))
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 0.65)))
    else:  # strong but still legible
        img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.Resampling.BICUBIC,
                         expand=False, fillcolor=(238, 238, 238))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.62, 0.88))
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 0.9)))
    arr = np.asarray(img).astype(np.int16)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 2.0 if profile == "moderate" else 3.2,
                                                               arr.shape[:2] + (1,))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("ml/ocr/dataset/real_world_synthetic_v1"))
    parser.add_argument("--documents-per-type", type=int, default=30)
    parser.add_argument("--seed", type=int, default=481516)
    parser.add_argument("--width", type=int, default=PAGE_W)
    parser.add_argument("--height", type=int, default=PAGE_H)
    args = parser.parse_args()
    if args.documents_per_type < 1:
        raise ValueError("--documents-per-type must be >= 1")

    rng = random.Random(args.seed)
    out = args.output.resolve()
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    types = ["laboratory", "medication", "nursing", "vitals", "short_fields"]
    profiles = ["clean", "light", "moderate", "strong"]
    profile_weights = [0.25, 0.35, 0.28, 0.12]
    all_docs, all_lines = [], []
    counts = Counter()

    for doc_type in types:
        for i in range(args.documents_per_type):
            doc_id = f"{doc_type}_{i+1:04d}"
            base, line_records = create_document(doc_id, doc_type, rng)
            if (args.width, args.height) != base.size:
                base = base.resize((args.width, args.height), Image.Resampling.LANCZOS)
                sx, sy = args.width / PAGE_W, args.height / PAGE_H
                for item in line_records:
                    x1, y1, x2, y2 = item["bbox_xyxy"]
                    item["bbox_xyxy"] = [round(x1*sx), round(y1*sy), round(x2*sx), round(y2*sy)]
            profile = rng.choices(profiles, weights=profile_weights, k=1)[0]
            rendered = degrade(base, profile, rng)
            filename = f"{doc_id}_{profile}.png"
            rendered.save(image_dir / filename, optimize=True)
            record = {
                "document_id": doc_id,
                "image": f"images/{filename}",
                "document_type": doc_type,
                "degradation_profile": profile,
                "width": args.width,
                "height": args.height,
                "line_count": len(line_records),
                "lines": line_records,
            }
            all_docs.append(record)
            all_lines.extend(line_records)
            counts[(doc_type, profile)] += 1

    (out / "documents.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_docs), encoding="utf-8"
    )
    (out / "ground_truth_lines.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_lines), encoding="utf-8"
    )
    manifest = {
        "dataset": "Nursery Synthetic Real-World Document Benchmark v1",
        "synthetic_only": True,
        "seed": args.seed,
        "documents": len(all_docs),
        "line_annotations": len(all_lines),
        "document_types": types,
        "degradation_profiles": profiles,
        "profile_weights": dict(zip(profiles, profile_weights)),
        "image_size": [args.width, args.height],
        "annotations": "Line-level text and axis-aligned bounding boxes refer to the pristine rendered layout before geometric/noise degradation. Boxes are approximate after rotation.",
        "limitations": [
            "Synthetic layouts and fonts do not fully represent real clinical documents.",
            "Ground-truth boxes are axis-aligned and are approximate after rotation.",
            "No perspective warp, handwriting, folds, occlusion, or real scanner sensor pipeline is simulated in v1.",
            "The footer explicitly marks every page as synthetic."
        ],
        "counts_by_type_and_profile": {
            f"{k[0]}|{k[1]}": v for k, v in sorted(counts.items())
        }
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("=" * 72)
    print("NURSERY SYNTHETIC REAL-WORLD DOCUMENT BENCHMARK")
    print("=" * 72)
    print(f"Output:          {out}")
    print(f"Documents:       {len(all_docs)}")
    print(f"Line annotations:{len(all_lines):>7}")
    print(f"Image size:      {args.width} x {args.height}")
    print(f"Seed:            {args.seed}")
    print("\nBy document type:")
    for t in types:
        print(f"  {t:<16} {sum(1 for d in all_docs if d['document_type'] == t)}")
    print("\nFiles: images/, documents.jsonl, ground_truth_lines.jsonl, manifest.json")
    print("No real patient data is used.")


if __name__ == "__main__":
    main()
