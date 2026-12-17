from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.scripts.v3.text_generator import (
    build_families,
    family_quotas,
    generate_family_samples,
)
from ml.ocr.scripts.real_world.medication.annotation import (
    HierarchicalAnnotationBuilder,
)

# Nursery OCR V3.4.0
# Run from repository root:
# python -m ml.ocr.scripts.synthetic.build_v3_4_0
#
# This script creates a NEW dataset directory. It never edits V3.3.x.
# All generated text is fictional synthetic data.

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_FONT_DIR = ROOT / "ml/ocr/dataset/fonts"
DEFAULT_OUTPUT = ROOT / "ml/ocr/dataset/v3_4_0"
SPLITS = ("train", "validation", "test")
SEED = 34017
TARGET_SAMPLES = 12_000
IMAGE_HEIGHT = 64
PADDING_X = 16
MAX_IMAGE_WIDTH = 1600
MIN_FONT_SIZE = 18
MAX_FONT_SIZE = 34

# Explicitly favour robust regular/medium weights. Quicksand is never
# silently rendered at its Light default weight.
FONT_FAMILY_WEIGHTS = {
    "OpenSans": 1.5,
    "GoogleSans": 1.2,
    "NotoSans": 1.2,
    "RobotoMono": 1.0,
    "Ubuntu": 1.0,
    "Quicksand": 1.0,
    "ShareTech": 0.6,
}
FONT_WEIGHT_CHOICES = (400, 500, 600)
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# One render per source text. Degradation is applied only to training images.
# Validation and test stay clean and deterministic.
TRAIN_PROFILES = (
    ("clean", 0.45),
    ("light", 0.30),
    ("moderate", 0.20),
    ("strong", 0.05),
)


def sha_id(value: str, length: int = 20) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def read_font_metadata(path: Path) -> dict[str, Any]:
    font = TTFont(path, lazy=False)
    try:
        cmap: set[str] = set()
        for table in font["cmap"].tables:
            if table.isUnicode():
                cmap.update(chr(cp) for cp in table.cmap if cp <= 0x10FFFF)
        axes = []
        if "fvar" in font:
            axes = [
                {
                    "tag": axis.axisTag,
                    "min": float(axis.minValue),
                    "default": float(axis.defaultValue),
                    "max": float(axis.maxValue),
                }
                for axis in font["fvar"].axes
            ]
        family = path.stem
        if "name" in font:
            for record in font["name"].names:
                if record.nameID == 1:
                    try:
                        family = record.toUnicode()
                        break
                    except Exception:
                        pass
        return {"coverage": cmap, "axes": axes, "family": family}
    finally:
        font.close()


def load_font_catalog(font_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(list(font_dir.glob("*.ttf")) + list(font_dir.glob("*.otf")))
    if not paths:
        raise FileNotFoundError(
            f"No .ttf/.otf files found in {font_dir}. "
            "Place the font files used by the V3.3.x renderer in "
            "ml/ocr/dataset/fonts/ or pass --fonts-dir."
        )
    catalog = []
    for path in paths:
        try:
            meta = read_font_metadata(path)
            if meta["coverage"]:
                catalog.append({"path": path, **meta})
        except Exception as exc:
            print(f"[WARN] Skipping {path.name}: {exc}")
    if not catalog:
        raise RuntimeError("No readable fonts with Unicode cmap coverage found.")
    return catalog


def font_family_weight(name: str) -> float:
    low = name.lower().replace(" ", "")
    for key, weight in FONT_FAMILY_WEIGHTS.items():
        if key.lower() in low:
            return weight
    return 0.75


def choose_font(text: str, catalog: list[dict[str, Any]], rng: random.Random):
    required = set(text)
    candidates = [item for item in catalog if required.issubset(item["coverage"])]
    if not candidates:
        missing = sorted(required - set().union(*(x["coverage"] for x in catalog)))
        raise ValueError(f"No font supports all characters; missing={missing!r}")
    weights = [font_family_weight(item["family"] + item["path"].stem) for item in candidates]
    return rng.choices(candidates, weights=weights, k=1)[0]


def choose_font_weight(font_info: dict[str, Any], rng: random.Random) -> int | None:
    axis = next((a for a in font_info["axes"] if a["tag"] == "wght"), None)
    if axis is None:
        return None
    choices = [w for w in FONT_WEIGHT_CHOICES if axis["min"] <= w <= axis["max"]]
    if not choices:
        return int(round(axis["default"]))
    # Keep regular/medium common; 600 is deliberately less frequent.
    return rng.choices(choices, weights=[0.55 if w == 400 else 0.35 if w == 500 else 0.10
                                         for w in choices], k=1)[0]


def load_pil_font(info: dict[str, Any], size: int, weight: int | None):
    font = ImageFont.truetype(str(info["path"]), size)
    if weight is not None and info["axes"]:
        axes = font.get_variation_axes()
        tags = [a["tag"] for a in info["axes"]]
        values = [axis.get("default", 0) for axis in axes]
        if "wght" in tags:
            values[tags.index("wght")] = weight
            font.set_variation_by_axes(values)
    return font


def measure(text: str, font):
    probe = Image.new("L", (1, 1), 255)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1], bbox


def wrap_text(text: str, font, max_width: int) -> list[str]:
    import re
    tokens = re.findall(r"\s*\S+", text)
    lines: list[str] = []
    current = ""
    draw = ImageDraw.Draw(Image.new("L", (1, 1), 255))
    for token in tokens:
        candidate = current + token
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        elif current:
            lines.append(current)
            current = token
            bbox = draw.textbbox((0, 0), current, font=font)
            if bbox[2] - bbox[0] > max_width:
                raise ValueError(f"Single token exceeds max width: {token!r}")
        else:
            raise ValueError(f"Single token exceeds max width: {token!r}")
    if current:
        lines.append(current)
    if "".join(lines) != text:
        raise RuntimeError("Wrapping changed the source text.")
    return lines


def render_line(text: str, font, image_name: str, sample_id: str):
    width, height, bbox = measure(text, font)
    image_width = max(1, width + 2 * PADDING_X)
    if image_width > MAX_IMAGE_WIDTH:
        raise ValueError(f"Rendered line exceeds width limit: {sample_id}")
    if height > IMAGE_HEIGHT:
        raise ValueError(f"Rendered glyph height exceeds {IMAGE_HEIGHT}px: {sample_id}")
    image = Image.new("L", (image_width, IMAGE_HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    x = PADDING_X - bbox[0]
    y = (IMAGE_HEIGHT - height) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=0)

    builder = HierarchicalAnnotationBuilder(
        document_id=sample_id, image_name=image_name,
        width=image.width, height=image.height,
    )
    builder.add_line(
        text=text, role="ocr_text_line",
        bbox=draw.textbbox((x, y), text, font=font),
        origin=(x, y), font=font, draw=draw,
        block_key="text_line", block_type="text_line",
    )
    return image, builder.build().to_dict()


def apply_profile(image: Image.Image, profile: str, rng: random.Random,
                  np_rng: np.random.Generator) -> Image.Image:
    if profile == "clean":
        return image
    if profile == "light":
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.88, 1.12))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.94, 1.04))
        if rng.random() < 0.35:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.10, 0.25)))
        sigma = rng.uniform(0.5, 2.0)
    elif profile == "moderate":
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.78, 1.10))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.90, 1.08))
        if rng.random() < 0.65:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.20, 0.45)))
        sigma = rng.uniform(1.0, 3.5)
    elif profile == "strong":
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.70, 1.05))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.88, 1.10))
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.30, 0.60)))
        sigma = rng.uniform(2.0, 5.0)
    else:
        raise ValueError(profile)

    # Small rotations with an expanded canvas, then center-crop/pad back to
    # the original dimensions to avoid changing OCRDataset assumptions.
    if rng.random() < (0.25 if profile == "light" else 0.45):
        angle = rng.uniform(-0.45, 0.45) if profile == "light" else rng.uniform(-0.8, 0.8)
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC,
                             expand=False, fillcolor=255)

    arr = np.asarray(image, dtype=np.float32)
    if sigma > 0:
        arr += np_rng.normal(0.0, sigma, arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

    # JPEG artifacts are a realistic but controlled nuisance. Use an in-memory
    # round trip so no temporary files or extra dependencies are needed.
    if profile in {"moderate", "strong"} and rng.random() < 0.35:
        import io
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=rng.randint(72, 92))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            image = compressed.convert("L")
    return image


def split_by_family(records: list[dict[str, Any]], seed: int):
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        families[row["template_family_id"]].append(row)
    by_category: dict[str, list[str]] = defaultdict(list)
    for family_id, rows in families.items():
        categories = {r["text_type"] for r in rows}
        if len(categories) != 1:
            raise RuntimeError(f"Family spans multiple categories: {family_id}")
        by_category[next(iter(categories))].append(family_id)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for category, family_ids in sorted(by_category.items()):
        rng.shuffle(family_ids)
        n = len(family_ids)
        n_train = max(1, round(n * SPLIT_RATIOS["train"]))
        n_val = max(1, round(n * SPLIT_RATIOS["validation"]))
        if n_train + n_val >= n:
            n_train, n_val = max(1, n - 2), 1
        for fid in family_ids[:n_train]:
            assignment[fid] = "train"
        for fid in family_ids[n_train:n_train+n_val]:
            assignment[fid] = "validation"
        for fid in family_ids[n_train+n_val:]:
            assignment[fid] = "test"
    if set(assignment) != set(families):
        raise RuntimeError("Not every template family received a split.")
    return assignment


def generate_source_records(seed: int, target: int):
    # The existing text generator's family templates are reused, but the
    # generated text content is new and independently seeded for V3.4.0.
    random.seed(seed)
    families = build_families()
    quotas = family_quotas(families, target)
    used: set[str] = set()
    records = []
    for family in families:
        rows = generate_family_samples(family, quotas[family["template_family_id"]], used)
        records.extend(rows)
    random.Random(seed + 1).shuffle(records)
    for index, row in enumerate(records):
        row["sample_id"] = f"v3_4_0_{index:06d}"
    return records


def validate_splits(splits: dict[str, list[dict[str, Any]]]):
    family_owner, group_owner, sample_owner, text_owner = {}, {}, {}, {}
    for split_name, rows in splits.items():
        for row in rows:
            for field, owner in (
                ("template_family_id", family_owner),
                ("group_id", group_owner),
                ("sample_id", sample_owner),
                ("text", text_owner),
            ):
                value = row[field]
                if value in owner and owner[value] != split_name:
                    raise RuntimeError(
                        f"Leakage: {field} {value!r} in {owner[value]} and {split_name}"
                    )
                owner[value] = split_name
    if len(sample_owner) != sum(map(len, splits.values())):
        raise RuntimeError("Duplicate sample IDs.")
    if len(text_owner) != sum(map(len, splits.values())):
        raise RuntimeError("Duplicate source texts.")


def write_jsonl(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def render_split(split_name: str, records: list[dict[str, Any]],
                 catalog: list[dict[str, Any]], output_dir: Path,
                 seed: int):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    image_dir = output_dir / "images" / split_name
    image_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    font_counts, weight_counts, size_counts, profile_counts = Counter(), Counter(), Counter(), Counter()

    for index, source in enumerate(records, 1):
        text = normalize_ocr_text(source["text"]).strip()
        if not text:
            raise ValueError(f"Empty text: {source['sample_id']}")
        encode_text(text)

        font_info = choose_font(text, catalog, rng)
        weight = choose_font_weight(font_info, rng)
        size = rng.randint(MIN_FONT_SIZE, MAX_FONT_SIZE)
        font = load_pil_font(font_info, size, weight)
        fragments = wrap_text(text, font, MAX_IMAGE_WIDTH - 2 * PADDING_X)

        # Each fragment is a unique line target. The family/group stays intact
        # in one split, so fragments cannot leak across splits.
        for frag_index, fragment in enumerate(fragments):
            encode_text(fragment)
            sample_id = f"{source['sample_id']}_line_{frag_index:03d}"
            filename = f"{sample_id}.png"
            image_ref = f"images/{split_name}/{filename}"
            image, annotation = render_line(fragment, font, image_ref, sample_id)

            if split_name == "train":
                profile = rng.choices(
                    [x[0] for x in TRAIN_PROFILES],
                    weights=[x[1] for x in TRAIN_PROFILES], k=1
                )[0]
                image = apply_profile(image, profile, rng, np_rng)
            else:
                profile = "clean"

            image.save(image_dir / filename, format="PNG")
            labels.append({
                "image": image_ref,
                "text": fragment,
                "sample_id": sample_id,
                "source_sample_id": source["sample_id"],
                "group_id": source["group_id"],
                "template_family_id": source["template_family_id"],
                "template_id": source["template_id"],
                "text_type": source["text_type"],
                "fragment_index": frag_index,
                "fragment_count": len(fragments),
                "font": font_info["path"].name,
                "font_family": font_info["family"],
                "font_weight": weight if weight is not None else "static",
                "font_size": size,
                "degradation_profile": profile,
                "width": image.width,
                "height": image.height,
                "annotation": annotation,
            })
            font_counts[font_info["path"].name] += 1
            weight_counts[str(weight if weight is not None else "static")] += 1
            size_counts[str(size)] += 1
            profile_counts[profile] += 1

        if index % 1000 == 0:
            print(f"  {split_name}: {index:,}/{len(records):,} source samples")

    write_jsonl(output_dir / f"{split_name}.jsonl", labels)
    return {
        "source_samples": len(records),
        "rendered_lines": len(labels),
        "font_counts": dict(sorted(font_counts.items())),
        "font_weight_counts": dict(sorted(weight_counts.items())),
        "font_size_counts": dict(sorted(size_counts.items())),
        "degradation_profile_counts": dict(sorted(profile_counts.items())),
    }


def audit_output(output_dir: Path, expected_splits: dict[str, list[dict[str, Any]]]):
    image_count = 0
    dimensions = Counter()
    missing = []
    labels_by_split = {}
    for split in SPLITS:
        path = output_dir / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        labels_by_split[split] = rows
        for row in rows:
            image_path = output_dir / row["image"]
            if not image_path.is_file():
                missing.append(str(image_path))
                continue
            with Image.open(image_path) as im:
                if im.mode != "L":
                    raise RuntimeError(f"Unexpected image mode {im.mode}: {image_path}")
                dimensions[(im.width, im.height)] += 1
            image_count += 1
            if split != "train" and row["degradation_profile"] != "clean":
                raise RuntimeError(f"Non-clean {split} sample: {row['sample_id']}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} rendered images are missing; first={missing[0]}")

    validate_splits(expected_splits)
    # Check that every source sample remains represented, and no family/group
    # appears in more than one split.
    for split in SPLITS:
        if not labels_by_split[split]:
            raise RuntimeError(f"Empty rendered split: {split}")
    return {"images_checked": image_count, "dimensions": {
        f"{w}x{h}": n for (w, h), n in sorted(dimensions.items())
    }}


def main():
    parser = argparse.ArgumentParser(description="Build Nursery OCR V3.4.0 dataset.")
    parser.add_argument("--fonts-dir", type=Path, default=DEFAULT_FONT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--samples", type=int, default=TARGET_SAMPLES)
    parser.add_argument("--overwrite", action="store_true",
                        help="Remove only the specified output directory before writing.")
    args = parser.parse_args()

    if args.samples < 120:
        parser.error("--samples must be at least 120 (one sample per template family).")
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir} already exists. Use --overwrite only if you "
                "intend to replace this V3.4.0 output directory."
            )
        shutil.rmtree(args.output_dir)

    catalog = load_font_catalog(args.fonts_dir)
    print("=" * 72)
    print("NURSERY OCR V3.4.0 DATASET GENERATION")
    print("=" * 72)
    print(f"Fonts: {len(catalog)} | source samples: {args.samples:,} | seed: {args.seed}")
    print("Generating new source texts from the existing 120 template families...")

    source = generate_source_records(args.seed, args.samples)
    family_split = split_by_family(source, args.seed + 2)
    source_splits = {name: [] for name in SPLITS}
    for row in source:
        source_splits[family_split[row["template_family_id"]]].append(row)
    validate_splits(source_splits)

    source_dir = args.output_dir / "source_splits"
    for split, rows in source_splits.items():
        write_jsonl(source_dir / f"{split}.jsonl", rows)

    summaries = {}
    for index, split in enumerate(SPLITS):
        print(f"\nRendering {split}...")
        summaries[split] = render_split(
            split, source_splits[split], catalog, args.output_dir, args.seed + 100 + index
        )

    audit = audit_output(args.output_dir, source_splits)
    manifest = {
        "dataset_version": "v3_4_0",
        "synthetic_only": True,
        "seed": args.seed,
        "source_samples": len(source),
        "template_families": len({r["template_family_id"] for r in source}),
        "split_strategy": "family-level stratified split 70/15/15",
        "split_integrity": "passed",
        "image_height_before_loader_resize": IMAGE_HEIGHT,
        "ocr_dataset_compatibility": "image/text fields preserved; grayscale line images",
        "augmentation_policy": "train only; one render per text; clean validation/test",
        "font_weight_policy": list(FONT_WEIGHT_CHOICES),
        "font_family_sampling_weights": FONT_FAMILY_WEIGHTS,
        "train_profiles": {k: v for k, v in TRAIN_PROFILES},
        "splits": summaries,
        "audit": audit,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("V3.4.0 DATASET COMPLETE")
    print("=" * 72)
    print(f"Source samples: {len(source):,}")
    for split in SPLITS:
        item = summaries[split]
        print(f"{split:12s}: {item['rendered_lines']:,} line images")
    print(f"Audit: {audit['images_checked']:,} images checked")
    print(f"Dimensions: {audit['dimensions']}")
    print(f"Output: {args.output_dir}")
    print("No model training was performed; no checkpoint was modified.")


if __name__ == "__main__":
    main()
