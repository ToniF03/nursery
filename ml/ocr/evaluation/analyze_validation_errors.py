"""
Nursery OCR - Detailed validation error analysis.

Keeps the model, checkpoint, dataset and decoder configuration from
evaluate_validation.py. Does not train or modify model weights.

Outputs:
  metrics.json
  errors.csv
  character_confusions.csv
  report.html
"""

import csv
import html
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import BLANK_ID, NUM_CLASSES


# ---------------------------------------------------------------------
# Configuration (copied from the supplied evaluate_validation.py)
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR / "ml" / "ocr" / "checkpoints"
    / "learning_rate_comparison" / "lr_0_0005" / "final_model.pt"
)

OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "reports" / "error_analysis"
BATCH_SIZE = 16
TOP_CONFUSIONS = 100
TOP_WORST = 100


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("µ", "μ"))


def edit_alignment(reference: str, hypothesis: str):
    """
    Levenshtein alignment with deterministic tie-breaking.
    Returns distance and operation list:
      equal: same character
      substitute: ref char -> hyp char
      delete: character present in reference only
      insert: character present in hypothesis only
    """
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "insert"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "equal"
            else:
                # Deterministic preference: substitution, deletion, insertion.
                candidates = [
                    (dp[i - 1][j - 1] + 1, "substitute"),
                    (dp[i - 1][j] + 1, "delete"),
                    (dp[i][j - 1] + 1, "insert"),
                ]
                dp[i][j], back[i][j] = min(candidates, key=lambda x: x[0])

    ops = []
    i, j = n, m
    while i or j:
        op = back[i][j]
        if op in ("equal", "substitute"):
            ops.append({
                "op": op,
                "reference": reference[i - 1],
                "prediction": hypothesis[j - 1],
                "reference_index": i - 1,
                "prediction_index": j - 1,
            })
            i -= 1
            j -= 1
        elif op == "delete":
            ops.append({
                "op": op,
                "reference": reference[i - 1],
                "prediction": "",
                "reference_index": i - 1,
                "prediction_index": None,
            })
            i -= 1
        elif op == "insert":
            ops.append({
                "op": op,
                "reference": "",
                "prediction": hypothesis[j - 1],
                "reference_index": None,
                "prediction_index": j - 1,
            })
            j -= 1
        else:
            raise RuntimeError(f"Unexpected alignment state at {(i, j)}")

    ops.reverse()
    return dp[n][m], ops


def levenshtein_tokens(reference, hypothesis):
    """Edit distance for word sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(min(
                previous[j - 1] + (ref_token != hyp_token),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1]


def get_group_metadata(sample):
    """
    Extract only explicit, scalar metadata. The JSONL schema has evolved;
    do not silently invent a category when it is absent.
    """
    if not isinstance(sample, dict):
        return {"category": "not_available", "template_family_id": ""}

    category = (
        sample.get("category")
        or sample.get("document_category")
        or sample.get("document_type")
        or sample.get("type")
        or "not_available"
    )
    family = sample.get("template_family_id", "")
    return {
        "category": str(category),
        "template_family_id": str(family) if family is not None else "",
        "font": str(sample.get("font", "")),
        "font_size": str(sample.get("font_size", "")),
        "group_id": str(sample.get("group_id", "")),
    }


def safe_image_path(sample, html_dir):
    if not isinstance(sample, dict):
        return ""
    image_value = sample.get("image")
    if not image_value:
        return ""
    image_path = (DATASET_DIR / str(image_value)).resolve()
    try:
        return Path(os.path.relpath(image_path, html_dir.resolve())).as_posix()
    except Exception:
        return ""


def load_model(device):
    print("Loading checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict.")

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Checkpoint loaded.")
    for key in ("step", "epoch", "learning_rate", "cer", "validation_cer"):
        if key in checkpoint:
            print(f"  {key}: {checkpoint[key]}")
    return model, checkpoint


def evaluate(model, loader, device):
    totals = Counter()
    predicted_chars = Counter()
    substitutions = Counter()
    deletions = Counter()
    insertions = Counter()
    category_stats = defaultdict(lambda: {"samples": 0, "errors": 0, "reference_chars": 0})
    family_stats = defaultdict(lambda: {"samples": 0, "errors": 0, "reference_chars": 0})
    records = []

    sample_index = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            images = batch["images"].to(device)
            widths = batch["widths"]
            targets = batch["texts"]

            log_probs = model(images, widths)
            input_lengths = model.output_lengths(widths)
            predictions = ctc_greedy_decode(log_probs, input_lengths)
            raw = log_probs.argmax(dim=2)

            for batch_pos, (prediction, target) in enumerate(zip(predictions, targets)):
                sample = loader.dataset.samples[sample_index]
                metadata = get_group_metadata(sample)
                target = normalize_text(target)
                prediction = normalize_text(prediction)

                distance, alignment = edit_alignment(target, prediction)
                word_ref = target.split()
                word_hyp = prediction.split()
                word_errors = levenshtein_tokens(word_ref, word_hyp)

                subs = [x for x in alignment if x["op"] == "substitute"]
                dels = [x for x in alignment if x["op"] == "delete"]
                ins = [x for x in alignment if x["op"] == "insert"]

                substitutions.update((x["reference"], x["prediction"]) for x in subs)
                deletions.update(x["reference"] for x in dels)
                insertions.update(x["prediction"] for x in ins)
                predicted_chars.update(prediction)

                valid_tokens = raw[:input_lengths[batch_pos], batch_pos].tolist()
                totals["blank_steps"] += sum(token == BLANK_ID for token in valid_tokens)
                totals["time_steps"] += len(valid_tokens)

                totals["samples"] += 1
                totals["char_errors"] += distance
                totals["reference_chars"] += len(target)
                totals["word_errors"] += word_errors
                totals["reference_words"] += len(word_ref)
                totals["exact_matches"] += int(prediction == target)
                totals["predicted_chars"] += len(prediction)

                cat = metadata["category"]
                category_stats[cat]["samples"] += 1
                category_stats[cat]["errors"] += distance
                category_stats[cat]["reference_chars"] += len(target)

                family = metadata["template_family_id"] or "not_available"
                family_stats[family]["samples"] += 1
                family_stats[family]["errors"] += distance
                family_stats[family]["reference_chars"] += len(target)

                records.append({
                    "index": sample_index,
                    **metadata,
                    "image": str(sample.get("image", "")) if isinstance(sample, dict) else "",
                    "target": target,
                    "prediction": prediction,
                    "character_errors": distance,
                    "word_errors": word_errors,
                    "exact_match": prediction == target,
                    "substitutions": len(subs),
                    "deletions": len(dels),
                    "insertions": len(ins),
                    "alignment": alignment,
                })
                sample_index += 1

            if (batch_index + 1) % 20 == 0:
                print(f"Processed {sample_index}/{len(loader.dataset)} samples")

    if sample_index != len(loader.dataset):
        raise RuntimeError(f"Evaluated {sample_index} samples, expected {len(loader.dataset)}")

    s = totals
    summary = {
        "samples": s["samples"],
        "character_errors": s["char_errors"],
        "reference_characters": s["reference_chars"],
        "cer": s["char_errors"] / s["reference_chars"] if s["reference_chars"] else 0.0,
        "word_errors": s["word_errors"],
        "reference_words": s["reference_words"],
        "wer": s["word_errors"] / s["reference_words"] if s["reference_words"] else 0.0,
        "exact_matches": s["exact_matches"],
        "exact_match_rate": s["exact_matches"] / s["samples"] if s["samples"] else 0.0,
        "blank_ratio": s["blank_steps"] / s["time_steps"] if s["time_steps"] else 0.0,
        "average_prediction_length": s["predicted_chars"] / s["samples"] if s["samples"] else 0.0,
        "average_reference_length": s["reference_chars"] / s["samples"] if s["samples"] else 0.0,
        "substitutions": sum(substitutions.values()),
        "deletions": sum(deletions.values()),
        "insertions": sum(insertions.values()),
    }

    def summarize_groups(groups):
        result = {}
        for name, value in sorted(groups.items()):
            result[name] = {
                **value,
                "cer": value["errors"] / value["reference_chars"] if value["reference_chars"] else 0.0,
            }
        return result

    return {
        "summary": summary,
        "categories": summarize_groups(category_stats),
        "template_families": summarize_groups(family_stats),
        "predicted_character_distribution": dict(predicted_chars.most_common()),
        "substitution_pairs": [
            {"reference": a, "prediction": b, "count": count}
            for (a, b), count in substitutions.most_common(TOP_CONFUSIONS)
        ],
        "deletions_by_character": [
            {"character": char, "count": count}
            for char, count in deletions.most_common(TOP_CONFUSIONS)
        ],
        "insertions_by_character": [
            {"character": char, "count": count}
            for char, count in insertions.most_common(TOP_CONFUSIONS)
        ],
        "records": records,
    }


def write_csvs(results):
    records = results["records"]
    with (OUTPUT_DIR / "errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "index", "category", "template_family_id", "font", "font_size",
            "group_id", "image", "target", "prediction", "character_errors",
            "word_errors", "exact_match", "substitutions", "deletions", "insertions",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    with (OUTPUT_DIR / "character_confusions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["reference", "prediction", "count"])
        writer.writeheader()
        writer.writerows(results["substitution_pairs"])


def write_html(results):
    rows = sorted(
        (r for r in results["records"] if not r["exact_match"]),
        key=lambda r: (r["character_errors"], r["word_errors"]),
        reverse=True,
    )
    html_path = OUTPUT_DIR / "report.html"
    cards = []
    for row in rows:
        img = safe_image_path({"image": row["image"]}, OUTPUT_DIR)
        image_html = (
            f'<img src="{html.escape(img, quote=True)}" alt="OCR sample" loading="lazy">'
            if img else '<p class="muted">Image path unavailable</p>'
        )
        cards.append(f"""
        <article class="sample">
          <div class="meta">Sample #{row['index']} · {html.escape(row['category'])}
            · family: {html.escape(row['template_family_id'] or '—')}
            · CER contribution: {row['character_errors']} errors</div>
          {image_html}
          <div class="label">Ground truth</div>
          <pre>{html.escape(row['target'])}</pre>
          <div class="label">Prediction</div>
          <pre>{html.escape(row['prediction'])}</pre>
          <div class="meta">S: {row['substitutions']} · D: {row['deletions']} · I: {row['insertions']}
            · WER errors: {row['word_errors']}</div>
        </article>""")

    s = results["summary"]
    content = f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nursery OCR – Error Analysis</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;color:#222}}
h1{{margin-bottom:4px}} .muted,.meta{{color:#666;font-size:13px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0}}
.metric,.sample{{border:1px solid #ddd;border-radius:10px;padding:14px}}
.metric strong{{display:block;font-size:23px}} .sample{{margin:16px 0}}
.sample img{{display:block;max-width:100%;max-height:240px;object-fit:contain;margin:12px 0;background:#f4f4f4}}
.label{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#666;margin-top:12px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f7f7;padding:10px;border-radius:6px;margin:4px 0}}
</style></head><body>
<h1>Nursery OCR – Validation Error Analysis</h1>
<p class="muted">Fehlerhafte Samples sortiert nach Zeichenfehlern. Keine Modellgewichte verändert.</p>
<div class="metrics">
<div class="metric">Samples<strong>{s['samples']}</strong></div>
<div class="metric">CER<strong>{s['cer']:.2%}</strong></div>
<div class="metric">WER<strong>{s['wer']:.2%}</strong></div>
<div class="metric">Exact Match<strong>{s['exact_match_rate']:.2%}</strong></div>
<div class="metric">Blank Ratio<strong>{s['blank_ratio']:.2%}</strong></div>
<div class="metric">S / D / I<strong>{s['substitutions']} / {s['deletions']} / {s['insertions']}</strong></div>
</div>
<h2>Fehlerhafte Samples ({len(rows)})</h2>
{''.join(cards)}
</body></html>"""
    html_path.write_text(content, encoding="utf-8")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 64)
    print("NURSERY OCR - DETAILED VALIDATION ERROR ANALYSIS")
    print("=" * 64)
    print(f"Device: {device}")
    print(f"Dataset: {VALIDATION_LABELS}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    for path in (VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    print(f"Validation samples: {len(dataset)}")
    print(f"Validation batches: {len(loader)}")

    model, checkpoint = load_model(device)
    results = evaluate(model, loader, device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),
        "checkpoint_metadata": {
            key: checkpoint[key]
            for key in ("step", "epoch", "learning_rate", "cer", "validation_cer")
            if key in checkpoint and isinstance(checkpoint[key], (str, int, float, bool))
        },
        **results,
    }

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "records"},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csvs(results)
    write_html(results)

    print("\n" + "=" * 64)
    print("RESULTS")
    print("=" * 64)
    for key, value in results["summary"].items():
        print(f"{key:30}: {value:.4%}" if key in ("cer", "wer", "exact_match_rate", "blank_ratio") else f"{key:30}: {value}")
    print("\nTop substitution pairs:")
    for item in results["substitution_pairs"][:20]:
        print(f"  {item['reference']!r} -> {item['prediction']!r}: {item['count']}")
    print("\nCategory grouping:")
    for name, metrics in results["categories"].items():
        print(f"  {name}: n={metrics['samples']}, CER={metrics['cer']:.2%}")
    print("\nTemplate family grouping:")
    for name, metrics in results["template_families"].items():
        print(f"  {name}: n={metrics['samples']}, CER={metrics['cer']:.2%}")
    print(f"\nReports written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
