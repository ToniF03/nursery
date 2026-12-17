from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR, NUM_CLASSES, normalize_ocr_text
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


def edit_distance(a: list[Any], b: list[Any]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def aligned_edits(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Return edit operations (substitution, deletion, insertion) using DP backtrace."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    edits = []
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                edits.append(("substitution", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            edits.append(("deletion", ref[i - 1], ""))
            i -= 1
        else:
            edits.append(("insertion", "", hyp[j - 1]))
            j -= 1
    return list(reversed(edits))


def decode_batch(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    best = log_probs.argmax(dim=2)
    decoded = []
    for b in range(best.shape[1]):
        chars, previous = [], None
        for token in best[:int(lengths[b].item()), b].tolist():
            if token != previous and token != BLANK_ID:
                if token not in ID_TO_CHAR:
                    raise ValueError(f"Unknown character ID {token}")
                chars.append(ID_TO_CHAR[token])
            previous = token
        decoded.append(normalize_ocr_text("".join(chars)))
    return decoded


def load_model(path: Path, device: torch.device):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"Checkpoint has no model_state_dict: {path}")
    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def category_for_char(ch: str) -> str:
    if ch.isspace():
        return "whitespace"
    if ch.isdigit():
        return "digit"
    if ch.isalpha():
        return "letter"
    if ch in ".,;:!?%‰+-−/=()[]{}":
        return "punctuation_or_operator"
    return "other_symbol"


def add_metric(bucket: dict, ref: str, hyp: str):
    bucket["samples"] += 1
    bucket["char_errors"] += edit_distance(list(ref), list(hyp))
    bucket["ref_chars"] += len(ref)
    bucket["word_errors"] += edit_distance(ref.split(), hyp.split())
    bucket["ref_words"] += len(ref.split())
    bucket["exact"] += int(ref == hyp)


def metric_rows(groups: dict[str, dict]) -> list[dict]:
    rows = []
    for key, x in sorted(groups.items()):
        rows.append({
            "group": key,
            "samples": x["samples"],
            "CER_percent": 100 * x["char_errors"] / max(1, x["ref_chars"]),
            "WER_percent": 100 * x["word_errors"] / max(1, x["ref_words"]),
            "exact_match_percent": 100 * x["exact"] / max(1, x["samples"]),
            "char_errors": x["char_errors"],
            "reference_characters": x["ref_chars"],
            "word_errors": x["word_errors"],
            "reference_words": x["ref_words"],
        })
    return rows


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(name: str, checkpoint_path: Path, dataset: OCRDataset,
             loader: DataLoader, output_dir: Path, device: torch.device) -> dict:
    print(f"\n{'=' * 72}\nEvaluating {name}\nCheckpoint: {checkpoint_path}\n{'=' * 72}")
    model, ckpt = load_model(checkpoint_path, device)

    totals = Counter()
    groups = {
        "text_type": defaultdict(Counter),
        "font_family": defaultdict(Counter),
        "font_weight": defaultdict(Counter),
        "degradation_profile": defaultdict(Counter),
        "font_size": defaultdict(Counter),
    }
    char_errors = Counter()
    confusion = Counter()
    numeric_context = Counter()
    predictions_path = output_dir / f"{name}_test_predictions.jsonl"
    errors_path = output_dir / f"{name}_test_errors.jsonl"

    sample_index = 0
    with predictions_path.open("w", encoding="utf-8") as pred_f, \
         errors_path.open("w", encoding="utf-8") as err_f, \
         torch.inference_mode():
        for batch_no, batch in enumerate(loader, 1):
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)
            refs = [normalize_ocr_text(x) for x in batch["texts"]]
            log_probs = model(images, widths)
            lengths = model.output_lengths(widths)
            hyps = decode_batch(log_probs, lengths)
            frame_preds = log_probs.argmax(dim=2)

            for i, (ref, hyp) in enumerate(zip(refs, hyps)):
                meta = dataset.samples[sample_index]
                sample_index += 1
                edits = aligned_edits(ref, hyp)
                ce = sum(op[0] != "match" for op in [])  # explicit below
                c_err = edit_distance(list(ref), list(hyp))
                w_err = edit_distance(ref.split(), hyp.split())
                exact = ref == hyp
                totals["samples"] += 1
                totals["char_errors"] += c_err
                totals["ref_chars"] += len(ref)
                totals["word_errors"] += w_err
                totals["ref_words"] += len(ref.split())
                totals["exact"] += int(exact)
                totals["first_total"] += int(bool(ref))
                totals["first_correct"] += int(bool(ref) and bool(hyp) and ref[0] == hyp[0])
                valid = int(lengths[i].item())
                frames = frame_preds[:valid, i]
                totals["blank_frames"] += int((frames == BLANK_ID).sum().item())
                totals["total_frames"] += valid

                for field in groups:
                    value = meta.get(field, "unknown")
                    if field == "font_size":
                        value = str(value)
                    add_metric(groups[field][str(value)], ref, hyp)

                for op, rch, hch in edits:
                    if op == "substitution":
                        char_errors[category_for_char(rch)] += 1
                        confusion[(rch, hch)] += 1
                        if rch.isdigit() or hch.isdigit() or rch in ".,%/" or hch in ".,%/":
                            numeric_context[(rch, hch)] += 1
                    elif op == "deletion":
                        char_errors[f"deleted_{category_for_char(rch)}"] += 1
                    else:
                        char_errors[f"inserted_{category_for_char(hch)}"] += 1

                record = {
                    "image": meta.get("image"),
                    "sample_id": meta.get("sample_id"),
                    "text_type": meta.get("text_type", "unknown"),
                    "font_family": meta.get("font_family", "unknown"),
                    "font": meta.get("font"),
                    "font_weight": meta.get("font_weight", "unknown"),
                    "font_size": meta.get("font_size"),
                    "degradation_profile": meta.get("degradation_profile", "unknown"),
                    "reference": ref,
                    "prediction": hyp,
                    "char_errors": c_err,
                    "reference_chars": len(ref),
                    "CER": c_err / max(1, len(ref)),
                    "word_errors": w_err,
                    "reference_words": len(ref.split()),
                    "exact_match": exact,
                    "edits": [{"operation": x, "reference_char": y, "predicted_char": z}
                              for x, y, z in edits],
                }
                pred_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if not exact:
                    err_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if batch_no % 20 == 0 or batch_no == len(loader):
                print(f"  Processed {min(batch_no * loader.batch_size, len(dataset))}/{len(dataset)}")

    n = totals["samples"]
    metrics = {
        "model": name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_step": ckpt.get("step"),
        "samples": n,
        "character_errors": totals["char_errors"],
        "reference_characters": totals["ref_chars"],
        "CER": totals["char_errors"] / max(1, totals["ref_chars"]),
        "word_errors": totals["word_errors"],
        "reference_words": totals["ref_words"],
        "WER": totals["word_errors"] / max(1, totals["ref_words"]),
        "exact_matches": totals["exact"],
        "exact_match_accuracy": totals["exact"] / max(1, n),
        "first_character_accuracy": totals["first_correct"] / max(1, totals["first_total"]),
        "ctc_blank_ratio": totals["blank_frames"] / max(1, totals["total_frames"]),
        "character_error_categories": dict(char_errors),
        "top_character_confusions": [
            {"reference": a, "prediction": b, "count": c}
            for (a, b), c in confusion.most_common(30)
        ],
        "top_numeric_symbol_confusions": [
            {"reference": a, "prediction": b, "count": c}
            for (a, b), c in numeric_context.most_common(30)
        ],
        "predictions_file": str(predictions_path),
        "errors_file": str(errors_path),
    }

    for field, data in groups.items():
        rows = metric_rows(data)
        write_csv(output_dir / f"{name}_by_{field}.csv", rows)
        metrics[f"by_{field}"] = rows

    (output_dir / f"{name}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n{name}: CER={metrics['CER']:.4%} | WER={metrics['WER']:.4%} | "
          f"Exact={metrics['exact_match_accuracy']:.4%} | "
          f"First char={metrics['first_character_accuracy']:.4%}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="One-time common test evaluation and OCR error analysis for Nursery OCR."
    )
    parser.add_argument("--labels", type=Path,
                        default=Path("ml/ocr/dataset/v3_4_0/test.jsonl"))
    parser.add_argument("--dataset-dir", type=Path, default=None,
                        help="Root for image paths; defaults to the test JSONL parent.")
    parser.add_argument("--v3-3-3", type=Path,
                        default=Path("ml/ocr/checkpoints/v3_3_3/final_training/best_model.pt"))
    parser.add_argument("--v3-4-0-best", type=Path,
                        default=Path("ml/ocr/checkpoints/v3_4_0/best_model.pt"))
    parser.add_argument("--v3-4-0-last", type=Path,
                        default=Path("ml/ocr/checkpoints/v3_4_0/last_checkpoint.pt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("ml/ocr/results/v3_4_0/test_evaluation"))
    args = parser.parse_args()

    labels = args.labels.resolve()
    root = args.dataset_dir.resolve() if args.dataset_dir else labels.parent
    if not labels.is_file():
        raise FileNotFoundError(f"Test labels not found: {labels}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    # Guardrail: this script is specifically for the held-out test split.
    if labels.name.lower() not in {"test.jsonl", "test"}:
        raise ValueError(
            f"Refusing to evaluate non-test labels: {labels.name}. "
            "Pass the held-out test.jsonl only."
        )
    dataset = OCRDataset(labels_path=labels, images_dir=root, image_height=64)
    if len(dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

    # Confirm expected V3.4.0 metadata exists for meaningful stratification.
    required = {"text_type", "font_family", "font_weight"}
    missing = required - set(dataset.samples[0])
    if missing:
        raise KeyError(f"Test JSONL is missing metadata fields: {sorted(missing)}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_ocr_batch,
                        pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NURSERY OCR - HELD-OUT TEST EVALUATION")
    print("=" * 72)
    print(f"Labels:       {labels}")
    print(f"Images root:  {root}")
    print(f"Samples:      {len(dataset)}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Device:       {device}")
    print("Split:        TEST ONLY")
    print("Normalization: same for references and hypotheses")
    print("Decoder:       shared greedy CTC decoder")
    print("No training, tuning, or checkpoint selection is performed.")

    models = [
        ("v3_3_3_baseline", args.v3_3_3),
        ("v3_4_0_best_cer", args.v3_4_0_best),
        ("v3_4_0_last_epoch", args.v3_4_0_last),
    ]
    all_metrics = [evaluate(name, path.resolve(), dataset, loader, out, device)
                   for name, path in models]

    summary = {
        "dataset": str(labels),
        "samples": len(dataset),
        "split": "test",
        "batch_size": args.batch_size,
        "device": str(device),
        "normalization": "normalize_ocr_text on references and hypotheses",
        "decoder": "shared greedy CTC decoder",
        "models": all_metrics,
        "warning": "Held-out test results must not be used for further tuning without creating a new independent test set.",
    }
    summary_path = out / "test_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    rows = []
    for m in all_metrics:
        rows.append({
            "model": m["model"],
            "checkpoint_epoch": m["checkpoint_epoch"],
            "CER_percent": 100 * m["CER"],
            "WER_percent": 100 * m["WER"],
            "Exact_match_percent": 100 * m["exact_match_accuracy"],
            "First_character_percent": 100 * m["first_character_accuracy"],
            "CTC_blank_percent": 100 * m["ctc_blank_ratio"],
        })
    write_csv(out / "test_comparison_summary.csv", rows)

    print(f"\n{'=' * 72}\nTEST COMPARISON\n{'=' * 72}")
    print(f"{'Model':<24} {'CER':>10} {'WER':>10} {'Exact':>10} {'1st char':>10}")
    for r in rows:
        print(f"{r['model']:<24} {r['CER_percent']:>9.4f}% "
              f"{r['WER_percent']:>9.4f}% {r['Exact_match_percent']:>9.4f}% "
              f"{r['First_character_percent']:>9.4f}%")
    print(f"\nDetailed results: {out}")


if __name__ == "__main__":
    main()
