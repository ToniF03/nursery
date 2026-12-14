from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ml.ocr.config.charset import BLANK_ID, CHARACTERS, encode_text
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


def ctc_collapse(path: list[int]) -> list[int]:
    """Greedy CTC collapse: merge repeats, then remove blanks."""
    result: list[int] = []
    previous = None
    for token in path:
        if token != previous and token != BLANK_ID:
            result.append(token)
        previous = token
    return result


def ids_to_text(ids: list[int]) -> str:
    return "".join(CHARACTERS[token - 1] for token in ids if token != BLANK_ID)


def make_ctc_target(target_ids: list[int]) -> list[int]:
    """Insert blank tokens before, between, and after target characters."""
    expanded = [BLANK_ID]
    for token in target_ids:
        expanded.extend((token, BLANK_ID))
    return expanded


def forced_ctc_viterbi(log_probs: torch.Tensor, target_ids: list[int]) -> dict[str, Any]:
    """
    Best-path CTC alignment for a known target.

    Args:
        log_probs: [T, C], log probabilities for one image.
        target_ids: encoded reference text, without blank.

    Returns the best expanded-state path and per-character frame spans.
    """
    if not target_ids:
        raise ValueError("Cannot align an empty target.")

    time_steps, classes = log_probs.shape
    expanded = make_ctc_target(target_ids)
    states = len(expanded)

    if time_steps < len(target_ids):
        return {"possible": False, "reason": "fewer timesteps than target characters"}

    neg_inf = torch.tensor(float("-inf"), device=log_probs.device)
    dp = torch.full((time_steps, states), neg_inf, device=log_probs.device)
    back = torch.full((time_steps, states), -1, dtype=torch.int32, device=log_probs.device)

    dp[0, 0] = log_probs[0, BLANK_ID]
    if states > 1:
        dp[0, 1] = log_probs[0, expanded[1]]

    for t in range(1, time_steps):
        for s, token in enumerate(expanded):
            candidates = [(dp[t - 1, s], s)]
            if s >= 1:
                candidates.append((dp[t - 1, s - 1], s - 1))
            if s >= 2 and token != BLANK_ID and token != expanded[s - 2]:
                candidates.append((dp[t - 1, s - 2], s - 2))

            best_score, best_state = max(candidates, key=lambda item: float(item[0]))
            dp[t, s] = best_score + log_probs[t, token]
            back[t, s] = best_state

    final_states = [states - 1]
    if states >= 2:
        final_states.append(states - 2)
    final_state = max(final_states, key=lambda s: float(dp[-1, s]))
    best_score = float(dp[-1, final_state])

    state_path = [final_state]
    state = final_state
    for t in range(time_steps - 1, 0, -1):
        previous_state = int(back[t, state])
        if previous_state < 0:
            return {"possible": False, "reason": "no valid CTC path"}
        state = previous_state
        state_path.append(state)
    state_path.reverse()

    spans = []
    for target_position, token in enumerate(target_ids):
        state_index = 2 * target_position + 1
        frames = [t for t, s in enumerate(state_path) if s == state_index]
        spans.append({
            "target_position": target_position,
            "character_id": token,
            "character": CHARACTERS[token - 1],
            "start_timestep": min(frames) if frames else None,
            "end_timestep": max(frames) if frames else None,
            "num_frames": len(frames),
            "mean_character_probability": (
                float(log_probs[frames, token].exp().mean()) if frames else None
            ),
        })

    return {
        "possible": True,
        "best_path_log_probability": best_score,
        "state_path": state_path,
        "character_spans": spans,
    }


def pad_left(image: torch.Tensor, pixels: int) -> torch.Tensor:
    if pixels == 0:
        return image
    return F.pad(image, (pixels, 0, 0, 0), mode="constant", value=1.0)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[CRNNLayerNorm, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model = CRNNLayerNorm().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def analyze_one(
    model: CRNNLayerNorm,
    sample: dict,
    dataset_index: int,
    offsets: list[int],
    device: torch.device,
) -> dict[str, Any]:
    image = sample["image"]
    original_width = int(sample["width"])
    target_text = sample["text"]
    target_ids = encode_text(target_text)

    conditions = []
    for offset in offsets:
        # Offsets are constrained to multiples of four so the CNN time-axis
        # shift is integral and output_lengths(width) remains exact.
        if offset % 4:
            raise ValueError(f"Offset {offset} must be divisible by 4.")

        variant = pad_left(image, offset).unsqueeze(0).to(device)
        variant_width = torch.tensor([original_width + offset], dtype=torch.long)

        with torch.inference_mode():
            log_probs = model(variant, variant_width)[:, 0, :]
        valid_length = int(model.output_lengths(variant_width).item())
        log_probs = log_probs[:valid_length].detach().float()

        greedy_ids = ctc_collapse(log_probs.argmax(dim=-1).tolist())
        greedy_text = ids_to_text(greedy_ids)
        alignment = forced_ctc_viterbi(log_probs, target_ids)

        # Probability trace at each timestep for target symbols of interest.
        interesting_chars = ["Ü", "U", "I", "G", ".", ",", ";", ":"]
        traces = {}
        for char in interesting_chars:
            try:
                char_id = CHARACTERS.index(char) + 1
            except ValueError:
                continue
            traces[char] = log_probs[:, char_id].exp().cpu().tolist()

        conditions.append({
            "left_padding_px": offset,
            "input_width": original_width + offset,
            "valid_timesteps": valid_length,
            "reference": target_text,
            "prediction": greedy_text,
            "prediction_exact": greedy_text == target_text,
            "greedy_token_ids": greedy_ids,
            "greedy_raw_argmax_ids": log_probs.argmax(dim=-1).cpu().tolist(),
            "blank_argmax_ratio": float(
                (log_probs.argmax(dim=-1) == BLANK_ID).float().mean()
            ),
            "blank_probability_mean": float(log_probs[:, BLANK_ID].exp().mean()),
            "forced_alignment": alignment,
            "character_probability_traces": traces,
        })

    return {
        "dataset_index": dataset_index,
        "image": sample.get("image_path", None),
        "font": sample.get("font"),
        "font_size": sample.get("font_size"),
        "template_family_id": sample.get("template_family_id"),
        "reference": target_text,
        "conditions": conditions,
    }


def select_indices(dataset: OCRDataset, max_ue: int, max_punctuation: int, max_control: int) -> tuple[list[int], dict[str, list[int]]]:
    ue, punctuation, control = [], [], []
    for index, record in enumerate(dataset.samples):
        text = record.get("text", "")
        if text.startswith("Ü"):
            ue.append(index)
        elif any(char in text[:12] for char in ".,;:"):
            punctuation.append(index)
        elif text and text[0].isalpha():
            control.append(index)

    # Deterministic, spread-out selection for manageable first run.
    def evenly(items: list[int], limit: int) -> list[int]:
        if limit <= 0 or len(items) <= limit:
            return items
        positions = torch.linspace(0, len(items) - 1, steps=limit).round().long().tolist()
        return [items[position] for position in positions]

    groups = {
        "ue_initial": evenly(ue, max_ue),
        "punctuation_near_start": evenly(punctuation, max_punctuation),
        "normal_initial": evenly(control, max_control),
    }
    selected = list(dict.fromkeys(i for group in groups.values() for i in group))
    return selected, groups


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect CRNN CTC logits, greedy paths and forced alignments under left-padding interventions."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("ml/ocr/dataset/v3_3_2/rendered"))
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab/seed_456/layer_norm/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/ocr/results/v3_3_2/ctc_alignment_diagnostic"))
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 4, 8, 16])
    parser.add_argument("--max-ue", type=int, default=83)
    parser.add_argument("--max-punctuation", type=int, default=40)
    parser.add_argument("--max-control", type=int, default=40)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    labels_path = args.labels or (args.dataset_dir / "validation.jsonl")
    for required in (labels_path, args.checkpoint):
        if not required.exists():
            raise FileNotFoundError(
                f"Required path not found: {required}\n"
                "Run this script from the Nursery repository root or pass explicit paths."
            )

    if any(offset < 0 or offset % 4 for offset in args.offsets):
        raise ValueError("All offsets must be non-negative multiples of 4.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

    dataset = OCRDataset(labels_path, args.dataset_dir, image_height=64)
    selected, groups = select_indices(
        dataset, args.max_ue, args.max_punctuation, args.max_control
    )
    model, checkpoint = load_model(args.checkpoint, device)

    print("=" * 72)
    print("NURSERY OCR - CTC ALIGNMENT DIAGNOSTIC")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Checkpoint metadata: epoch={checkpoint.get('epoch')} step={checkpoint.get('step')} seed={checkpoint.get('seed')}")
    print(f"Dataset samples: {len(dataset)}")
    print(f"Selected: {len(selected)}")
    print(f"Groups: { {name: len(indices) for name, indices in groups.items()} }")
    print(f"Left-padding offsets: {args.offsets}")
    print()

    results = []
    for number, index in enumerate(selected, start=1):
        sample = dataset[index]
        # Include the exact manifest image path in output.
        sample["image_path"] = dataset.samples[index]["image"]
        result = analyze_one(model, sample, index, args.offsets, device)
        results.append(result)
        if number % 10 == 0 or number == len(selected):
            print(f"Processed {number}/{len(selected)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "ctc_alignment_diagnostic.json"
    csv_path = args.output_dir / "ctc_alignment_summary.csv"

    payload = {
        "experiment": "ctc_alignment_left_padding",
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": {
            key: checkpoint.get(key)
            for key in ("epoch", "step", "seed", "validation_loss")
            if key in checkpoint
        },
        "dataset": str(args.dataset_dir),
        "sample_count": len(dataset),
        "selected_groups": {key: values for key, values in groups.items()},
        "offsets": args.offsets,
        "notes": [
            "Left padding shifts the original glyph pixels without resizing them.",
            "Widths passed to the model include the added left padding.",
            "Offsets are multiples of four pixels to preserve integer CNN timestep shifts.",
            "Forced alignment is a Viterbi best-path alignment of the known reference, not a posterior marginal alignment.",
            "This is an inference-only diagnostic; no weights are updated.",
        ],
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "dataset_index", "group", "font", "font_size", "template_family_id",
            "left_padding_px", "reference", "prediction", "prediction_exact",
            "blank_argmax_ratio", "blank_probability_mean",
            "valid_timesteps", "alignment_log_probability",
        ])
        writer.writeheader()
        group_by_index = {
            index: group_name
            for group_name, indices in groups.items()
            for index in indices
        }
        for item in results:
            for condition in item["conditions"]:
                alignment = condition["forced_alignment"]
                writer.writerow({
                    "dataset_index": item["dataset_index"],
                    "group": group_by_index.get(item["dataset_index"], "unknown"),
                    "font": item.get("font"),
                    "font_size": item.get("font_size"),
                    "template_family_id": item.get("template_family_id"),
                    "left_padding_px": condition["left_padding_px"],
                    "reference": condition["reference"],
                    "prediction": condition["prediction"],
                    "prediction_exact": condition["prediction_exact"],
                    "blank_argmax_ratio": condition["blank_argmax_ratio"],
                    "blank_probability_mean": condition["blank_probability_mean"],
                    "valid_timesteps": condition["valid_timesteps"],
                    "alignment_log_probability": alignment.get("best_path_log_probability"),
                })

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


if __name__ == "__main__":
    main()
