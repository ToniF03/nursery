from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ml.ocr.config.charset import (
    BLANK_ID,
    CHAR_TO_ID,
    ID_TO_CHAR,
    NUM_CLASSES,
)
from ml.ocr.data_loader import OCRDataset
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"

CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab"
    / "seed_456/layer_norm/best_model.pt"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "ml/ocr/results/v3_3_2"
    / "ctc_top5_diagnostic"
)

# The previously investigated Ü-initial sample.
SAMPLE_INDEX = 59

# Must remain multiples of four to align with the CNN's total
# horizontal downsampling factor.
LEFT_PADDING_OFFSETS = [0, 4, 8, 16]

# Inspect the first N model output steps in detail.
EARLY_TIMESTEPS = 32
TOP_K = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Helpers
# ============================================================

def token_label(token_id: int) -> str:
    if token_id == BLANK_ID:
        return "<BLANK>"
    return ID_TO_CHAR.get(token_id, f"<UNKNOWN:{token_id}>")


def ctc_greedy_decode_ids(frame_ids: list[int]) -> list[int]:
    """Apply CTC collapse: remove repeats, then blanks."""
    decoded = []
    previous = None

    for token in frame_ids:
        if token != previous and token != BLANK_ID:
            decoded.append(token)
        previous = token

    return decoded


def forced_ctc_viterbi(
    log_probs: torch.Tensor,
    target_ids: list[int],
) -> list[dict]:
    """
    Best-path CTC alignment for a known target.

    log_probs: [T, C], already restricted to valid timesteps.
    Returns one record per target character with its aligned timestep
    and the probability assigned to that character at that timestep.
    """
    time_steps, _ = log_probs.shape

    if not target_ids:
        return []

    extended = [BLANK_ID]
    for token in target_ids:
        extended.extend([token, BLANK_ID])

    states = len(extended)
    neg_inf = float("-inf")

    scores = torch.full(
        (time_steps, states),
        neg_inf,
        dtype=log_probs.dtype,
        device=log_probs.device,
    )
    back = torch.full(
        (time_steps, states),
        -1,
        dtype=torch.long,
        device=log_probs.device,
    )

    scores[0, 0] = log_probs[0, BLANK_ID]
    if states > 1:
        scores[0, 1] = log_probs[0, extended[1]]

    for t in range(1, time_steps):
        for s in range(states):
            candidates = [(scores[t - 1, s], s)]

            if s > 0:
                candidates.append((scores[t - 1, s - 1], s - 1))

            if (
                s > 1
                and extended[s] != BLANK_ID
                and extended[s] != extended[s - 2]
            ):
                candidates.append((scores[t - 1, s - 2], s - 2))

            best_score, best_state = max(
                candidates,
                key=lambda item: float(item[0]),
            )
            scores[t, s] = best_score + log_probs[t, extended[s]]
            back[t, s] = best_state

    if states == 1:
        final_state = 0
    else:
        final_state = (
            states - 1
            if scores[-1, states - 1] >= scores[-1, states - 2]
            else states - 2
        )

    state_path = [final_state]
    state = final_state

    for t in range(time_steps - 1, 0, -1):
        state = int(back[t, state].item())
        if state < 0:
            raise RuntimeError("Forced alignment backtracking failed.")
        state_path.append(state)

    state_path.reverse()

    aligned = []
    for target_position, token_id in enumerate(target_ids):
        state_id = 2 * target_position + 1
        frames = [
            t for t, path_state in enumerate(state_path)
            if path_state == state_id
        ]

        if not frames:
            aligned.append({
                "target_position": target_position,
                "character": token_label(token_id),
                "timestep": None,
                "character_probability": None,
            })
            continue

        # Use the frame with the highest target-character probability
        # among frames assigned to this target state.
        best_t = max(
            frames,
            key=lambda t: float(log_probs[t, token_id]),
        )

        aligned.append({
            "target_position": target_position,
            "character": token_label(token_id),
            "timestep": best_t,
            "character_probability": float(
                log_probs[best_t, token_id].exp().item()
            ),
        })

    return aligned


def topk_for_timestep(
    probabilities: torch.Tensor,
    timestep: int,
) -> list[dict]:
    values, indices = torch.topk(
        probabilities[timestep],
        k=min(TOP_K, probabilities.shape[-1]),
    )

    return [
        {
            "token_id": int(token_id.item()),
            "token": token_label(int(token_id.item())),
            "probability": float(value.item()),
        }
        for value, token_id in zip(values, indices)
    ]


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = CRNNLayerNorm(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Epoch:", checkpoint.get("epoch", "unknown"))
    print("Step:", checkpoint.get("step", "unknown"))
    print("Seed:", checkpoint.get("seed", "unknown"))
    print("Device:", DEVICE)

    return model


# ============================================================
# Main
# ============================================================

def main():
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if SAMPLE_INDEX < 0 or SAMPLE_INDEX >= len(dataset):
        raise IndexError(
            f"SAMPLE_INDEX={SAMPLE_INDEX} outside dataset "
            f"of length {len(dataset)}"
        )

    sample = dataset[SAMPLE_INDEX]
    image = sample["image"].unsqueeze(0).to(DEVICE)
    reference = sample["text"]

    unknown = set(reference) - set(CHAR_TO_ID)
    if unknown:
        raise ValueError(f"Reference contains unsupported characters: {unknown}")

    target_ids = [CHAR_TO_ID[char] for char in reference]

    model = load_model()

    print("\n" + "=" * 78)
    print("NURSERY OCR - CTC TOP-5 / TIMESTEP DIAGNOSTIC")
    print("=" * 78)
    print("Dataset index:", SAMPLE_INDEX)
    print("Reference:", repr(reference))
    print("Image shape:", tuple(image.shape))
    print("Target length:", len(target_ids))
    print("Offsets:", LEFT_PADDING_OFFSETS)

    all_results = []

    with torch.inference_mode():
        for offset in LEFT_PADDING_OFFSETS:
            padded = F.pad(
                image,
                (offset, 0, 0, 0),
                mode="constant",
                value=1.0,
            )
            width = torch.tensor(
                [image.shape[-1] + offset],
                dtype=torch.long,
                device=DEVICE,
            )

            # CRNNLayerNorm returns [T, B, C] log probabilities.
            log_probs = model(padded, width)[:, 0, :]
            valid_steps = int(model.output_lengths(width)[0].item())
            log_probs = log_probs[:valid_steps]
            probabilities = log_probs.exp()

            raw_ids = log_probs.argmax(dim=-1).tolist()
            greedy_ids = ctc_greedy_decode_ids(raw_ids)
            greedy_text = "".join(
                ID_TO_CHAR[token] for token in greedy_ids
            )

            alignment = forced_ctc_viterbi(
                log_probs,
                target_ids,
            )

            timestep_records = []
            for t in range(min(EARLY_TIMESTEPS, valid_steps)):
                argmax_id = int(raw_ids[t])
                timestep_records.append({
                    "timestep": t,
                    "argmax_id": argmax_id,
                    "argmax": token_label(argmax_id),
                    "argmax_probability": float(
                        probabilities[t, argmax_id].item()
                    ),
                    "top_k": topk_for_timestep(probabilities, t),
                })

            # Focused view: first 12 target characters and their
            # forced-aligned model timesteps.
            aligned_topk = []
            for item in alignment[:12]:
                t = item["timestep"]
                record = dict(item)

                if t is not None:
                    record["top_k_at_aligned_timestep"] = (
                        topk_for_timestep(probabilities, t)
                    )

                aligned_topk.append(record)

            blank_ratio = sum(
                token == BLANK_ID for token in raw_ids
            ) / max(len(raw_ids), 1)

            result = {
                "dataset_index": SAMPLE_INDEX,
                "reference": reference,
                "left_padding_px": offset,
                "input_width": int(width.item()),
                "valid_timesteps": valid_steps,
                "greedy_prediction": greedy_text,
                "greedy_exact": greedy_text == reference,
                "blank_argmax_ratio": blank_ratio,
                "early_timesteps": timestep_records,
                "forced_alignment_first_12": aligned_topk,
                "forced_alignment": alignment,
            }
            all_results.append(result)

            print("\n" + "-" * 78)
            print(
                f"LEFT PADDING: {offset}px | "
                f"timesteps={valid_steps} | "
                f"blank={blank_ratio:.2%}"
            )
            print("Greedy:", repr(greedy_text))
            print("\nFirst output timesteps:")
            print("t | argmax | p(argmax) | top-5")
            for row in timestep_records[:20]:
                top = ", ".join(
                    f"{entry['token']}:{entry['probability']:.3f}"
                    for entry in row["top_k"]
                )
                print(
                    f"{row['timestep']:>2} | "
                    f"{row['argmax']!r:<8} | "
                    f"{row['argmax_probability']:.3f}     | {top}"
                )

            print("\nForced alignment: first 12 reference characters")
            for item in aligned_topk:
                if item["timestep"] is None:
                    print(
                        f"{item['target_position']:>2} "
                        f"{item['character']!r}: no aligned timestep"
                    )
                    continue

                top = ", ".join(
                    f"{entry['token']}:{entry['probability']:.3f}"
                    for entry in item["top_k_at_aligned_timestep"]
                )
                print(
                    f"{item['target_position']:>2} "
                    f"{item['character']!r} -> t={item['timestep']:>3} "
                    f"(p={item['character_probability']:.3f}) | {top}"
                )

    json_path = OUTPUT_DIR / "ctc_top5_diagnostic.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "sample_index": SAMPLE_INDEX,
                "reference": reference,
                "offsets": LEFT_PADDING_OFFSETS,
                "top_k": TOP_K,
                "early_timesteps": EARLY_TIMESTEPS,
                "results": all_results,
                "notes": [
                    "Inference only; model weights are not modified.",
                    "Top-k values are posterior probabilities at individual timesteps.",
                    "Forced alignment is a Viterbi best path constrained to the reference.",
                    "Forced alignment probabilities are not posterior marginals.",
                    "Left padding changes both image position and valid sequence length.",
                ],
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = OUTPUT_DIR / "ctc_top5_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "left_padding_px",
                "target_position",
                "character",
                "aligned_timestep",
                "character_probability",
            ],
        )
        writer.writeheader()

        for result in all_results:
            for item in result["forced_alignment"]:
                writer.writerow({
                    "left_padding_px": result["left_padding_px"],
                    "target_position": item["target_position"],
                    "character": item["character"],
                    "aligned_timestep": item["timestep"],
                    "character_probability": item["character_probability"],
                })

    print("\n" + "=" * 78)
    print("DIAGNOSTIC COMPLETED")
    print("JSON:", json_path)
    print("CSV: ", csv_path)
    print("=" * 78)


if __name__ == "__main__":
    main()
