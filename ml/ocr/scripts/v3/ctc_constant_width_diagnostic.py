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
    / "ctc_constant_width_diagnostic"
)

# Same validation example used in the previous CTC diagnostics.
SAMPLE_INDEX = 59

# Every offset must be divisible by four because the CNN downsamples
# the horizontal dimension by a factor of four.
LEFT_OFFSETS = [0, 4, 8, 16]

# Inspect the first output frames and top-k classes.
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


def ctc_greedy_decode(frame_ids: list[int]) -> list[int]:
    """Collapse repeated CTC labels and remove blank labels."""
    decoded: list[int] = []
    previous = None

    for token_id in frame_ids:
        if token_id != previous and token_id != BLANK_ID:
            decoded.append(token_id)
        previous = token_id

    return decoded


def levenshtein_distance(reference: str, prediction: str) -> int:
    """Character-level Levenshtein distance using O(min(n, m)) memory."""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference

    previous = list(range(len(prediction) + 1))

    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for col, pred_char in enumerate(prediction, start=1):
            substitution = previous[col - 1] + (ref_char != pred_char)
            deletion = previous[col] + 1
            insertion = current[col - 1] + 1
            current.append(min(substitution, deletion, insertion))
        previous = current

    return previous[-1]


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


def forced_ctc_viterbi(
    log_probs: torch.Tensor,
    target_ids: list[int],
) -> list[dict]:
    """
    Best-path CTC alignment constrained to the known reference.
    Returns the most likely timestep assigned to each target character.
    """
    time_steps, _ = log_probs.shape

    if time_steps == 0:
        raise ValueError("Model returned zero output timesteps.")
    if not target_ids:
        return []

    extended = [BLANK_ID]
    for token_id in target_ids:
        extended.extend([token_id, BLANK_ID])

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
        for state_index in range(states):
            candidates = [(scores[t - 1, state_index], state_index)]

            if state_index > 0:
                candidates.append(
                    (scores[t - 1, state_index - 1], state_index - 1)
                )

            if (
                state_index > 1
                and extended[state_index] != BLANK_ID
                and extended[state_index] != extended[state_index - 2]
            ):
                candidates.append(
                    (scores[t - 1, state_index - 2], state_index - 2)
                )

            best_score, best_state = max(
                candidates,
                key=lambda item: float(item[0]),
            )
            scores[t, state_index] = (
                best_score + log_probs[t, extended[state_index]]
            )
            back[t, state_index] = best_state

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
            raise RuntimeError("Forced-alignment backtracking failed.")
        state_path.append(state)

    state_path.reverse()

    aligned: list[dict] = []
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


def load_model() -> tuple[CRNNLayerNorm, dict]:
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

    return model, checkpoint


# ============================================================
# Main
# ============================================================

def main() -> None:
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    if not LEFT_OFFSETS:
        raise ValueError("LEFT_OFFSETS must not be empty.")
    if any(offset < 0 for offset in LEFT_OFFSETS):
        raise ValueError("Offsets must be non-negative.")
    if any(offset % 4 != 0 for offset in LEFT_OFFSETS):
        raise ValueError(
            "All offsets must be multiples of four to preserve "
            "the CNN's horizontal downsampling alignment."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if not 0 <= SAMPLE_INDEX < len(dataset):
        raise IndexError(
            f"SAMPLE_INDEX={SAMPLE_INDEX} outside dataset "
            f"of length {len(dataset)}"
        )

    sample = dataset[SAMPLE_INDEX]
    original_image = sample["image"].unsqueeze(0).to(DEVICE)
    reference = sample["text"]

    unknown = set(reference) - set(CHAR_TO_ID)
    if unknown:
        raise ValueError(
            f"Reference contains unsupported characters: {sorted(unknown)}"
        )

    target_ids = [CHAR_TO_ID[char] for char in reference]

    original_width = int(original_image.shape[-1])
    max_offset = max(LEFT_OFFSETS)
    canvas_width = original_width + max_offset

    model, checkpoint = load_model()

    # Every variant has exactly this same tensor width and the same
    # sequence length passed to the packed BiLSTM.
    constant_widths = torch.tensor(
        [canvas_width],
        dtype=torch.long,
        device=DEVICE,
    )
    expected_steps = int(model.output_lengths(constant_widths)[0].item())

    print("\n" + "=" * 78)
    print("NURSERY OCR - CTC CONSTANT-WIDTH POSITION DIAGNOSTIC")
    print("=" * 78)
    print("Dataset index:", SAMPLE_INDEX)
    print("Reference:", repr(reference))
    print("Original image width:", original_width)
    print("Constant canvas width:", canvas_width)
    print("Offsets:", LEFT_OFFSETS)
    print("Expected output timesteps:", expected_steps)
    print("All variants use the same canvas width and valid sequence length.")

    all_results: list[dict] = []

    with torch.inference_mode():
        for offset in LEFT_OFFSETS:
            right_padding = max_offset - offset

            # Constant-width canvas:
            # - shift the original image right by `offset` white pixels
            # - fill the remaining canvas on the right
            # - total width is always original_width + max_offset
            canvas = F.pad(
                original_image,
                (offset, right_padding, 0, 0),
                mode="constant",
                value=1.0,
            )

            if int(canvas.shape[-1]) != canvas_width:
                raise RuntimeError(
                    f"Canvas width mismatch: got {canvas.shape[-1]}, "
                    f"expected {canvas_width}"
                )

            log_probs_batch = model(canvas, constant_widths)
            log_probs = log_probs_batch[:, 0, :]
            valid_steps = expected_steps
            log_probs = log_probs[:valid_steps]
            probabilities = log_probs.exp()

            raw_ids = log_probs.argmax(dim=-1).tolist()
            decoded_ids = ctc_greedy_decode(raw_ids)
            prediction = "".join(ID_TO_CHAR[token] for token in decoded_ids)

            distance = levenshtein_distance(reference, prediction)
            cer = distance / max(len(reference), 1)

            blank_ratio = sum(
                token_id == BLANK_ID for token_id in raw_ids
            ) / max(len(raw_ids), 1)

            alignment = forced_ctc_viterbi(log_probs, target_ids)

            early_frames = []
            for timestep in range(min(EARLY_TIMESTEPS, valid_steps)):
                argmax_id = int(raw_ids[timestep])
                early_frames.append({
                    "timestep": timestep,
                    "argmax": token_label(argmax_id),
                    "argmax_probability": float(
                        probabilities[timestep, argmax_id].item()
                    ),
                    "top_k": topk_for_timestep(probabilities, timestep),
                })

            first_char_alignment = alignment[0] if alignment else None
            first_char_timestep = (
                first_char_alignment["timestep"]
                if first_char_alignment
                else None
            )

            first_char_topk = (
                topk_for_timestep(probabilities, first_char_timestep)
                if first_char_timestep is not None
                else []
            )

            # Record probabilities for the main competing initial glyphs
            # at timestep zero, plus the reference-constrained alignment.
            tracked_tokens = ["Ü", "G", "I", "V", " "]
            timestep_zero = {
                token: float(probabilities[0, CHAR_TO_ID[token]].item())
                for token in tracked_tokens
                if token in CHAR_TO_ID
            }

            result = {
                "dataset_index": SAMPLE_INDEX,
                "reference": reference,
                "prediction": prediction,
                "left_offset_px": offset,
                "right_padding_px": right_padding,
                "original_width": original_width,
                "canvas_width": canvas_width,
                "valid_timesteps": valid_steps,
                "greedy_exact": prediction == reference,
                "edit_distance": distance,
                "cer": cer,
                "blank_argmax_ratio": blank_ratio,
                "timestep_zero_tracked_probabilities": timestep_zero,
                "first_reference_character_alignment": first_char_alignment,
                "first_reference_character_top_k": first_char_topk,
                "early_timesteps": early_frames,
                "forced_alignment": alignment,
            }
            all_results.append(result)

            print("\n" + "-" * 78)
            print(
                f"OFFSET {offset:>2}px | right={right_padding:>2}px | "
                f"canvas={canvas_width}px | T={valid_steps}"
            )
            print("Prediction:", repr(prediction))
            print(
                f"CER: {cer:.4%} ({distance}/{len(reference)}) | "
                f"exact={prediction == reference} | "
                f"blank={blank_ratio:.2%}"
            )
            print(
                "t=0 probabilities:",
                ", ".join(
                    f"{token!r}={probability:.4f}"
                    for token, probability in timestep_zero.items()
                ),
            )

            if first_char_alignment:
                print(
                    "Forced-aligned first character:",
                    first_char_alignment["character"],
                    "at timestep",
                    first_char_alignment["timestep"],
                    "p=",
                    (
                        f"{first_char_alignment['character_probability']:.4f}"
                        if first_char_alignment["character_probability"] is not None
                        else "n/a"
                    ),
                )
                print(
                    "Top-k at aligned timestep:",
                    ", ".join(
                        f"{entry['token']}:{entry['probability']:.3f}"
                        for entry in first_char_topk
                    ),
                )

            print("First output frames:")
            for frame in early_frames[:12]:
                top = ", ".join(
                    f"{entry['token']}:{entry['probability']:.3f}"
                    for entry in frame["top_k"]
                )
                print(
                    f"t={frame['timestep']:>2} "
                    f"argmax={frame['argmax']!r:<9} "
                    f"p={frame['argmax_probability']:.3f} | {top}"
                )

    # Verify the experiment really held the sequence length constant.
    widths = {result["canvas_width"] for result in all_results}
    timesteps = {result["valid_timesteps"] for result in all_results}
    if len(widths) != 1 or len(timesteps) != 1:
        raise RuntimeError(
            "Control failure: canvas width or output sequence length varied."
        )

    json_path = OUTPUT_DIR / "ctc_constant_width_diagnostic.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset_index": SAMPLE_INDEX,
                "reference": reference,
                "checkpoint": str(CHECKPOINT_PATH),
                "checkpoint_epoch": checkpoint.get("epoch"),
                "checkpoint_step": checkpoint.get("step"),
                "checkpoint_seed": checkpoint.get("seed"),
                "original_width": original_width,
                "constant_canvas_width": canvas_width,
                "offsets": LEFT_OFFSETS,
                "constant_valid_timesteps": expected_steps,
                "top_k": TOP_K,
                "early_timesteps": EARLY_TIMESTEPS,
                "results": all_results,
                "notes": [
                    "Inference only; model weights are not modified.",
                    "Every variant has exactly the same input canvas width.",
                    "Every variant is passed the same width to the model, "
                    "so packed BiLSTM sequence length is constant.",
                    "The original image is shifted right by the selected "
                    "offset; remaining canvas pixels are white.",
                    "Offsets are multiples of four to preserve alignment "
                    "with the CNN's total horizontal downsampling factor.",
                    "Forced alignment is a Viterbi best path constrained "
                    "to the reference, not a posterior marginal.",
                    "This isolates horizontal image position from changes "
                    "in input width/sequence length, but does not by itself "
                    "identify which CNN or recurrent operation causes "
                    "any remaining position sensitivity.",
                ],
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = OUTPUT_DIR / "ctc_constant_width_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        fieldnames = [
            "left_offset_px",
            "right_padding_px",
            "canvas_width",
            "valid_timesteps",
            "prediction",
            "greedy_exact",
            "edit_distance",
            "cer",
            "blank_argmax_ratio",
            "t0_Ü_probability",
            "t0_G_probability",
            "t0_I_probability",
            "t0_V_probability",
            "t0_space_probability",
            "first_char_aligned_timestep",
            "first_char_aligned_probability",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in all_results:
            tracked = result["timestep_zero_tracked_probabilities"]
            first_char = result["first_reference_character_alignment"] or {}
            writer.writerow({
                "left_offset_px": result["left_offset_px"],
                "right_padding_px": result["right_padding_px"],
                "canvas_width": result["canvas_width"],
                "valid_timesteps": result["valid_timesteps"],
                "prediction": result["prediction"],
                "greedy_exact": result["greedy_exact"],
                "edit_distance": result["edit_distance"],
                "cer": result["cer"],
                "blank_argmax_ratio": result["blank_argmax_ratio"],
                "t0_Ü_probability": tracked.get("Ü"),
                "t0_G_probability": tracked.get("G"),
                "t0_I_probability": tracked.get("I"),
                "t0_V_probability": tracked.get("V"),
                "t0_space_probability": tracked.get(" "),
                "first_char_aligned_timestep": first_char.get("timestep"),
                "first_char_aligned_probability": first_char.get(
                    "character_probability"
                ),
            })

    print("\n" + "=" * 78)
    print("DIAGNOSTIC COMPLETED")
    print("JSON:", json_path)
    print("CSV: ", csv_path)
    print("Constant canvas width:", canvas_width)
    print("Constant valid timesteps:", expected_steps)
    print("=" * 78)


if __name__ == "__main__":
    main()
