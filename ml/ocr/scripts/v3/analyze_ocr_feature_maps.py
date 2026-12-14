from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm
from ml.ocr.models.decoder import ctc_greedy_decode


ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml/ocr/dataset/v3_3_2/rendered"
VALIDATION_LABELS = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = (
    ROOT_DIR
    / "ml/ocr/checkpoints/v3_3_2/multi_seed_normalization_ab/"
    "seed_456/layer_norm/best_model.pt"
)
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/feature_map_analysis"

IMAGE_HEIGHT = 64
BATCH_SIZE = 1
SHIFTS = (0, 4, 8, 12)
MAX_CONTROL_SAMPLES = 20
TARGET_TEMPLATE = "nursing_20"


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def load_model(device: torch.device) -> CRNNLayerNorm:
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError("Checkpoint does not contain model_state_dict.")

    saved_characters = checkpoint.get("characters")
    if saved_characters is not None and list(saved_characters) != CHARACTERS:
        raise ValueError("Checkpoint charset differs from current CHARACTERS.")

    model = CRNNLayerNorm(num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


def main() -> None:
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )

    # All initial-Ü examples in nursing_20, plus a small same-template
    # control group whose first character is D/V/R/I.
    target_indices = []
    control_indices = []
    for index, sample in enumerate(dataset.samples):
        if sample.get("template_family_id") != TARGET_TEMPLATE:
            continue
        first = first_non_whitespace(sample["text"])
        if first == "Ü":
            target_indices.append(index)
        elif first in {"D", "V", "R", "I"}:
            control_indices.append(index)

    control_indices = control_indices[:MAX_CONTROL_SAMPLES]
    selected_indices = target_indices + control_indices
    if not target_indices:
        raise RuntimeError(
            f"No initial-Ü samples found in template {TARGET_TEMPLATE!r}."
        )

    print(
        f"Selected {len(target_indices)} initial-Ü samples and "
        f"{len(control_indices)} controls from {TARGET_TEMPLATE}."
    )

    subset = Subset(dataset, selected_indices)
    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    model = load_model(device)
    captured: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def hook(_module, _inputs, output):
            captured[name] = output.detach()
        return hook

    handles = [
        model.cnn.register_forward_hook(capture("cnn")),
        model.projection.register_forward_hook(capture("projection")),
        model.sequence_norm.register_forward_hook(capture("sequence_norm")),
        model.classifier.register_forward_hook(capture("logits")),
    ]

    rows = []
    activation_arrays = {}
    selected_cursor = 0
    ue_index = CHARACTERS.index("Ü") + 1  # CTC blank occupies class 0.

    try:
        with torch.inference_mode():
            for batch in loader:
                image = batch["images"].to(device)
                width = batch["widths"]
                reference = batch["texts"][0]
                dataset_index = selected_indices[selected_cursor]
                source = dataset.samples[dataset_index]
                template = source.get("template_family_id", "unknown")
                first_ref = first_non_whitespace(reference)
                sample_type = "initial_Ü" if first_ref == "Ü" else "control"

                for shift in SHIFTS:
                    if shift:
                        shifted = F.pad(
                            image, (shift, 0, 0, 0),
                            mode="constant", value=1.0,
                        )
                        shifted_width = width + shift
                    else:
                        shifted = image
                        shifted_width = width

                    captured.clear()
                    log_probs = model(shifted, shifted_width)
                    input_length = int(
                        model.output_lengths(shifted_width)[0].item()
                    )
                    prediction = ctc_greedy_decode(
                        log_probs, torch.tensor([input_length])
                    )[0]

                    # CNN: [1,128,16,T]; projection: [1,256,1,T]
                    # Save compact time profiles plus class evidence.
                    cnn = captured["cnn"][0, :, :, :input_length]
                    projection = captured["projection"][0, :, 0, :input_length]
                    sequence = captured["sequence_norm"][0, :input_length, :]
                    logits = captured["logits"][:input_length, 0, :]
                    probs = log_probs[:input_length, 0, :].exp()

                    cnn_energy = cnn.abs().mean(dim=(0, 1)).cpu().numpy()
                    projection_energy = (
                        projection.abs().mean(dim=0).cpu().numpy()
                    )
                    sequence_energy = (
                        sequence.abs().mean(dim=1).cpu().numpy()
                    )
                    ue_probability = probs[:, ue_index].cpu().numpy()
                    top_ids = probs.argmax(dim=1).cpu().numpy()
                    top_chars = [
                        "<blank>" if token == 0 else CHARACTERS[token - 1]
                        for token in top_ids
                    ]

                    key = f"sample_{dataset_index}_shift_{shift}"
                    activation_arrays[f"{key}_cnn_energy"] = cnn_energy
                    activation_arrays[f"{key}_projection_energy"] = projection_energy
                    activation_arrays[f"{key}_sequence_energy"] = sequence_energy
                    activation_arrays[f"{key}_ue_probability"] = ue_probability
                    activation_arrays[f"{key}_top_class_ids"] = top_ids

                    rows.append({
                        "dataset_index": dataset_index,
                        "sample_type": sample_type,
                        "template_family_id": template,
                        "font": source.get("font", ""),
                        "font_size": source.get("font_size", ""),
                        "shift_px": shift,
                        "reference": reference,
                        "prediction": prediction,
                        "reference_first_char": first_ref,
                        "prediction_first_char": first_non_whitespace(prediction),
                        "first_char_correct": (
                            first_ref == first_non_whitespace(prediction)
                        ),
                        "cnn_time_steps": int(cnn.shape[-1]),
                        "max_ue_probability": float(ue_probability.max()),
                        "mean_ue_probability": float(ue_probability.mean()),
                        "max_ue_probability_step": int(ue_probability.argmax()),
                        "cnn_energy_peak_step": int(cnn_energy.argmax()),
                        "projection_energy_peak_step": int(
                            projection_energy.argmax()
                        ),
                        "top_path": "".join(top_chars),
                    })

                selected_cursor += 1
    finally:
        for handle in handles:
            handle.remove()

    csv_path = OUTPUT_DIR / "feature_map_sample_analysis.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    npz_path = OUTPUT_DIR / "feature_map_time_profiles.npz"
    np.savez_compressed(npz_path, **activation_arrays)

    # Compact summary grouped by shift and sample type.
    summary = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),
        "template": TARGET_TEMPLATE,
        "initial_ue_samples": len(target_indices),
        "control_samples": len(control_indices),
        "shifts_px": list(SHIFTS),
        "interpretation_note": (
            "CNN/projection/sequence energy profiles and per-time-step Ü "
            "probabilities are diagnostics, not character-level localization. "
            "CTC time steps are not directly aligned to character boundaries."
        ),
        "results": {},
    }

    for shift in SHIFTS:
        summary["results"][str(shift)] = {}
        for sample_type in ("initial_Ü", "control"):
            group = [
                row for row in rows
                if row["shift_px"] == shift and row["sample_type"] == sample_type
            ]
            if not group:
                continue
            summary["results"][str(shift)][sample_type] = {
                "samples": len(group),
                "first_char_accuracy": sum(
                    row["first_char_correct"] for row in group
                ) / len(group),
                "mean_max_ue_probability": float(np.mean([
                    row["max_ue_probability"] for row in group
                ])),
                "mean_ue_probability": float(np.mean([
                    row["mean_ue_probability"] for row in group
                ])),
            }

    json_path = OUTPUT_DIR / "feature_map_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nFEATURE-MAP / CTC EVIDENCE ANALYSIS")
    print("=" * 76)
    for shift in SHIFTS:
        print(f"\nShift {shift}px")
        for sample_type, result in summary["results"][str(shift)].items():
            print(
                f"  {sample_type:10s} | n={result['samples']:2d} "
                f"| first-char={result['first_char_accuracy']:.2%} "
                f"| mean max P(Ü)={result['mean_max_ue_probability']:.4f}"
            )

    print(f"\nCSV: {csv_path}")
    print(f"NPZ: {npz_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
