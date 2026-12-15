from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUTPUT_DIR = ROOT_DIR / "ml/ocr/results/v3_3_2/feature_map_diagnostic"

TARGET_TEMPLATE = "nursing_20"
IMAGE_HEIGHT = 64
BATCH_SIZE = 1
SHIFTS = (0, 8)
MAX_PER_GROUP = 8
CONTROL_CHARS = {"D", "V", "R", "I"}
RANDOM_SEED = 456


def first_non_whitespace(text: str) -> str:
    return next((char for char in text if not char.isspace()), "")


def load_model(device: torch.device) -> CRNNLayerNorm:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Update CHECKPOINT_PATH in this script if necessary."
        )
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


def build_groups(dataset: OCRDataset) -> tuple[dict[str, list[int]], dict]:
    groups = {
        "A_nursing20_initial_UE": [],
        "B_other_templates_initial_UE": [],
        "C_nursing20_control_initial": [],
        "D_other_templates_control_initial": [],
    }
    available_first_chars = Counter()

    for index, sample in enumerate(dataset.samples):
        text = sample["text"]
        first = first_non_whitespace(text)
        template = sample.get("template_family_id", "unknown")
        available_first_chars[(template, first)] += 1

        is_target_template = template == TARGET_TEMPLATE
        is_ue = first == "Ü"
        is_control = first in CONTROL_CHARS

        if is_target_template and is_ue:
            groups["A_nursing20_initial_UE"].append(index)
        elif not is_target_template and is_ue:
            groups["B_other_templates_initial_UE"].append(index)
        elif is_target_template and is_control:
            groups["C_nursing20_control_initial"].append(index)
        elif not is_target_template and is_control:
            groups["D_other_templates_control_initial"].append(index)

    availability = {
        "group_counts": {name: len(indices) for name, indices in groups.items()},
        "nursing20_first_character_counts": {
            char: count
            for (template, char), count in sorted(available_first_chars.items())
            if template == TARGET_TEMPLATE
        },
        "control_characters": sorted(CONTROL_CHARS),
        "target_template": TARGET_TEMPLATE,
    }
    return groups, availability


def choose_examples(groups: dict[str, list[int]]) -> dict[str, list[int]]:
    # Deterministic, spread-out selection rather than taking only adjacent rows.
    rng = np.random.default_rng(RANDOM_SEED)
    chosen = {}
    for name, indices in groups.items():
        if len(indices) <= MAX_PER_GROUP:
            chosen[name] = list(indices)
        else:
            chosen[name] = sorted(
                rng.choice(indices, size=MAX_PER_GROUP, replace=False).tolist()
            )
    return chosen


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def save_heatmap(array: np.ndarray, title: str, path: Path,
                 xlabel: str = "CNN time step", ylabel: str = "Feature/channel"):
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(array, aspect="auto", interpolation="nearest", origin="lower")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_cnn_heatmap(cnn: np.ndarray, title: str, path: Path):
    # cnn shape: [channels, height, time]
    # Keep channels and height visible; average only channels for spatial map.
    spatial = np.mean(np.abs(cnn), axis=0)  # [height, time]
    save_heatmap(
        spatial, title, path,
        xlabel="CNN time step (horizontal)",
        ylabel="CNN feature-map height",
    )


def main() -> None:
    for path in (DATASET_DIR, VALIDATION_LABELS, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    heatmap_dir = OUTPUT_DIR / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = OCRDataset(
        labels_path=VALIDATION_LABELS,
        images_dir=DATASET_DIR,
        image_height=IMAGE_HEIGHT,
    )
    groups, availability = build_groups(dataset)
    chosen = choose_examples(groups)

    print("\nGROUP AVAILABILITY")
    print("=" * 72)
    for name, indices in groups.items():
        print(f"{name:38s}: {len(indices):4d} available, "
              f"{len(chosen[name]):2d} selected")

    (OUTPUT_DIR / "group_availability.json").write_text(
        json.dumps(availability, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    selected_records = []
    for group_name, indices in chosen.items():
        for index in indices:
            selected_records.append({
                "group": group_name,
                "dataset_index": index,
            })

    selected_records.sort(key=lambda item: (item["group"], item["dataset_index"]))
    selected_indices = [item["dataset_index"] for item in selected_records]
    record_by_index = {item["dataset_index"]: item for item in selected_records}

    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )
    model = load_model(device)

    captured: dict[str, torch.Tensor] = {}

    def output_hook(name: str):
        def hook(_module, _inputs, output):
            captured[name] = output.detach()
        return hook

    def classifier_input_hook(_module, inputs):
        captured["lstm_output"] = inputs[0].detach()

    handles = [
        model.cnn.register_forward_hook(output_hook("cnn")),
        model.projection.register_forward_hook(output_hook("projection")),
        model.sequence_norm.register_forward_hook(output_hook("layer_norm")),
        model.classifier.register_forward_pre_hook(classifier_input_hook),
        model.classifier.register_forward_hook(output_hook("logits")),
    ]

    all_arrays = {}
    rows = []
    try:
        with torch.inference_mode():
            for batch in loader:
                image = batch["images"].to(device)
                width = batch["widths"]
                reference = batch["texts"][0]
                dataset_index = selected_indices[len(rows) // (len(SHIFTS))]
                record = record_by_index[dataset_index]
                group_name = record["group"]
                sample = dataset.samples[dataset_index]

                for shift in SHIFTS:
                    if shift:
                        shifted_image = F.pad(
                            image, (shift, 0, 0, 0),
                            mode="constant", value=1.0,
                        )
                        shifted_width = width + shift
                    else:
                        shifted_image = image
                        shifted_width = width

                    captured.clear()
                    log_probs = model(shifted_image, shifted_width)
                    valid_steps = int(
                        model.output_lengths(shifted_width)[0].item()
                    )
                    prediction = ctc_greedy_decode(
                        log_probs, torch.tensor([valid_steps])
                    )[0]
                    probs = log_probs[:valid_steps, 0, :].exp()

                    # Full feature tensors for this sample and shift.
                    cnn = captured["cnn"][0, :, :, :valid_steps].cpu().numpy()
                    projection = captured["projection"][0, :, 0, :valid_steps].cpu().numpy()
                    layer_norm = captured["layer_norm"][0, :valid_steps, :].cpu().numpy()
                    lstm_output = captured["lstm_output"][0, :valid_steps, :].cpu().numpy()
                    logits = captured["logits"][0, :valid_steps, :].cpu().numpy()
                    probabilities = probs.cpu().numpy()

                    key = f"{safe_name(group_name)}_idx{dataset_index}_shift{shift}"
                    all_arrays[f"{key}_cnn"] = cnn
                    all_arrays[f"{key}_projection"] = projection
                    all_arrays[f"{key}_layer_norm"] = layer_norm
                    all_arrays[f"{key}_lstm_output"] = lstm_output
                    all_arrays[f"{key}_logits"] = logits
                    all_arrays[f"{key}_probabilities"] = probabilities

                    # Heatmaps: spatial CNN map and channel/time maps downstream.
                    save_cnn_heatmap(
                        cnn,
                        f"{group_name} | idx {dataset_index} | shift {shift}px | CNN",
                        heatmap_dir / f"{key}_cnn.png",
                    )
                    save_heatmap(
                        projection,
                        f"{group_name} | idx {dataset_index} | shift {shift}px | Projection",
                        heatmap_dir / f"{key}_projection.png",
                    )
                    save_heatmap(
                        layer_norm.T,
                        f"{group_name} | idx {dataset_index} | shift {shift}px | LayerNorm",
                        heatmap_dir / f"{key}_layer_norm.png",
                        ylabel="Normalized feature",
                    )
                    save_heatmap(
                        lstm_output.T,
                        f"{group_name} | idx {dataset_index} | shift {shift}px | LSTM output",
                        heatmap_dir / f"{key}_lstm.png",
                        ylabel="LSTM feature",
                    )

                    # Probabilities for selected classes + blank, per time step.
                    selected_classes = ["<blank>", "Ü", "G", "I", "V", "D", "R"]
                    class_ids = [0 if char == "<blank>" else CHARACTERS.index(char) + 1
                                 for char in selected_classes]
                    class_matrix = probabilities[:, class_ids].T
                    save_heatmap(
                        class_matrix,
                        f"{group_name} | idx {dataset_index} | shift {shift}px | CTC classes",
                        heatmap_dir / f"{key}_ctc.png",
                        xlabel="CTC time step",
                        ylabel="Class: blank, Ü, G, I, V, D, R",
                    )

                    top_path_ids = probabilities.argmax(axis=1)
                    top_path = [
                        "<blank>" if token == 0 else CHARACTERS[token - 1]
                        for token in top_path_ids
                    ]
                    rows.append({
                        "group": group_name,
                        "dataset_index": dataset_index,
                        "template_family_id": sample.get("template_family_id", ""),
                        "font": sample.get("font", ""),
                        "font_size": sample.get("font_size", ""),
                        "shift_px": shift,
                        "reference": reference,
                        "prediction": prediction,
                        "reference_first_char": first_non_whitespace(reference),
                        "prediction_first_char": first_non_whitespace(prediction),
                        "first_char_correct": (
                            first_non_whitespace(reference)
                            == first_non_whitespace(prediction)
                        ),
                        "valid_time_steps": valid_steps,
                        "cnn_shape": str(tuple(cnn.shape)),
                        "projection_shape": str(tuple(projection.shape)),
                        "layer_norm_shape": str(tuple(layer_norm.shape)),
                        "lstm_output_shape": str(tuple(lstm_output.shape)),
                        "top_ctc_path": "".join(top_path),
                    })
    finally:
        for handle in handles:
            handle.remove()

    npz_path = OUTPUT_DIR / "full_feature_tensors.npz"
    np.savez_compressed(npz_path, **all_arrays)

    csv_path = OUTPUT_DIR / "sample_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate first-character accuracy by group and shift.
    summary = {
        "checkpoint": str(CHECKPOINT_PATH),
        "dataset": str(VALIDATION_LABELS),
        "target_template": TARGET_TEMPLATE,
        "shifts_px": list(SHIFTS),
        "groups": availability["group_counts"],
        "selected_per_group": {name: len(indices) for name, indices in chosen.items()},
        "results": {},
        "files": {
            "feature_tensors": str(npz_path),
            "predictions": str(csv_path),
            "heatmaps": str(heatmap_dir),
        },
        "note": (
            "Feature tensors are stored in full. CNN heatmaps average absolute "
            "activation across channels for spatial overview; NPZ preserves all "
            "channels. CTC time steps are not exact character alignments."
        ),
    }

    for group_name in groups:
        summary["results"][group_name] = {}
        for shift in SHIFTS:
            subset_rows = [
                row for row in rows
                if row["group"] == group_name and row["shift_px"] == shift
            ]
            if subset_rows:
                summary["results"][group_name][str(shift)] = {
                    "samples": len(subset_rows),
                    "first_char_accuracy": sum(
                        row["first_char_correct"] for row in subset_rows
                    ) / len(subset_rows),
                }

    json_path = OUTPUT_DIR / "diagnostic_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nDIAGNOSTIC COMPLETE")
    print("=" * 72)
    for group_name, shift_results in summary["results"].items():
        print(f"\n{group_name}")
        if not shift_results:
            print("  No samples available.")
        for shift, result in shift_results.items():
            print(
                f"  shift={shift:>2}px | n={result['samples']:2d} "
                f"| first-char accuracy={result['first_char_accuracy']:.2%}"
            )

    print(f"\nSummary: {json_path}")
    print(f"Predictions: {csv_path}")
    print(f"Full feature tensors: {npz_path}")
    print(f"Heatmaps: {heatmap_dir}")


if __name__ == "__main__":
    main()
