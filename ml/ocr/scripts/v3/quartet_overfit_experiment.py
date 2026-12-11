from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import NORMALIZATION_VERSION
from ml.ocr.checkpoint_utils import save_checkpoint


# ==================================================
# Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
LABELS_PATH = DATASET_DIR / "train.jsonl"

OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2" / "quartet_experiment"

# Group 1 deliberately repeats the previously tested four-sample set.
# The remaining twelve samples are split into three additional quartets.
GROUPS = {
    "group_1_known_quartet": [4, 2, 3, 6],
    "group_2": [0, 12, 5274, 2085],
    "group_3": [5660, 3222, 2991, 4822],
    "group_4": [791, 3620, 6707, 3387],
}

BATCH_SIZE = 4
MAX_STEPS = 5000
LEARNING_RATE = 0.001
GRADIENT_CLIP = 5.0
EVALUATION_INTERVAL = 250
SEED = 42


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# Metrics
# ==================================================

def edit_distance(reference: str, hypothesis: str) -> int:
    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = previous_row[j - 1] + (ref_char != hyp_char)
            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1
            current_row.append(min(substitution, deletion, insertion))

        previous_row = current_row

    return previous_row[-1]


@torch.no_grad()
def evaluate(model, batch: dict, device: torch.device) -> dict:
    model.eval()

    images = batch["images"].to(device)
    widths = batch["widths"]
    targets = batch["texts"]

    log_probs = model(images, widths)
    input_lengths = model.output_lengths(widths)

    predictions = ctc_greedy_decode(log_probs, input_lengths)

    total_errors = 0
    total_characters = 0
    exact_matches = 0
    examples = []

    for target, prediction in zip(targets, predictions):
        errors = edit_distance(target, prediction)
        total_errors += errors
        total_characters += len(target)
        exact_matches += int(target == prediction)

        examples.append({
            "target": target,
            "prediction": prediction,
            "errors": errors,
            "exact": target == prediction,
        })

    cer = total_errors / max(1, total_characters)

    # Evaluate CTC loss without updating model parameters.
    targets_tensor = batch["targets"].to(device)
    target_lengths = batch["target_lengths"]

    loss = OCRCTCLoss().to(device)(
        log_probs,
        targets_tensor,
        widths,
        target_lengths,
    )

    return {
        "cer": cer,
        "exact_matches": exact_matches,
        "sample_count": len(targets),
        "loss": float(loss.item()),
        "examples": examples,
    }


# ==================================================
# One independent quartet experiment
# ==================================================

def run_group(
    group_name: str,
    sample_indices: list[int],
    dataset: OCRDataset,
    device: torch.device,
) -> dict:
    print("\n" + "=" * 76)
    print(f"{group_name.upper()} — indices: {sample_indices}")
    print("=" * 76)

    # Reset to the same initialization seed for a fairer comparison
    # between groups. Every group still gets a completely new model.
    set_seed(SEED)

    subset = Subset(dataset, sample_indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    if len(loader) != 1:
        raise RuntimeError(
            f"{group_name}: expected exactly one batch, got {len(loader)}."
        )

    batch = next(iter(loader))

    # Print the exact samples and check CTC feasibility before training.
    print("\nSelected samples:")
    target_offset = 0
    for index, text, width, target_length in zip(
        sample_indices,
        batch["texts"],
        batch["widths"].tolist(),
        batch["target_lengths"].tolist(),
    ):
        input_steps = int(CRNN.output_lengths(torch.tensor([width])).item())
        target = batch["targets"][
            target_offset:target_offset + target_length
        ].tolist()
        target_offset += target_length

        repeated_neighbors = sum(a == b for a, b in zip(target, target[1:]))
        minimum_steps = target_length + repeated_neighbors

        print(
            f"  Index {index:5d} | width {width:4d} | "
            f"time steps {input_steps:3d} | required {minimum_steps:3d} | "
            f"text: {text!r}"
        )

        if input_steps < minimum_steps:
            raise ValueError(
                f"{group_name}, sample {index}: CTC requires "
                f"{minimum_steps} steps but only {input_steps} are available."
            )

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    model = CRNN().to(device)
    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    group_dir = OUTPUT_DIR / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    best_cer = float("inf")
    best_step = 0
    best_loss = float("inf")
    history = []

    print("\nInitial evaluation:")
    initial = evaluate(model, batch, device)
    print(
        f"  Loss: {initial['loss']:.4f} | CER: {initial['cer']:.2%} | "
        f"Exact: {initial['exact_matches']}/{initial['sample_count']}"
    )

    print(f"\nTraining for {MAX_STEPS} optimizer steps...")

    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        log_probs = model(images, widths)
        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"{group_name}: non-finite loss at step {step}: {loss.item()}"
            )

        loss.backward()

        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        if step % EVALUATION_INTERVAL == 0 or step == 1 or step == MAX_STEPS:
            metrics = evaluate(model, batch, device)

            row = {
                "step": step,
                "train_loss": float(loss.item()),
                "evaluation_loss": metrics["loss"],
                "cer": metrics["cer"],
                "exact_matches": metrics["exact_matches"],
                "grad_norm": float(grad_norm.item()),
            }
            history.append(row)

            print(
                f"\nStep {step:4d}/{MAX_STEPS} "
                f"| Train loss: {loss.item():.4f} "
                f"| Eval loss: {metrics['loss']:.4f} "
                f"| CER: {metrics['cer']:.2%} "
                f"| Exact: {metrics['exact_matches']}/4 "
                f"| Grad norm: {float(grad_norm):.4f}"
            )

            for number, example in enumerate(metrics["examples"], start=1):
                print(f"  [{number}] Target: {example['target']!r}")
                print(f"       Pred.: {example['prediction']!r}")

            if metrics["cer"] < best_cer:
                best_cer = metrics["cer"]
                best_step = step
                best_loss = metrics["loss"]

                save_checkpoint(
                    group_dir / "best_model.pt",
                    model=model,
                    optimizer=optimizer,
                    metadata={
                        "experiment": "v3_3_2_quartet_overfit",
                        "dataset_version": "v3_3_2",
                        "group": group_name,
                        "seed": SEED,
                        "step": step,
                        "sample_indices": list(sample_indices),
                        "texts": list(batch["texts"]),
                        "cer": metrics["cer"],
                        "best_cer": metrics["cer"],
                        "exact_matches": metrics["exact_matches"],
                        "evaluation_loss": metrics["loss"],
                        "normalization_version": NORMALIZATION_VERSION,
                    },
                )

                print("  -> Best checkpoint saved.")

    # Save the final state separately; do not confuse it with the best CER state.
    final_metrics = evaluate(model, batch, device)

    save_checkpoint(
        group_dir / "final_model.pt",
        model=model,
        optimizer=optimizer,
        metadata={
            "experiment": "v3_3_2_quartet_overfit",
            "dataset_version": "v3_3_2",
            "group": group_name,
            "seed": SEED,
            "step": MAX_STEPS,
            "sample_indices": list(sample_indices),
            "texts": list(batch["texts"]),
            "cer": final_metrics["cer"],
            "exact_matches": final_metrics["exact_matches"],
            "best_cer": best_cer,
            "best_step": best_step,
            "evaluation_loss": final_metrics["loss"],
            "normalization_version": NORMALIZATION_VERSION,
        },
    )

    result = {
        "group": group_name,
        "sample_indices": sample_indices,
        "best_step": best_step,
        "best_cer": best_cer,
        "best_evaluation_loss": best_loss,
        "final_cer": final_metrics["cer"],
        "final_evaluation_loss": final_metrics["loss"],
        "final_exact_matches": final_metrics["exact_matches"],
        "history": history,
        "final_examples": final_metrics["examples"],
    }

    (group_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nGroup result:")
    print(f"  Best CER:  {best_cer:.2%} at step {best_step}")
    print(f"  Final CER: {final_metrics['cer']:.2%}")
    print(
        f"  Final exact matches: "
        f"{final_metrics['exact_matches']}/{final_metrics['sample_count']}"
    )
    print(f"  Artifacts: {group_dir}")

    return result


# ==================================================
# Main
# ==================================================

def main() -> None:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Training labels not found: {LABELS_PATH}"
        )

    all_indices = [
        index
        for indices in GROUPS.values()
        for index in indices
    ]

    if len(all_indices) != 16 or len(set(all_indices)) != 16:
        raise ValueError(
            "The four groups must contain exactly 16 unique sample indices."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 76)
    print("NURSERY OCR V3.3.2 — FOUR INDEPENDENT QUARTET OVERFIT TESTS")
    print("=" * 76)
    print(f"Device:              {device}")
    print(f"Dataset:             {DATASET_DIR}")
    print(f"Training labels:     {LABELS_PATH}")
    print(f"Batch size:          {BATCH_SIZE}")
    print(f"Optimizer steps:     {MAX_STEPS} per group")
    print(f"Learning rate:       {LEARNING_RATE}")
    print(f"Evaluation interval: {EVALUATION_INTERVAL}")
    print(f"Output directory:    {OUTPUT_DIR}")
    print("\nGroups:")
    for name, indices in GROUPS.items():
        print(f"  {name}: {indices}")

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR,
    )

    if max(all_indices) >= len(dataset):
        raise IndexError(
            f"Highest requested index {max(all_indices)} exceeds "
            f"dataset size {len(dataset)}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for group_name, indices in GROUPS.items():
        result = run_group(
            group_name=group_name,
            sample_indices=indices,
            dataset=dataset,
            device=device,
        )
        results.append(result)

    summary = {
        "dataset": str(DATASET_DIR),
        "labels": str(LABELS_PATH),
        "device": str(device),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_steps_per_group": MAX_STEPS,
        "learning_rate": LEARNING_RATE,
        "evaluation_interval": EVALUATION_INTERVAL,
        "groups": results,
    }

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("EXPERIMENT SUMMARY")
    print("=" * 76)
    print(f"{'Group':30s} {'Best CER':>10s} {'Final CER':>10s} {'Exact':>8s}")
    print("-" * 64)

    for result in results:
        print(
            f"{result['group']:30s} "
            f"{result['best_cer']:9.2%} "
            f"{result['final_cer']:9.2%} "
            f"{result['final_exact_matches']:>4d}/4"
        )

    print(f"\nSummary saved to: {summary_path}")
    print("All four groups completed.")


if __name__ == "__main__":
    main()
