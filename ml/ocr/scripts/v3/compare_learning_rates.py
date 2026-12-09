
import copy
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2"
LABELS_PATH = DATASET_DIR / "rendered" / "train.jsonl"

CHECKPOINT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "learning_rate_comparison"
)

SAMPLE_INDICES = SAMPLE_INDICES = [
    0, 2, 3, 4, 6, 12, 5274, 2085,
    5660, 3222, 2991, 4822, 791, 3620, 6707, 3387
]

LEARNING_RATES = [0.0005,]

SEED = 42
BATCH_SIZE = 4
TRAINING_STEPS = 8000
EVALUATION_INTERVAL = 100
GRADIENT_CLIP = 5.0


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Character Error Rate
# --------------------------------------------------

def edit_distance(reference, hypothesis):
    previous_row = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = (
                previous_row[j - 1]
                + (ref_char != hyp_char)
            )

            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1

            current_row.append(
                min(substitution, deletion, insertion)
            )

        previous_row = current_row

    return previous_row[-1]


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, batch, criterion, device):

    model.eval()

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)

    widths = batch["widths"]
    target_lengths = batch["target_lengths"]
    texts = batch["texts"]

    with torch.no_grad():

        log_probs = model(images, widths)

        loss = criterion(
            log_probs,
            targets,
            widths,
            target_lengths,
        )

        input_lengths = model.output_lengths(widths)

        predictions = ctc_greedy_decode(
            log_probs,
            input_lengths,
        )

    total_errors = 0
    total_characters = 0
    exact_matches = 0

    examples = []

    for target, prediction in zip(texts, predictions):

        errors = edit_distance(target, prediction)

        total_errors += errors
        total_characters += len(target)

        if target == prediction:
            exact_matches += 1

        examples.append({
            "target": target,
            "prediction": prediction,
            "errors": errors,
        })

    cer = total_errors / max(total_characters, 1)

    exact_match = exact_matches / len(texts)

    return {
        "loss": loss.item(),
        "cer": cer,
        "exact_match": exact_match,
        "examples": examples,
    }


# --------------------------------------------------
# One Learning Rate Experiment
# --------------------------------------------------

def run_experiment(learning_rate, batch, device):

    name = f"lr_{learning_rate:.4f}".replace(".", "_")
    experiment_dir = CHECKPOINT_DIR / name

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Identical model initialization for every experiment.
    set_seed(SEED)

    model = CRNN().to(device)
    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    best_cer = float("inf")
    best_step = 0
    best_state = None

    history = []

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: Learning Rate {learning_rate}")
    print("=" * 70)

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)

    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    for step in range(1, TRAINING_STEPS + 1):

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
                f"Non-finite loss at step {step}, "
                f"learning rate {learning_rate}"
            )

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        optimizer.step()

        should_evaluate = (
            step % EVALUATION_INTERVAL == 0
            or step == 1
            or step == TRAINING_STEPS
        )

        if not should_evaluate:
            continue

        metrics = evaluate(
            model,
            batch,
            criterion,
            device,
        )

        history.append({
            "step": step,
            "train_loss": loss.item(),
            "eval_loss": metrics["loss"],
            "cer": metrics["cer"],
            "exact_match": metrics["exact_match"],
            "grad_norm": float(grad_norm),
        })

        print(
            f"Step {step:4d}/{TRAINING_STEPS} "
            f"| Train loss: {loss.item():.4f} "
            f"| Eval loss: {metrics['loss']:.4f} "
            f"| CER: {metrics['cer']:.2%} "
            f"| Exact: {metrics['exact_match']:.0%} "
            f"| Grad: {float(grad_norm):.4f}"
        )

        if metrics["cer"] < best_cer:

            best_cer = metrics["cer"]
            best_step = step

            best_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "step": step,
                    "learning_rate": learning_rate,
                    "cer": best_cer,
                    "model_state_dict": best_state,
                },
                experiment_dir / "best_model.pt",
            )

    # Save final model separately.
    torch.save(
        {
            "step": TRAINING_STEPS,
            "learning_rate": learning_rate,
            "model_state_dict": model.state_dict(),
        },
        experiment_dir / "final_model.pt",
    )

    final_metrics = evaluate(
        model,
        batch,
        criterion,
        device,
    )

    result = {
        "learning_rate": learning_rate,
        "best_cer": best_cer,
        "best_step": best_step,
        "final_cer": final_metrics["cer"],
        "final_loss": final_metrics["loss"],
        "final_exact_match": final_metrics["exact_match"],
        "history": history,
        "final_examples": final_metrics["examples"],
    }

    with (experiment_dir / "results.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nBest CER:  {best_cer:.2%} at step {best_step}")
    print(f"Final CER: {final_metrics['cer']:.2%}")

    for example in final_metrics["examples"]:
        print(f"\nExpected:  {example['target']}")
        print(f"Predicted: {example['prediction']}")
        print(f"Errors:    {example['errors']}")

    return result


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Dataset: {LABELS_PATH}")
    print(f"Sample indices: {SAMPLE_INDICES}")

    if not LABELS_PATH.exists():
        raise FileNotFoundError(LABELS_PATH)

    dataset = OCRDataset(
        labels_path=LABELS_PATH,
        images_dir=DATASET_DIR / "rendered",
    )

    if max(SAMPLE_INDICES) >= len(dataset):
        raise IndexError("Sample index exceeds dataset size.")

    subset = Subset(dataset, SAMPLE_INDICES)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("\nSelected samples:")

    for index, text in zip(SAMPLE_INDICES, batch["texts"]):
        print(f"  [{index}] {text}")

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for learning_rate in LEARNING_RATES:

        result = run_experiment(
            learning_rate,
            batch,
            device,
        )

        results.append(result)

    # --------------------------------------------------
    # Final comparison
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("LEARNING RATE COMPARISON")
    print("=" * 70)

    print(
        f"{'LR':<12}"
        f"{'Best CER':<15}"
        f"{'Best Step':<15}"
        f"{'Final CER':<15}"
        f"{'Exact':<10}"
    )

    for result in results:

        print(
            f"{result['learning_rate']:<12.4f}"
            f"{result['best_cer']:<15.2%}"
            f"{result['best_step']:<15}"
            f"{result['final_cer']:<15.2%}"
            f"{result['final_exact_match']:<10.0%}"
        )

    with (CHECKPOINT_DIR / "comparison.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nAll experiments completed.")
    print(f"Results: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
