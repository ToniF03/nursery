
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode


# ==================================================
# Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "dataset"
    / "v3_3_2"
    / "rendered"
)

TRAIN_LABELS = DATASET_DIR / "train.jsonl"

OUTPUT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "results"
    / "v3_3_2"
    / "generalization_test"
)

CHECKPOINT_DIR = (
    ROOT_DIR
    / "ml"
    / "ocr"
    / "checkpoints"
    / "v3_3_2"
    / "generalization_test"
)

# Experiment
SEED = 42

TOTAL_SAMPLES = 320
TRAIN_SAMPLES = 256
TEST_SAMPLES = 64

BATCH_SIZE = 16
LEARNING_RATE = 0.0005

MAX_STEPS = 3000
EVALUATION_INTERVAL = 100

GRADIENT_CLIP = 5.0

# Limit the number of examples stored per evaluation.
NUM_EXAMPLES = 10


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================================================
# Edit Distance
# ==================================================

def edit_distance(reference: str, hypothesis: str) -> int:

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


# ==================================================
# Evaluation
# ==================================================

def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_errors = 0
    total_characters = 0

    exact_matches = 0

    blank_steps = 0
    total_steps = 0

    predicted_characters = 0
    expected_characters = 0

    examples = []

    with torch.no_grad():

        for batch in loader:

            images = batch["images"].to(device)
            targets = batch["targets"].to(device)

            widths = batch["widths"]
            target_lengths = batch["target_lengths"]
            texts = batch["texts"]

            log_probs = model(images, widths)

            loss = criterion(
                log_probs,
                targets,
                widths,
                target_lengths,
            )

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            input_lengths = model.output_lengths(widths)

            predictions = ctc_greedy_decode(
                log_probs,
                input_lengths,
            )

            raw_predictions = log_probs.argmax(dim=2)

            for index, (prediction, target) in enumerate(
                zip(predictions, texts)
            ):

                errors = edit_distance(target, prediction)

                total_errors += errors
                total_characters += len(target)

                predicted_characters += len(prediction)
                expected_characters += len(target)

                if prediction == target:
                    exact_matches += 1

                # CTC blank statistics
                valid_tokens = raw_predictions[
                    :input_lengths[index],
                    index,
                ].tolist()

                blank_steps += sum(
                    token == 0
                    for token in valid_tokens
                )

                total_steps += len(valid_tokens)

                if len(examples) < NUM_EXAMPLES or errors > 0:

                    examples.append({
                        "target": target,
                        "prediction": prediction,
                        "errors": errors,
                    })

    cer = (
        total_errors / total_characters
        if total_characters > 0
        else 0.0
    )

    exact_match = (
        exact_matches / total_samples
        if total_samples > 0
        else 0.0
    )

    blank_ratio = (
        blank_steps / total_steps
        if total_steps > 0
        else 0.0
    )

    average_predicted = (
        predicted_characters / total_samples
        if total_samples > 0
        else 0.0
    )

    average_expected = (
        expected_characters / total_samples
        if total_samples > 0
        else 0.0
    )

    # Keep only the most difficult examples.
    examples.sort(
        key=lambda item: item["errors"],
        reverse=True,
    )

    return {
        "loss": total_loss / total_samples,
        "cer": cer,
        "exact_match": exact_match,
        "blank_ratio": blank_ratio,
        "average_predicted_characters": average_predicted,
        "average_expected_characters": average_expected,
        "samples": total_samples,
        "examples": examples[:NUM_EXAMPLES],
    }


# ==================================================
# Training
# ==================================================

def train_step(
    model,
    batch,
    criterion,
    optimizer,
    device,
):

    model.train()

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)

    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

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
            f"Non-finite training loss: {loss.item()}"
        )

    loss.backward()

    gradient_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP,
    )

    optimizer.step()

    return loss.item(), float(gradient_norm)


# ==================================================
# Main
# ==================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("NURSERY OCR V3.3.2 - GENERALIZATION TEST")
    print("=" * 65)

    print(f"Device:          {device}")
    print(f"Dataset:         {DATASET_DIR}")
    print(f"Training samples: {TRAIN_SAMPLES}")
    print(f"Test samples:     {TEST_SAMPLES}")
    print(f"Batch size:       {BATCH_SIZE}")
    print(f"Learning rate:    {LEARNING_RATE}")
    print(f"Training steps:   {MAX_STEPS}")
    print(f"Evaluation every: {EVALUATION_INTERVAL}")
    print()

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    dataset = OCRDataset(
        labels_path=TRAIN_LABELS,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if TOTAL_SAMPLES != TRAIN_SAMPLES + TEST_SAMPLES:
        raise ValueError(
            "TOTAL_SAMPLES must equal TRAIN_SAMPLES + TEST_SAMPLES."
        )

    if len(dataset) < TOTAL_SAMPLES:
        raise ValueError(
            f"Dataset contains only {len(dataset)} samples."
        )

    # Deterministic random split.
    indices = list(range(len(dataset)))

    rng = random.Random(SEED)
    selected_indices = rng.sample(
        indices,
        TOTAL_SAMPLES,
    )

    train_indices = selected_indices[:TRAIN_SAMPLES]
    test_indices = selected_indices[TRAIN_SAMPLES:]

    train_dataset = Subset(
        dataset,
        train_indices,
    )

    test_dataset = Subset(
        dataset,
        test_indices,
    )

    print("Dataset split created.")
    print(f"Training: {len(train_dataset)}")
    print(f"Test:     {len(test_dataset)}")
    print()

    # --------------------------------------------------
    # DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_ocr_batch,
        num_workers=0,
    )

    # --------------------------------------------------
    # Initialize model
    # --------------------------------------------------

    model = CRNN().to(device)

    criterion = OCRCTCLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("Fresh CRNN initialized.")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print()

    # --------------------------------------------------
    # Initial evaluation
    # --------------------------------------------------

    print("Initial evaluation...")

    initial_train = evaluate(
        model,
        train_eval_loader,
        criterion,
        device,
    )

    initial_test = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    print(
        f"Initial Train CER: {initial_train['cer']:.2%}"
    )

    print(
        f"Initial Test CER:  {initial_test['cer']:.2%}"
    )

    print()

    history = []

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    train_iterator = iter(train_loader)

    for step in range(1, MAX_STEPS + 1):

        try:
            batch = next(train_iterator)

        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)

        train_loss, gradient_norm = train_step(
            model,
            batch,
            criterion,
            optimizer,
            device,
        )

        # --------------------------------------------------
        # Evaluation
        # --------------------------------------------------

        if (
            step % EVALUATION_INTERVAL == 0
            or step == 1
            or step == MAX_STEPS
        ):

            train_metrics = evaluate(
                model,
                train_eval_loader,
                criterion,
                device,
            )

            test_metrics = evaluate(
                model,
                test_loader,
                criterion,
                device,
            )

            result = {
                "step": step,
                "training_step_loss": train_loss,
                "gradient_norm": gradient_norm,
                "train": train_metrics,
                "test": test_metrics,
            }

            history.append(result)

            print()
            print("-" * 65)
            print(f"STEP {step}/{MAX_STEPS}")
            print("-" * 65)

            print(
                f"Training Loss: {train_metrics['loss']:.4f}"
            )

            print(
                f"Training CER:  {train_metrics['cer']:.2%}"
            )

            print(
                f"Training Exact Match: "
                f"{train_metrics['exact_match']:.2%}"
            )

            print()

            print(
                f"Test Loss: {test_metrics['loss']:.4f}"
            )

            print(
                f"Test CER:  {test_metrics['cer']:.2%}"
            )

            print(
                f"Test Exact Match: "
                f"{test_metrics['exact_match']:.2%}"
            )

            print(
                f"Test Blank Ratio: "
                f"{test_metrics['blank_ratio']:.2%}"
            )

            print(
                f"Predicted / Expected Characters: "
                f"{test_metrics['average_predicted_characters']:.1f} / "
                f"{test_metrics['average_expected_characters']:.1f}"
            )

            # Save progress after every evaluation.
            progress = {
                "configuration": {
                    "seed": SEED,
                    "total_samples": TOTAL_SAMPLES,
                    "train_samples": TRAIN_SAMPLES,
                    "test_samples": TEST_SAMPLES,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "max_steps": MAX_STEPS,
                    "evaluation_interval": EVALUATION_INTERVAL,
                },
                "train_indices": train_indices,
                "test_indices": test_indices,
                "history": history,
            }

            with (
                OUTPUT_DIR / "progress.json"
            ).open("w", encoding="utf-8") as file:

                json.dump(
                    progress,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

    # --------------------------------------------------
    # Save final model
    # --------------------------------------------------

    checkpoint_path = (
        CHECKPOINT_DIR / "final_model.pt"
    )

    torch.save(
        {
            "step": MAX_STEPS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "train_indices": train_indices,
            "test_indices": test_indices,
        },
        checkpoint_path,
    )

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    final_result = {
        "configuration": {
            "seed": SEED,
            "total_samples": TOTAL_SAMPLES,
            "train_samples": TRAIN_SAMPLES,
            "test_samples": TEST_SAMPLES,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_steps": MAX_STEPS,
            "evaluation_interval": EVALUATION_INTERVAL,
        },
        "train_indices": train_indices,
        "test_indices": test_indices,
        "initial_train": initial_train,
        "initial_test": initial_test,
        "final_train": history[-1]["train"],
        "final_test": history[-1]["test"],
        "history": history,
        "checkpoint": str(checkpoint_path),
    }

    report_path = (
        OUTPUT_DIR / "generalization_results.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 65)
    print("GENERALIZATION TEST COMPLETED")
    print("=" * 65)

    print(
        f"Final Training CER: "
        f"{final_result['final_train']['cer']:.2%}"
    )

    print(
        f"Final Test CER:     "
        f"{final_result['final_test']['cer']:.2%}"
    )

    print(
        f"Final Train Exact:  "
        f"{final_result['final_train']['exact_match']:.2%}"
    )

    print(
        f"Final Test Exact:   "
        f"{final_result['final_test']['exact_match']:.2%}"
    )

    print()
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Results:    {report_path}")


if __name__ == "__main__":
    main()
