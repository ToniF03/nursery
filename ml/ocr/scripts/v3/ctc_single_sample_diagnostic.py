from pathlib import Path
import math
import random

import torch

from ml.ocr.data_loader import OCRDataset, collate_ocr_batch
from ml.ocr.loss import OCRCTCLoss
from ml.ocr.models.crnn import CRNN
from ml.ocr.models.decoder import ctc_greedy_decode
from ml.ocr.config.charset import (
    BLANK_ID,
    CHAR_TO_ID,
    ID_TO_CHAR,
    encode_text,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[4]
DATASET_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "rendered"
CHECKPOINT_DIR = ROOT_DIR / "ml" / "ocr" / "checkpoints" / "v3_3_2"

# This is the sample that previously reached 0% CER in the
# single-sample overfit experiment.
SAMPLE_INDEX = 4
EXPECTED_TEXT = "Patientenkennung: PAT-72701"

SEED = 42
LEARNING_RATE = 0.001
TRAINING_STEPS = 1200
LOG_INTERVAL = 100
GRADIENT_CLIP = 5.0

OUTPUT_CHECKPOINT = CHECKPOINT_DIR / "ctc_single_sample_diagnostic.pt"


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j - 1] + (ref_char != hyp_char),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1]


def grad_norm(parameters) -> float:
    squared_sum = 0.0
    found = False

    for parameter in parameters:
        if parameter.grad is not None:
            found = True
            value = parameter.grad.detach().norm(2).item()
            squared_sum += value * value

    return math.sqrt(squared_sum) if found else 0.0


def module_gradient_norms(model):
    return {
        "cnn": grad_norm(model.cnn.parameters()),
        "projection": grad_norm(model.projection.parameters()),
        "lstm": grad_norm(model.lstm.parameters()),
        "classifier": grad_norm(model.classifier.parameters()),
    }


def describe_character(token_id: int) -> str:
    if token_id == BLANK_ID:
        return "<BLANK>"
    return repr(ID_TO_CHAR.get(token_id, f"<UNKNOWN:{token_id}>"))


def inspect_predictions(model, batch, device, label: str):
    model.eval()

    with torch.no_grad():
        images = batch["images"].to(device)
        widths = batch["widths"]
        log_probs = model(images, widths)

        input_lengths = model.output_lengths(widths)
        prediction = ctc_greedy_decode(log_probs, input_lengths)[0]

        probabilities = log_probs.exp()[:, 0, :]
        valid_steps = int(input_lengths[0].item())
        valid_probabilities = probabilities[:valid_steps]

        blank_probability = valid_probabilities[:, BLANK_ID].mean().item()
        blank_argmax_ratio = (
            valid_probabilities.argmax(dim=1) == BLANK_ID
        ).float().mean().item()

        target = batch["texts"][0]
        errors = edit_distance(target, prediction)
        cer = errors / max(1, len(target))

        print(f"\n--- {label} ---")
        print(f"Prediction:          {prediction!r}")
        print(f"Target:               {target!r}")
        print(f"Edit distance:        {errors}")
        print(f"CER:                  {cer:.2%}")
        print(f"Mean blank prob.:     {blank_probability:.2%}")
        print(f"Blank argmax ratio:   {blank_argmax_ratio:.2%}")

        # Inspect the top-5 classes at representative valid time steps.
        positions = sorted(set([
            0,
            max(0, valid_steps // 4),
            max(0, valid_steps // 2),
            max(0, (3 * valid_steps) // 4),
            valid_steps - 1,
        ]))

        print("Top-5 classes at selected time steps:")
        for position in positions:
            values, indices = valid_probabilities[position].topk(5)
            entries = [
                f"{describe_character(int(token))}:{float(prob):.3f}"
                for token, prob in zip(indices, values)
            ]
            print(f"  t={position:3d}: " + " | ".join(entries))

        # Distribution of raw argmax classes.
        raw_ids = valid_probabilities.argmax(dim=1)
        unique_ids, counts = raw_ids.unique(return_counts=True)
        distribution = sorted(
            [
                (int(token), int(count))
                for token, count in zip(unique_ids, counts)
            ],
            key=lambda item: item[1],
            reverse=True,
        )[:12]

        print("Most common raw argmax classes:")
        for token, count in distribution:
            print(f"  {describe_character(token):12s}: {count:4d}")

    return cer, prediction


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels_candidates = [
        DATASET_DIR / "splits" / "train.jsonl",
        DATASET_DIR / "train.jsonl",
    ]
    labels_path = next((path for path in labels_candidates if path.exists()), None)

    if labels_path is None:
        raise FileNotFoundError(
            "Could not find train.jsonl in rendered/ or rendered/splits/."
        )

    dataset = OCRDataset(
        labels_path=labels_path,
        images_dir=DATASET_DIR,
        image_height=64,
    )

    if SAMPLE_INDEX >= len(dataset):
        raise IndexError(
            f"Sample index {SAMPLE_INDEX} is outside dataset size {len(dataset)}."
        )

    sample = dataset[SAMPLE_INDEX]
    batch = collate_ocr_batch([sample])

    actual_text = batch["texts"][0]
    if actual_text != EXPECTED_TEXT:
        raise ValueError(
            "The selected dataset row does not match the known sample.\n"
            f"Expected: {EXPECTED_TEXT!r}\n"
            f"Actual:   {actual_text!r}\n"
            "Stop here rather than diagnosing the wrong sample."
        )

    target_ids = batch["targets"].tolist()
    reencoded_ids = encode_text(actual_text)
    if target_ids != reencoded_ids:
        raise AssertionError("Dataset target IDs differ from encode_text().")

    width = int(batch["widths"][0].item())
    target_length = len(target_ids)
    input_length = int(CRNN.output_lengths(batch["widths"])[0].item())

    repeated_adjacent = sum(
        left == right for left, right in zip(target_ids, target_ids[1:])
    )
    minimum_ctc_steps = target_length + repeated_adjacent

    if input_length < minimum_ctc_steps:
        raise ValueError(
            f"CTC alignment impossible: {input_length} steps available, "
            f"{minimum_ctc_steps} required."
        )

    image = batch["images"][0, 0, :, :width]
    pixel_values = image.flatten()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("NURSERY OCR V3.3.2 — SINGLE-SAMPLE CTC DIAGNOSTIC")
    print("=" * 76)
    print(f"Device:                {device}")
    print(f"Dataset labels:        {labels_path}")
    print(f"Dataset index:         {SAMPLE_INDEX}")
    print(f"Text:                  {actual_text!r}")
    print(f"Image tensor shape:    {tuple(batch['images'].shape)}")
    print(f"Image width:           {width}")
    print(f"Pixel min/max:         {pixel_values.min().item():.4f} / "
          f"{pixel_values.max().item():.4f}")
    print(f"Pixel mean/std:        {pixel_values.mean().item():.4f} / "
          f"{pixel_values.std().item():.4f}")
    print(f"Target length:         {target_length}")
    print(f"Target IDs:            {target_ids}")
    print(f"Re-encoded IDs match:  {target_ids == reencoded_ids}")
    print(f"Input time steps:      {input_length}")
    print(f"Minimum CTC steps:    {minimum_ctc_steps}")
    print(f"CTC length margin:     {input_length - minimum_ctc_steps}")
    print(f"Blank ID:              {BLANK_ID}")
    print(f"Number of classes:     {len(ID_TO_CHAR) + 1}")
    print(f"Output checkpoint:     {OUTPUT_CHECKPOINT}")

    print("\nTarget ID mapping:")
    print("  " + " ".join(
        f"{char!r}:{token}"
        for char, token in zip(actual_text, target_ids)
    ))

    model = CRNN().to(device)
    criterion = OCRCTCLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)
    widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    # Initial forward/loss in evaluation mode (dropout disabled).
    model.eval()
    with torch.no_grad():
        initial_log_probs = model(images, widths)
        initial_loss = criterion(
            initial_log_probs,
            targets,
            widths,
            target_lengths,
        )

    print(f"\nInitial eval-mode CTC loss: {initial_loss.item():.6f}")
    inspect_predictions(model, batch, device, "INITIAL MODEL")

    best_cer = float("inf")
    best_loss = float("inf")
    best_step = 0

    print("\nStarting single-sample training...\n")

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
            raise RuntimeError(f"Non-finite CTC loss at step {step}.")

        loss.backward()

        # Measure gradients before clipping.
        component_norms = module_gradient_norms(model)
        total_grad_norm = grad_norm(model.parameters())

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )
        optimizer.step()

        if step == 1 or step % LOG_INTERVAL == 0 or step == TRAINING_STEPS:
            cer, prediction = inspect_predictions(
                model,
                batch,
                device,
                f"STEP {step}",
            )

            print(
                f"Train loss: {loss.item():.6f} | "
                f"Total grad norm: {total_grad_norm:.6f}"
            )
            print(
                "Gradient norms before clipping: "
                + " | ".join(
                    f"{name}={value:.6f}"
                    for name, value in component_norms.items()
                )
            )

            if cer < best_cer:
                best_cer = cer
                best_loss = loss.item()
                best_step = step

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "step": step,
                        "sample_index": SAMPLE_INDEX,
                        "text": actual_text,
                        "cer": cer,
                        "loss": loss.item(),
                        "seed": SEED,
                        "test_type": "single_sample_ctc_diagnostic",
                    },
                    OUTPUT_CHECKPOINT,
                )
                print("-> New best checkpoint saved.")

    print("\n" + "=" * 76)
    print("DIAGNOSTIC TRAINING COMPLETED")
    print("=" * 76)
    print(f"Best CER:       {best_cer:.2%}")
    print(f"Best loss:      {best_loss:.6f}")
    print(f"Best step:      {best_step}")
    print(f"Checkpoint:     {OUTPUT_CHECKPOINT}")
    print("No existing model checkpoint was loaded or overwritten.")


if __name__ == "__main__":
    main()
