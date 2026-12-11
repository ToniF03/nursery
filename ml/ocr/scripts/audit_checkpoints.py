
from pathlib import Path
import torch

from ml.ocr.config.charset import CHARACTERS, NUM_CLASSES
from ml.ocr.models.crnn import CRNN


ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = ROOT / "ml" / "ocr" / "checkpoints" / "v3_3_2"

CHECKPOINTS = [
    CHECKPOINT_DIR / "best_model.pt",
    CHECKPOINT_DIR / "overfit_test.pt",
]


def inspect_checkpoint(path: Path, model: CRNN):
    print("\n" + "=" * 70)
    print(f"CHECKPOINT: {path.name}")
    print("=" * 70)

    if not path.exists():
        print("ERROR: File does not exist.")
        return

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        print(f"LOAD ERROR: {type(exc).__name__}: {exc}")
        return

    if not isinstance(checkpoint, dict):
        print(f"Unexpected checkpoint type: {type(checkpoint)}")
        return

    print(f"File size: {path.stat().st_size:,} bytes")
    print(f"Top-level keys: {list(checkpoint.keys())}")

    # Training metadata
    for key in [
        "epoch",
        "validation_loss",
        "validation_cer",
        "seed",
        "dataset_version",
        "num_classes",
    ]:
        if key in checkpoint:
            print(f"{key:20}: {checkpoint[key]}")

    # Charset comparison
    if "characters" in checkpoint:
        saved_characters = checkpoint["characters"]

        print(f"\nSaved charset size: {len(saved_characters)}")
        print(f"Current charset size: {len(CHARACTERS)}")
        print(f"Charset identical: {tuple(saved_characters) == tuple(CHARACTERS)}")

        if tuple(saved_characters) != tuple(CHARACTERS):
            saved = set(saved_characters)
            current = set(CHARACTERS)

            print(f"Missing in checkpoint: {sorted(current - saved)}")
            print(f"Additional in checkpoint: {sorted(saved - current)}")
    else:
        print("\nNo saved charset metadata.")

    # Locate model weights
    state_dict = checkpoint.get("model_state_dict")

    if state_dict is None:
        state_dict = checkpoint.get("state_dict")

    if state_dict is None:
        # Some checkpoints contain the state dict directly.
        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            state_dict = checkpoint

    if state_dict is None:
        print("\nNo recognizable model state_dict found.")
        return

    print(f"\nStored tensors: {len(state_dict)}")

    try:
        result = model.load_state_dict(
            state_dict,
            strict=True,
        )

        print("Strict model loading: SUCCESS")
        print(f"Missing keys: {result.missing_keys}")
        print(f"Unexpected keys: {result.unexpected_keys}")

    except RuntimeError as exc:
        print("Strict model loading: FAILED")
        print(exc)

        return

    print("\nCheckpoint architecture matches current CRNN.")


def main():
    print("=" * 70)
    print("NURSERY OCR - CHECKPOINT AUDIT")
    print("=" * 70)

    print(f"PyTorch version: {torch.__version__}")
    print(f"Current classes: {NUM_CLASSES}")
    print(f"Current characters: {len(CHARACTERS)}")

    for path in CHECKPOINTS:
        inspect_checkpoint(path, CRNN())


if __name__ == "__main__":
    main()
