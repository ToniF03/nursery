from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ml.ocr.config.charset import (
    CHARACTERS,
    CHAR_TO_ID,
    NORMALIZATION_VERSION,
    NUM_CLASSES,
)


CHECKPOINT_FORMAT_VERSION = 1


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Take an immutable CPU snapshot of the current model parameters."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def build_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build a self-describing checkpoint with model and optional optimizer state."""
    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": _cpu_state_dict(model),
        "metadata": dict(metadata),
        # Top-level compatibility fields retained for existing project scripts.
        "characters": list(CHARACTERS),
        "char_to_id": dict(CHAR_TO_ID),
        "normalization_version": NORMALIZATION_VERSION,
        "num_classes": NUM_CLASSES,
        "model_class": model.__class__.__name__,
    }

    # Mirror commonly used fields at top level for compatibility with
    # existing diagnostics, while keeping the complete metadata nested.
    for key in (
        "experiment", "dataset_version", "seed", "step",
        "sample_indices", "texts", "cer", "exact_matches",
        "best_cer", "best_step", "best_loss",
    ):
        if key in metadata:
            payload[key] = metadata[key]

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    return payload


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    metadata: dict[str, Any],
) -> Path:
    """Write a checkpoint without retaining references to live model tensors."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = build_checkpoint(
        model=model,
        optimizer=optimizer,
        metadata=metadata,
    )
    torch.save(payload, destination)
    return destination


def validate_checkpoint_charset(checkpoint: dict[str, Any]) -> None:
    """Fail loudly if a checkpoint's class-index mapping differs from this code."""
    saved_characters = checkpoint.get("characters")
    if saved_characters is None:
        raise ValueError(
            "Checkpoint has no saved character vocabulary. "
            "Its output-class mapping cannot be verified safely."
        )
    if list(saved_characters) != list(CHARACTERS):
        raise ValueError(
            "Checkpoint charset does not match the current Nursery OCR charset. "
            "Do not evaluate this checkpoint with the current decoder."
        )

    saved_mapping = checkpoint.get("char_to_id")
    if saved_mapping is not None and dict(saved_mapping) != dict(CHAR_TO_ID):
        raise ValueError(
            "Checkpoint char_to_id mapping differs from the current mapping."
        )

    saved_num_classes = checkpoint.get("num_classes")
    if saved_num_classes is not None and int(saved_num_classes) != NUM_CLASSES:
        raise ValueError(
            f"Checkpoint has {saved_num_classes} classes, current charset expects "
            f"{NUM_CLASSES}."
        )
