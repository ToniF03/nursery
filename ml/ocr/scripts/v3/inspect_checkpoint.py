
from pathlib import Path
import torch

CHECKPOINTS = {
    "learning_rate": Path(
        "ml/ocr/checkpoints/learning_rate_comparison/"
        "lr_0_0005/final_model.pt"
    ),
    "layer_norm": Path(
        "ml/ocr/checkpoints/v3_3_2/normalization_ab/"
        "layer_norm/best_model.pt"
    ),
}


def inspect_checkpoint(name: str, path: Path):
    print("\n" + "=" * 70)
    print(f"CHECKPOINT: {name}")
    print(f"PATH: {path}")
    print("=" * 70)

    if not path.exists():
        print("ERROR: File not found!")
        return

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("\nTop-level type:", type(checkpoint))

    if not isinstance(checkpoint, dict):
        print("Checkpoint is not a dictionary.")
        return

    print("\nStored metadata:")
    for key, value in checkpoint.items():
        if isinstance(value, dict):
            print(f"  {key}: dict ({len(value)} entries)")
        elif isinstance(value, torch.Tensor):
            print(f"  {key}: Tensor {tuple(value.shape)}")
        else:
            print(f"  {key}: {value}")

    # Find likely model state dictionaries
    state_dict = None
    state_dict_key = None

    for key in ("model_state_dict", "state_dict", "model"):
        candidate = checkpoint.get(key)

        if isinstance(candidate, dict) and candidate:
            if all(isinstance(v, torch.Tensor)
                   for v in candidate.values()):
                state_dict = candidate
                state_dict_key = key
                break

    if state_dict is None:
        if all(isinstance(v, torch.Tensor)
               for v in checkpoint.values()):
            state_dict = checkpoint
            state_dict_key = "<root>"

    if state_dict is None:
        print("\nNo recognizable model state_dict found.")
        return

    print(f"\nModel state_dict: {state_dict_key}")
    print("Parameter tensors:", len(state_dict))

    total_params = 0

    for key, tensor in state_dict.items():
        total_params += tensor.numel()
        print(f"  {key:55} {str(tuple(tensor.shape)):20}")

    print(f"\nTotal parameters: {total_params:,}")


for name, path in CHECKPOINTS.items():
    inspect_checkpoint(name, path)
