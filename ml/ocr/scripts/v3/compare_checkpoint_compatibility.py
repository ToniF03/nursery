
from pathlib import Path
import torch

from ml.ocr.config.charset import CHAR_TO_ID, ID_TO_CHAR, NUM_CLASSES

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


def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )


print("=" * 70)
print("CURRENT CHARSET")
print("=" * 70)

print("NUM_CLASSES:", NUM_CLASSES)
print("CHAR_TO_ID entries:", len(CHAR_TO_ID))
print("ID_TO_CHAR entries:", len(ID_TO_CHAR))

for index in range(NUM_CLASSES):
    print(f"{index:3} -> {ID_TO_CHAR.get(index)!r}")


print("\n" + "=" * 70)
print("CHECKPOINT COMPARISON")
print("=" * 70)

old = load_checkpoint(CHECKPOINTS["learning_rate"])
new = load_checkpoint(CHECKPOINTS["layer_norm"])

old_state = old["model_state_dict"]
new_state = new["model_state_dict"]

print("\nClassifier dimensions:")
print("Old:", tuple(old_state["classifier.weight"].shape))
print("New:", tuple(new_state["classifier.weight"].shape))

print("\nLayerNorm present:")
print("Old:", any("sequence_norm" in k for k in old_state))
print("New:", any("sequence_norm" in k for k in new_state))

print("\nCharset metadata:")
print("Old:", old.get("characters", "<not stored>"))
print("New:", len(new.get("characters", [])), "characters")

old_keys = set(old_state)
new_keys = set(new_state)

print("\nState dict differences:")
print("Only old:", sorted(old_keys - new_keys))
print("Only new:", sorted(new_keys - old_keys))

print("\nCurrent charset vs LayerNorm checkpoint:")
checkpoint_chars = new.get("characters", [])

# Checkpoint speichert nur die eigentlichen Zeichen,
# ohne CTC-Blank an Index 0.
current_chars_without_blank = [
    ID_TO_CHAR[i]
    for i in range(1, NUM_CLASSES)
]

print(
    "Identical:",
    current_chars_without_blank == checkpoint_chars
)

if current_chars_without_blank != checkpoint_chars:
    for i, (a, b) in enumerate(
        zip(current_chars_without_blank, checkpoint_chars),
        start=1
    ):
        if a != b:
            print(
                f"First mismatch at {i}: "
                f"current={a!r}, checkpoint={b!r}"
            )
            break
