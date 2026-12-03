
import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.crnn import CRNN


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load a small batch
    loader = create_dataloader(
        labels_path="ml/ocr/dataset/splits/train.jsonl",
        images_dir="ml/ocr/dataset",
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))
    images = batch["images"].to(device)
    widths = batch["widths"]

    # Initialize model
    model = CRNN().to(device)
    model.eval()

    with torch.no_grad():
        log_probs = model(images, widths)

    output_lengths = model.output_lengths(widths)

    print("\n--- CRNN Input ---")
    print(f"Images: {images.shape}")

    print("\n--- CRNN Output ---")
    print(f"Log probabilities: {log_probs.shape}")

    print("\n--- Sequence Lengths ---")
    print(f"Original widths: {widths.tolist()}")
    print(f"Output lengths: {output_lengths.tolist()}")

    print("\n--- Model Information ---")
    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print(f"Trainable parameters: {parameters:,}")

    print("\n--- Probability Check ---")
    probabilities = log_probs.exp()
    sums = probabilities.sum(dim=2)

    print(
        "Probability sum (first time step):",
        sums[0].tolist(),
    )

    print("\nCRNN test completed.")


if __name__ == "__main__":
    main()
