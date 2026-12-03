
import torch

from ml.ocr.data_loader import create_dataloader
from ml.ocr.models.crnn import CRNN
from ml.ocr.loss import OCRCTCLoss


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    loader = create_dataloader(
        labels_path="ml/ocr/dataset/splits/train.jsonl",
        images_dir="ml/ocr/dataset",
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    targets = batch["targets"].to(device)

    input_widths = batch["widths"]
    target_lengths = batch["target_lengths"]

    model = CRNN().to(device)
    criterion = OCRCTCLoss()

    model.eval()

    with torch.no_grad():
        log_probs = model(images)

        loss = criterion(
            log_probs,
            targets,
            input_widths,
            target_lengths,
        )

    print("\n--- CTC Input ---")
    print(f"Log probabilities: {log_probs.shape}")
    print(f"Targets: {targets.shape}")
    print(f"Input widths: {input_widths.tolist()}")
    print(f"Target lengths: {target_lengths.tolist()}")

    print("\n--- CTC Loss ---")
    print(f"Loss: {loss.item():.6f}")

    print("\nCTC test completed.")


if __name__ == "__main__":
    main()
