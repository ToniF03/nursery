
import torch

from ml.ocr.models.crnn_layer_norm import CRNNLayerNorm


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CRNNLayerNorm().to(device)
    model.eval()

    # Simulate three images with different widths.
    images = torch.ones(
        3,
        1,
        64,
        310,
        device=device,
    )

    widths = torch.tensor([221, 285, 310])

    with torch.no_grad():

        log_probs = model(
            images,
            widths,
        )

    expected_time_steps = 310 // 4

    print("Output shape:", log_probs.shape)

    print(
        "Expected shape:",
        (expected_time_steps, 3, log_probs.shape[2]),
    )

    print(
        "Output lengths:",
        CRNNLayerNorm.output_lengths(widths).tolist(),
    )

    print(
        "All finite:",
        torch.isfinite(log_probs).all().item(),
    )

    print(
        "Probability sums:",
        log_probs.exp().sum(dim=2).mean().item(),
    )

    assert log_probs.shape == (
        expected_time_steps,
        3,
        log_probs.shape[2],
    )

    assert torch.isfinite(log_probs).all()

    print("\nModel test passed!")


if __name__ == "__main__":
    main()
