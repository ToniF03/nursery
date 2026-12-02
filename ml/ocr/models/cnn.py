"""
Convolutional Neural Network for OCR.
"""
import torch
import torch.nn as nn


class OcrCnn(nn.Module):
    """
    Convolutional feature extractor for OCR.

    Input:
        [batch, 1, 64, width]

    Output:
        [batch, 128, 16, width // 4]
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            # [B, 1, 64, W]
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            # [B, 32, 32, W/2]

            # Block 2
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            # [B, 64, 16, W/4]

            # Block 3
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            # [B, 128, 16, W/4]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the CNN.
        """

        if x.ndim != 4:
            raise ValueError(
                "Expected input shape [B, C, H, W], "
                f"received {tuple(x.shape)}"
            )

        if x.shape[1] != 1:
            raise ValueError(
                f"Expected 1 input channel, got {x.shape[1]}"
            )

        return self.features(x)
