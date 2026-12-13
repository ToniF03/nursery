
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from ml.ocr.config.charset import NUM_CLASSES
from ml.ocr.models.cnn import OcrCnn


class CRNNLayerNorm(nn.Module):
    """
    CRNN with Layer Normalization before the LSTM.

    Input:
        images: [batch, 1, 64, width]
        widths: [batch]

    Output:
        log_probs: [time_steps, batch, num_classes]
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        hidden_size: int = 128,
        num_lstm_layers: int = 2,
    ):
        super().__init__()

        # 1. Convolutional feature extraction
        self.cnn = OcrCnn()

        # 2. Reduce feature-map height from 16 to 1
        self.projection = nn.Conv2d(
            in_channels=128,
            out_channels=256,
            kernel_size=(16, 1),
        )

        self.projection_activation = nn.ReLU(inplace=True)

        # 3. Normalize the 256 features at each time step.
        self.sequence_norm = nn.LayerNorm(256)

        # 4. Bidirectional sequence processing
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_lstm_layers > 1 else 0.0,
        )

        # 5. Classify each time step
        self.classifier = nn.Linear(
            in_features=hidden_size * 2,
            out_features=num_classes,
        )

    def forward(
        self,
        images: torch.Tensor,
        widths: torch.Tensor | None = None,
        right_padding: int = 0,
    ) -> torch.Tensor:

        if images.ndim != 4:
            raise ValueError(
                f"Expected 4D input [B, 1, H, W], "
                f"got shape {images.shape}"
            )

        if images.shape[1] != 1:
            raise ValueError(
                f"Expected 1 input channel, got {images.shape[1]}"
            )

        # 1. Optional right-side padding before CNN feature extraction.
        # White pixels are represented by 1.0.
        if right_padding < 0:
            raise ValueError(
                f"right_padding must be >= 0, got {right_padding}"
            )

        if right_padding > 0:
            images = F.pad(
                images,
                (0, right_padding, 0, 0),
                mode="constant",
                value=1.0,
            )

        # 2. CNN feature extraction
        features = self.cnn(images)

        # 3. Projection:
        # [B, 128, 16, W/4] -> [B, 256, 1, W/4]
        features = self.projection(features)
        features = self.projection_activation(features)

        # 4. Remove height dimension
        # [B, 256, 1, T] -> [B, 256, T]
        features = features.squeeze(2)

        # 5. Rearrange for sequence processing
        # [B, 256, T] -> [B, T, 256]
        sequence = features.permute(0, 2, 1)

        # 6. Layer Normalization
        # Normalize the feature dimension independently
        # at every time step.
        sequence = self.sequence_norm(sequence)

        # 7. Bidirectional LSTM
        if widths is not None:

            sequence_lengths = self.output_lengths(widths)

            packed_sequence = pack_padded_sequence(
                sequence,
                sequence_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

            packed_output, _ = self.lstm(packed_sequence)

            sequence, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=sequence.size(1),
            )

        else:

            sequence, _ = self.lstm(sequence)

        # 8. Classification
        logits = self.classifier(sequence)

        # 9. CTC format: [T, B, C]
        logits = logits.permute(1, 0, 2)

        # 10. Log probabilities
        log_probs = F.log_softmax(
            logits,
            dim=2,
        )

        return log_probs

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        """
        Calculate the output sequence length for each input image.

        The CNN contains two 2x2 pooling layers with stride 2.
        Therefore, the horizontal resolution is reduced by a factor of 4.
        """
        return torch.div(
            widths,
            4,
            rounding_mode="floor",
        )
