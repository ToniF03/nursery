
import torch
import torch.nn as nn

from ml.ocr.config.charset import BLANK_ID
from ml.ocr.models.crnn import CRNN


class OCRCTCLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.ctc_loss = nn.CTCLoss(
            blank=BLANK_ID,
            reduction="mean",
            zero_infinity=True,
        )

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_widths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:

        
        input_lengths = CRNN.output_lengths(input_widths)

        input_lengths = input_lengths.to(
            device=log_probs.device,
            dtype=torch.long,
        )

        target_lengths = target_lengths.to(
            device=log_probs.device,
            dtype=torch.long,
        )

        # Validate CTC sequence lengths
        offset = 0

        for index, target_length in enumerate(target_lengths.tolist()):
            target = targets[
                offset:offset + target_length
            ].tolist()

            offset += target_length

            repeated = sum(
                a == b for a, b in zip(target, target[1:])
            )

            minimum_steps = target_length + repeated

            if input_lengths[index].item() < minimum_steps:
                raise ValueError(
                    f"CTC sequence too short for sample {index}: "
                    f"{input_lengths[index].item()} available, "
                    f"{minimum_steps} required."
                )

        return self.ctc_loss(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
        )

