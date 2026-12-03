import torch

from ml.ocr.config.charset import BLANK_ID, ID_TO_CHAR


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
) -> list[str]:
    """
    Decode CRNN predictions using CTC greedy decoding.

    Args:
        log_probs: [T, B, C]
        input_lengths: [B]

    Returns:
        A list containing one decoded string per batch item.
    """

    # Select the most likely class at every time step
    predictions = log_probs.argmax(dim=2)

    # Convert from [T, B] to [B, T]
    predictions = predictions.transpose(0, 1)

    decoded_texts = []

    for prediction, length in zip(
        predictions,
        input_lengths.tolist(),
    ):
        tokens = prediction[:length].tolist()

        decoded = []
        previous_token = None

        for token in tokens:

            # Remove consecutive repetitions
            if token != previous_token and token != BLANK_ID:
                decoded.append(ID_TO_CHAR[token])

            previous_token = token

        decoded_texts.append("".join(decoded))

    return decoded_texts
