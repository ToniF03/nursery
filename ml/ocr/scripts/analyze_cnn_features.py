from pathlib import Path
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from ml.ocr.models.crnn import CRNN
from ml.ocr.models.cnn import OcrCnn


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path("ml/ocr")

FONT_DIR = PROJECT_ROOT / "dataset" / "fonts"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "v2" / "best_model.pt"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "v2" / "analysis"

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
FONT_SIZE = 28

DEVICE = torch.device("cpu")

# Characters selected from the error analysis.
CHARACTERS = [
    "u", "t",
    "g", "l",
    "1", "9",
    "e", "o",
    "z", "d",
    "k", "n",
    "µ", "m", "r",
]


# --------------------------------------------------
# Font handling
# --------------------------------------------------

def get_font_characters(font_path):
    font = TTFont(font_path)
    characters = set()

    for table in font["cmap"].tables:
        if table.isUnicode():
            characters.update(
                chr(codepoint)
                for codepoint in table.cmap
                if codepoint <= 0x10FFFF
            )

    font.close()
    return characters


def load_fonts():
    font_files = (
        list(FONT_DIR.glob("*.ttf"))
        + list(FONT_DIR.glob("*.otf"))
    )

    fonts = []

    for font_path in font_files:
        try:
            coverage = get_font_characters(font_path)
            fonts.append({
                "path": font_path,
                "coverage": coverage,
            })
        except Exception as error:
            print(f"Skipping {font_path.name}: {error}")

    print(f"Loaded {len(fonts)} fonts.")
    return fonts


# --------------------------------------------------
# Character image generation
# --------------------------------------------------

def render_character(character, font_path):
    """Render one centered character on a fixed 64x64 white canvas."""
    font = ImageFont.truetype(str(font_path), FONT_SIZE)

    temporary_image = Image.new("L", (200, 100), 255)
    draw = ImageDraw.Draw(temporary_image)
    bbox = draw.textbbox((0, 0), character, font=font)

    glyph_width = bbox[2] - bbox[0]
    glyph_height = bbox[3] - bbox[1]

    image = Image.new(
        "L",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        255,
    )

    draw = ImageDraw.Draw(image)

    x = (IMAGE_WIDTH - glyph_width) // 2 - bbox[0]
    y = (IMAGE_HEIGHT - glyph_height) // 2 - bbox[1]

    draw.text(
        (x, y),
        character,
        font=font,
        fill=0,
    )

    pixels = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)


# --------------------------------------------------
# Model loading
# --------------------------------------------------

def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    state_dict = None

    for key in (
        "model_state_dict",
        "model_state",
        "state_dict",
        "model",
    ):
        candidate = checkpoint.get(key)

        if isinstance(candidate, dict) and candidate:
            if all(torch.is_tensor(value) for value in candidate.values()):
                state_dict = candidate
                break

    if state_dict is None:
        if isinstance(checkpoint, dict) and checkpoint:
            if all(torch.is_tensor(value) for value in checkpoint.values()):
                state_dict = checkpoint

    if state_dict is None:
        raise ValueError(
            "Could not find model state in checkpoint. "
            f"Available keys: {list(checkpoint.keys())}"
        )

    model = CRNN().to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    # Find the CNN module inside the CRNN.
    cnn = next(
        (
            module
            for module in model.modules()
            if isinstance(module, OcrCnn)
        ),
        None,
    )

    if cnn is None:
        raise RuntimeError("Could not find OcrCnn inside CRNN.")

    cnn.eval()

    epoch = checkpoint.get("epoch", "?")
    print(f"Loaded checkpoint: epoch {epoch}")

    return cnn


# --------------------------------------------------
# Feature extraction
# --------------------------------------------------

@torch.no_grad()
def extract_features(cnn, fonts):
    """
    Extract character-specific CNN features after subtracting
    the feature map of an equally sized white image.

    Returns:
        features_by_character: normalized spatial difference vectors
        changes_by_character: relative feature-map change per font
    """
    features_by_character = {}
    changes_by_character = {}

    for character in CHARACTERS:
        character_vectors = []
        character_changes = []

        compatible_fonts = [
            font
            for font in fonts
            if character in font["coverage"]
        ]

        print(
            f"Character '{character}': "
            f"{len(compatible_fonts)} compatible fonts"
        )

        for font_info in compatible_fonts:
            image = render_character(
                character,
                font_info["path"],
            ).to(DEVICE)

            # A completely white image with the same dimensions.
            blank = torch.ones_like(image)

            # Both inputs pass through the same trained CNN.
            character_feature_map = cnn(image)
            blank_feature_map = cnn(blank)

            # Keep the feature changes caused by the glyph.
            delta = character_feature_map - blank_feature_map

            relative_change = (
                torch.linalg.vector_norm(delta)
                / (
                    torch.linalg.vector_norm(blank_feature_map)
                    + 1e-8
                )
            ).item()

            # Preserve channel and spatial dimensions.
            # [1, C, H, W] -> [C * H * W]
            feature_vector = delta.squeeze(0).flatten()
            feature_vector = F.normalize(
                feature_vector,
                p=2,
                dim=0,
            )

            character_vectors.append(feature_vector.cpu().numpy())
            character_changes.append(relative_change)

        features_by_character[character] = np.asarray(
            character_vectors,
            dtype=np.float32,
        )

        changes_by_character[character] = np.asarray(
            character_changes,
            dtype=np.float32,
        )

    return features_by_character, changes_by_character


# --------------------------------------------------
# Feature diagnostics
# --------------------------------------------------

def debug_feature_vectors(features):
    print("\n--- Feature Vector Diagnostics ---")

    for character in ["u", "t", "g", "l", "1", "9"]:
        vectors = features[character]

        if len(vectors) == 0:
            print(f"\nCharacter '{character}': no compatible fonts")
            continue

        print(f"\nCharacter: {character}")
        print(f"Number of vectors: {len(vectors)}")
        print(f"Shape: {vectors.shape}")
        print(f"Mean: {vectors.mean():.8f}")
        print(f"Std: {vectors.std():.8f}")
        print(f"Min: {vectors.min():.8f}")
        print(f"Max: {vectors.max():.8f}")

        if len(vectors) >= 2:
            similarity = float(np.dot(vectors[0], vectors[1]))
            difference = float(np.linalg.norm(vectors[0] - vectors[1]))

            print(
                "Same character cosine similarity "
                f"(first two fonts): {similarity:.8f}"
            )
            print(
                "Distance between first two fonts: "
                f"{difference:.8f}"
            )

    print("\n--- Cross Character Comparison ---")

    pairs = [
        ("u", "t"),
        ("g", "l"),
        ("1", "9"),
        ("e", "o"),
    ]

    for char_a, char_b in pairs:
        if len(features[char_a]) == 0 or len(features[char_b]) == 0:
            continue

        vector_a = features[char_a][0]
        vector_b = features[char_b][0]

        similarity = float(np.dot(vector_a, vector_b))
        difference = float(np.linalg.norm(vector_a - vector_b))

        print(
            f"{char_a} vs {char_b}: "
            f"similarity={similarity:.8f}, "
            f"distance={difference:.8f}"
        )


def print_relative_changes(changes):
    print("\n--- Relative Feature Changes ---")

    for character in CHARACTERS:
        values = changes[character]

        if len(values) == 0:
            print(f"'{character}': no compatible fonts")
            continue

        print(
            f"'{character}': "
            f"mean={values.mean():.8f}, "
            f"std={values.std():.8f}, "
            f"min={values.min():.8f}, "
            f"max={values.max():.8f}"
        )


# --------------------------------------------------
# Similarity analysis
# --------------------------------------------------

def calculate_similarity(features_a, features_b):
    similarities = features_a @ features_b.T
    return float(similarities.mean())


def analyze_similarities(features):
    characters = [
        character
        for character in CHARACTERS
        if len(features[character]) > 1
    ]

    matrix = np.zeros(
        (len(characters), len(characters)),
        dtype=np.float32,
    )

    results = []

    for i, char_a in enumerate(characters):
        vectors_a = features[char_a]

        # Same-character similarity across different fonts.
        same_character_similarities = [
            float(np.dot(a, b))
            for a, b in combinations(vectors_a, 2)
        ]

        matrix[i, i] = (
            float(np.mean(same_character_similarities))
            if same_character_similarities
            else 1.0
        )

        for j in range(i + 1, len(characters)):
            char_b = characters[j]

            similarity = calculate_similarity(
                vectors_a,
                features[char_b],
            )

            matrix[i, j] = similarity
            matrix[j, i] = similarity

            results.append((char_a, char_b, similarity))

    results.sort(
        key=lambda item: item[2],
        reverse=True,
    )

    return characters, matrix, results


# --------------------------------------------------
# Visualization
# --------------------------------------------------

def save_heatmap(characters, matrix):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    size = max(9, len(characters) * 0.7)
    fig, ax = plt.subplots(figsize=(size, size))

    # Use the observed value range so small differences remain visible.
    vmin = float(np.min(matrix))
    vmax = float(np.max(matrix))
    if np.isclose(vmin, vmax):
        vmin = max(-1.0, vmin - 0.001)
        vmax = min(1.0, vmax + 0.001)

    image = ax.imshow(
        matrix,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xticks(range(len(characters)))
    ax.set_yticks(range(len(characters)))
    ax.set_xticklabels(characters)
    ax.set_yticklabels(characters)

    ax.set_title("CNN Feature Similarity Between Characters")
    ax.set_xlabel("Character")
    ax.set_ylabel("Character")

    fig.colorbar(
        image,
        ax=ax,
        label="Cosine Similarity",
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "cnn_feature_similarity.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"\nSaved heatmap to: {output_path}")


def save_character_grid(fonts):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(12, 8),
    )

    for ax, character in zip(axes.flat, CHARACTERS):
        compatible_font = next(
            (
                font
                for font in fonts
                if character in font["coverage"]
            ),
            None,
        )

        if compatible_font is None:
            ax.set_title(f"{character!r} (no font)")
            ax.axis("off")
            continue

        image = render_character(
            character,
            compatible_font["path"],
        )

        ax.imshow(
            image.squeeze().numpy(),
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        ax.set_title(repr(character))
        ax.axis("off")

    plt.tight_layout()

    path = OUTPUT_DIR / "rendered_characters.png"
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved character grid to: {path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    fonts = load_fonts()

    if not fonts:
        raise RuntimeError(f"No fonts found in {FONT_DIR.resolve()}")

    cnn = load_model()

    print("\nExtracting background-corrected CNN features...")

    features, changes = extract_features(
        cnn,
        fonts,
    )

    debug_feature_vectors(features)
    print_relative_changes(changes)

    print("\nCalculating similarities...")

    characters, matrix, results = analyze_similarities(features)

    print("\n--- Most Similar Different Characters ---")

    for char_a, char_b, similarity in results[:20]:
        print(
            f"'{char_a}' <-> '{char_b}': "
            f"{similarity:.8f}"
        )

    print("\n--- Average Similarity ---")

    different_character_similarity = [
        item[2]
        for item in results
    ]

    same_character_similarity = [
        matrix[i, i]
        for i in range(len(characters))
    ]

    if same_character_similarity:
        print(
            "Same character, different fonts: "
            f"{np.mean(same_character_similarity):.8f}"
        )

    if different_character_similarity:
        print(
            "Different characters: "
            f"{np.mean(different_character_similarity):.8f}"
        )

    save_character_grid(fonts)
    save_heatmap(characters, matrix)


if __name__ == "__main__":
    main()
