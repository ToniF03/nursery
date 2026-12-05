
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

from fontTools.ttLib import TTFont

from ml.ocr.config.charset import CHARACTERS, CHAR_TO_ID
from ml.ocr.models.crnn import CRNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

IMAGE_SIZE = 64
IMAGES_PER_CHARACTER = 200

BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FONT_DIR = Path("ml/ocr/dataset/fonts")

CHECKPOINT_PATH = Path(
    "ml/ocr/checkpoints/v2/best_model.pt"
)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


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


def load_compatible_fonts():
    font_files = list(FONT_DIR.glob("*.ttf"))

    compatible_fonts = []

    for font_path in font_files:
        supported = get_font_characters(font_path)

        if set(CHARACTERS).issubset(supported):
            compatible_fonts.append(font_path)

    if len(compatible_fonts) < 2:
        raise RuntimeError(
            "Not enough compatible fonts found."
        )

    print(f"Loaded {len(compatible_fonts)} compatible fonts.")

    return compatible_fonts


# --------------------------------------------------
# Character image generation
# --------------------------------------------------

def render_character(character, font_path):
    font_size = random.randint(22, 34)

    font = ImageFont.truetype(
        str(font_path),
        font_size
    )

    image = Image.new(
        "L",
        (IMAGE_SIZE, IMAGE_SIZE),
        255
    )

    draw = ImageDraw.Draw(image)

    bbox = draw.textbbox(
        (0, 0),
        character,
        font=font
    )

    left, top, right, bottom = bbox

    text_width = right - left
    text_height = bottom - top

    # Center the glyph with a little random displacement.
    x = (IMAGE_SIZE - text_width) / 2 - left
    y = (IMAGE_SIZE - text_height) / 2 - top

    x += random.randint(-2, 2)
    y += random.randint(-2, 2)

    draw.text(
        (x, y),
        character,
        fill=0,
        font=font
    )

    # Small rotation to simulate natural variation.
    angle = random.uniform(-1.0, 1.0)

    image = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255
    )

    pixels = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    return torch.from_numpy(pixels).unsqueeze(0)


def create_character_dataset(fonts):
    images = []
    labels = []
    font_indices = []

    print("\nGenerating character images...")

    for font_index, font_path in enumerate(fonts):

        for character in CHARACTERS:

            for _ in range(IMAGES_PER_CHARACTER):
                image = render_character(
                    character,
                    font_path
                )

                images.append(image)
                labels.append(CHAR_TO_ID[character] - 1)
                font_indices.append(font_index)

    images = torch.stack(images)

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    font_indices = torch.tensor(
        font_indices,
        dtype=torch.long
    )

    print(f"Generated {len(images)} images.")
    print(f"Number of classes: {len(CHARACTERS)}")
    print(f"Image tensor shape: {images.shape}")

    return images, labels, font_indices


# --------------------------------------------------
# Load pretrained CNN
# --------------------------------------------------

def load_pretrained_cnn():
    print("\nLoading pretrained CRNN...")

    crnn = CRNN().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    crnn.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"Loaded checkpoint from epoch "
        f"{checkpoint['epoch']}"
    )

    cnn = crnn.cnn

    cnn.eval()

    # Freeze all CNN parameters.
    for parameter in cnn.parameters():
        parameter.requires_grad = False

    return cnn


# --------------------------------------------------
# Extract CNN features
# --------------------------------------------------


def extract_features(cnn, images):
    print("\nExtracting background-corrected CNN features...")

    feature_batches = []

    loader = DataLoader(
        TensorDataset(images),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    cnn.eval()

    with torch.no_grad():

        # Calculate the background feature map once.
        blank = torch.ones(
            (1, 1, IMAGE_SIZE, IMAGE_SIZE),
            device=DEVICE
        )

        blank_features = cnn(blank)

        for (batch,) in loader:
            batch = batch.to(DEVICE)

            character_features = cnn(batch)

            # Remove the background contribution.
            delta = character_features - blank_features

            # Preserve coarse spatial information.
            features = F.adaptive_avg_pool2d(
                delta,
                output_size=(2, 2)
            )

            features = features.flatten(start_dim=1)

            feature_batches.append(
                features.cpu()
            )

    features = torch.cat(feature_batches)

    print(f"Feature shape: {features.shape}")

    return features


# --------------------------------------------------
# Train/test split by font
# --------------------------------------------------

def split_by_font(features, labels, font_indices, font_count):

    indices = list(range(font_count))

    random.shuffle(indices)

    split_index = max(
        1,
        int(len(indices) * 0.8)
    )

    train_fonts = set(indices[:split_index])
    test_fonts = set(indices[split_index:])

    train_mask = torch.tensor([
        index.item() in train_fonts
        for index in font_indices
    ])

    test_mask = torch.tensor([
        index.item() in test_fonts
        for index in font_indices
    ])

    return (
        features[train_mask],
        labels[train_mask],
        features[test_mask],
        labels[test_mask],
        train_fonts,
        test_fonts
    )


# --------------------------------------------------
# Classification head
# --------------------------------------------------

class CharacterClassifier(nn.Module):

    def __init__(self, input_features, num_classes):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


# --------------------------------------------------
# Training and evaluation
# --------------------------------------------------

def train_classifier(
    classifier,
    train_features,
    train_labels,
    test_features,
    test_labels
):

    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    print("\nStarting classifier training...")

    for epoch in range(EPOCHS):

        classifier.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = classifier(features)

            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        # Measure both train and test accuracy in eval mode.
        # This disables dropout and makes the metrics comparable.
        classifier.eval()

        with torch.no_grad():
            train_logits = classifier(
                train_features.to(DEVICE)
            )
            train_predictions = train_logits.argmax(dim=1)

            train_accuracy = (
                train_predictions
                == train_labels.to(DEVICE)
            ).float().mean().item()

            test_logits = classifier(
                test_features.to(DEVICE)
            )
            test_predictions = test_logits.argmax(dim=1)

            test_accuracy = (
                test_predictions
                == test_labels.to(DEVICE)
            ).float().mean().item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}% | "
            f"Test Accuracy: {test_accuracy * 100:.2f}%"
        )

    return classifier


def analyze_confusion_matrix(
    classifier,
    test_features,
    test_labels
):
    from collections import Counter

    import matplotlib.pyplot as plt

    print("\nAnalyzing character confusion...")

    classifier.eval()

    with torch.no_grad():
        logits = classifier(
            test_features.to(DEVICE)
        )

        predictions = logits.argmax(dim=1).cpu()

    labels = test_labels.cpu()

    num_classes = len(CHARACTERS)

    confusion = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.long
    )

    for actual, predicted in zip(labels, predictions):
        confusion[actual, predicted] += 1

    # Per-character accuracy.
    print("\n--- Per Character Accuracy ---")

    class_results = []

    for index, character in enumerate(CHARACTERS):
        total = confusion[index].sum().item()
        correct = confusion[index, index].item()

        accuracy = correct / total if total else 0.0

        class_results.append((
            character,
            accuracy,
            total
        ))

    class_results.sort(key=lambda item: item[1])

    for character, accuracy, total in class_results:
        print(
            f"{repr(character):8s} "
            f"Accuracy: {accuracy * 100:6.2f}% "
            f"Samples: {total}"
        )

    # Most frequent misclassifications.
    errors = []

    for actual in range(num_classes):
        for predicted in range(num_classes):

            if actual == predicted:
                continue

            count = confusion[actual, predicted].item()

            if count > 0:
                errors.append((
                    count,
                    CHARACTERS[actual],
                    CHARACTERS[predicted]
                ))

    errors.sort(reverse=True)

    print("\n--- Most Common Misclassifications ---")

    for count, actual, predicted in errors[:30]:
        print(
            f"{repr(actual):8s} -> "
            f"{repr(predicted):8s}: {count}"
        )

    # Normalize rows to percentages.
    row_sums = confusion.sum(dim=1, keepdim=True).clamp(min=1)

    normalized = (
        confusion.float() / row_sums.float()
    ).numpy()

    # Visualization.
    fig, ax = plt.subplots(figsize=(20, 18))

    image = ax.imshow(
        normalized,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))

    ax.set_xticklabels(CHARACTERS, fontsize=7)
    ax.set_yticklabels(CHARACTERS, fontsize=7)

    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("Actual Character")

    ax.set_title("Character Classifier Confusion Matrix")

    fig.colorbar(
        image,
        ax=ax,
        label="Recognition Rate"
    )

    plt.tight_layout()

    output_dir = Path(
        "ml/ocr/dataset/v2/analysis"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "character_confusion_matrix.png"

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    print(f"\nSaved confusion matrix: {output_path}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print(f"Device: {DEVICE}")

    fonts = load_compatible_fonts()

    images, labels, font_indices = (
        create_character_dataset(fonts)
    )

    cnn = load_pretrained_cnn()

    features = extract_features(
        cnn,
        images
    )

    cache_path = Path(
        "ml/ocr/dataset/v2/analysis/character_features.pt"
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "features": features,
            "labels": labels,
            "font_indices": font_indices,
        },
        cache_path
    )

    print(f"Saved feature cache: {cache_path}")

    (
        train_features,
        train_labels,
        test_features,
        test_labels,
        train_fonts,
        test_fonts
    ) = split_by_font(
        features,
        labels,
        font_indices,
        len(fonts)
    )

    print("\nDataset split:")
    print(f"Training fonts: {len(train_fonts)}")
    print(f"Testing fonts: {len(test_fonts)}")
    print(f"Training images: {len(train_labels)}")
    print(f"Testing images: {len(test_labels)}")

    classifier = CharacterClassifier(
        input_features=features.shape[1],
        num_classes=len(CHARACTERS)
    ).to(DEVICE)

    classifier = train_classifier(
        classifier,
        train_features,
        train_labels,
        test_features,
        test_labels
    )
    
    analyze_confusion_matrix(
        classifier,
        test_features,
        test_labels
    )

    print("\nCharacter classifier test completed.")


if __name__ == "__main__":
    main()
