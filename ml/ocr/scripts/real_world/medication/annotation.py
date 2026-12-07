from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import re


@dataclass
class CharacterAnnotation:
    id: str
    text: str
    bbox: list[float]


@dataclass
class WordAnnotation:
    id: str
    text: str
    bbox: list[float]
    reading_order: int
    characters: list[CharacterAnnotation] = field(default_factory=list)


@dataclass
class LineAnnotation:
    id: str
    text: str
    bbox: list[float]
    reading_order: int
    role: str
    words: list[WordAnnotation] = field(default_factory=list)


@dataclass
class BlockAnnotation:
    id: str
    type: str
    bbox: list[float]
    reading_order: int
    lines: list[LineAnnotation] = field(default_factory=list)


@dataclass
class DocumentAnnotation:
    document_id: str
    image: str
    width: int
    height: int
    coordinate_system: str
    text: str
    blocks: list[BlockAnnotation]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_bbox(bbox: tuple[float, float, float, float] | list[float],
                   width: int, height: int) -> list[float]:
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    x1, y1, x2, y2 = map(float, bbox)
    values = [x1 / width, y1 / height, x2 / width, y2 / height]
    return [round(min(1.0, max(0.0, value)), 8) for value in values]


def union_bboxes(boxes: list[list[float]]) -> list[float]:
    if not boxes:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


class HierarchicalAnnotationBuilder:
    """Build Document -> Block -> Line -> Word -> Character annotations."""

    def __init__(self, document_id: str, image_name: str, width: int, height: int):
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive.")
        self.document_id = document_id
        self.image_name = image_name
        self.width = width
        self.height = height
        self._blocks: dict[str, BlockAnnotation] = {}
        self._block_order: list[str] = []
        self._line_counter = 0

    def add_line(self, *, text: str, role: str, bbox: tuple[int, int, int, int],
                 origin: tuple[int, int], font: Any, draw: Any,
                 block_key: str, block_type: str | None = None) -> None:
        text = str(text)
        if not text:
            return

        if block_key not in self._blocks:
            block = BlockAnnotation(
                id=f"{self.document_id}-block-{len(self._block_order):04d}",
                type=block_type or role,
                bbox=[0.0, 0.0, 0.0, 0.0],
                reading_order=len(self._block_order),
            )
            self._blocks[block_key] = block
            self._block_order.append(block_key)
        block = self._blocks[block_key]

        x, y = origin
        line_id = f"{block.id}-line-{len(block.lines):04d}"
        words: list[WordAnnotation] = []

        # Split on whitespace but retain exact word character spans.
        for word_index, match in enumerate(re.finditer(r"\S+", text)):
            word = match.group(0)
            prefix = text[:match.start()]
            word_x = x + draw.textlength(prefix, font=font)
            word_bbox_px = draw.textbbox((word_x, y), word, font=font)
            word_bbox = normalize_bbox(word_bbox_px, self.width, self.height)
            characters: list[CharacterAnnotation] = []

            for char_index, char in enumerate(word):
                char_prefix = word[:char_index]
                char_x = word_x + draw.textlength(char_prefix, font=font)
                char_bbox_px = draw.textbbox((char_x, y), char, font=font)
                characters.append(CharacterAnnotation(
                    id=f"{line_id}-word-{word_index:04d}-char-{char_index:04d}",
                    text=char,
                    bbox=normalize_bbox(char_bbox_px, self.width, self.height),
                ))

            words.append(WordAnnotation(
                id=f"{line_id}-word-{word_index:04d}",
                text=word,
                bbox=word_bbox,
                reading_order=word_index,
                characters=characters,
            ))

        line = LineAnnotation(
            id=line_id,
            text=text,
            bbox=normalize_bbox(bbox, self.width, self.height),
            reading_order=self._line_counter,
            role=role,
            words=words,
        )
        self._line_counter += 1
        block.lines.append(line)
        block.bbox = union_bboxes(
            [block.bbox] + [line.bbox] if block.lines[:-1] else [line.bbox]
        )

    def build(self) -> DocumentAnnotation:
        blocks = [self._blocks[key] for key in self._block_order]
        ordered_lines = sorted(
            (line for block in blocks for line in block.lines),
            key=lambda line: line.reading_order,
        )
        text = "\\n".join(line.text for line in ordered_lines)
        return DocumentAnnotation(
            document_id=self.document_id,
            image=self.image_name,
            width=self.width,
            height=self.height,
            coordinate_system="normalized",
            text=text,
            blocks=blocks,
        )
