
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ml.ocr.config.charset import encode_text, normalize_ocr_text
from ml.ocr.scripts.real_world.medication.annotation import (
    HierarchicalAnnotationBuilder,
)


PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754

MARGIN = 85

BLACK = (25, 25, 25)
GRAY = (110, 110, 110)
LIGHT_GRAY = (225, 225, 225)
WHITE = (255, 255, 255)


class MedicationRenderer:

    def __init__(self, font_paths):
        if not font_paths:
            raise ValueError("No fonts provided.")

        self.font_paths = list(font_paths)

    def render(self, document, image_name=None):

        image = Image.new(
            "RGB",
            (PAGE_WIDTH, PAGE_HEIGHT),
            WHITE,
        )

        draw = ImageDraw.Draw(image)

        image_name = image_name or f"{document['document_id']}.png"
        self.annotation_builder = HierarchicalAnnotationBuilder(
            document_id=document["document_id"],
            image_name=image_name,
            width=PAGE_WIDTH,
            height=PAGE_HEIGHT,
        )

        all_text = self._collect_text(document)

        font_path = self._select_font(all_text)

        self.fonts = {
            "title": ImageFont.truetype(str(font_path), 34),
            "section": ImageFont.truetype(str(font_path), 24),
            "body": ImageFont.truetype(str(font_path), 19),
            "small": ImageFont.truetype(str(font_path), 15),
            "table": ImageFont.truetype(str(font_path), 16),
            "table_bold": ImageFont.truetype(str(font_path), 14),
            "table_compact": ImageFont.truetype(str(font_path), 13),
        }

        self.image = image
        self.draw = draw
        self.font_path = font_path

        self._draw_header(document)

        layout = document["layout"]

        if layout == "classic":
            self._draw_classic(document)

        elif layout == "administration":
            self._draw_administration(document)

        elif layout == "overview":
            self._draw_overview(document)

        elif layout == "structured_medication_plan":
            self._draw_structured_medication_plan(document)

        else:
            raise ValueError(f"Unknown layout: {layout}")

        self._draw_footer(document)

        return image, self.annotation_builder.build()

    # --------------------------------------------------
    # Font handling
    # --------------------------------------------------

    def _collect_text(self, document):

        texts = [
            "Medikationsplan",
            document["patient"]["name"],
            document["patient"]["birth_date"],
            document["patient"]["patient_id"],
            document["prescriber"],
        ]

        for medication in document["medications"]:
            texts.extend([
                medication["name"],
                medication.get("brand_name", medication["name"]),
                medication["strength"],
                medication["form"],
                medication.get("unit", "Tbl."),
                medication["indication"],
                medication["instructions"],
            ])

        return " ".join(texts)

    def _select_font(self, text):

        text = normalize_ocr_text(text)

        encode_text(text)

        random.shuffle(self.font_paths)

        for path in self.font_paths:
            try:
                font = ImageFont.truetype(
                    str(path),
                    20,
                )

                # Check that the selected font can render the text.
                if font.getmask(text).getbbox() is not None:
                    return path

            except OSError:
                continue

        raise RuntimeError(
            "No usable font found for document."
        )

    # --------------------------------------------------
    # Primitive drawing methods
    # --------------------------------------------------

    def _text(
        self,
        text,
        x,
        y,
        style="body",
        role="text",
        cell_id=None,
        block_id=None,
    ):

        text = normalize_ocr_text(str(text))

        encode_text(text)

        font = self.fonts[style]

        bbox = self.draw.textbbox(
            (x, y),
            text,
            font=font,
        )

        self.draw.text(
            (x, y),
            text,
            font=font,
            fill=BLACK,
        )

        block_key, block_type = self._annotation_group(
            role, cell_id, text, block_id
        )

        self.annotation_builder.add_line(
            text=text,
            role=role,
            bbox=bbox,
            origin=(x, y),
            font=font,
            draw=self.draw,
            block_key=block_key,
            block_type=block_type,
        )

        return bbox[3] - bbox[1]

    @staticmethod
    def _annotation_group(role, cell_id, text, block_id=None):
        if block_id is not None:
            return block_id, "medication_details"
        if role in {"patient_name", "patient_birth_date", "patient_id"}:
            return "patient", "patient_information"
        if role in {"document_date", "valid_from"}:
            return "document_dates", "document_metadata"
        if role in {"table_header", "table_cell"}:
            return "medication_table", "table"
        if role == "instruction":
            return "administration_instructions", "instructions"
        if role == "title":
            return "document_title", "title"
        if role == "section":
            return f"section:{text}", "section"
        if role in {"prescriber", "document_id", "disclaimer"}:
            return "footer", "footer"
        if role in {"medication_name", "strength", "form", "indication", "dosage"}:
            # Overview cards share one semantic medication-details block.
            return "medication_overview", "medication_details"
        return f"role:{role}", role

    def _line(self, x1, y1, x2, y2, color=LIGHT_GRAY, width=1):

        self.draw.line(
            (x1, y1, x2, y2),
            fill=color,
            width=width,
        )

    def _rectangle(
        self,
        x1,
        y1,
        x2,
        y2,
        fill=None,
        outline=LIGHT_GRAY,
    ):

        self.draw.rectangle(
            (x1, y1, x2, y2),
            fill=fill,
            outline=outline,
        )

    # --------------------------------------------------
    # Header
    # --------------------------------------------------

    def _draw_header(self, document):

        patient = document["patient"]

        x = MARGIN
        y = 65

        self._text(
            "MEDIKATIONSPLAN",
            x,
            y,
            "title",
            "title",
        )

        y += 65

        self._text(
            patient["name"],
            x,
            y,
            "section",
            "patient_name",
        )

        self._text(
            f"Geburtsdatum: {patient['birth_date']}",
            x,
            y + 38,
            "body",
            "patient_birth_date",
        )

        self._text(
            f"Patienten-ID: {patient['patient_id']}",
            x,
            y + 68,
            "body",
            "patient_id",
        )

        self._text(
            f"Erstellt am: {document['created_at']}",
            800,
            y + 38,
            "body",
            "document_date",
        )

        self._text(
            f"Gültig ab: {document['valid_from']}",
            800,
            y + 68,
            "body",
            "valid_from",
        )

        self._line(
            MARGIN,
            250,
            PAGE_WIDTH - MARGIN,
            250,
            width=2,
        )

    # --------------------------------------------------
    # Table helpers
    # --------------------------------------------------

    def _draw_table(
        self,
        headers,
        rows,
        x,
        y,
        widths,
        row_height=55,
    ):

        total_width = sum(widths)

        self._rectangle(
            x,
            y,
            x + total_width,
            y + row_height,
            fill=(235, 238, 242),
        )

        current_x = x

        for index, header in enumerate(headers):

            self._text(
                header,
                current_x + 8,
                y + 17,
                "table_bold",
                "table_header",
                f"header_{index}",
            )

            current_x += widths[index]

        current_y = y + row_height

        for row_index, row in enumerate(rows):

            self._rectangle(
                x,
                current_y,
                x + total_width,
                current_y + row_height,
                fill=(
                    (250, 250, 250)
                    if row_index % 2 == 0
                    else WHITE
                ),
            )

            current_x = x

            for column_index, value in enumerate(row):

                self._text(
                    value,
                    current_x + 8,
                    current_y + 17,
                    "table",
                    "table_cell",
                    f"row_{row_index}_col_{column_index}",
                )

                current_x += widths[column_index]

            current_y += row_height

        current_x = x

        for width in widths[:-1]:
            current_x += width

            self._line(
                current_x,
                y,
                current_x,
                current_y,
            )

        return current_y

    # --------------------------------------------------
    # Layout A: Classic
    # --------------------------------------------------

    def _draw_classic(self, document):

        y = 290

        self._text(
            "Dauermedikation",
            MARGIN,
            y,
            "section",
            "section",
        )

        y += 45

        headers = [
            "Medikament",
            "Stärke",
            "Morgens",
            "Mittags",
            "Abends",
            "Nachts",
        ]

        widths = [350, 150, 125, 125, 125, 125]

        rows = []

        for medication in document["regular_medications"]:

            dosage = medication["dosage"]

            rows.append([
                medication["name"],
                medication["strength"],
                str(dosage[0]),
                str(dosage[1]),
                str(dosage[2]),
                str(dosage[3]),
            ])

        y = self._draw_table(
            headers,
            rows,
            MARGIN,
            y,
            widths,
            58,
        )

        if document["prn_medications"]:

            y += 55

            self._text(
                "Bedarfsmedikation",
                MARGIN,
                y,
                "section",
                "section",
            )

            y += 45

            headers = [
                "Medikament",
                "Stärke",
                "Indikation",
                "Max. Gaben",
            ]

            widths = [270, 150, 350, 250]

            rows = [
                [
                    item["name"],
                    item["strength"],
                    item["indication"],
                    str(item["prn_max"]),
                ]
                for item in document["prn_medications"]
            ]

            self._draw_table(
                headers,
                rows,
                MARGIN,
                y,
                widths,
                58,
            )

    # --------------------------------------------------
    # Layout B: Administration
    # --------------------------------------------------

    def _draw_administration(self, document):

        y = 300

        self._text(
            "Medikamentengabe",
            MARGIN,
            y,
            "section",
            "section",
        )

        y += 55

        headers = [
            "Uhrzeit",
            "Medikament",
            "Stärke",
            "Dosierung",
            "Form",
        ]

        widths = [130, 300, 150, 150, 240]

        rows = []

        for medication in document["regular_medications"]:

            for index, amount in enumerate(medication["dosage"]):

                if amount == 0:
                    continue

                rows.append([
                    medication["times"][index],
                    medication["name"],
                    medication["strength"],
                    str(amount),
                    medication["form"],
                ])

        rows.sort(key=lambda row: row[0])

        self._draw_table(
            headers,
            rows,
            MARGIN,
            y,
            widths,
            65,
        )

        y += 65 * (len(rows) + 2)

        self._text(
            "Hinweise zur Verabreichung",
            MARGIN,
            y,
            "section",
            "section",
        )

        y += 45

        for medication in document["medications"]:

            self._text(
                f"{medication['name']}: {medication['instructions']}",
                MARGIN,
                y,
                "body",
                "instruction",
            )

            y += 34

    # --------------------------------------------------
    # Layout C: Overview
    # --------------------------------------------------

    def _draw_overview(self, document):

        y = 300

        self._text(
            "Medikamentenübersicht",
            MARGIN,
            y,
            "section",
            "section",
        )

        y += 55

        for medication in document["medications"]:

            self._rectangle(
                MARGIN,
                y,
                PAGE_WIDTH - MARGIN,
                y + 150,
                fill=(248, 249, 250),
            )

            self._text(
                medication["name"],
                MARGIN + 18,
                y + 15,
                "section",
                "medication_name",
                block_id=f"medication:{medication['name']}",
            )

            self._text(
                f"Stärke: {medication['strength']}",
                MARGIN + 18,
                y + 55,
                "body",
                "strength",
                block_id=f"medication:{medication['name']}",
            )

            self._text(
                f"Darreichungsform: {medication['form']}",
                MARGIN + 18,
                y + 85,
                "body",
                "form",
                block_id=f"medication:{medication['name']}",
            )

            self._text(
                f"Indikation: {medication['indication']}",
                MARGIN + 18,
                y + 115,
                "small",
                "indication",
                block_id=f"medication:{medication['name']}",
            )

            dosage = " - ".join(
                str(value)
                for value in medication["dosage"]
            )

            self._text(
                f"Dosierung: {dosage}",
                750,
                y + 55,
                "body",
                "dosage",
                block_id=f"medication:{medication['name']}",
            )

            y += 175


    # --------------------------------------------------
    # Layout D: Structured patient medication plan
    # --------------------------------------------------

    def _draw_structured_medication_plan(self, document):
        """
        Compact tabular medication plan inspired by common German
        patient medication overviews. All text is synthetic test data.
        """

        # Header area with compact metadata, similar to the reference.
        self._text(
            "Patientenbezogener Medikationsplan",
            MARGIN,
            275,
            "section",
            "section",
        )

        headers = [
            "Wirkstoff",
            "Handelsname",
            "Stärke",
            "Form",
            "Mo",
            "Mi",
            "Ab",
            "ZN",
            "Einheit",
            "Hinweise",
            "Grund",
        ]

        widths = [140, 155, 78, 82, 42, 42, 42, 42, 68, 205, 132]
        x = MARGIN
        y = 330
        header_height = 54
        row_height = 112
        total_width = sum(widths)

        if total_width > PAGE_WIDTH - 2 * MARGIN:
            raise ValueError(
                f"Structured medication table is too wide: {total_width}px"
            )

        # Header background and border.
        self._rectangle(
            x, y, x + total_width, y + header_height,
            fill=(238, 240, 242),
            outline=GRAY,
        )

        current_x = x
        for column_index, header in enumerate(headers):
            self._draw_cell_text(
                header,
                current_x + 5,
                y + 8,
                widths[column_index] - 10,
                header_height - 12,
                style="table_bold",
                role="table_header",
                cell_id=f"structured_header_{column_index}",
            )
            current_x += widths[column_index]

        medications = document["medications"]
        current_y = y + header_height

        for row_index, medication in enumerate(medications):
            row_fill = (250, 250, 250) if row_index % 2 == 0 else WHITE
            self._rectangle(
                x,
                current_y,
                x + total_width,
                current_y + row_height,
                fill=row_fill,
                outline=GRAY,
            )

            dosage = medication.get("dosage_display")
            if not dosage:
                dosage = [str(value) for value in medication["dosage"]]

            # Zero doses are represented by empty cells, as on many plans.
            dosage_cells = (
                ["", "", "", ""]
                if medication.get("is_prn")
                else [
                    "" if value in ("0", "0.0", "0,0") else str(value)
                    for value in dosage
                ]
            )

            instruction = medication["instructions"]
            if medication.get("is_prn"):
                instruction = (
                    f"Bei Bedarf (max. {medication.get('prn_max')} Gaben): "
                    f"{instruction}"
                )

            values = [
                medication["name"],
                medication.get("brand_name", medication["name"]),
                medication["strength"],
                medication["form"],
                *dosage_cells,
                medication.get("unit", "Tbl."),
                instruction,
                medication["indication"],
            ]

            current_x = x
            for column_index, value in enumerate(values):
                if value:
                    self._draw_cell_text(
                        value,
                        current_x + 5,
                        current_y + 8,
                        widths[column_index] - 10,
                        row_height - 16,
                        style="table_compact",
                        role="table_cell",
                        cell_id=f"structured_row_{row_index}_col_{column_index}",
                    )
                current_x += widths[column_index]

            current_y += row_height

        # Draw complete vertical and horizontal grid lines.
        current_x = x
        self._line(x, y, x + total_width, y, color=GRAY)
        self._line(x, current_y, x + total_width, current_y, color=GRAY)
        for width in widths:
            current_x += width
            self._line(current_x, y, current_x, current_y, color=GRAY)

        # Footer note specific to the synthetic form.
        note_y = current_y + 24
        self._text(
            "Einnahmezeiten: Mo = morgens, Mi = mittags, Ab = abends, ZN = zur Nacht",
            MARGIN,
            note_y,
            "small",
            "legend",
        )
    def _draw_cell_text(
        self,
        text,
        x,
        y,
        max_width,
        max_height,
        style="table_compact",
        role="table_cell",
        cell_id=None,
    ):
        """Wrap text inside a table cell and annotate each rendered line."""

        text = normalize_ocr_text(str(text)).strip()
        if not text:
            return

        font = self.fonts[style]
        words = text.split()
        lines = []
        current = ""

        for word in words:
            candidate = word if not current else f"{current} {word}"
            if self.draw.textlength(candidate, font=font) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word

        if current:
            lines.append(current)

        # Preserve legibility; unusually long content is clipped to cell capacity.
        line_height = max(15, font.size + 3)
        max_lines = max(1, max_height // line_height)
        lines = lines[:max_lines]

        for line_index, line in enumerate(lines):
            self._text(
                line,
                x,
                y + line_index * line_height,
                style,
                role,
                f"{cell_id}_line_{line_index}" if cell_id else None,
                block_id="structured_medication_table",
            )

    # --------------------------------------------------
    # Footer
    # --------------------------------------------------

    def _draw_footer(self, document):

        y = PAGE_HEIGHT - 150

        self._line(
            MARGIN,
            y,
            PAGE_WIDTH - MARGIN,
            y,
        )

        self._text(
            f"Verordnende Stelle: {document['prescriber']}",
            MARGIN,
            y + 20,
            "small",
            "prescriber",
        )

        self._text(
            f"Dokument-ID: {document['document_id']}",
            MARGIN,
            y + 48,
            "small",
            "document_id",
        )

        self._text(
            "FIKTIVES TESTDOKUMENT - NICHT ZUR MEDIKATION VERWENDEN",
            MARGIN,
            y + 80,
            "small",
            "disclaimer",
        )
