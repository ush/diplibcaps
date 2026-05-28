from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from loguru import logger

ALIGNMENT_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "centre": WD_ALIGN_PARAGRAPH.CENTER,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    "justified": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


class docxGeneratorService:

    def __init__(self):
        self.doc = Document()
        logger.info("docxGenerator initialized")

    def addNewParagraph(self, text):
        if text.strip():
            self.doc.add_paragraph(text)
            logger.debug("Added paragraph to docx")

    def addFormattedParagraph(self, item):
        lines = item.get("lines") or []
        if not lines and not item.get("text"):
            return
        paragraph = self.doc.add_paragraph()
        alignment = item.get("alignment")
        if alignment and str(alignment).lower() in ALIGNMENT_MAP:
            paragraph.alignment = ALIGNMENT_MAP[str(alignment).lower()]

        if lines:
            for line_idx, line in enumerate(lines):
                words = line.get("words") or []
                if not words and line.get("text"):
                    words = [{"text": line.get("text", "")}]
                for word in words:
                    text = word.get("text", "")
                    if not text:
                        continue
                    run = paragraph.add_run(text + " ")
                    if word.get("bold"):
                        run.bold = True
                    if word.get("italic"):
                        run.italic = True
                    size_pt = word.get("font_size_pt")
                    if size_pt:
                        try:
                            run.font.size = Pt(float(size_pt))
                        except Exception as e:
                            logger.debug(f"Skipping invalid font_size_pt={size_pt}: {e}")
                    color_rgb = word.get("color_rgb")
                    if color_rgb and len(color_rgb) == 3:
                        try:
                            r, g, b = (int(c) for c in color_rgb)
                            run.font.color.rgb = RGBColor(r, g, b)
                        except Exception as e:
                            logger.debug(f"Skipping invalid color_rgb={color_rgb}: {e}")
                if line_idx < len(lines) - 1:
                    paragraph.add_run().add_break()
        else:
            paragraph.add_run(item.get("text", ""))
        logger.debug("Added formatted paragraph to docx")

    def addNewTable(self, tableData):
        logger.info("Adding table to docx")
        rows_count = len(tableData)
        if rows_count == 0:
            return

        cols_count = max(len(row) for row in tableData) if rows_count > 0 else 0

        if cols_count == 0:
            return

        table = self.doc.add_table(rows=rows_count, cols=cols_count)
        table.style = 'Table Grid'

        for r_idx, row in enumerate(tableData):
            for c_idx, cellText in enumerate(row):
                if c_idx < cols_count:
                    table.cell(r_idx, c_idx).text = str(cellText)

    def generateDocx(self, extractedData, outputPath):
        logger.info(f"Starting docx generation: {outputPath}")

        for item in extractedData:
            kind = item.get("type")
            if kind == "paragraph":
                self.addFormattedParagraph(item)
            elif kind == "text_line":
                self.addNewParagraph(item.get("text", ""))
            elif kind == "table":
                self.addNewTable(item.get("data", [[]]))

        self.doc.save(outputPath)
        logger.info(f"Docx file saved successfully at: {outputPath}")
        return outputPath
