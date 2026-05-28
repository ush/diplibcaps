import csv
import cv2
from loguru import logger
import os
import subprocess
import sys
import types

sys.modules.setdefault('albumentations.pytorch', types.ModuleType('albumentations.pytorch'))
sys.modules.setdefault('albumentations.pytorch.transforms', types.ModuleType('albumentations.pytorch.transforms'))

try:
    import easyocr
    _EASYOCR_IMPORT_ERROR = None
except Exception as _e:
    easyocr = None
    _EASYOCR_IMPORT_ERROR = _e

try:
    from paddleocr import PaddleOCR
    _PADDLE_IMPORT_ERROR = None
except Exception as _e:
    PaddleOCR = None
    _PADDLE_IMPORT_ERROR = _e

class ocrComparerService:
    ENGINES = ("tesseract", "paddleocr", "easyocr", "yandex")

    def __init__(self, ocrService, orientationService):
        self.ocrService = ocrService
        self.orientationService = orientationService
        self.output_dir = "output"
        self.base_name = "run"
        self.paddle_ocr = None
        self.easy_reader = None
        if PaddleOCR is None:
            logger.warning(f"ocrComparerService: PaddleOCR unavailable: {_PADDLE_IMPORT_ERROR}")
        else:
            try:
                self.paddle_ocr = PaddleOCR(use_angle_cls=False, lang='cyrillic', show_log=False,
                                            use_gpu=False, enable_mkldnn=False, use_tensorrt=False)
                logger.info("ocrComparerService: PaddleOCR ready")
            except Exception as e:
                logger.warning(f"ocrComparerService: PaddleOCR unavailable: {e}")
        if easyocr is None:
            logger.warning(
                f"ocrComparerService: EasyOCR unavailable: {_EASYOCR_IMPORT_ERROR}. "
                "EasyOCR requires a working torch install; on Windows reinstall via "
                "'pip install torch --index-url https://download.pytorch.org/whl/cpu'."
            )
        else:
            try:
                self.easy_reader = easyocr.Reader(['ru', 'en'], gpu=False, verbose=False)
                logger.info("ocrComparerService: EasyOCR ready")
            except Exception as e:
                logger.warning(
                    f"ocrComparerService: EasyOCR unavailable: {e}. "
                    "EasyOCR requires a working torch install; on Windows reinstall via "
                    "'pip install torch --index-url https://download.pytorch.org/whl/cpu'."
                )
        logger.info("ocrComparerService initialized")

    def setRunContext(self, output_dir, base_name):
        self.output_dir = output_dir or self.output_dir
        self.base_name = base_name or self.base_name
        logger.debug(f"ocrComparerService: run context set to output_dir={self.output_dir}, base_name={self.base_name}")

    def processNonTable(self, image_path):
        logger.info(f"ocrComparerService: comparing OCR engines on non-table {image_path}")
        name = os.path.basename(image_path)

        best_lines = []
        best_caps = -1.0
        best_engine = None
        for engine in self.ENGINES:
            try:
                lines = self.linesFromEngine(engine, image_path)
                text = " ".join(line.get("text", "") for line in lines)
                caps = float(self.ocrService.calculateCapsScore(text))
            except Exception as e:
                logger.warning(f"ocrComparerService: {engine} failed on non-table: {e}")
                lines, caps = [], 0.0
            self.logCsv(image=name, kind="text", model=engine, caps=caps)
            logger.debug(f"ocrComparerService: non-table {engine} CAPS={caps:.3f} lines={len(lines)}")
            if caps > best_caps:
                best_caps = caps
                best_lines = lines
                best_engine = engine

        logger.info(f"ocrComparerService: non-table winner = {best_engine} (CAPS={best_caps:.3f})")
        return best_lines

    def processTable(self, table_img, table_id, output_path, bbox):
        logger.info(f"ocrComparerService: comparing OCR engines on table {table_id}")
        table_img_aligned = self.orientationService.deskew(table_img)
        cv2.imwrite(output_path, table_img_aligned)
        name = os.path.basename(output_path)

        best_words = []
        best_caps = -1.0
        best_engine = None
        for engine in self.ENGINES:
            try:
                words = self.wordsFromEngine(engine, output_path)
                text = " ".join(w.get("text", "") for w in words)
                caps = float(self.ocrService.calculateCapsScore(text))
            except Exception as e:
                logger.warning(f"ocrComparerService: {engine} failed on table: {e}")
                words, caps = [], 0.0
            self.logCsv(image=name, kind="table", model=engine, caps=caps)
            logger.debug(f"ocrComparerService: table {engine} CAPS={caps:.3f} words={len(words)}")
            if caps > best_caps:
                best_caps = caps
                best_words = words
                best_engine = engine

        logger.info(f"ocrComparerService: table winner = {best_engine} (CAPS={best_caps:.3f})")
        if not best_words:
            return None
        return self.assembleTable(best_words, bbox)

    def wordsFromEngine(self, engine, image_path):
        if engine == "tesseract":
            return self.tesseractWords(image_path)
        if engine == "paddleocr":
            return self.paddleWords(image_path)
        if engine == "easyocr":
            return self.easyocrWords(image_path)
        if engine == "yandex":
            return self.yandexWords(image_path)
        return []

    def linesFromEngine(self, engine, image_path):
        if engine == "yandex":
            return self.yandexLines(image_path)
        words = self.wordsFromEngine(engine, image_path)
        return self.wordsToLines(words)

    def wordsToLines(self, words):
        items = [w for w in words if w.get("bbox")]
        if not items:
            return []
        items.sort(key=lambda w: w["bbox"][1] + w["bbox"][3] / 2)
        groups = []
        current = [items[0]]
        for w in items[1:]:
            avg_h = sum(x["bbox"][3] for x in current) / len(current)
            cy_curr = w["bbox"][1] + w["bbox"][3] / 2
            cy_prev = current[0]["bbox"][1] + current[0]["bbox"][3] / 2
            if abs(cy_curr - cy_prev) < avg_h * 0.7:
                current.append(w)
            else:
                groups.append(current)
                current = [w]
        groups.append(current)

        line_objs = []
        for group in groups:
            group.sort(key=lambda w: w["bbox"][0])
            text = " ".join(w["text"] for w in group)
            min_x = min(w["bbox"][0] for w in group)
            min_y = min(w["bbox"][1] for w in group)
            max_x = max(w["bbox"][0] + w["bbox"][2] for w in group)
            max_y = max(w["bbox"][1] + w["bbox"][3] for w in group)
            line_objs.append({
                "type": "text_line",
                "text": text,
                "confidence": float(sum(w.get("confidence", 1.0) for w in group) / len(group)),
                "bbox": (min_x, min_y, max_x - min_x, max_y - min_y),
                "words": [{"text": w["text"], "bbox": w["bbox"]} for w in group],
            })
        return line_objs

    def tesseractWords(self, image_path):
        try:
            out = subprocess.run(
                ["tesseract", image_path, "-", "-l", "rus+eng", "--psm", "6", "tsv"],
                capture_output=True, text=True, timeout=60,
                encoding="utf-8", errors="replace",
            ).stdout
        except Exception as e:
            logger.warning(f"tesseract OCR failed: {e}")
            return []
        if not out:
            return []
        words = []
        for line in out.splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            try:
                conf = float(cols[10])
                left = int(cols[6])
                top = int(cols[7])
                width = int(cols[8])
                height = int(cols[9])
            except ValueError:
                continue
            text = cols[11].strip()
            if not text or conf < 0:
                continue
            words.append({"text": text, "bbox": (left, top, width, height), "confidence": conf / 100.0})
        recognized = " ".join(w["text"] for w in words)
        logger.info(f"ocrComparerService: tesseract recognized {len(words)} words on {os.path.basename(image_path)}: {recognized!r}")
        return words

    def paddleWords(self, image_path):
        if not self.paddle_ocr:
            return []
        try:
            result = self.paddle_ocr.ocr(image_path, cls=False)
        except Exception as e:
            logger.warning(f"PaddleOCR failed: {e}")
            return []
        words = []
        if result and result[0]:
            for line in result[0]:
                if not line or len(line) < 2:
                    continue
                box = line[0]
                tc = line[1]
                text = str(tc[0]) if tc else ""
                conf = float(tc[1]) if tc and len(tc) > 1 else 1.0
                if not text:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                x0, y0 = int(min(xs)), int(min(ys))
                x1, y1 = int(max(xs)), int(max(ys))
                words.append({"text": text, "bbox": (x0, y0, x1 - x0, y1 - y0), "confidence": conf})
        recognized = " ".join(w["text"] for w in words)
        logger.info(f"ocrComparerService: paddleocr recognized {len(words)} words on {os.path.basename(image_path)}: {recognized!r}")
        return words

    def easyocrWords(self, image_path):
        if not self.easy_reader:
            return []
        try:
            results = self.easy_reader.readtext(image_path, detail=1)
        except Exception as e:
            logger.warning(f"EasyOCR failed: {e}")
            return []
        words = []
        for item in results:
            if not item or len(item) < 3:
                continue
            box = item[0]
            text = str(item[1])
            conf = float(item[2])
            if not text:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x0, y0 = int(min(xs)), int(min(ys))
            x1, y1 = int(max(xs)), int(max(ys))
            words.append({"text": text, "bbox": (x0, y0, x1 - x0, y1 - y0), "confidence": conf})
        return words

    def yandexLines(self, image_path):
        try:
            raw = self.ocrService.analyzeImage(image_path)
            lines, _ = self.ocrService.parseOcrResponse(raw)
        except Exception as e:
            logger.warning(f"Yandex OCR failed: {e}")
            return []
        return lines

    def yandexWords(self, image_path):
        lines = self.yandexLines(image_path)
        words = []
        for line in lines:
            line_words = line.get("words") or []
            if line_words:
                for w in line_words:
                    if w.get("text") and w.get("bbox"):
                        words.append({"text": w["text"], "bbox": w["bbox"], "confidence": line.get("confidence", 1.0)})
            elif line.get("text") and line.get("bbox"):
                words.append({"text": line["text"], "bbox": line["bbox"], "confidence": line.get("confidence", 1.0)})
        return words

    def logCsv(self, image, kind, model, caps):
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, f"{self.base_name}_ocrComparerServiceResults.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["image", "kind", "model", "caps"])
                w.writerow([image, kind, model, f"{caps:.4f}"])
        except Exception as e:
            logger.error(f"Failed to append CSV row: {e}")

    def assembleTable(self, all_words, bbox):
        all_words = [w for w in all_words if w.get("bbox")]
        if not all_words:
            return None

        all_words.sort(key=lambda w: w["bbox"][1] + w["bbox"][3] / 2)
        rows = []
        current_row = [all_words[0]]
        for i in range(1, len(all_words)):
            curr = all_words[i]
            prev = current_row[0]
            curr_cy = curr["bbox"][1] + curr["bbox"][3] / 2
            prev_cy = prev["bbox"][1] + prev["bbox"][3] / 2
            avg_h = sum(w["bbox"][3] for w in current_row) / len(current_row)
            if abs(curr_cy - prev_cy) < avg_h * 0.8:
                current_row.append(curr)
            else:
                rows.append(current_row)
                current_row = [curr]
        rows.append(current_row)

        row_cells = []
        for row in rows:
            row.sort(key=lambda w: w["bbox"][0])
            cells = []
            current_cell = [row[0]]
            for i in range(1, len(row)):
                prev = current_cell[-1]
                curr = row[i]
                char_width = prev["bbox"][2] / max(1, len(prev["text"]))
                gap = curr["bbox"][0] - (prev["bbox"][0] + prev["bbox"][2])
                if gap > char_width * 2.5:
                    cells.append(current_cell)
                    current_cell = [curr]
                else:
                    current_cell.append(curr)
            cells.append(current_cell)

            merged_cells = []
            for cell in cells:
                min_x = min(w["bbox"][0] for w in cell)
                max_x = max(w["bbox"][0] + w["bbox"][2] for w in cell)
                text = " ".join([w["text"] for w in cell])
                merged_cells.append({"text": text, "cx": min_x + (max_x - min_x) / 2})
            row_cells.append(merged_cells)

        all_cxs = []
        for cells in row_cells:
            for cell in cells:
                all_cxs.append(cell["cx"])

        all_cxs.sort()
        columns = []
        if all_cxs:
            current_col = [all_cxs[0]]
            for cx in all_cxs[1:]:
                if cx - current_col[-1] < 40:
                    current_col.append(cx)
                else:
                    columns.append(sum(current_col) / len(current_col))
                    current_col = [cx]
            columns.append(sum(current_col) / len(current_col))

        final_table_rows = []
        for cells in row_cells:
            row_data = [""] * len(columns)
            for cell in cells:
                if columns:
                    col_idx = min(range(len(columns)), key=lambda i: abs(columns[i] - cell["cx"]))
                    if row_data[col_idx]:
                        row_data[col_idx] += " " + cell["text"]
                    else:
                        row_data[col_idx] = cell["text"]
            final_table_rows.append(row_data)

        return {
            "type": "table",
            "data": final_table_rows,
            "bbox": bbox,
        }
