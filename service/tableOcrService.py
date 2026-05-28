import cv2
from loguru import logger
import os

class tableOcrService:
    def __init__(self, ocrService, orientationService):
        self.ocrService = ocrService
        self.orientationService = orientationService
        logger.info("tableOcrService initialized")

    def processTable(self, table_img, table_id, output_path, bbox):
        table_img_aligned = self.orientationService.deskew(table_img)
        cv2.imwrite(output_path, table_img_aligned)
        
        logger.info(f"Performing OCR on extracted table {table_id}")
        table_ocr_raw = self.ocrService.analyzeImage(output_path)
        table_data, _ = self.ocrService.parseOcrResponse(table_ocr_raw)
        
        all_words = []
        for block in table_data:
            if "words" in block and block["words"]:
                all_words.extend(block["words"])
            elif block.get("text"):
                all_words.append({"text": block.get("text", ""), "bbox": block.get("bbox")})
        
        if not all_words:
            return None
            
        all_words = [w for w in all_words if w.get("bbox")]
        if not all_words:
            return None
            
        all_words.sort(key=lambda w: w["bbox"][1] + w["bbox"][3]/2)
        rows = []
        current_row = [all_words[0]]
        for i in range(1, len(all_words)):
            curr = all_words[i]
            prev = current_row[0]
            curr_cy = curr["bbox"][1] + curr["bbox"][3]/2
            prev_cy = prev["bbox"][1] + prev["bbox"][3]/2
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
                    columns.append(sum(current_col)/len(current_col))
                    current_col = [cx]
            columns.append(sum(current_col)/len(current_col))
            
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
            "bbox": bbox
        }
