import base64
import cv2
import json
from loguru import logger
import os
import requests

class tableService:
    YANDEX_OCR_URL = "https://ocr.api.cloud.yandex.net/ocr/v1/recognizeText"
    MAX_BASE64_BYTES = 10 * 1024 * 1024
    MAX_PIXELS = 20_000_000
    MAX_SIDE = 20_000
    DEFAULT_TATR_CHECKPOINT = "models/tatr_detection.pth"
    TATR_BASE_MODEL = "microsoft/table-transformer-structure-recognition-v1.1-all"
    TATR_CHECKPOINT_PATH = DEFAULT_TATR_CHECKPOINT
    FORCE_TATR = False
    TATR_THRESHOLD = 0.7
    TATR_TABLE_CLASS_ID = 0

    def __init__(self, yandex_vision):
        self.yandex_vision = yandex_vision
        self.force_tatr = self.FORCE_TATR
        self.tatr_checkpoint_path = self.TATR_CHECKPOINT_PATH
        self.tatr_model = None
        self.tatr_processor = None
        logger.info(
            f"tableService initialized (yandex primary, tatr fallback; "
            f"force_tatr={self.force_tatr}, tatr_checkpoint={self.tatr_checkpoint_path})"
        )

    def prepareImagePayload(self, image_path):
        logger.debug(f"Preparing image payload for Yandex table OCR: {image_path}")
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")

        orig_h, orig_w = img.shape[:2]
        scale = 1.0
        if orig_w * orig_h > self.MAX_PIXELS:
            scale = (self.MAX_PIXELS / float(orig_w * orig_h)) ** 0.5
        if max(orig_w, orig_h) * scale > self.MAX_SIDE:
            scale = min(scale, self.MAX_SIDE / float(max(orig_w, orig_h)))

        if scale < 1.0:
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            logger.info(f"Resizing image for Yandex table OCR: {orig_w}x{orig_h} -> {new_w}x{new_h}")
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = orig_w, orig_h

        quality = 98
        b64 = None
        while quality >= 50:
            success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not success:
                raise ValueError("Could not encode image to JPEG")
            b64 = base64.b64encode(buf).decode("utf-8")
            if len(b64) <= self.MAX_BASE64_BYTES:
                logger.debug(f"Encoded image at quality={quality}, base64 size={len(b64)} bytes")
                break
            quality -= 5

        while b64 is None or len(b64) > self.MAX_BASE64_BYTES:
            new_w, new_h = int(new_w * 0.9), int(new_h * 0.9)
            if new_w < 100 or new_h < 100:
                raise ValueError("Failed to fit image into Yandex API size limit")
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not success:
                raise ValueError("Could not encode image to JPEG")
            b64 = base64.b64encode(buf).decode("utf-8")
            logger.info(f"Further downscaling to {new_w}x{new_h}, b64 size={len(b64)} bytes")

        return b64, (new_w, new_h), (orig_w, orig_h)

    def callYandexTableApi(self, b64_content):
        payload = {
            "mimeType": "JPEG",
            "languageCodes": ["ru", "en"],
            "model": "table",
            "content": b64_content
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Api-Key {self.yandex_vision.apiKey}",
            "x-folder-id": self.yandex_vision.folderId,
            "x-data-logging-enabled": "true"
        }
        response = requests.post(self.YANDEX_OCR_URL, headers=headers, json=payload)
        try:
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.error(f"Yandex table OCR call failed: {e}")
            if response.text:
                logger.error(f"Response body: {response.text}")
            raise
        return response.json()

    def bboxFromVertices(self, bounding_box):
        if not bounding_box:
            return None
        vertices = bounding_box.get("vertices", [])
        if not vertices:
            return None
        xs = [int(float(v.get("x", 0))) for v in vertices]
        ys = [int(float(v.get("y", 0))) for v in vertices]
        if xs and ys:
            x0, y0 = min(xs), min(ys)
            x1, y1 = max(xs), max(ys)
            return (x0, y0, x1 - x0, y1 - y0)
        return None

    def extractTables(self, response_data):
        result = response_data.get("result", {})
        text_annotation = result.get("textAnnotation", {})
        return text_annotation.get("tables", []) or []

    def detectTables(self, image_path):
        if self.force_tatr:
            logger.info(f"force_tatr is enabled, using TATR directly for {image_path}")
            return self.tatrDetectTables(image_path)
        try:
            return self.yandexDetectTables(image_path)
        except Exception as e:
            logger.warning(f"Yandex table detection failed ({e}); falling back to TATR")
            try:
                return self.tatrDetectTables(image_path)
            except Exception as fallback_error:
                logger.error(f"TATR fallback also failed: {fallback_error}")
                raise e

    def yandexDetectTables(self, image_path):
        logger.debug(f"Starting table detection using Yandex Vision API for {image_path}")
        b64, (sent_w, sent_h), (orig_w, orig_h) = self.prepareImagePayload(image_path)
        response_data = self.callYandexTableApi(b64)

        os.makedirs("temp_uploads", exist_ok=True)
        with open("temp_uploads/latest_yandex_table_response.json", "w", encoding="utf-8") as f:
            json.dump(response_data, f, ensure_ascii=False, indent=2)

        scale_x = orig_w / float(sent_w) if sent_w else 1.0
        scale_y = orig_h / float(sent_h) if sent_h else 1.0

        tables = self.extractTables(response_data)
        table_boxes = []
        for tbl in tables:
            bbox = self.bboxFromVertices(tbl.get("boundingBox", {}))
            if not bbox:
                continue
            x, y, w, h = bbox
            table_boxes.append((
                int(x * scale_x),
                int(y * scale_y),
                int(w * scale_x),
                int(h * scale_y)
            ))

        logger.info(f"Yandex API detected {len(tables)} tables ({len(table_boxes)} with valid bbox)")

        img_for_draw = cv2.imread(image_path)
        if img_for_draw is not None:
            for tbl in tables:
                bbox = self.bboxFromVertices(tbl.get("boundingBox", {}))
                if bbox:
                    x, y, w, h = bbox
                    x = int(x * scale_x); y = int(y * scale_y)
                    w = int(w * scale_x); h = int(h * scale_y)
                    cv2.rectangle(img_for_draw, (x, y), (x + w, y + h), (0, 255, 0), 3)
                for cell in tbl.get("cells", []) or []:
                    c_bbox = self.bboxFromVertices(cell.get("boundingBox", {}))
                    if not c_bbox:
                        continue
                    cx, cy, cw, ch = c_bbox
                    cx = int(cx * scale_x); cy = int(cy * scale_y)
                    cw = int(cw * scale_x); ch = int(ch * scale_y)
                    cv2.rectangle(img_for_draw, (cx, cy), (cx + cw, cy + ch), (255, 0, 0), 2)

            base_path, ext = os.path.splitext(image_path)
            draw_path = f"{base_path}_yandex_tables{ext}"
            cv2.imwrite(draw_path, img_for_draw)
            logger.info(f"Saved image with drawn Yandex tables to {draw_path}")

        return table_boxes

    def loadTatr(self):
        if self.tatr_model is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, TableTransformerForObjectDetection
        except Exception as e:
            raise RuntimeError(f"TATR fallback unavailable: missing dependency ({e}). Install: pip install transformers torch pillow timm")

        if not os.path.exists(self.tatr_checkpoint_path):
            raise FileNotFoundError(
                f"TATR checkpoint not found at {self.tatr_checkpoint_path}. "
                f"Place your custom .pth (or HF directory) there, or set TATR_CHECKPOINT_PATH."
            )

        self.tatr_processor = AutoImageProcessor.from_pretrained(self.TATR_BASE_MODEL)
        self._patchTatrProcessorSize()

        base_kwargs = {}
        try:
            import timm  # noqa: F401
            base_kwargs["use_timm_backbone"] = True
            base_kwargs["backbone"] = "resnet18"
            base_kwargs["use_pretrained_backbone"] = True
        except ImportError:
            logger.warning(
                "timm is not installed — falling back to HF ResNetBackbone. The fine-tuned "
                "checkpoint stores backbone weights in torchvision naming, so they will be "
                "discarded and ImageNet-pretrained weights used instead. "
                "Install timm to load the full fine-tuned backbone: pip install timm"
            )

        if os.path.isdir(self.tatr_checkpoint_path):
            self.tatr_model = TableTransformerForObjectDetection.from_pretrained(
                self.tatr_checkpoint_path, **base_kwargs
            )
        else:
            self.tatr_model = TableTransformerForObjectDetection.from_pretrained(
                self.TATR_BASE_MODEL, **base_kwargs
            )
            state_dict = torch.load(self.tatr_checkpoint_path, map_location="cpu")
            if isinstance(state_dict, dict):
                for k in ("model", "state_dict", "model_state_dict"):
                    if k in state_dict and isinstance(state_dict[k], dict):
                        state_dict = state_dict[k]
                        break
            missing, unexpected = self.tatr_model.load_state_dict(state_dict, strict=False)
            if missing:
                logger.warning(f"TATR checkpoint missing {len(missing)} keys (first 5: {missing[:5]})")
            if unexpected:
                logger.warning(f"TATR checkpoint has {len(unexpected)} unexpected keys (first 5: {unexpected[:5]})")
        self.tatr_model.eval()
        logger.info(f"TATR model loaded from {self.tatr_checkpoint_path}")

    def _patchTatrProcessorSize(self):
        size = getattr(self.tatr_processor, "size", None)
        if isinstance(size, dict) and "longest_edge" in size and "shortest_edge" not in size:
            le = size["longest_edge"]
            self.tatr_processor.size = {"shortest_edge": le, "longest_edge": le}
            logger.debug(f"Patched TATR processor size to {self.tatr_processor.size}")

    def tatrDetectTables(self, image_path):
        logger.debug(f"Starting table detection using TATR for {image_path}")
        self.loadTatr()
        import torch
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        inputs = self.tatr_processor(images=img, return_tensors="pt")
        with torch.no_grad():
            outputs = self.tatr_model(**inputs)
        target_sizes = torch.tensor([img.size[::-1]])
        results = self.tatr_processor.post_process_object_detection(
            outputs, threshold=self.TATR_THRESHOLD, target_sizes=target_sizes
        )[0]

        table_boxes = []
        kept_scores = []
        for box, label, score in zip(results["boxes"], results["labels"], results["scores"]):
            if int(label.item()) != self.TATR_TABLE_CLASS_ID:
                continue
            x0, y0, x1, y1 = [int(v.item()) for v in box]
            table_boxes.append((x0, y0, x1 - x0, y1 - y0))
            kept_scores.append(float(score.item()))
        logger.info(
            f"TATR detected {len(table_boxes)} tables "
            f"(of {len(results['boxes'])} total predictions; scores={kept_scores})"
        )

        img_for_draw = cv2.imread(image_path)
        if img_for_draw is not None:
            for (x, y, w, h) in table_boxes:
                cv2.rectangle(img_for_draw, (x, y), (x + w, y + h), (0, 255, 255), 3)
            base_path, ext = os.path.splitext(image_path)
            draw_path = f"{base_path}_tatr_tables{ext}"
            cv2.imwrite(draw_path, img_for_draw)
            logger.info(f"Saved image with drawn TATR tables to {draw_path}")

        return table_boxes

    def extractAndMaskTables(self, image, table_boxes):
        logger.debug("Extracting and masking tables")
        table_images = []
        masked_image = image.copy()
        for i, (x, y, w, h) in enumerate(table_boxes):
            img_h, img_w = image.shape[:2]
            x_start = max(0, x)
            y_start = max(0, y)
            x_end = min(img_w, x + w)
            y_end = min(img_h, y + h)

            table_img = image[y_start:y_end, x_start:x_end]
            if table_img.size > 0:
                table_images.append({"id": i, "image": table_img, "bbox": (x, y, w, h)})
                cv2.rectangle(masked_image, (x_start, y_start), (x_end, y_end), (255, 255, 255), -1)
        return masked_image, table_images
