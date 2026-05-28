import base64
from service.capsService import capsService
import cv2
import json
from loguru import logger
import requests

class yandexVisionService:

    def __init__(self, apiKey, folderId):
        self.apiKey = apiKey
        self.folderId = folderId
        self.apiUrl = "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze"
        self.caps = capsService()
        logger.info("yandexVisionService initialized")

    def calculateCapsScore(self, text):
        return self.caps.computeCaps(text)

    def encodeImage(self, imagePath, max_dimension=None):
        logger.debug(f"Encoding image: {imagePath}, resizing to max_dim={max_dimension}")
        img = cv2.imread(imagePath)
        if img is None:
            raise FileNotFoundError(f"Could not read image at {imagePath}")

        h, w = img.shape[:2]
        
        if max_dimension and (w > max_dimension or h > max_dimension):
            scale = max_dimension / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            logger.info(f"Resizing image for OCR: {w}x{h} -> {new_w}x{new_h}")
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        success, encoded_img = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 98])
        if not success:
            raise ValueError("Could not encode image to JPEG")
            
        return base64.b64encode(encoded_img).decode('utf-8')

    def analyzeImage(self, imagePath, max_dimension=None, model="page"):
        logger.info(f"Sending OCR request for: {imagePath} (max_dim={max_dimension}, model={model})")
        base64Content = self.encodeImage(imagePath, max_dimension=max_dimension)
        
        payload = {
            "folderId": self.folderId,
            "analyzeSpecs": [{
                "content": base64Content,
                "features": [{
                    "type": "TEXT_DETECTION",
                    "textDetectionConfig": {
                        "languageCodes": ["en", "ru"],
                        "model": model
                    }
                }]
            }]
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Api-Key {self.apiKey}"
        }
        
        try:
            response = requests.post(self.apiUrl, headers=headers, json=payload)
            response.raise_for_status()
            logger.debug("Successfully received response from Yandex Vision API")
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error calling Yandex Vision API: {e}")
            if response.text:
                logger.error(f"Response body: {response.text}")
            raise

    def calculateGeometricScore(self, ocr_results):
        if not ocr_results:
            return 0.0
            
        score = 0.0
        for block in ocr_results:
            bbox = block.get("bbox")
            if bbox:
                x, y, w, h = bbox
                if w > h:
                    score += 10.0 * (w / (h + 0.1))
                else:
                    score -= 10.0 * (h / (w + 0.1))
                
                score *= block.get("confidence", 1.0)
                    
        return score

    def extractBbox(self, boundingBox):
        if not boundingBox:
            return None
            
        vertices = boundingBox.get("vertices", [])
        if not vertices:
            return None
            
        x_coords = [int(v.get("x", 0)) for v in vertices]
        y_coords = [int(v.get("y", 0)) for v in vertices]
        
        if x_coords and y_coords:
            x0, y0 = min(x_coords), min(y_coords)
            x1, y1 = max(x_coords), max(y_coords)
            return (x0, y0, x1 - x0, y1 - y0)
        return None

    def parseOcrResponse(self, rawData):
        logger.info("Parsing OCR response")
        results = []
        orientation = "UP"
        
        if "results" not in rawData:
            logger.error("Invalid OCR response format")
            return results, orientation
            
        analyzeResults = rawData["results"][0]
        if "results" not in analyzeResults:
             return results, orientation
             
        textDetection = analyzeResults["results"][0].get("textDetection", {})
        pages = textDetection.get("pages", [])
        
        for page in pages:
            orientation = page.get("orientation", "UP")
            
            blocks = page.get("blocks", [])
            for block in blocks:
                lines = block.get("lines", [])
                for line in lines:
                    line_bbox = self.extractBbox(line.get("boundingBox", {}))
                    
                    words = line.get("words", [])
                    line_text = ""
                    line_words = []
                    for word in words:
                        txt = word.get("text", "").strip()
                        if txt:
                            line_text += txt + " "
                            w_bbox = self.extractBbox(word.get("boundingBox", {}))
                            line_words.append({
                                "text": txt,
                                "bbox": w_bbox
                            })
                    
                    if line_text:
                        results.append({
                            "type": "text_line",
                            "text": line_text.strip(),
                            "confidence": float(line.get("confidence", 1.0)),
                            "bbox": line_bbox,
                            "words": line_words
                        })
                
        logger.info(f"Extracted {len(results)} text lines. Detected page orientation: {orientation}")
        return results, orientation
