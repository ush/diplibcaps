from loguru import logger

class nonTableOcrService:
    def __init__(self, ocrService):
        self.ocrService = ocrService
        logger.info("nonTableOcrService initialized")

    def processImage(self, image_path):
        logger.info(f"Performing OCR on document text: {image_path}")
        raw = self.ocrService.analyzeImage(image_path)
        data, _ = self.ocrService.parseOcrResponse(raw)
        return data
