import cv2
from loguru import logger
import os
from service.cropperService import cropperService
from service.deShadowerService import deShadowerService
from service.docxGeneratorService import docxGeneratorService
from service.formatting.formattingService import formattingService
from service.ocrComparerService import ocrComparerService
from service.orientationService import orientationService
from service.tableService import tableService
from service.yandexVisionService import yandexVisionService

class pipelineService:
    def __init__(self, apiKey, folderId):
        self.deShadower = deShadowerService()
        self.yandexVision = yandexVisionService(apiKey, folderId)
        self.orientation = orientationService(self.yandexVision)
        self.cropper = cropperService()
        self.tableDetector = tableService(self.yandexVision)
        self.ocrComparer = ocrComparerService(self.yandexVision, self.orientation)
        self.formatting = formattingService()
        self.docxGenerator = docxGeneratorService()
        logger.info("pipelineService orchestrator initialized")

    def runPipeline(self, sourceImagePath, outputDir="output"):
        try:
            logger.info(f"--- Starting pipeline for {sourceImagePath} ---")
            
            if not os.path.exists(outputDir):
                os.makedirs(outputDir)
            
            baseName = os.path.basename(sourceImagePath).split('.')[0]
            alignedDocPath = os.path.join(outputDir, f"{baseName}_aligned.jpg")
            self.ocrComparer.setRunContext(outputDir, baseName)
            
            image = cv2.imread(sourceImagePath)
            if image is None:
                raise FileNotFoundError(f"Image not found: {sourceImagePath}")

            contourPreviewPath = os.path.join(outputDir, f"{baseName}_contour.jpg")
            contour = self.cropper.findDocumentContour(image, output_path=contourPreviewPath)
            warped = self.cropper.applyPerspectiveTransform(image, contour)
            
            deskewed = self.orientation.deskew(warped)

            final_cleaned = self.deShadower.removeShadows(deskewed)
            cv2.imwrite(alignedDocPath, final_cleaned)
            
            aligned_img, final_rotation, initial_ocr_data = self.orientation.getBestRotation(alignedDocPath)
            if final_rotation != 0:
                cv2.imwrite(alignedDocPath, aligned_img)
            
            table_boxes = self.tableDetector.detectTables(alignedDocPath)
            
            masked_img, table_info = self.tableDetector.extractAndMaskTables(aligned_img, table_boxes)
            final_extracted_data = []
            
            masked_path = os.path.join(outputDir, f"{baseName}_masked.jpg")
            cv2.imwrite(masked_path, masked_img)
            
            masked_data = self.ocrComparer.processNonTable(masked_path)
            final_extracted_data.extend(masked_data)

            if table_info:
                for table in table_info:
                    t_path = os.path.join(outputDir, f"{baseName}_table_{table['id']}.jpg")
                    table_result = self.ocrComparer.processTable(table["image"], table["id"], t_path, table["bbox"])
                    if table_result:
                        final_extracted_data.append(table_result)

            final_extracted_data = self.formatting.reconstructFormatting(
                final_extracted_data, image_path=alignedDocPath
            )

            final_extracted_data.sort(key=lambda x: x.get("bbox", (0, 0, 0, 0))[1] if x.get("bbox") else 0)

            docxPath = os.path.join(outputDir, f"{baseName}_result.docx")
            self.docxGenerator.generateDocx(final_extracted_data, docxPath)
            logger.success(f"Pipeline finished successfully. Result: {docxPath}")
            return docxPath
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
