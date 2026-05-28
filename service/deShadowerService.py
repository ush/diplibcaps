import cv2
from loguru import logger
import numpy as np

class deShadowerService:
    def removeShadows(self, image):
        logger.debug("Starting shadow removal")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        kernel = np.ones((7,7), np.uint8)
        dilated = cv2.dilate(gray, kernel, iterations=5)
        bgBuffer = cv2.medianBlur(dilated, 21)
        
        diff = cv2.absdiff(gray, bgBuffer)
        diff = 255 - diff
        normalized = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        logger.debug("Shadow removal completed")
        return normalized
