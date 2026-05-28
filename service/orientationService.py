import cv2
from loguru import logger
import numpy as np
import os
import re
import subprocess

CYR_SPECIFIC = set("ыъьэюяжфщчцшЫЪЬЭЮЯЖФЩЧЦШ")

class orientationService:
    def __init__(self, ocrService):
        self.ocrService = ocrService
        logger.info("orientationService initialized (tesseract OSD + cyrillic OCR scoring)")

    def deskew(self, image):
        logger.debug("Starting deskewing process")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)

        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) == 0:
            return image

        angle = cv2.minAreaRect(coords)[-1]

        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = angle - 90
        else:
            angle = -angle

        if abs(angle) > 10:
            logger.warning(f"Large skew angle detected ({angle:.2f}). Skipping deskew.")
            return image

        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def preprocessForOsd(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 35)
        flat = cv2.divide(gray, blur, scale=180)
        _, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw

    def tesseractOsd(self, bgr):
        bw = self.preprocessForOsd(bgr)
        os.makedirs("temp_uploads", exist_ok=True)
        tmp = "temp_uploads/orientation_osd.png"
        cv2.imwrite(tmp, bw)
        try:
            out = subprocess.run(
                ["tesseract", tmp, "-", "--psm", "0", "-l", "osd"],
                capture_output=True, text=True, timeout=20,
                encoding="utf-8", errors="replace",
            ).stdout
        except Exception as e:
            logger.warning(f"tesseract OSD failed: {e}")
            return None, 0.0
        if not out:
            return None, 0.0
        m = re.search(r"Rotate:\s*(\d+)", out)
        c = re.search(r"Orientation confidence:\s*([\d.]+)", out)
        if not m:
            return None, 0.0
        return int(m.group(1)), (float(c.group(1)) if c else 0.0)

    def rotateImage(self, img, deg):
        return {
            0:   img,
            90:  cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            180: cv2.rotate(img, cv2.ROTATE_180),
            270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        }[deg]

    def ocrOrientationScore(self, bgr, lang="rus"):
        h, w = bgr.shape[:2]
        target_h = 1000
        s = target_h / h
        if abs(s - 1.0) > 0.01:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)),
                             interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        bw = self.preprocessForOsd(bgr)
        os.makedirs("temp_uploads", exist_ok=True)
        tmp = "temp_uploads/orientation_ocr.png"
        cv2.imwrite(tmp, bw)
        try:
            out = subprocess.run(
                ["tesseract", tmp, "-", "-l", lang, "--psm", "6", "tsv"],
                capture_output=True, text=True, timeout=40,
                encoding="utf-8", errors="replace",
            ).stdout
        except Exception as e:
            logger.warning(f"tesseract OCR scoring failed: {e}")
            return (0, 0, 0)
        if not out:
            return (0, 0, 0)

        cyr = 0
        hi = 0
        all_words = 0
        for line in out.splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            try:
                conf = float(cols[10])
            except ValueError:
                continue
            text = cols[11].strip()
            if not text:
                continue
            clean = re.sub(r"[^А-Яа-яA-Za-z]", "", text)
            if len(clean) >= 3:
                all_words += 1
            if len(clean) >= 4 and conf >= 60:
                hi += 1
            if len(clean) >= 3 and conf >= 60 and any(ch in CYR_SPECIFIC for ch in clean):
                cyr += 1
        return (cyr, hi, all_words)

    def getBestRotation(self, img_path):
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        total = 0
        forced_portrait = False
        if w > h:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            total = (total + 90) % 360
            forced_portrait = True
            logger.info("aspect: landscape -> +90 (forced portrait)")

        rot, conf = self.tesseractOsd(img)
        if rot is not None and conf >= 2.0:
            img = self.rotateImage(img, rot)
            total = (total + rot) % 360
            logger.info(f"OSD strong (conf={conf:.2f}), rotate {rot}, total={total}°")
            return img, total, []

        candidates = (0, 180) if forced_portrait else (0, 90, 180, 270)
        scores = {deg: self.ocrOrientationScore(self.rotateImage(img, deg)) for deg in candidates}
        best = max(scores, key=scores.get)
        img = self.rotateImage(img, best)
        total = (total + best) % 360
        logger.info(
            "OCR scores (cyr,hi,all): "
            + ", ".join(f"{d}:{s}" for d, s in scores.items())
            + f" -> pick {best}, total={total}°"
        )
        return img, total, []
