import cv2
from loguru import logger
import numpy as np
import os

class cropperService:
    def __init__(self):
        logger.info("cropperService initialized (bright-core + convex hull)")

    def orderPoints(self, pts):
        rect = np.zeros((4, 2), dtype="float32")
        pts = pts.reshape(4, 2)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def colourMask(self, bgr):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)
        L_top = float(np.percentile(L, 95))
        bright = (L >= L_top - 25).astype(np.uint8) * 255
        chroma = np.maximum(cv2.absdiff(a, 128), cv2.absdiff(b, 128))
        achromatic = (chroma < 10).astype(np.uint8) * 255
        return cv2.bitwise_and(bright, achromatic)

    def edgeQuad(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 50, 50)
        edges = cv2.Canny(gray, 40, 120)

        H, W = edges.shape
        lines = cv2.HoughLinesP(edges, 1, np.pi / 360,
                                threshold=80,
                                minLineLength=min(H, W) * 0.25,
                                maxLineGap=20)
        if lines is None:
            return None

        horiz, vert = [], []
        for x1, y1, x2, y2 in lines[:, 0]:
            ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(ang) < 30 or abs(ang) > 150:
                horiz.append((x1, y1, x2, y2))
            elif 60 < abs(ang) < 120:
                vert.append((x1, y1, x2, y2))

        if len(horiz) < 2 or len(vert) < 2:
            return None

        horiz.sort(key=lambda L: (L[1] + L[3]) / 2)
        vert.sort(key=lambda L: (L[0] + L[2]) / 2)
        top, bottom = horiz[0], horiz[-1]
        left, right = vert[0], vert[-1]

        def intersect(L1, L2):
            x1, y1, x2, y2 = L1
            x3, y3, x4, y4 = L2
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-6:
                return None
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dtype=np.float32)

        tl = intersect(top, left)
        tr = intersect(top, right)
        br = intersect(bottom, right)
        bl = intersect(bottom, left)
        if any(p is None for p in (tl, tr, br, bl)):
            return None

        quad = np.array([tl, tr, br, bl], dtype=np.float32)
        if np.any(quad < -50) or np.any(quad[:, 0] > W + 50) or np.any(quad[:, 1] > H + 50):
            return None
        return quad

    def findDocumentContour(self, image, output_path=None):
        logger.debug("Finding document contour via bright-core + convex hull")
        H0, W0 = image.shape[:2]
        scale = min(1.0, 1600.0 / max(H0, W0))
        small = cv2.resize(image, (int(W0 * scale), int(H0 * scale))) if scale < 1 else image
        H, W = small.shape[:2]
        area = H * W

        mask = self.colourMask(small)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
        self.saveStagePreview(mask, output_path, "colour_mask")

        coverage = mask.sum() / 255.0 / area
        quad = None
        branch = ""

        if coverage > 0.85:
            quad = self.edgeQuad(small)
            if quad is not None:
                branch = "edge_fallback"

        if quad is None:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n > 1:
                largest = stats[1:, cv2.CC_STAT_AREA].max()
                keep = np.zeros_like(mask)
                for i in range(1, n):
                    if stats[i, cv2.CC_STAT_AREA] >= max(50, largest * 0.01):
                        keep[labels == i] = 255
                self.saveStagePreview(keep, output_path, "anchors")
                ys, xs = np.where(keep > 0)
                if len(xs) > 0:
                    pts = np.stack([xs, ys], axis=1).astype(np.int32)
                    hull = cv2.convexHull(pts)
                    rect = cv2.minAreaRect(hull)
                    quad = self.orderPoints(cv2.boxPoints(rect))
                    branch = f"bright_core+hull (cov={coverage:.2f})"

            if quad is None:
                quad = self.edgeQuad(small)
                if quad is not None:
                    branch = "edge_fallback_no_mask"

        if quad is None:
            logger.warning("Document quad not detected, falling back to full frame")
            quad = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)
            branch = "full_frame"

        logger.info(f"findDocumentContour branch: {branch}")
        quad_full = (quad / scale).astype(np.float32)
        contour = quad_full.astype(np.int32).reshape(4, 1, 2)
        self.saveContourPreview(image, contour, output_path)
        return contour

    def saveStagePreview(self, stage_image, output_path, stage_name):
        if not output_path or stage_image is None:
            return
        try:
            base, ext = os.path.splitext(output_path)
            ext = ext or ".jpg"
            stage_path = f"{base}_{stage_name}{ext}"
            os.makedirs(os.path.dirname(stage_path) or ".", exist_ok=True)
            cv2.imwrite(stage_path, stage_image)
            logger.info(f"Saved {stage_name} stage preview to {stage_path}")
        except Exception as e:
            logger.error(f"Failed to save {stage_name} stage preview: {e}")

    def saveContourPreview(self, image, contour, output_path):
        if not output_path:
            return
        try:
            preview = image.copy()
            pts = np.array(contour, dtype=np.int32).reshape(-1, 1, 2)
            cv2.drawContours(preview, [pts], -1, (0, 255, 0), 3)
            for p in pts.reshape(-1, 2):
                cv2.circle(preview, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            cv2.imwrite(output_path, preview)
            logger.info(f"Saved document contour preview to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save contour preview: {e}")

    def applyPerspectiveTransform(self, image, contour):
        logger.debug("Applying perspective transform")
        h, w = image.shape[:2]
        pts = np.array(contour, dtype=np.float32).reshape(4, 2)
        rect = self.orderPoints(pts)
        (tl, tr, br, bl) = rect

        maxWidth = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
        maxHeight = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))

        if maxWidth < w * 0.1 or maxHeight < h * 0.1:
            return image

        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype="float32")

        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        warped = cv2.copyMakeBorder(warped, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        return warped
