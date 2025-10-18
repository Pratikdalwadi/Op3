import cv2
import numpy as np
from PIL import Image

class TableDetector:
    """Computer vision-based table detection as fallback"""

    def __init__(self):
        self.min_horizontal_lines = 2
        self.min_vertical_lines = 2
        self.min_line_length = 30
        self.max_line_gap = 10
        self.edge_threshold_low = 50
        self.edge_threshold_high = 150

    def looks_like_table(self, image: Image.Image) -> bool:
        """Detect if image contains a table using computer vision"""
        try:
            img_array = np.array(image.convert('RGB'))
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            edges = cv2.Canny(
                gray,
                self.edge_threshold_low,
                self.edge_threshold_high,
                apertureSize=3
            )

            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi/180,
                threshold=50,
                minLineLength=self.min_line_length,
                maxLineGap=self.max_line_gap
            )

            if lines is None:
                return False

            horizontal_lines = 0
            vertical_lines = 0

            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 != 0:
                    angle = np.arctan((y2 - y1) / (x2 - x1)) * 180 / np.pi
                else:
                    angle = 90

                if abs(angle) < 10 or abs(angle) > 170:
                    horizontal_lines += 1
                if 80 < abs(angle) < 100:
                    vertical_lines += 1

            has_table_structure = (
                horizontal_lines >= self.min_horizontal_lines and
                vertical_lines >= self.min_vertical_lines
            )

            if has_table_structure:
                kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
                kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

                horizontal_detected = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_horizontal)
                vertical_detected = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_vertical)

                horizontal_pixels = cv2.countNonZero(horizontal_detected)
                vertical_pixels = cv2.countNonZero(vertical_detected)

                grid_strength = horizontal_pixels + vertical_pixels
                image_area = image.size[0] * image.size[1]
                grid_ratio = grid_strength / image_area

                has_table_structure = has_table_structure and grid_ratio > 0.01

            return has_table_structure

        except Exception as e:
            print(f"Table detection error: {e}")
            return False
