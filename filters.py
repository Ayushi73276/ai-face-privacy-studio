import cv2
import numpy as np
from typing import List, Tuple


def apply_gaussian_blur(image: np.ndarray, faces: List[Tuple[int, int, int, int]], intensity: int = 55) -> np.ndarray:
    """Applies smooth Gaussian blur over detected face regions."""
    output = image.copy()
    ksize = intensity if intensity % 2 == 1 else intensity + 1
    ksize = max(15, ksize)

    for (x, y, w, h) in faces:
        roi = output[y:y+h, x:x+w]
        blurred = cv2.GaussianBlur(roi, (ksize, ksize), 30)
        output[y:y+h, x:x+w] = blurred
    return output


def apply_pixelation(image: np.ndarray, faces: List[Tuple[int, int, int, int]], blocks: int = 12) -> np.ndarray:
    """Applies retro mosaic pixelation over detected face regions."""
    output = image.copy()
    for (x, y, w, h) in faces:
        roi = output[y:y+h, x:x+w]
        small = cv2.resize(roi, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        output[y:y+h, x:x+w] = pixelated
    return output


def draw_detection_boxes(image: np.ndarray, faces: List[Tuple[int, int, int, int]]) -> np.ndarray:
    """Draws bounding boxes and face IDs without blurring."""
    output = image.copy()
    for idx, (x, y, w, h) in enumerate(faces, 1):
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 229, 255), 3)
        cv2.putText(output, f"Face #{idx}", (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255), 2)
    return output
