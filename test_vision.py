import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detector import FaceDetector
from src.filters import apply_gaussian_blur, apply_pixelation, draw_detection_boxes


def test_filters_and_detector_pipeline():
    dummy_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    detector = FaceDetector()
    faces = detector.detect_faces(dummy_img)
    assert isinstance(faces, list)

    sample_box = [(50, 50, 80, 80)]
    blurred = apply_gaussian_blur(dummy_img, sample_box, intensity=35)
    pixelated = apply_pixelation(dummy_img, sample_box, blocks=10)
    boxed = draw_detection_boxes(dummy_img, sample_box)

    assert blurred.shape == dummy_img.shape
    assert pixelated.shape == dummy_img.shape
    assert boxed.shape == dummy_img.shape
    