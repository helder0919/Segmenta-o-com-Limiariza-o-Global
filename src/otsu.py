from __future__ import annotations

import cv2
import numpy as np


def otsu_threshold(gray_image: np.ndarray, max_value: int = 255):
    """Aplica limiarização automática pelo método de Otsu."""
    _, mask = cv2.threshold(gray_image, 0, max_value, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def otsu_threshold_inverse(gray_image: np.ndarray, max_value: int = 255):
    """Aplica Otsu invertido para destacar o fundo."""
    _, mask = cv2.threshold(gray_image, 0, max_value, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask
