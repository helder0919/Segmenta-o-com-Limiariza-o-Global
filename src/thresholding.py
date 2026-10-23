from __future__ import annotations

import cv2
import numpy as np


def global_threshold(gray_image: np.ndarray, threshold: int = 127, max_value: int = 255):
    """Aplica limiarização global binária."""
    _, mask = cv2.threshold(gray_image, threshold, max_value, cv2.THRESH_BINARY)
    return mask


def inverse_global_threshold(gray_image: np.ndarray, threshold: int = 127, max_value: int = 255):
    """Aplica limiarização global invertida."""
    _, mask = cv2.threshold(gray_image, threshold, max_value, cv2.THRESH_BINARY_INV)
    return mask


def adaptive_threshold(gray_image: np.ndarray, block_size: int = 31, c: int = 10):
    """Aplica limiarização adaptativa por região local."""
    block_size = max(3, block_size)
    if block_size % 2 == 0:
        block_size += 1

    mask = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
    return mask
