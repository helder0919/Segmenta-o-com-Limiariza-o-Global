from __future__ import annotations

import cv2
import numpy as np


def apply_morphology(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1):
    """Aplica operações morfológicas para remover ruído e preencher buracos."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    return closed
