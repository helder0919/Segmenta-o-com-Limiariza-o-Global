from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image: np.ndarray, blur_kernel: int = 5, equalize: bool = True) -> np.ndarray:
    """Aplica pré-processamento básico em imagens BGR."""
    if image is None:
        raise ValueError("Imagem inválida.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if blur_kernel > 1:
        gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

    if equalize:
        gray = cv2.equalizeHist(gray)

    return gray
