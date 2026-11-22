from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


def apply_morphology(
    mask: np.ndarray,
    open_kernel_size: int = 3,
    close_kernel_size: int = 7,
    iterations: int = 1,
    fill_internal_holes: bool = True,
) -> np.ndarray:
    """Aplica abertura, fechamento e preenchimento de buracos na máscara binária."""
    binary_mask = (mask > 0).astype(np.uint8) * 255

    # 1. Abertura com kernel menor para remover ruídos sem destruir as pernas do cavalo
    if open_kernel_size > 1:
        k_open = open_kernel_size | 1  # Garante número ímpar
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open, iterations=iterations)

    # 2. Fechamento com kernel maior para unir regiões próximas da silhueta
    if close_kernel_size > 1:
        k_close = close_kernel_size | 1  # Garante número ímpar
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close, iterations=iterations)

    # 3. Preenchimento topológico de buracos internos (ex: manchas na pelagem)
    if fill_internal_holes:
        filled = binary_fill_holes(binary_mask > 0)
        binary_mask = (filled.astype(np.uint8)) * 255

    return binary_mask
