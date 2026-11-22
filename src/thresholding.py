from __future__ import annotations

import cv2
import numpy as np


def _auto_invert_by_border(mask: np.ndarray) -> np.ndarray:
    """Inverte a máscara se a maioria dos pixels das bordas da imagem estiver branca."""
    border_pixels = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if np.mean(border_pixels > 0) > 0.5:
        return cv2.bitwise_not(mask)
    return mask


def global_threshold(
    gray_image: np.ndarray,
    threshold: int = 127,
    max_value: int = 255,
    auto_invert: bool = False,
) -> np.ndarray:
    """Aplica limiarização global binária."""
    _, mask = cv2.threshold(gray_image, threshold, max_value, cv2.THRESH_BINARY)
    if auto_invert:
        mask = _auto_invert_by_border(mask)
    return mask


def inverse_global_threshold(gray_image: np.ndarray, threshold: int = 127, max_value: int = 255) -> np.ndarray:
    """Aplica limiarização global invertida."""
    _, mask = cv2.threshold(gray_image, threshold, max_value, cv2.THRESH_BINARY_INV)
    return mask


def adaptive_threshold(
    gray_image: np.ndarray,
    block_size: int = 51,
    c: int = 10,
    invert: bool = False,
    auto_invert: bool = False,
) -> np.ndarray:
    """Aplica limiarização adaptativa Gaussiana por região local."""
    block_size = max(3, block_size)
    if block_size % 2 == 0:
        block_size += 1

    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    mask = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresh_type,
        block_size,
        c,
    )

    if auto_invert:
        mask = _auto_invert_by_border(mask)

    return mask
