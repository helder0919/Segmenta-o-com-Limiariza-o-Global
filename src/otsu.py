from __future__ import annotations

import cv2
import numpy as np


def _ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Garante que a imagem em escala de cinza esteja no formato uint8 (0-255)."""
    if image.dtype == np.uint8:
        return image
    if image.max() <= 1.0:
        return (image * 255).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def otsu_threshold(gray_image: np.ndarray, max_value: int = 255) -> tuple[float, np.ndarray]:
    """Aplica limiarização automática pelo método de Otsu e retorna (limiar, máscara)."""
    img_uint8 = _ensure_uint8(gray_image)
    thresh_val, mask = cv2.threshold(img_uint8, 0, max_value, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thresh_val), mask


def otsu_threshold_inverse(gray_image: np.ndarray, max_value: int = 255) -> tuple[float, np.ndarray]:
    """Aplica Otsu invertido (objetos escuros em fundo claro) e retorna (limiar, máscara)."""
    img_uint8 = _ensure_uint8(gray_image)
    thresh_val, mask = cv2.threshold(img_uint8, 0, max_value, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float(thresh_val), mask


def otsu_threshold_auto(gray_image: np.ndarray, max_value: int = 255) -> tuple[float, np.ndarray, bool]:
    """
    Aplica Otsu e decide automaticamente se deve inverter a máscara baseando-se nas bordas
    (assume que o objeto de interesse está centralizado e o fundo toca as margens da imagem).
    Retorna: (limiar, máscara, foi_invertida)
    """
    thresh_val, mask = otsu_threshold(gray_image, max_value=max_value)

    # Coleta os pixels das 4 bordas da imagem (topo, base, esquerda, direita)
    top = mask[0, :]
    bottom = mask[-1, :]
    left = mask[:, 0]
    right = mask[:, -1]
    border_pixels = np.concatenate([top, bottom, left, right])

    # Se mais de 50% das bordas forem brancas, o fundo ficou marcado como objeto -> inverte
    inverted = bool(np.mean(border_pixels > 0) > 0.5)
    if inverted:
        mask = cv2.bitwise_not(mask)

    return thresh_val, mask, inverted
