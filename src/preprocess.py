from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(
    image: np.ndarray,
    color_mode: str = "gray",
    blur_kernel: int = 5,
    use_clahe: bool = False,
) -> np.ndarray:
    """
    Aplica pré-processamento em imagens BGR para facilitar a segmentação.
    
    Parâmetros:
        color_mode: 'gray' (padrão), 'lab_a' (destaca marrom vs grama verde) ou 'hsv_s' (saturação).
        blur_kernel: Tamanho do kernel Gaussiano (será ajustado para ímpar).
        use_clahe: Aplica realce de contraste local controlado (mais seguro que equalizeHist para Otsu).
    """
    if image is None or image.size == 0:
        raise ValueError("Imagem inválida ou vazia.")

    # 1. Extração do canal de intensidade/cor mais discriminativo
    if len(image.shape) == 2:
        channel = image.copy()
    elif color_mode == "lab_a":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        _, channel, _ = cv2.split(lab)  # Canal 'a' separa verde (fundo) de tons quentes (cavalo)
    elif color_mode == "hsv_s":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        _, channel, _ = cv2.split(hsv)  # Canal de saturação
    else:
        channel = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Realce de contraste opcional (CLAHE preserva melhor a bimodalidade que equalizeHist)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        channel = clahe.apply(channel)

    # 3. Suavização Gaussiana (sempre por último para eliminar ruído antes do limiar)
    if blur_kernel > 1:
        k = blur_kernel | 1  # Garante número ímpar
        channel = cv2.GaussianBlur(channel, (k, k), 0)

    return channel
