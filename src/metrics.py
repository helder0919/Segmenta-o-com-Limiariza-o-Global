from __future__ import annotations

import cv2
import numpy as np


def count_connected_components(mask: np.ndarray):
    """Conta objetos conectados presentes na máscara."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return num_labels - 1, labels, stats, centroids


def extract_object_metrics(mask: np.ndarray, min_area: int = 50):
    """Extrai área, bounding box e centroide real de cada objeto acima da área mínima."""
    object_count, _, stats, centroids = count_connected_components(mask)
    metrics = []

    for idx in range(1, object_count + 1):
        x, y, w, h, area = stats[idx]

        # Ignora pequenos ruídos residuais da segmentação
        if area < min_area:
            continue

        cx, cy = centroids[idx]
        metrics.append({
            "id": idx,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "centroid_x": int(round(cx)),
            "centroid_y": int(round(cy)),
        })

    return metrics


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Mantém apenas o maior componente conectado da máscara (ideal para isolar o objeto principal)."""
    object_count, labels, stats, _ = count_connected_components(mask)
    if object_count == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    # Ignora o índice 0 (fundo) e busca o índice com maior área (coluna cv2.CC_STAT_AREA)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    return clean_mask
