from __future__ import annotations

import cv2
import numpy as np


def count_connected_components(mask: np.ndarray):
    """Conta objetos conectados presentes na máscara."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return num_labels - 1, labels, stats


def extract_object_metrics(mask: np.ndarray):
    """Extrai área e centroide de cada objeto conectado."""
    object_count, labels, stats = count_connected_components(mask)
    metrics = []

    for idx in range(1, object_count + 1):
        x, y, w, h, area = stats[idx]
        centroid_x = x + w // 2
        centroid_y = y + h // 2
        metrics.append({
            "id": idx,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "centroid_x": int(centroid_x),
            "centroid_y": int(centroid_y),
        })

    return metrics
