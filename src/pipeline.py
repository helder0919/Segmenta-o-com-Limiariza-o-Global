from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .metrics import extract_object_metrics
from .morphology import apply_morphology
from .otsu import otsu_threshold
from .preprocess import preprocess_image
from .thresholding import adaptive_threshold, global_threshold


def save_image(path: Path, image: np.ndarray):
    """Salva imagem no disco."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def process_image(image: np.ndarray, threshold_value: int = 120, output_dir: str | Path = "results", save_results: bool = True):
    """Executa o pipeline completo de segmentação e retorna os resultados."""
    gray = preprocess_image(image)

    mask_global = global_threshold(gray, threshold=threshold_value)
    mask_adaptive = adaptive_threshold(gray, block_size=31, c=10)
    mask_otsu = otsu_threshold(gray)

    mask_global_refined = apply_morphology(mask_global, kernel_size=3, iterations=1)
    mask_adaptive_refined = apply_morphology(mask_adaptive, kernel_size=3, iterations=1)
    mask_otsu_refined = apply_morphology(mask_otsu, kernel_size=3, iterations=1)

    output_path = Path(output_dir)

    if save_results:
        save_image(output_path / "masks" / "global.png", mask_global_refined)
        save_image(output_path / "masks" / "adaptive.png", mask_adaptive_refined)
        save_image(output_path / "masks" / "otsu.png", mask_otsu_refined)
        save_image(output_path / "plots" / "gray.png", gray)

    metrics_otsu = extract_object_metrics(mask_otsu_refined)
    object_count = len(metrics_otsu)

    return {
        "gray": gray,
        "masks": {
            "global": mask_global_refined,
            "adaptive": mask_adaptive_refined,
            "otsu": mask_otsu_refined,
        },
        "metrics": {
            "otsu": metrics_otsu,
        },
        "summary": {
            "object_count": object_count,
            "threshold_value": threshold_value,
            "image_shape": image.shape,
        },
    }
