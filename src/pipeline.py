from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .metrics import extract_object_metrics, keep_largest_component
from .morphology import apply_morphology
from .otsu import otsu_threshold_auto
from .preprocess import preprocess_image
from .thresholding import adaptive_threshold, global_threshold


def save_image(path: Path, image: np.ndarray) -> None:
    """Salva imagem no disco."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Calcula IoU (Jaccard) e Coeficiente Dice entre a máscara predita e o ground truth."""
    pred = pred_mask > 0
    gt = gt_mask > 0

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    denom_dice = pred.sum() + gt.sum()

    iou = float(intersection / union) if union > 0 else 1.0
    dice = float((2.0 * intersection) / denom_dice) if denom_dice > 0 else 1.0

    return {"iou": round(iou, 4), "dice": round(dice, 4)}


def process_image(
    image: np.ndarray,
    image_name: str = "sample",
    threshold_value: int = 120,
    gt_mask: np.ndarray | None = None,
    isolate_main_object: bool = True,
    output_dir: str | Path = "results",
    save_results: bool = True,
) -> dict:
    """Executa o pipeline completo de segmentação e retorna os resultados."""
    gray = preprocess_image(image)

    # 1. Aplicação das limiarizações
    mask_global = global_threshold(gray, threshold=threshold_value)
    mask_adaptive = adaptive_threshold(gray, block_size=31, c=10)
    otsu_thresh_val, mask_otsu, otsu_inverted = otsu_threshold_auto(gray)

    # 2. Pós-processamento morfológico (abertura menor para preservar pernas, fechamento maior para o corpo)
    mask_global_refined = apply_morphology(mask_global, open_kernel_size=3, close_kernel_size=7)
    mask_adaptive_refined = apply_morphology(mask_adaptive, open_kernel_size=3, close_kernel_size=7)
    mask_otsu_refined = apply_morphology(mask_otsu, open_kernel_size=3, close_kernel_size=7)

    # 3. Isolamento opcional do maior componente conectado (o cavalo)
    if isolate_main_object:
        mask_global_final = keep_largest_component(mask_global_refined)
        mask_adaptive_final = keep_largest_component(mask_adaptive_refined)
        mask_otsu_final = keep_largest_component(mask_otsu_refined)
    else:
        mask_global_final = mask_global_refined
        mask_adaptive_final = mask_adaptive_refined
        mask_otsu_final = mask_otsu_refined

    # 4. Salvamento com nomes únicos por imagem
    output_path = Path(output_dir)
    if save_results:
        save_image(output_path / "masks" / "global" / f"{image_name}.png", mask_global_final)
        save_image(output_path / "masks" / "adaptive" / f"{image_name}.png", mask_adaptive_final)
        save_image(output_path / "masks" / "otsu" / f"{image_name}.png", mask_otsu_final)
        save_image(output_path / "gray" / f"{image_name}.png", gray)

    # 5. Extração de propriedades geométricas
    metrics_global = extract_object_metrics(mask_global_final)
    metrics_adaptive = extract_object_metrics(mask_adaptive_final)
    metrics_otsu = extract_object_metrics(mask_otsu_final)

    # 6. Avaliação contra Ground Truth (se fornecido)
    evaluation = {}
    if gt_mask is not None:
        evaluation = {
            "global": compute_segmentation_metrics(mask_global_final, gt_mask),
            "adaptive": compute_segmentation_metrics(mask_adaptive_final, gt_mask),
            "otsu": compute_segmentation_metrics(mask_otsu_final, gt_mask),
        }

    return {
        "gray": gray,
        "masks": {
            "global": mask_global_final,
            "adaptive": mask_adaptive_final,
            "otsu": mask_otsu_final,
            "otsu_raw_refined": mask_otsu_refined,  # Mantém a versão antes de isolar o maior objeto
        },
        "metrics": {
            "global": metrics_global,
            "adaptive": metrics_adaptive,
            "otsu": metrics_otsu,
        },
        "evaluation": evaluation,
        "summary": {
            "image_name": image_name,
            "object_count_otsu_raw": len(extract_object_metrics(mask_otsu_refined)),
            "global_threshold": threshold_value,
            "otsu_threshold": otsu_thresh_val,
            "otsu_inverted": otsu_inverted,
            "image_shape": image.shape,
        },
    }
