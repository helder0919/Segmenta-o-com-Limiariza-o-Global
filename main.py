from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import process_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segmentação automática de objetos com limiarização global, adaptativa e Otsu."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Caminho de uma única imagem para segmentar.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Diretório contendo múltiplas imagens do dataset (ex: data/raw/rgb).",
    )
    parser.add_argument(
        "--gt-dir",
        type=str,
        default=None,
        help="Diretório opcional com as máscaras Ground Truth para calcular IoU e Dice.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=120,
        help="Valor fixo de limite para limiarização global.",
    )
    parser.add_argument(
        "--color-mode",
        type=str,
        default="gray",
        choices=["gray", "lab_a", "hsv_s"],
        help="Canal de cor extraído no pré-processamento.",
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Não isola apenas o maior componente conectado (mantém todos os objetos).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Diretório para salvar máscaras, painéis e relatórios.",
    )
    return parser.parse_args()


def save_comparison_panel(
    image_bgr: np.ndarray,
    result: dict,
    gt_mask: np.ndarray | None,
    save_path: Path,
) -> None:
    """Gera e salva um painel visual comparando original, histograma e máscaras."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cols = 6 if gt_mask is not None else 5
    fig, axes = plt.subplots(1, cols, figsize=(3.5 * cols, 4))

    # 1. Original
    axes[0].imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[0].axis("off")

    # 2. Histograma + Limiar Otsu
    otsu_t = result["summary"]["otsu_threshold"]
    axes[1].hist(result["gray"].ravel(), bins=256, range=(0, 256), color="gray")
    axes[1].axvline(otsu_t, color="red", linestyle="--", linewidth=1.5, label=f"Otsu={int(otsu_t)}")
    axes[1].set_title("Histograma")
    axes[1].legend(fontsize=8)

    # 3. Global
    axes[2].imshow(result["masks"]["global"], cmap="gray")
    title_g = f"Global (T={result['summary']['global_threshold']})"
    if "global" in result["evaluation"]:
        title_g += f"\nIoU: {result['evaluation']['global']['iou']:.2f}"
    axes[2].set_title(title_g)
    axes[2].axis("off")

    # 4. Adaptativa
    axes[3].imshow(result["masks"]["adaptive"], cmap="gray")
    title_a = "Adaptativa"
    if "adaptive" in result["evaluation"]:
        title_a += f"\nIoU: {result['evaluation']['adaptive']['iou']:.2f}"
    axes[3].set_title(title_a)
    axes[3].axis("off")

    # 5. Otsu
    axes[4].imshow(result["masks"]["otsu"], cmap="gray")
    title_o = f"Otsu (T={int(otsu_t)})"
    if "otsu" in result["evaluation"]:
        title_o += f"\nIoU: {result['evaluation']['otsu']['iou']:.2f}"
    axes[4].set_title(title_o)
    axes[4].axis("off")

    # 6. Ground Truth (se existir)
    if gt_mask is not None:
        axes[5].imshow(gt_mask, cmap="gray")
        axes[5].set_title("Ground Truth")
        axes[5].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def find_gt_mask(gt_dir: Path | None, image_stem: str) -> np.ndarray | None:
    """Procura a máscara ground truth correspondente pelo nome base do arquivo."""
    if gt_dir is None or not gt_dir.exists():
        return None
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif"]:
        candidate = gt_dir / f"{image_stem}{ext}"
        if candidate.exists():
            return cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
    return None


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    # Coleta lista de imagens a processar
    image_paths: list[Path] = []
    if args.input_dir:
        in_dir = Path(args.input_dir)
        if not in_dir.exists():
            print(f"Diretório não encontrado: {in_dir}")
            return 1
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in exts])
    else:
        single_path = Path(args.image or "data/raw/sample.jpg")
        if not single_path.exists():
            print(f"Imagem não encontrada: {single_path}")
            return 1
        image_paths = [single_path]

    if not image_paths:
        print("Nenhuma imagem válida encontrada para processar.")
        return 1

    print(f"Processando {len(image_paths)} imagem(ns)...")
    csv_rows = []

    for img_path in image_paths:
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[AVISO] Falha ao ler: {img_path.name}")
            continue

        gt_mask = find_gt_mask(gt_dir, img_path.stem)

        result = process_image(
            image=image,
            image_name=img_path.stem,
            threshold_value=args.threshold,
            gt_mask=gt_mask,
            isolate_main_object=not args.no_isolate,
            output_dir=output_dir,
            save_results=True,
        )

        # Salva painel comparativo (útil para inspeção visual)
        save_comparison_panel(
            image_bgr=image,
            result=result,
            gt_mask=gt_mask,
            save_path=output_dir / "panels" / f"{img_path.stem}_panel.png",
        )

        # Registra métricas para o CSV
        row = {
            "image": img_path.name,
            "otsu_threshold": result["summary"]["otsu_threshold"],
            "otsu_inverted": result["summary"]["otsu_inverted"],
            "raw_objects_detected": result["summary"]["object_count_otsu_raw"],
        }
        if result["evaluation"]:
            for method in ["global", "adaptive", "otsu"]:
                row[f"{method}_iou"] = result["evaluation"][method]["iou"]
                row[f"{method}_dice"] = result["evaluation"][method]["dice"]
        csv_rows.append(row)

    # Salva relatório quantitativo em CSV
    if csv_rows:
        csv_path = output_dir / "metrics_summary.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)

        print(f"\nConcluído! Resultados salvos em: {output_dir.resolve()}")
        print(f"Relatório CSV gerado em: {csv_path}")

        # Exibe médias no terminal se houver Ground Truth
        if "otsu_iou" in csv_rows[0]:
            for method in ["global", "adaptive", "otsu"]:
                mean_iou = np.mean([r[f"{method}_iou"] for r in csv_rows])
                mean_dice = np.mean([r[f"{method}_dice"] for r in csv_rows])
                print(f"Média {method.upper():<10} -> IoU: {mean_iou:.4f} | Dice: {mean_dice:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


