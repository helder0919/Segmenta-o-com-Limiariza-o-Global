import argparse
from pathlib import Path

import cv2

from src.pipeline import process_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segmentação automática de objetos com limiarização global, adaptativa e Otsu."
    )
    parser.add_argument(
        "--image",
        type=str,
        default="data/raw/sample.jpg",
        help="Caminho da imagem para segmentar.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=120,
        help="Valor inicial de limite para limiarização global.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Diretório para salvar máscaras e imagens processadas.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        print(f"Imagem não encontrada: {image_path}")
        print("Coloque uma imagem em data/raw/ ou passe --image com o caminho correto.")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Não foi possível carregar a imagem: {image_path}")
        return 1

    result = process_image(
        image=image,
        threshold_value=args.threshold,
        output_dir=output_dir,
        save_results=True,
    )

    print("Segmentação concluída.")
    print(f"Tipo da máscara Otsu: {result['masks']['otsu'].dtype}")
    print(f"Número de objetos segmentados: {result['summary']['object_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
