"""
Herramienta de segmentacion dental semiautomatica basada en SAM (Segment Anything Model).

El ground truth se anota una sola vez sobre las radiografias individuales en
polaridad positiva. Los lienzos 1x4/2x2 y los negativos se generan despues con
exportar_gt.py.

Ejemplo de uso (desde la raiz del repositorio):
    python -m bitewing.anotacion.anotador ^
        --data-dir "datos\\procesadas\\individuales" ^
        --output-dir "datos\\procesadas\\segmentacion_sam_vith" ^
        --checkpoint "checkpoints\\sam_vit_h_4b8939.pth" ^
        --model-type vit_h
"""
from __future__ import annotations

import argparse
from pathlib import Path

from bitewing.comun.data_manager import discover_images
from bitewing.comun.sam_engine import SAMSegmenter
from bitewing.anotacion.ui_controller import run_annotation_ui


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anotador semiautomatico de dientes (nomenclatura FDI) usando SAM."
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="Carpeta 'individuales' (polaridad positiva) de los datos procesados.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Carpeta donde se guardaran las mascaras PNG y el JSON por paciente.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Ruta al checkpoint local de SAM (.pth), descargado previamente.",
    )
    parser.add_argument(
        "--model-type", choices=["vit_h", "vit_l", "vit_b"], default="vit_h",
        help="Variante del modelo SAM (debe coincidir con el checkpoint).",
    )
    parser.add_argument(
        "--device", default=None,
        help="'cuda' o 'cpu'. Por defecto se autodetecta (cuda si esta disponible).",
    )
    parser.add_argument(
        "--no-fp16", action="store_true",
        help="Desactiva la inferencia en media precision (fp16) al usar GPU.",
    )
    parser.add_argument(
        "--patients", nargs="+", default=None,
        help="Limita la sesion a estos pacientes (ej. --patients 001 002 015).",
    )
    parser.add_argument(
        "--lote", type=int, default=None,
        help="Anota solo los proximos N pacientes con radiografias pendientes (ej. --lote 20).",
    )
    parser.add_argument(
        "--images", nargs="+", default=None,
        help="Abre solo estas radiografias para corregirlas, aunque esten completadas "
             "(ej. --images 003_1.jpg 005_3.jpg).",
    )
    parser.add_argument(
        "--restart", action="store_true",
        help="Vuelve a mostrar todas las imagenes, incluidas las ya marcadas como completadas "
             "(no borra anotaciones).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de datos: {args.data_dir}")

    image_entries = discover_images(args.data_dir)
    if args.patients:
        wanted = set(args.patients)
        image_entries = [e for e in image_entries if e.patient_id in wanted]
    if args.images:
        wanted_images = set(args.images)
        image_entries = [e for e in image_entries if e.image_path.name in wanted_images]
    if not image_entries:
        raise RuntimeError(f"No se encontraron radiografias individuales para anotar en {args.data_dir}")

    n_patients = len(set(e.patient_id for e in image_entries))
    print(f"Se encontraron {len(image_entries)} imagenes de {n_patients} pacientes en {args.data_dir}")

    sam = SAMSegmenter(
        checkpoint_path=str(args.checkpoint),
        model_type=args.model_type,
        device=args.device,
        use_fp16=not args.no_fp16,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_annotation_ui(
        sam, image_entries, args.output_dir,
        resume=not (args.restart or args.images), max_patients=args.lote,
    )


if __name__ == "__main__":
    main()
