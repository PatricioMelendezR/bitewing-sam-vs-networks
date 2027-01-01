"""
Evalua SAM (zero-shot) sobre las 6 configuraciones de entrada del estudio y
mide su concordancia con el ground truth (Dice, IoU) diente por diente.

Diseno:
  - Una sola imagen de entrada por configuracion: SAM calcula el embedding del
    lienzo completo (1x4 o 2x2), que es lo que aporta el contexto de la serie.
  - Prompts automaticos y deterministas derivados del ground truth, no clics
    interactivos (el GT se construyo con SAM; los prompts automaticos acotan ese
    sesgo y hacen la evaluacion reproducible):
        caja : bounding box del diente.
        punto: un punto positivo en el pixel mas interno del diente.
  - La mascara predicha se evalua en coordenadas de la radiografia individual.
    Lo que SAM pinte fuera de esa radiografia (p. ej. en la vecina dentro del
    lienzo) cuenta como falso positivo, para no favorecer a los lienzos.
  - `escala_sam` registra el reescalado interno de SAM (lado mayor -> 1024 px):
    individual x1.6, 2x2 x0.8, 1x4 x0.4. Es una covariable de resolucion efectiva.

Las filas son pareadas por (paciente, radiografia, fdi) entre configuraciones,
lo que permite pruebas pareadas (Friedman / Wilcoxon).

Uso (piloto con 5 pacientes del split de test):
    python -m bitewing.evaluacion_sam.evaluar_sam ^
        --data-dir "datos\\procesadas" ^
        --annotations-dir "datos\\procesadas\\segmentacion_sam_vith" ^
        --gt-dir "datos\\procesadas\\ground_truth" ^
        --output-dir "datos\\procesadas\\evaluacion_sam" ^
        --checkpoint "checkpoints\\sam_vit_b_01ec64.pth" --model-type vit_b ^
        --max-patients 5
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitewing.comun.data_manager import iter_complete_patients
from bitewing.comun.layouts import CONFIGURACIONES, POLARIDADES
from bitewing.comun.metricas import conteos, dice, iou
from bitewing.comun.sam_engine import SAMSegmenter
from bitewing.comun.splits import SPLITS, cargar_o_crear_splits

PROMPTS = ("caja", "punto")
COLUMNAS = [
    "paciente", "split", "radiografia", "fdi", "configuracion", "polaridad", "prompt",
    "dice", "iou", "tp", "fp", "fn", "fp_fuera_radiografia", "area_gt", "area_pred",
    "score_sam", "escala_sam", "modelo",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluacion zero-shot de SAM en individual/1x4/2x2 (pos/neg).")
    parser.add_argument("--data-dir", type=Path, required=True, help="Carpeta de datos procesados.")
    parser.add_argument("--annotations-dir", type=Path, required=True, help="Salida del anotador (segmentacion_sam_vith).")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Carpeta del ground truth (se usa su splits.json).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Carpeta donde se guardan los CSV de resultados.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-type", choices=["vit_h", "vit_l", "vit_b"], default="vit_h")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGURACIONES), default=list(CONFIGURACIONES))
    parser.add_argument("--polaridades", nargs="+", choices=POLARIDADES, default=list(POLARIDADES))
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--split", choices=[*SPLITS, "todos"], default="test",
                        help="Pacientes a evaluar. 'test' para comparar con la CNN en el mismo conjunto.")
    parser.add_argument("--max-patients", type=int, default=None, help="Limita la cantidad de pacientes (piloto).")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--sobrescribir", action="store_true",
                        help="Descarta resultados previos (usar tras corregir anotaciones).")
    return parser.parse_args()


def punto_interior(mask: np.ndarray) -> tuple[int, int]:
    """(x, y) del pixel mas alejado del borde de la mascara: siempre cae dentro del diente."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    fila, col = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(col), int(fila)


def claves_ya_evaluadas(ruta_csv: Path) -> set[tuple[str, str, str, str]]:
    if not ruta_csv.exists():
        return set()
    df = pd.read_csv(ruta_csv, dtype={"paciente": str})
    return set(zip(df["paciente"], df["configuracion"], df["polaridad"], df["prompt"]))


def evaluar_grupo(sam, config, polaridad, patient_id, split, dientes_por_indice, prompts, data_dir) -> list[dict]:
    filas = []
    for entrada in config.entradas():
        ruta = config.ruta_imagen(data_dir, patient_id, polaridad, None if config.es_lienzo else entrada[0])
        imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
        if imagen is None:
            raise FileNotFoundError(f"No se pudo leer {ruta}")
        sam.reset()
        sam.set_image(imagen)

        for k in entrada:
            fila0, col0 = config.offsets[k]
            region = config.region(k)
            for tooth, gt in dientes_por_indice[k]:
                x, y, w, h = tooth["bbox"]
                for prompt in prompts:
                    if prompt == "caja":
                        box = np.array([x + col0, y + fila0, x + w - 1 + col0, y + h - 1 + fila0])
                        pred, score = sam.predict(box=box)
                    else:
                        px, py = punto_interior(gt)
                        pred, score = sam.predict(points=np.array([[px + col0, py + fila0]]), labels=np.array([1]))

                    tp, fp_dentro, fn = conteos(pred[region], gt)
                    area_pred = int(pred.sum())
                    fp_fuera = area_pred - int(pred[region].sum())
                    fp = fp_dentro + fp_fuera
                    filas.append({
                        "paciente": patient_id, "split": split, "radiografia": k, "fdi": tooth["fdi"],
                        "configuracion": config.nombre, "polaridad": polaridad, "prompt": prompt,
                        "dice": round(dice(tp, fp, fn), 5), "iou": round(iou(tp, fp, fn), 5),
                        "tp": tp, "fp": fp, "fn": fn, "fp_fuera_radiografia": fp_fuera,
                        "area_gt": int(gt.sum()), "area_pred": area_pred,
                        "score_sam": round(score, 4), "escala_sam": config.escala_sam(), "modelo": sam.model_name,
                    })
    return filas


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ruta_csv = args.output_dir / f"resultados_sam_{args.model_type}.csv"
    if args.sobrescribir:
        ruta_csv.unlink(missing_ok=True)

    splits = cargar_o_crear_splits(args.gt_dir / "splits.json", args.data_dir)
    hechas = claves_ya_evaluadas(ruta_csv)
    if hechas:
        print(f"[RESUME] {len(hechas)} combinaciones paciente/configuracion/polaridad/prompt ya evaluadas en {ruta_csv}")

    sam = SAMSegmenter(str(args.checkpoint), args.model_type, use_fp16=not args.no_fp16)
    configs = [CONFIGURACIONES[c] for c in args.configs]

    nuevo_archivo = not ruta_csv.exists()
    n_pacientes = 0
    with open(ruta_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo_archivo:
            writer.writeheader()

        for patient_id, dientes_por_indice in iter_complete_patients(args.annotations_dir):
            split = splits.get(patient_id, "sin_split")
            if args.split != "todos" and split != args.split:
                continue
            if args.max_patients is not None and n_pacientes >= args.max_patients:
                break
            n_pacientes += 1

            t0 = time.perf_counter()
            n_dientes = sum(len(v) for v in dientes_por_indice.values())
            for config in configs:
                for polaridad in args.polaridades:
                    prompts = [p for p in args.prompts if (patient_id, config.nombre, polaridad, p) not in hechas]
                    if not prompts:
                        continue
                    filas = evaluar_grupo(sam, config, polaridad, patient_id, split,
                                          dientes_por_indice, prompts, args.data_dir)
                    writer.writerows(filas)
                    f.flush()
            print(f"Paciente {patient_id} ({split}, {n_dientes} dientes) evaluado en {time.perf_counter() - t0:.1f} s")

    if n_pacientes == 0:
        print(f"No hay pacientes con anotacion completa en el split '{args.split}'.")
        return

    df = pd.read_csv(ruta_csv, dtype={"paciente": str})
    resumen = (
        df.groupby(["configuracion", "polaridad", "prompt"])[["dice", "iou"]]
        .agg(["mean", "std", "median", "count"])
        .round(4)
    )
    resumen.to_csv(args.output_dir / f"resumen_sam_{args.model_type}.csv")
    print("\n=== Resumen (Dice / IoU por diente) ===")
    print(resumen.to_string())
    print(f"\nResultados por diente: {ruta_csv}")


if __name__ == "__main__":
    main()
