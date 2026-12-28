"""
Ablacion del preprocesamiento: genera las radiografias individuales "crudas", es decir, solo
redimensionadas a 640x640 con relleno negro (misma funcion resize_con_padding del pipeline),
sin normalizacion tonal, filtros adaptativos ni ajuste de histograma.

La geometria es identica a la de procesadas/individuales, de modo que el ground truth
(mascaras y mapas de etiquetas) sirve sin cambios. Se verifica comparando la region no negra.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.preprocesamiento.generar_crudas --entrada datos\\originales ^
        --procesadas datos\\procesadas --gt-dir datos\\procesadas\\ground_truth --salida datos\\crudas
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bitewing.preprocesamiento.preprocesamiento_imagenes import TARGET_SIZE, resize_con_padding  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--entrada", type=Path, required=True, help="Radiografias de entrada del preprocesamiento (<pid>/<k>.jpg)")
    p.add_argument("--procesadas", type=Path, required=True, help="Carpeta de datos procesados (para verificar la geometria)")
    p.add_argument("--gt-dir", type=Path, required=True)
    p.add_argument("--salida", type=Path, required=True)
    args = p.parse_args()

    splits = json.loads((args.gt_dir / "splits.json").read_text(encoding="utf-8"))
    pacientes = sorted(set(splits["train"]) | set(splits["val"]) | set(splits["test"]))
    destino = args.salida / "individuales"
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for pid in pacientes:
        for k in (1, 2, 3, 4):
            img = cv2.imread(str(args.entrada / pid / f"{k}.jpg"), cv2.IMREAD_GRAYSCALE)
            cruda = resize_con_padding(img, TARGET_SIZE)
            cv2.imwrite(str(destino / f"{pid}_{k}.jpg"), cruda)
            proc = cv2.imread(str(args.procesadas / "individuales" / f"{pid}_{k}.jpg"), cv2.IMREAD_GRAYSCALE)
            # el relleno es negro en ambas: la region con contenido debe coincidir
            a, b = cruda > 8, proc > 8
            iou = (a & b).sum() / max((a | b).sum(), 1)
            corr = float(np.corrcoef(cruda[a & b].astype(float), proc[a & b].astype(float))[0, 1])
            filas.append({"paciente": pid, "k": k, "iou_roi": round(float(iou), 4), "corr": round(corr, 4)})
    with open(args.salida / "verificacion_geometria.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, filas[0].keys())
        w.writeheader()
        w.writerows(filas)
    iou = np.array([r["iou_roi"] for r in filas])
    corr = np.array([r["corr"] for r in filas])
    print(f"{len(filas)} radiografias crudas en {destino}")
    print(f"IoU de la region con contenido: min {iou.min():.3f}, p1 {np.percentile(iou, 1):.3f}, mediana {np.median(iou):.3f}")
    print(f"Correlacion de intensidades: min {corr.min():.3f}, p1 {np.percentile(corr, 1):.3f}, mediana {np.median(corr):.3f}")
    peores = sorted(filas, key=lambda r: r["corr"])[:5]
    print("Menor correlacion:", [(r["paciente"], r["k"], r["corr"]) for r in peores])


if __name__ == "__main__":
    main()
