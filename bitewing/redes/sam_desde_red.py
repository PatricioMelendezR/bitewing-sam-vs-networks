"""
SAM con cajas predichas por una red: un pipeline totalmente automatico en que la red localiza y
numera cada pieza y SAM ViT-B la delinea a partir de la caja de esa prediccion. Como referencia,
tambien evalua SAM con la caja del ground truth en las mismas piezas (con distancias de contorno).

Lee los mapas de clases crudos guardados por evaluar_cnn.py --guardar-pred y escribe, por pieza del
ground truth, las mismas columnas que evaluar_cnn.py (modelo = '<arq>+sam' o 'sam_caja_gt').

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.sam_desde_red --arquitecturas unet deeplabv3plus segformer ^
        --checkpoint checkpoints\\sam_vit_b_01ec64.pth --data-dir datos\\procesadas ^
        --annotations-dir datos\\procesadas\\segmentacion_sam_vith --gt-dir datos\\procesadas\\ground_truth ^
        --pred-dir datos\\procesadas\\evaluacion_cnn\\predicciones --output-dir datos\\procesadas\\evaluacion_cnn
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.redes.evaluar_cnn import CAMPOS_DIENTE
from bitewing.comun.fdi import CLASE_A_FDI, FDI_A_CLASE
from bitewing.comun.layouts import CONFIGURACIONES, INDICES_RADIOGRAFIA
from bitewing.comun.metricas import conteos, dice, distancias_contorno, iou
from bitewing.comun.sam_engine import SAMSegmenter

AREA_MIN = 300


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAM con cajas predichas por una red (pipeline automatico).")
    p.add_argument("--arquitecturas", nargs="+", default=["unet", "deeplabv3plus", "segformer"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-type", default="vit_b")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--annotations-dir", type=Path, required=True)
    p.add_argument("--gt-dir", type=Path, required=True)
    p.add_argument("--pred-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", default="test")
    return p.parse_args()


def cajas_por_clase(pred: np.ndarray) -> dict[int, np.ndarray]:
    """Caja [x0, y0, x1, y1] de la componente conexa mayor de cada codigo predicho (>= AREA_MIN)."""
    cajas = {}
    for c in [int(c) for c in np.unique(pred) if c != 0]:
        n, _, stats, _ = cv2.connectedComponentsWithStats((pred == c).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[i]
        if area >= AREA_MIN:
            cajas[c] = np.array([x, y, x + w - 1, y + h - 1])
    return cajas


def fila(pid, split, rad, fdi, p, gt, modelo, fraccion, mayoritaria):
    tp, fp, fn = conteos(p, gt)
    hd95, assd = distancias_contorno(p, gt)
    return {"paciente": pid, "split": split, "radiografia": rad, "fdi": fdi, "configuracion": "individual",
            "polaridad": "pos", "prompt": "caja", "dice": round(dice(tp, fp, fn), 6), "iou": round(iou(tp, fp, fn), 6),
            "tp": tp, "fp": fp, "fn": fn, "fp_fuera_radiografia": 0, "area_gt": int(gt.sum()), "area_pred": int(p.sum()),
            "dice_sin_solape": "", "iou_sin_solape": "", "modelo": modelo, "fraccion_detectada": fraccion,
            "fdi_mayoritario": mayoritaria, "hd95": round(hd95, 3), "assd": round(assd, 3)}


def main() -> None:
    args = parse_args()
    sam = SAMSegmenter(str(args.checkpoint), args.model_type)
    ind = CONFIGURACIONES["individual"]
    pacientes = sorted(json.loads((args.gt_dir / "splits.json").read_text(encoding="utf-8"))[args.split])
    escritores, archivos = {}, []
    for nombre in [f"{a}+sam" for a in args.arquitecturas] + ["sam_caja_gt"]:
        f = open(args.output_dir / f"resultados_{nombre}_individual_pos_{args.split}.csv", "w", newline="", encoding="utf-8")
        archivos.append(f)
        escritores[nombre] = csv.DictWriter(f, CAMPOS_DIENTE)
        escritores[nombre].writeheader()
    t0 = time.time()
    for pid in pacientes:
        store = PatientAnnotationStore(args.annotations_dir, pid)
        for k in INDICES_RADIOGRAFIA:
            rad = f"{pid}_{k}.jpg"
            img = cv2.imread(str(ind.ruta_imagen(args.data_dir, pid, "pos", k)), cv2.IMREAD_GRAYSCALE)
            sam.reset()
            sam.set_image(img)
            dientes = [(t, store.load_mask(t)) for t in store.teeth_for_image(rad)]
            # referencia: SAM con la caja del ground truth
            for t, gt in dientes:
                x, y, w, h = t["bbox"]
                m, _ = sam.predict(box=np.array([x, y, x + w - 1, y + h - 1]))
                escritores["sam_caja_gt"].writerow(fila(pid, args.split, rad, t["fdi"], m, gt, "sam_caja_gt", "", ""))
            # pipeline automatico: cajas de la red -> SAM; el numero lo pone la red
            for a in args.arquitecturas:
                pred = cv2.imread(str(args.pred_dir / f"{a}_individual_pos" / f"{pid}_{k}.png"), cv2.IMREAD_GRAYSCALE)
                mascaras = {c: sam.predict(box=caja)[0] for c, caja in cajas_por_clase(pred).items()}
                # mapa de clases compuesto (las mascaras mayores primero, las menores encima)
                mapa = np.zeros(pred.shape, np.uint8)
                for c, m in sorted(mascaras.items(), key=lambda cm: -cm[1].sum()):
                    mapa[m] = c
                for t, gt in dientes:
                    c = FDI_A_CLASE[t["fdi"]]
                    p = mascaras.get(c, np.zeros(gt.shape, bool))
                    dentro = mapa[gt]
                    fg = dentro[dentro != 0]
                    may = CLASE_A_FDI[int(np.bincount(fg).argmax())] if fg.size else ""
                    escritores[f"{a}+sam"].writerow(
                        fila(pid, args.split, rad, t["fdi"], p, gt, f"{a}+sam", round(fg.size / max(dentro.size, 1), 6), may))
    for f in archivos:
        f.close()
    print(f"{len(pacientes)} pacientes en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
