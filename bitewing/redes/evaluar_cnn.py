"""
Evalua una red entrenada con entrenar_cnn.py, diente por diente, igual que evaluar_sam.py.

Para cada pieza del ground truth, la mascara predicha son los pixeles que la red asigna a su
clase FDI dentro de la radiografia correspondiente (en los lienzos, la region de esa radiografia;
la misma clase en la radiografia vecina no cuenta, porque una pieza visible en dos radiografias
se anota en ambas). Se compara con la mascara completa de la pieza (como SAM) y, como variante,
excluyendo los pixeles solapados (255 en el mapa de etiquetas).

Ademas, por radiografia, mide la identificacion de piezas: codigos FDI predichos (area minima
AREA_MIN_IDENTIFICACION) frente a los presentes en el ground truth.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.evaluar_cnn --modelo-dir datos\\procesadas\\cnn\\unet_individual_pos ^
        --data-dir datos\\procesadas --annotations-dir datos\\procesadas\\segmentacion_sam_vith ^
        --gt-dir datos\\procesadas\\ground_truth --output-dir datos\\procesadas\\evaluacion_cnn
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from bitewing.redes.cnn import CONFIGURACIONES, crear_modelo, predecir, ruta_mapa
from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.comun.fdi import CLASE_A_FDI, CLASE_IGNORAR, FDI_A_CLASE
from bitewing.comun.layouts import INDICES_RADIOGRAFIA
from bitewing.comun.metricas import conteos, dice, distancias_contorno, iou
from bitewing.redes.postproceso import aplicar_reglas

AREA_MIN_IDENTIFICACION = 300  # px; el diente mas pequeno del ground truth mide 446 px

CAMPOS_DIENTE = ["paciente", "split", "radiografia", "fdi", "configuracion", "polaridad", "prompt",
                 "dice", "iou", "tp", "fp", "fn", "fp_fuera_radiografia", "area_gt", "area_pred",
                 "dice_sin_solape", "iou_sin_solape", "modelo",
                 # fraccion de pixeles de la pieza predichos como alguna pieza, y codigo FDI predicho mas frecuente
                 # en ellos: distingue una pieza no detectada de una segmentada con el numero equivocado
                 "fraccion_detectada", "fdi_mayoritario",
                 # distancias entre contornos en pixeles de la imagen de 640 (NaN si la prediccion esta vacia)
                 "hd95", "assd"]
CAMPOS_ID = ["paciente", "split", "radiografia", "configuracion", "polaridad", "modelo",
             "n_gt", "n_pred", "tp", "fp", "fn", "fdi_fp", "fdi_fn"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluacion por diente de una red de segmentacion entrenada.")
    parser.add_argument("--modelo-dir", type=Path, default=None, help="Carpeta con mejor.pt y config.json.")
    parser.add_argument("--desde-pred", type=Path, default=None,
                        help="En vez de una red: carpeta con mapas de clases ya predichos (<pid>_<k>.png, individual "
                             "pos), p. ej. de YOLO-seg o nnU-Net.")
    parser.add_argument("--nombre", default=None, help="Nombre del modelo con --desde-pred (p. ej. yolo11m-seg).")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--max-pacientes", type=int, default=None, help="Limita los pacientes (piloto).")
    parser.add_argument("--dispositivo", default=None, help="'cuda' o 'cpu' (por defecto, cuda si esta disponible).")
    parser.add_argument("--postproceso", action="store_true",
                        help="Aplica las reglas anatomicas de postproceso.py a cada radiografia (salidas con sufijo _pp).")
    parser.add_argument("--guardar-pred", type=Path, default=None,
                        help="Carpeta donde guardar el mapa de clases predicho de cada radiografia (PNG).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dispositivo = args.dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.desde_pred:
        meta = {"config": "individual", "polaridad": "pos", "arquitectura": args.nombre, "sufijo": ""}
        modelo, punto = None, None
    else:
        meta = json.loads((args.modelo_dir / "config.json").read_text(encoding="utf-8"))
        modelo = crear_modelo(meta["arquitectura"], preentrenado=False, norma=meta.get("norma", "bn"))
        punto = torch.load(args.modelo_dir / "mejor.pt", map_location="cpu", weights_only=False)
        modelo.load_state_dict(punto["modelo"])
        modelo.to(dispositivo).eval()
    config = CONFIGURACIONES[meta["config"]]
    polaridad, arquitectura = meta["polaridad"], meta["arquitectura"]

    pacientes = sorted(json.loads((args.gt_dir / "splits.json").read_text(encoding="utf-8"))[args.split])
    pacientes = pacientes[:args.max_pacientes] if args.max_pacientes else pacientes
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.nombre if args.desde_pred else args.modelo_dir.name
    nombre = base + ("_pp" if args.postproceso else "")
    etiqueta_modelo = arquitectura + meta.get("sufijo", "") + ("_pp" if args.postproceso else "")
    if args.guardar_pred:
        (args.guardar_pred / nombre).mkdir(parents=True, exist_ok=True)
    f_dientes = open(args.output_dir / f"resultados_{nombre}_{args.split}.csv", "w", newline="", encoding="utf-8")
    f_id = open(args.output_dir / f"identificacion_{nombre}_{args.split}.csv", "w", newline="", encoding="utf-8")
    w_dientes, w_id = csv.DictWriter(f_dientes, CAMPOS_DIENTE), csv.DictWriter(f_id, CAMPOS_ID)
    w_dientes.writeheader()
    w_id.writeheader()

    t0 = time.time()
    for pid in pacientes:
        store = PatientAnnotationStore(args.annotations_dir, pid)
        # una prediccion por imagen de entrada (4 individuales o 1 lienzo)
        mapas_pred: dict[int, np.ndarray] = {}
        for grupo in config.entradas():
            k0 = grupo[0] if not config.es_lienzo else None
            if args.desde_pred:
                mapas_pred[k0] = cv2.imread(str(args.desde_pred / f"{pid}_{k0}.png"), cv2.IMREAD_UNCHANGED)
                continue
            img = cv2.imread(str(config.ruta_imagen(args.data_dir, pid, polaridad, k0)), cv2.IMREAD_GRAYSCALE)
            pred = predecir(modelo, img, dispositivo)
            for k in grupo:
                mapas_pred[k] = pred[config.region(k)] if config.es_lienzo else pred

        for k in INDICES_RADIOGRAFIA:
            radiografia = f"{pid}_{k}.jpg"
            pred = mapas_pred[k]
            if args.postproceso:
                pred = aplicar_reglas(pred, k)
            if args.guardar_pred:
                cv2.imwrite(str(args.guardar_pred / nombre / f"{pid}_{k}.png"), pred)
            etiquetas = cv2.imread(str(ruta_mapa(args.gt_dir, CONFIGURACIONES["individual"], pid, k)), cv2.IMREAD_UNCHANGED)
            validos = etiquetas != CLASE_IGNORAR
            dientes = store.teeth_for_image(radiografia)
            for tooth in dientes:
                gt = store.load_mask(tooth)
                p = pred == FDI_A_CLASE[tooth["fdi"]]
                tp, fp, fn = conteos(p, gt)
                tp2, fp2, fn2 = conteos(p & validos, gt & validos)
                # que hizo la red con los pixeles de la pieza: si los dejo como fondo o les puso otro codigo
                dentro = pred[gt]
                fg = dentro[dentro != 0]
                mayoritaria = CLASE_A_FDI[int(np.bincount(fg).argmax())] if fg.size else ""
                hd95, assd = distancias_contorno(p, gt)
                w_dientes.writerow({
                    "paciente": pid, "split": args.split, "radiografia": radiografia, "fdi": tooth["fdi"],
                    "configuracion": config.nombre, "polaridad": polaridad, "prompt": "ninguno",
                    "dice": round(dice(tp, fp, fn), 6), "iou": round(iou(tp, fp, fn), 6), "tp": tp, "fp": fp, "fn": fn,
                    "fp_fuera_radiografia": 0, "area_gt": int(gt.sum()), "area_pred": int(p.sum()),
                    "dice_sin_solape": round(dice(tp2, fp2, fn2), 6), "iou_sin_solape": round(iou(tp2, fp2, fn2), 6),
                    "modelo": etiqueta_modelo,
                    "fraccion_detectada": round(fg.size / max(dentro.size, 1), 6), "fdi_mayoritario": mayoritaria,
                    "hd95": round(hd95, 3), "assd": round(assd, 3),
                })
            gt_fdi = {t["fdi"] for t in dientes}
            clases, areas = np.unique(pred, return_counts=True)
            pred_fdi = {CLASE_A_FDI[int(c)] for c, a in zip(clases, areas) if c != 0 and a >= AREA_MIN_IDENTIFICACION}
            w_id.writerow({
                "paciente": pid, "split": args.split, "radiografia": radiografia, "configuracion": config.nombre,
                "polaridad": polaridad, "modelo": etiqueta_modelo, "n_gt": len(gt_fdi), "n_pred": len(pred_fdi),
                "tp": len(gt_fdi & pred_fdi), "fp": len(pred_fdi - gt_fdi), "fn": len(gt_fdi - pred_fdi),
                "fdi_fp": " ".join(sorted(pred_fdi - gt_fdi)), "fdi_fn": " ".join(sorted(gt_fdi - pred_fdi)),
            })
    f_dientes.close()
    f_id.close()
    origen = (f"modelo de la epoca {punto['epoca']}, Dice val {punto['dice_val']:.4f}" if punto
              else f"mapas de {args.desde_pred}")
    print(f"[{nombre}] {len(pacientes)} pacientes de {args.split} evaluados en {time.time() - t0:.0f} s ({origen})")


if __name__ == "__main__":
    main()
