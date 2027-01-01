"""
Metricas de concordancia entre segmentacion predicha y ground truth (Dice, IoU).
Compartidas por la evaluacion de SAM y de la CNN para que ambas se midan igual.
"""
from __future__ import annotations

import numpy as np

UMBRAL_DETECCION = 0.5  # fraccion minima de la pieza que debe cubrir la prediccion para contarla como detectada


def bien_numerada(df, fdi: str = "fdi"):
    """Serie booleana: pieza detectada cuyo codigo FDI predicho (el mas frecuente) es el de la columna `fdi`."""
    return (df.fraccion_detectada >= UMBRAL_DETECCION) & (df.fdi_mayoritario == df[fdi])


def conteos(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    """(TP, FP, FN) entre dos mascaras binarias del mismo tamano."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    return tp, int(pred.sum()) - tp, int(gt.sum()) - tp


def dice(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else 2 * tp / denom


def iou(tp: int, fp: int, fn: int) -> float:
    denom = tp + fp + fn
    return 1.0 if denom == 0 else tp / denom


def _contorno(mascara: np.ndarray) -> np.ndarray:
    import cv2
    m = mascara.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def distancias_contorno(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """(HD95, ASSD) en pixeles entre los contornos de dos mascaras binarias.

    HD95: maximo de los percentiles 95 de las distancias de cada contorno al otro.
    ASSD: distancia media simetrica entre contornos. NaN si alguna mascara esta vacia.
    """
    import cv2
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan"), float("nan")
    cp, cg = _contorno(pred), _contorno(gt)
    # distancia de cada pixel al contorno del otro (cv2: distancia al pixel 0 mas cercano)
    d_a_gt = cv2.distanceTransform((~cg).astype(np.uint8), cv2.DIST_L2, 5)[cp]
    d_a_pred = cv2.distanceTransform((~cp).astype(np.uint8), cv2.DIST_L2, 5)[cg]
    hd95 = max(np.percentile(d_a_gt, 95), np.percentile(d_a_pred, 95))
    assd = (d_a_gt.sum() + d_a_pred.sum()) / (len(d_a_gt) + len(d_a_pred))
    return float(hd95), float(assd)
