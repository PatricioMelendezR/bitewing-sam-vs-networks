"""
Post-procesamiento anatomico de un mapa de clases predicho para UNA radiografia bitewing.

Prueba si reglas sencillas, sin aprendizaje, corrigen los errores de numeracion de las redes:

  A. Una region por pieza: para cada codigo FDI se conserva su componente conexa mayor; las
     demas componentes (fragmentos) pasan al codigo vecino mas frecuente en su borde o, si no
     tocan ninguna pieza, al fondo. Las piezas de menos de AREA_MIN pixeles se eliminan igual.
  B. Lado y arcada: la radiografia 1-2 es del lado derecho (cuadrantes 1, 4, 5, 8) y la 3-4 del
     izquierdo (2, 3, 6, 7); una pieza del lado contrario conserva su posicion y cambia al
     cuadrante del lado correcto. Si el centroide de una pieza cae en la otra arcada (respecto
     del punto medio entre las medianas de ambas arcadas), se cambia de arcada.
  C. Orden mesiodistal: en cada arcada, las piezas permanentes ordenadas de izquierda a derecha
     deben tener posiciones estrictamente monotonas (decrecientes en el lado derecho y crecientes
     en el izquierdo; ver la comprobacion sobre el ground truth). Se reasignan las posiciones con
     programacion dinamica minimizando el cambio total |p_nuevo - p_original|. Las temporales
     no entran en el orden (en dentición mixta se superponen con el permanente en formacion).

Uso: pred2 = aplicar_reglas(pred, k), con pred (H, W) uint8 en clases 0-52 y k = 1..4.
"""
from __future__ import annotations

import cv2
import numpy as np

from bitewing.comun.fdi import CLASE_A_FDI, FDI_A_CLASE

AREA_MIN = 300
LADO_DERECHO = {1, 2}
CUADRANTE_ESPEJO = {1: 2, 2: 1, 4: 3, 3: 4, 5: 6, 6: 5, 8: 7, 7: 8}
SUPERIOR = {1, 2, 5, 6}


def _cuadrante(clase: int) -> int:
    return int(CLASE_A_FDI[clase][0])


def _posicion(clase: int) -> int:
    return int(CLASE_A_FDI[clase][1])


def _clase(cuadrante: int, posicion: int) -> int | None:
    return FDI_A_CLASE.get(f"{cuadrante}{posicion}")


def regla_una_region(pred: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for c in [int(c) for c in np.unique(pred) if c != 0]:
        n, comp, stats, _ = cv2.connectedComponentsWithStats((pred == c).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        mayor = 1 + int(np.argmax(areas))
        for i in range(1, n):
            if i == mayor and areas[i - 1] >= AREA_MIN:
                continue
            frag = comp == i
            borde = cv2.dilate(frag.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~frag
            vecinos = pred[borde]
            vecinos = vecinos[(vecinos != 0) & (vecinos != c)]
            out[frag] = int(np.bincount(vecinos).argmax()) if vecinos.size else 0
    return out


def _regiones(pred: np.ndarray) -> list[dict]:
    regiones = []
    for c in [int(c) for c in np.unique(pred) if c != 0]:
        ys, xs = np.nonzero(pred == c)
        regiones.append({"clase": c, "x": xs.mean(), "y": ys.mean(), "area": len(xs)})
    return regiones


def regla_lado_y_arcada(pred: np.ndarray, k: int) -> np.ndarray:
    derecho = k in LADO_DERECHO
    lado_ok = {1, 4, 5, 8} if derecho else {2, 3, 6, 7}
    cambio: dict[int, int] = {}
    regiones = _regiones(pred)
    for r in regiones:
        q = _cuadrante(r["clase"])
        if q not in lado_ok:
            nueva = _clase(CUADRANTE_ESPEJO[q], _posicion(r["clase"]))
            if nueva is not None:
                cambio[r["clase"]] = nueva
    # arcada: punto medio entre las medianas verticales de las piezas de cada arcada
    sup = [r["y"] for r in regiones if _cuadrante(cambio.get(r["clase"], r["clase"])) in SUPERIOR]
    inf = [r["y"] for r in regiones if _cuadrante(cambio.get(r["clase"], r["clase"])) not in SUPERIOR]
    if sup and inf and np.median(sup) < np.median(inf):
        corte = (np.median(sup) + np.median(inf)) / 2
        for r in regiones:
            c = cambio.get(r["clase"], r["clase"])
            q = _cuadrante(c)
            es_sup = q in SUPERIOR
            if es_sup != (r["y"] < corte):
                # misma posicion, arcada contraria, mismo lado
                q_nuevo = {1: 4, 4: 1, 2: 3, 3: 2, 5: 8, 8: 5, 6: 7, 7: 6}[q]
                nueva = _clase(q_nuevo, _posicion(c))
                if nueva is not None:
                    cambio[r["clase"]] = nueva
    return _aplicar_cambios(pred, cambio)


def _orden_optimo(originales: list[int], decreciente: bool) -> list[int]:
    """Posiciones 1-8 estrictamente monotonas que minimizan sum |p - original| (programacion dinamica)."""
    n = len(originales)
    if n == 0:
        return []
    if n > 8:
        return originales
    # trabajar siempre en orden creciente
    seq = originales[::-1] if decreciente else originales
    inf = float("inf")
    costo = [[inf] * 9 for _ in range(n)]
    previo = [[0] * 9 for _ in range(n)]
    for p in range(1, 9):
        costo[0][p] = abs(p - seq[0])
    for i in range(1, n):
        mejor, arg = inf, 0
        for p in range(1, 9):
            if costo[i - 1][p - 1] < mejor:
                mejor, arg = costo[i - 1][p - 1], p - 1
            if p >= 2 and mejor < inf:
                costo[i][p] = mejor + abs(p - seq[i])
                previo[i][p] = arg
    p = min(range(1, 9), key=lambda q: costo[n - 1][q])
    res = [0] * n
    for i in range(n - 1, -1, -1):
        res[i] = p
        p = previo[i][p]
    return res[::-1] if decreciente else res


def _componentes(pred: np.ndarray) -> list[dict]:
    """Cada componente conexa de cada codigo (>= AREA_MIN) es una pieza candidata: asi, dos piezas
    rotuladas con el mismo numero quedan como dos candidatas distintas."""
    comps = []
    for c in [int(c) for c in np.unique(pred) if c != 0]:
        n, lab, stats, cent = cv2.connectedComponentsWithStats((pred == c).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= AREA_MIN:
                comps.append({"clase": c, "x": cent[i][0], "y": cent[i][1], "mascara": lab == i})
    return comps


def regla_orden(pred: np.ndarray, k: int) -> np.ndarray:
    decreciente = k in LADO_DERECHO
    out = pred.copy()
    comps = _componentes(pred)
    for arcada_sup in (True, False):
        perm = [r for r in comps if _cuadrante(r["clase"]) in ({1, 2} if arcada_sup else {3, 4})]
        perm.sort(key=lambda r: r["x"])
        orig = [_posicion(r["clase"]) for r in perm]
        nuevas = _orden_optimo(orig, decreciente)
        for r, p in zip(perm, nuevas):
            if p != _posicion(r["clase"]):
                nueva = _clase(_cuadrante(r["clase"]), p)
                if nueva is not None:
                    out[r["mascara"]] = nueva
    return out


def _aplicar_cambios(pred: np.ndarray, cambio: dict[int, int]) -> np.ndarray:
    if not cambio:
        return pred
    tabla = np.arange(256, dtype=np.uint8)
    for a, b in cambio.items():
        tabla[a] = b
    return tabla[pred]


def aplicar_reglas(pred: np.ndarray, k: int) -> np.ndarray:
    # el orden va primero: necesita ver como piezas distintas las que comparten numero
    out = regla_lado_y_arcada(pred, k)
    out = regla_orden(out, k)
    return regla_una_region(out)
