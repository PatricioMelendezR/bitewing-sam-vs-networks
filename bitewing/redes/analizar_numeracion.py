"""
Exactitud de numeracion por pieza de las redes (test) y analisis por subgrupos clinicos.

Una pieza del ground truth esta "bien numerada" si la red asigna a una pieza mas de la mitad de sus
pixeles y el codigo FDI mas frecuente entre ellos es el suyo (columnas fraccion_detectada y
fdi_mayoritario de evaluar_cnn.py). Se informa el porcentaje sobre todas las piezas y sobre las
detectadas, con IC 95 % por bootstrap de pacientes (2.000 remuestreos).

Subgrupos, todos derivados del ground truth o de la imagen preprocesada:
  - tipo de pieza (incisivo, canino, premolar, molar, tercer molar; temporal);
  - arcada (superior, inferior);
  - pieza en el borde lateral (parcialmente visible): su mascara dilatada 3 px sale de la region
    radiografica (envolvente convexa de los pixeles no nulos de la imagen preprocesada) dentro del
    10 % izquierdo o derecho de su ancho;
  - vecina de un espacio: pieza permanente cuya posicion contigua (mismo cuadrante) no esta anotada
    en ninguna radiografia del paciente, aunque la siguiente si lo esta;
  - restauracion radiopaca: al menos el 5 % de la mascara por encima del techo diagnostico (> 240).

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.analizar_numeracion --modelos unet deeplabv3plus segformer
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.comun.metricas import UMBRAL_DETECCION, bien_numerada
from bitewing.comun.layouts import CONFIGURACIONES

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas"))
N_BOOT, SEMILLA = 2000, 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exactitud de numeracion por pieza y por subgrupos.")
    p.add_argument("--modelos", nargs="+", default=["unet", "deeplabv3plus", "segformer"])
    p.add_argument("--config", default="individual_pos")
    p.add_argument("--split", default="test")
    return p.parse_args()


def atributos_gt(split: str) -> pd.DataFrame:
    """Una fila por pieza del ground truth del split, con los atributos de cada subgrupo."""
    ind = CONFIGURACIONES["individual"]
    pacientes = sorted(json.loads((DATOS / "ground_truth" / "splits.json").read_text(encoding="utf-8"))[split])
    filas = []
    for pid in pacientes:
        st = PatientAnnotationStore(DATOS / "segmentacion_sam_vith", pid)
        presentes = {t["fdi"] for k in range(1, 5) for t in st.teeth_for_image(f"{pid}_{k}.jpg")}
        for k in range(1, 5):
            img = cv2.imread(str(ind.ruta_imagen(DATOS, pid, "pos", k)), cv2.IMREAD_GRAYSCALE)
            pts = cv2.findNonZero((img > 0).astype(np.uint8))
            roi = np.zeros(img.shape, np.uint8)
            cv2.fillConvexPoly(roi, cv2.convexHull(pts), 1)
            roi = cv2.erode(roi, np.ones((3, 3), np.uint8)).astype(bool)
            cols = np.nonzero(roi.any(0))[0]
            ancho = cols[-1] - cols[0]
            lateral = np.zeros(img.shape, bool)  # franjas del 10 % a izquierda y derecha de la region
            lateral[:, :cols[0] + int(0.1 * ancho)] = True
            lateral[:, cols[-1] - int(0.1 * ancho):] = True
            for t in st.teeth_for_image(f"{pid}_{k}.jpg"):
                m = st.load_mask(t)
                f = t["fdi"]
                q, pos = int(f[0]), int(f[1])
                dil = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                vecino_espacio = False
                if q <= 4:
                    for paso in (-1, 1):
                        p1, p2 = pos + paso, pos + 2 * paso
                        if 1 <= p1 <= 8 and 1 <= p2 <= 8 and f"{q}{p1}" not in presentes and f"{q}{p2}" in presentes:
                            vecino_espacio = True
                if q >= 5:
                    tipo = "deciduous"
                elif pos == 8:
                    tipo = "third molar"
                elif pos >= 6:
                    tipo = "molar"
                elif pos >= 4:
                    tipo = "premolar"
                elif pos == 3:
                    tipo = "canine"
                else:
                    tipo = "incisor"
                filas.append({"paciente": pid, "radiografia": f"{pid}_{k}.jpg", "fdi": f, "tipo": tipo,
                              "arcada": "upper" if q in (1, 2, 5, 6) else "lower",
                              "borde": bool((dil & ~roi & lateral).any()), "vecino_espacio": vecino_espacio,
                              "restaurada": bool((img[m] > 240).mean() >= 0.05)})
    return pd.DataFrame(filas)


def porcentaje_ic(ok: pd.Series, pacientes: pd.Series, rng) -> tuple[float, float, float]:
    g = pd.DataFrame({"ok": ok.astype(int), "p": pacientes.values}).groupby("p").ok.agg(["sum", "count"])
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    boot = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
    return 100 * ok.mean(), 100 * np.quantile(boot, .025), 100 * np.quantile(boot, .975)


def main() -> None:
    args = parse_args()
    attrs = atributos_gt(args.split)
    salida = []
    for m in args.modelos:
        r = pd.read_csv(DATOS / "evaluacion_cnn" / f"resultados_{m}_{args.config}_{args.split}.csv",
                        dtype={"paciente": str, "fdi": str, "fdi_mayoritario": str})
        df = r.merge(attrs, on=["paciente", "radiografia", "fdi"], how="inner", validate="one_to_one")
        df["detectada"] = df.fraccion_detectada >= UMBRAL_DETECCION
        df["bien"] = bien_numerada(df)
        grupos = [("All teeth", df)]
        grupos += [(f"Type: {t}", df[df.tipo == t]) for t in ["molar", "premolar", "canine", "third molar", "deciduous"]]
        grupos += [(f"Arch: {a}", df[df.arcada == a]) for a in ["upper", "lower"]]
        grupos += [("At image border", df[df.borde]), ("Not at border", df[~df.borde]),
                   ("Next to a gap", df[df.vecino_espacio]), ("Radiopaque restoration", df[df.restaurada]),
                   ("No radiopaque restoration", df[~df.restaurada])]
        for nombre, g in grupos:
            rng = np.random.default_rng(SEMILLA)
            pct, lo, hi = porcentaje_ic(g.bien, g.paciente, rng)
            det = g[g.detectada]
            rng = np.random.default_rng(SEMILLA)
            pct_d, lo_d, hi_d = porcentaje_ic(det.bien, det.paciente, rng) if len(det) else (np.nan,) * 3
            salida.append({"modelo": m, "grupo": nombre, "n": len(g), "pacientes": g.paciente.nunique(),
                           "bien_numeradas_pct": pct, "ic_inf": lo, "ic_sup": hi,
                           "bien_entre_detectadas_pct": pct_d, "ic_inf_det": lo_d, "ic_sup_det": hi_d,
                           "no_detectadas_pct": 100 * (~g.detectada).mean()})
    out = pd.DataFrame(salida)
    destino = DATOS / "evaluacion_cnn" / "analisis" / f"numeracion_subgrupos_{args.config}_{args.split}.csv"
    out.to_csv(destino, index=False)
    pd.set_option("display.width", 200)
    print(out.round(1).to_string(index=False))
    print("->", destino)


if __name__ == "__main__":
    main()
