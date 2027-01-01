"""Ablacion de las reglas de postproceso.py sobre los mapas crudos guardados por evaluar_cnn.py --guardar-pred.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.ablacion_postproceso unet deeplabv3plus segformer
"""
import json
import sys
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bitewing.comun.data_manager import PatientAnnotationStore  # noqa: E402
from bitewing.comun.fdi import CLASE_A_FDI  # noqa: E402
from bitewing.comun.metricas import UMBRAL_DETECCION  # noqa: E402
from bitewing.redes.postproceso import regla_lado_y_arcada, regla_orden, regla_una_region  # noqa: E402

D = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas"))


def main() -> None:
    pac = sorted(json.loads((D / "ground_truth" / "splits.json").read_text())["test"])
    variantes = {
        "cruda": lambda p, k: p,
        "A": lambda p, k: regla_una_region(p),
        "B": lambda p, k: regla_lado_y_arcada(p, k),
        "C": lambda p, k: regla_orden(p, k),
        "A+B": lambda p, k: regla_lado_y_arcada(regla_una_region(p), k),
        "C+A": lambda p, k: regla_una_region(regla_orden(p, k)),
        "B+C+A": lambda p, k: regla_una_region(regla_orden(regla_lado_y_arcada(p, k), k)),
    }
    filas = []
    for arq in sys.argv[1:] or ["unet", "deeplabv3plus", "segformer"]:
        res = {v: {"ok": 0, "n": 0, "fp": 0, "cambios": 0} for v in variantes}
        for pid in pac:
            st = PatientAnnotationStore(D / "segmentacion_sam_vith", pid)
            for k in range(1, 5):
                cruda = cv2.imread(str(D / "evaluacion_cnn" / "predicciones" / f"{arq}_individual_pos" / f"{pid}_{k}.png"), 0)
                dientes = st.teeth_for_image(f"{pid}_{k}.jpg")
                mascaras = [(t["fdi"], st.load_mask(t)) for t in dientes]
                gt_fdi = {f for f, _ in mascaras}
                for v, fn in variantes.items():
                    p = fn(cruda, k)
                    res[v]["cambios"] += int((p != cruda).any())
                    for f, m in mascaras:
                        d = p[m]
                        d = d[d != 0]
                        res[v]["n"] += 1
                        if d.size >= UMBRAL_DETECCION * m.sum() and CLASE_A_FDI[int(np.bincount(d).argmax())] == f:
                            res[v]["ok"] += 1
                    cl, ar = np.unique(p, return_counts=True)
                    pred_fdi = {CLASE_A_FDI[int(c)] for c, a in zip(cl, ar) if c and a >= 300}
                    res[v]["fp"] += len(pred_fdi - gt_fdi)
        for v, r in res.items():
            print(f"{arq:14s} {v:6s} numeracion correcta {100 * r['ok'] / r['n']:.2f}%  FP {r['fp']}  radiografias modificadas {r['cambios']}")
        filas += [{"modelo": arq, "variante": v, "numeracion_correcta_pct": 100 * r["ok"] / r["n"], "codigos_falsos": r["fp"], "radiografias_modificadas": r["cambios"]} for v, r in res.items()]
    pd.DataFrame(filas).to_csv(D / "evaluacion_cnn" / "analisis" / "ablacion_postproceso.csv", index=False)


if __name__ == "__main__":
    main()
