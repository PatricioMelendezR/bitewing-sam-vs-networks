"""
Variabilidad por semilla: U-Net, DeepLabV3+ y SegFormer en la configuracion
individual positiva, entrenadas con las semillas 42 (modelos de referencia), 43 y 44. Test, unidad = paciente.

  - por entrenamiento: los descriptivos de analizar_lineas_base (Dice por paciente, % bien numeradas, fallos,
    identificacion, Dice de las bien numeradas);
  - por arquitectura: media, DE y rango entre semillas;
  - comparaciones entre arquitecturas (Wilcoxon pareado por paciente, Holm por metrica): en cada semilla y con la
    metrica de cada paciente promediada entre las tres semillas.

    python -m bitewing.redes.analizar_semillas
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from bitewing.evaluacion_sam.analizar_sam import holm, wilcoxon_pareado
from bitewing.lineas_base.analizar_lineas_base import descriptivos

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas")) / "evaluacion_cnn"
ARQUITECTURAS = {"U-Net": "unet", "DeepLabV3+": "deeplabv3plus", "SegFormer": "segformer"}
SEMILLAS = [42, 43, 44]
PARES = [("DeepLabV3+", "U-Net"), ("SegFormer", "U-Net"), ("SegFormer", "DeepLabV3+")]
METRICAS = ["dice_paciente", "bien_numeradas_pct", "fallos_pct", "id_f1", "radiografias_perfectas_pct",
            "dice_bien_numeradas", "hd95_mediana_bien"]


def cargar(arq: str, semilla: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    nombre = f"{ARQUITECTURAS[arq]}_individual_pos" + ("" if semilla == 42 else f"_s{semilla}")
    carpeta = DATOS if semilla == 42 else DATOS / "semillas"
    r = carpeta / f"resultados_{nombre}_test.csv"
    if not r.exists():
        return None
    d = pd.read_csv(r, dtype={"paciente": str, "fdi": str, "fdi_mayoritario": str})
    d["bien"] = (d.fraccion_detectada >= 0.5) & (d.fdi_mayoritario == d.fdi)
    ide = pd.read_csv(carpeta / f"identificacion_{nombre}_test.csv", dtype={"paciente": str})
    return d, ide


def comparar(xa: pd.Series, xb: pd.Series) -> dict:
    xa, xb = xa.align(xb, join="inner")
    w = wilcoxon_pareado(xa.values.astype(float), xb.values.astype(float))
    return {"n": len(xa), "media_dif": float((xa - xb).mean()), "p": w["p"], "r_rb": w["r_rb"],
            "pacientes_a_mejor": int((xa > xb).sum())}


def main() -> None:
    datos = {(a, s): c for a in ARQUITECTURAS for s in SEMILLAS if (c := cargar(a, s)) is not None}
    filas = []
    for (a, s), (d, ide) in datos.items():
        fila = descriptivos(a, d, ide)
        fila["semilla"] = s
        filas.append(fila)
    por_run = pd.DataFrame(filas)
    resumen = (por_run.groupby("modelo")[METRICAS].agg(["mean", "std", "min", "max", "count"])
               .reindex(list(ARQUITECTURAS)))

    pruebas = []
    for metrica in ("dice", "bien"):
        por_semilla = {}
        for s in SEMILLAS:
            for a, b in PARES:
                if (a, s) in datos and (b, s) in datos:
                    xa = datos[(a, s)][0].groupby("paciente")[metrica].mean()
                    xb = datos[(b, s)][0].groupby("paciente")[metrica].mean()
                    pruebas.append({"analisis": f"semilla {s}", "a": a, "b": b, "metrica": metrica, **comparar(xa, xb)})
            for a in ARQUITECTURAS:
                if (a, s) in datos:
                    por_semilla.setdefault(a, []).append(datos[(a, s)][0].groupby("paciente")[metrica].mean())
        promedio = {a: pd.concat(v, axis=1).mean(axis=1) for a, v in por_semilla.items() if len(v) == len(SEMILLAS)}
        for a, b in PARES:
            if a in promedio and b in promedio:
                pruebas.append({"analisis": "promedio de semillas", "a": a, "b": b, "metrica": metrica,
                                **comparar(promedio[a], promedio[b])})
    pruebas = pd.DataFrame(pruebas)
    if len(pruebas):
        pruebas["p_holm"] = pruebas.groupby(["analisis", "metrica"]).p.transform(holm)

    salida = DATOS / "analisis"
    salida.mkdir(parents=True, exist_ok=True)
    por_run.to_csv(salida / "semillas_por_entrenamiento.csv", index=False)
    resumen.to_csv(salida / "semillas_resumen.csv")
    pruebas.to_csv(salida / "semillas_pruebas.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(por_run[["modelo", "semilla"] + METRICAS].round(3).to_string(index=False))
    print()
    print(resumen.round(4).to_string())
    print()
    print(pruebas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
