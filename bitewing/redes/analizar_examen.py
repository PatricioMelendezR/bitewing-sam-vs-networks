"""Contorno de las piezas bien numeradas frente a SAM y numeracion por examen.

1. Contorno de las piezas bien numeradas frente a SAM con la caja del ground truth EN LAS MISMAS PIEZAS: Dice medio
   por pieza de cada red y de SAM, y Wilcoxon pareado por paciente (Dice medio de las piezas bien numeradas del
   paciente) con Holm entre las redes.
2. Numeracion por examen (unidad clinica): piezas (mascaras) mal numeradas por examen y porcentaje de examenes sin
   ninguna pieza mal numerada, con IC 95 % bootstrap de pacientes; tambien por pieza distinta (paciente y FDI), que
   cuenta como mal numerada si lo esta en alguna de sus radiografias.

Configuracion individual positiva, test. Salidas: evaluacion_cnn/analisis/examen_{contorno_vs_sam,numeracion}.csv

    python -m bitewing.redes.analizar_examen
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from bitewing.comun.metricas import bien_numerada
from bitewing.evaluacion_sam.analizar_sam import holm, wilcoxon_pareado

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas"))
REDES = {"U-Net": ("evaluacion_cnn", "unet_individual_pos"),
         "DeepLabV3+": ("evaluacion_cnn", "deeplabv3plus_individual_pos"),
         "SegFormer": ("evaluacion_cnn", "segformer_individual_pos"),
         "YOLO11-seg": ("evaluacion_cnn/lineas_base", "yolo11m-seg"),
         "nnU-Net": ("evaluacion_cnn/lineas_base", "nnunet_2d")}
N_BOOT, SEMILLA = 2000, 42


def cargar_red(carpeta: str, nombre: str) -> pd.DataFrame:
    r = pd.read_csv(DATOS / carpeta / f"resultados_{nombre}_test.csv",
                    dtype={"paciente": str, "fdi": str, "fdi_mayoritario": str})
    r["rad"] = r.radiografia.str.removesuffix(".jpg")
    r["bien"] = bien_numerada(r)
    return r


def ic_pacientes(valores: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    v = valores.to_numpy()
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def main() -> None:
    sam = pd.read_csv(DATOS / "evaluacion_sam" / "resultados_sam_vit_b.csv",
                      dtype={"paciente": str, "radiografia": str, "fdi": str})
    sam = sam[(sam.split == "test") & (sam.configuracion == "individual") & (sam.polaridad == "pos")
              & (sam.prompt == "caja")]
    sam = sam.assign(rad=sam.paciente + "_" + sam.radiografia)[["rad", "fdi", "dice"]].rename(columns={"dice": "dice_sam"})

    filas_c, filas_n = [], []
    for nombre, (carpeta, archivo) in REDES.items():
        r = cargar_red(carpeta, archivo)
        m = r.merge(sam, on=["rad", "fdi"], how="left", validate="one_to_one")
        g = m[m.bien]
        pp = g.groupby("paciente")[["dice", "dice_sam"]].mean()
        w = wilcoxon_pareado(pp.dice.to_numpy(), pp.dice_sam.to_numpy())
        filas_c.append({"red": nombre, "piezas_bien": len(g), "dice_red": g.dice.mean(), "dice_sam": g.dice_sam.mean(),
                        "mediana_red": g.dice.median(), "mediana_sam": g.dice_sam.median(),
                        "dif_paciente": float((pp.dice - pp.dice_sam).mean()), "p": w["p"], "r_rb": w["r_rb"],
                        "pacientes_red_mejor": int((pp.dice > pp.dice_sam).sum())})

        rng = np.random.default_rng(SEMILLA)
        ex = r.groupby("paciente").agg(piezas=("bien", "size"), mal=("bien", lambda b: int((~b).sum())))
        distintas = r.groupby(["paciente", "fdi"]).bien.all().groupby("paciente").agg(["size", lambda b: int((~b).sum())])
        distintas.columns = ["distintas", "distintas_mal"]
        ex = ex.join(distintas)
        sin_error = (ex.mal == 0).astype(float)
        filas_n.append({"red": nombre, "examenes": len(ex), "piezas_por_examen": ex.piezas.mean(),
                        "mal_por_examen": ex.mal.mean(), "mal_por_examen_ic": ic_pacientes(ex.mal, rng),
                        "mal_por_examen_mediana": ex.mal.median(), "mal_por_examen_max": int(ex.mal.max()),
                        "examenes_sin_error_pct": 100 * sin_error.mean(),
                        "examenes_sin_error_ic": tuple(100 * x for x in ic_pacientes(sin_error, rng)),
                        "distintas_por_examen": ex.distintas.mean(), "distintas_mal_por_examen": ex.distintas_mal.mean(),
                        "examenes_con_3_o_mas_pct": 100 * (ex.mal >= 3).mean()})

    c = pd.DataFrame(filas_c)
    c["p_holm"] = np.nan
    redes3 = c.red.isin(["U-Net", "DeepLabV3+", "SegFormer"])
    c.loc[redes3, "p_holm"] = holm(c.loc[redes3, "p"]).to_numpy()
    c.loc[~redes3, "p_holm"] = holm(c.loc[~redes3, "p"]).to_numpy()
    n = pd.DataFrame(filas_n)
    salida = DATOS / "evaluacion_cnn" / "analisis"
    c.to_csv(salida / "examen_contorno_vs_sam.csv", index=False)
    n.to_csv(salida / "examen_numeracion.csv", index=False)
    pd.set_option("display.width", 250)
    print(c.round(4).to_string(index=False))
    print(n.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
