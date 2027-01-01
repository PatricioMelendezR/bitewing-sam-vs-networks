"""
Lineas base y experimentos de control (test, unidad = paciente):
  - lineas base: YOLO11-seg (instancias) y nnU-Net 2D frente a U-Net, DeepLabV3+ y SegFormer;
  - controles: U-Net con imagenes crudas, U-Net individual con lote 1 y U-Net en lienzos con
    normalizacion independiente del lote (BatchNorm congelada + GroupNorm), cada uno frente a su referencia;
  - normalizacion_gn: U-Net individual con la misma normalizacion que los lienzos GN, frente a U-Net (BN) y a
    los lienzos GN (familia de Holm aparte, para no alterar la de los controles).

Por modelo: Dice por paciente (media, IC 95 % bootstrap), Dice por pieza (mediana), tasa de fallo (Dice < 0,5),
exactitud de numeracion por pieza (IC bootstrap), identificacion por radiografia (P, S, F1) y HD95/ASSD en las
piezas bien numeradas; tipos de fallo (no detectada, numerada como otra pieza del mismo o de otro cuadrante) y
exactitud de numeracion por subgrupos (tipo de pieza, borde lateral, vecina de un espacio). Comparaciones: Wilcoxon pareado por paciente (Dice medio y % bien numeradas) con Holm
dentro de cada familia.

    python -m bitewing.lineas_base.analizar_lineas_base
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from bitewing.redes.analizar_cnn import tipo_fallo
from bitewing.redes.analizar_numeracion import atributos_gt, porcentaje_ic
from bitewing.comun.metricas import UMBRAL_DETECCION, bien_numerada
from bitewing.evaluacion_sam.analizar_sam import holm, wilcoxon_pareado

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas")) / "evaluacion_cnn"
N_BOOT, SEMILLA = 2000, 42

MODELOS = {  # nombre en el analisis: (carpeta, nombre del archivo)
    "U-Net": ("", "unet_individual_pos"),
    "DeepLabV3+": ("", "deeplabv3plus_individual_pos"),
    "SegFormer": ("", "segformer_individual_pos"),
    "YOLO11-seg": ("lineas_base", "yolo11m-seg"),
    "nnU-Net": ("lineas_base", "nnunet_2d"),
    "U-Net raw images": ("controles", "unet_individual_pos_crudas"),
    "U-Net batch 1": ("controles", "unet_individual_pos_lote1"),
    "U-Net 1x4": ("", "unet_1x4_pos"),
    "U-Net 1x4 GN": ("controles", "unet_1x4_pos_gn"),
    "U-Net 2x2": ("", "unet_2x2_pos"),
    "U-Net 2x2 GN": ("controles", "unet_2x2_pos_gn"),
    "U-Net GN": ("controles", "unet_individual_pos_gn"),
}
FAMILIAS = {
    "lineas_base": [("YOLO11-seg", "U-Net"), ("YOLO11-seg", "SegFormer"), ("nnU-Net", "U-Net"),
                    ("nnU-Net", "SegFormer"), ("YOLO11-seg", "nnU-Net")],
    "controles": [("U-Net raw images", "U-Net"), ("U-Net batch 1", "U-Net"), ("U-Net 1x4 GN", "U-Net 1x4"),
                  ("U-Net 2x2 GN", "U-Net 2x2"), ("U-Net 1x4 GN", "U-Net"), ("U-Net 2x2 GN", "U-Net")],
    # misma normalizacion (BN congelada + GN) en la imagen individual y en los lienzos
    "normalizacion_gn": [("U-Net GN", "U-Net"), ("U-Net 1x4 GN", "U-Net GN"), ("U-Net 2x2 GN", "U-Net GN")],
}


def cargar(nombre: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    carpeta, archivo = MODELOS[nombre]
    r = DATOS / carpeta / f"resultados_{archivo}_test.csv"
    if not r.exists():
        return None
    tipos = {"paciente": str, "fdi": str, "fdi_mayoritario": str}
    d = pd.read_csv(r, dtype=tipos)
    d["bien"] = bien_numerada(d)
    ide = pd.read_csv(DATOS / carpeta / f"identificacion_{archivo}_test.csv", dtype={"paciente": str})
    return d, ide


def ic(valores_por_paciente: pd.DataFrame, rng) -> tuple[float, float]:
    """IC 95 % bootstrap de una razon sum/count agregada por paciente."""
    idx = rng.integers(0, len(valores_por_paciente), size=(N_BOOT, len(valores_por_paciente)))
    boot = valores_por_paciente["sum"].values[idx].sum(1) / valores_por_paciente["count"].values[idx].sum(1)
    return float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def descriptivos(nombre: str, d: pd.DataFrame, ide: pd.DataFrame) -> dict:
    pac = d.groupby("paciente").dice.mean()
    rng = np.random.default_rng(SEMILLA)
    idx = rng.integers(0, len(pac), size=(N_BOOT, len(pac)))
    boot_dice = pac.values[idx].mean(1)
    rng = np.random.default_rng(SEMILLA)
    lo, hi = ic(d.assign(b=d.bien.astype(int)).groupby("paciente").b.agg(["sum", "count"]), rng)
    tp, fp, fn = ide.tp.sum(), ide.fp.sum(), ide.fn.sum()
    bien = d[d.bien]
    return {"modelo": nombre, "n_dientes": len(d), "n_pacientes": len(pac),
            "dice_paciente": pac.mean(), "dice_paciente_ic_inf": np.quantile(boot_dice, .025),
            "dice_paciente_ic_sup": np.quantile(boot_dice, .975), "dice_mediana_pieza": d.dice.median(),
            "fallos_pct": 100 * (d.dice < 0.5).mean(),
            "bien_numeradas_pct": 100 * d.bien.mean(), "bien_ic_inf": 100 * lo, "bien_ic_sup": 100 * hi,
            "no_detectadas_pct": 100 * (d.fraccion_detectada < UMBRAL_DETECCION).mean(),
            "id_precision": tp / (tp + fp), "id_sensibilidad": tp / (tp + fn), "id_f1": 2 * tp / (2 * tp + fp + fn),
            "radiografias_perfectas_pct": 100 * ((ide.fp == 0) & (ide.fn == 0)).mean(),
            "dice_bien_numeradas": bien.dice.mean(), "hd95_mediana_bien": bien["hd95"].median() if "hd95" in bien else np.nan,
            "assd_mediana_bien": bien["assd"].median() if "assd" in bien else np.nan}


def fallos_y_subgrupos(nombre: str, d: pd.DataFrame, attrs: pd.DataFrame) -> tuple[dict, list[dict]]:
    f = d[d.dice < 0.5]
    tipos = f.apply(tipo_fallo, axis=1).value_counts()
    fila = {"modelo": nombre, "dice_media": d.dice.mean(), "dice_sd": d.dice.std(), "dice_q1": d.dice.quantile(.25),
            "dice_q3": d.dice.quantile(.75), "fallos_n": len(f),
            **{t: int(tipos.get(t, 0)) for t in ("no_detectada", "mismo_cuadrante", "otro_cuadrante")}}
    rng = np.random.default_rng(SEMILLA)
    fila["fallos_ic_inf"], fila["fallos_ic_sup"] = (100 * x for x in ic(
        d.assign(b=(d.dice < 0.5).astype(int)).groupby("paciente").b.agg(["sum", "count"]), rng))
    df = d.merge(attrs, on=["paciente", "radiografia", "fdi"], how="inner", validate="one_to_one")
    fila["dice_temporales"] = df[df.tipo == "deciduous"].dice.mean()
    grupos = [(f"Type: {t}", df[df.tipo == t]) for t in ["molar", "premolar", "canine", "third molar", "deciduous"]]
    grupos += [("At image border", df[df.borde]), ("Next to a gap", df[df.vecino_espacio])]
    sub = []
    for g_nombre, g in grupos:
        pct, lo, hi = porcentaje_ic(g.bien, g.paciente, np.random.default_rng(SEMILLA))
        sub.append({"modelo": nombre, "grupo": g_nombre, "n": len(g), "pacientes": g.paciente.nunique(),
                    "bien_numeradas_pct": pct, "ic_inf": lo, "ic_sup": hi})
    return fila, sub


def main() -> None:
    datos = {n: c for n in MODELOS if (c := cargar(n)) is not None}
    desc = pd.DataFrame([descriptivos(n, *datos[n]) for n in datos])
    attrs = atributos_gt("test")
    fallos, subgrupos = [], []
    for n in datos:
        fila, sub = fallos_y_subgrupos(n, datos[n][0], attrs)
        fallos.append(fila)
        subgrupos += sub
    fallos, subgrupos = pd.DataFrame(fallos), pd.DataFrame(subgrupos)
    salida = DATOS / "analisis"
    salida.mkdir(parents=True, exist_ok=True)
    desc.to_csv(salida / "lineas_base_descriptivos.csv", index=False)
    fallos.to_csv(salida / "lineas_base_fallos.csv", index=False)
    subgrupos.to_csv(salida / "lineas_base_subgrupos.csv", index=False)
    pruebas = []
    for familia, pares in FAMILIAS.items():
        fam = []
        for a, b in pares:
            if a not in datos or b not in datos:
                continue
            for metrica in ("dice", "bien"):
                xa = datos[a][0].groupby("paciente")[metrica].mean()
                xb = datos[b][0].groupby("paciente")[metrica].mean()
                xa, xb = xa.align(xb, join="inner")
                w = wilcoxon_pareado(xa.values.astype(float), xb.values.astype(float))
                fam.append({"familia": familia, "a": a, "b": b, "metrica": metrica, "n": len(xa),
                            "media_dif": float((xa - xb).mean()), "mediana_dif": w["mediana_dif"], "p": w["p"],
                            "r_rb": w["r_rb"], "pacientes_a_mejor": int((xa > xb).sum())})
        if fam:
            fam = pd.DataFrame(fam)
            fam["p_holm"] = fam.groupby("metrica").p.transform(holm)
            pruebas.append(fam)
    pruebas = pd.concat(pruebas) if pruebas else pd.DataFrame()
    pruebas.to_csv(salida / "lineas_base_pruebas.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(desc.round(3).to_string(index=False))
    print()
    print(fallos.round(3).to_string(index=False))
    print()
    print(subgrupos.pivot(index="modelo", columns="grupo", values="bien_numeradas_pct").round(1).to_string())
    print()
    print(pruebas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
