"""
Analisis estadistico de las redes de segmentacion (resultados de evaluar_cnn.py) en el conjunto
de prueba, con la misma metodologia que analizar_sam.py (unidad = paciente; Friedman + W de
Kendall; Wilcoxon pareado con r rango-biserial y Holm; fallos = Dice < 0,5 con IC bootstrap).

  1. Arquitecturas (U-Net, DeepLabV3+, SegFormer) en individual positiva.
  2. U-Net en las seis configuraciones: organizacion dentro de cada polaridad y polaridad
     dentro de cada organizacion (si estan las seis).
  3. Redes frente a SAM ViT-B (caja y punto) en la misma configuracion y los mismos dientes.
  4. Tipos de fallo (pieza no detectada / segmentada con el codigo de otra pieza del mismo
     cuadrante / de otro cuadrante) e identificacion de piezas por radiografia.

Figuras: curvas de aprendizaje, comparacion de arquitecturas y configuraciones de U-Net.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.analizar_cnn --evaluacion-dir datos\\procesadas\\evaluacion_cnn ^
        --modelos-dir datos\\procesadas\\cnn ^
        --sam datos\\procesadas\\evaluacion_sam\\resultados_sam_vit_b.csv ^
        --figuras figuras
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import stats

from bitewing.evaluacion_sam.analizar_sam import (COLOR_POL, CONFIGS, T, N_BOOTSTRAP, NOMBRE_CONFIG, NOMBRE_POL, POLARIDADES, SEMILLA,
                          TINTA, TINTA_SEC, UMBRAL_FALLO, coma, estilo, guardar, holm, wilcoxon_pareado)
from bitewing.comun.metricas import UMBRAL_DETECCION

ARQUITECTURAS = ["unet", "deeplabv3plus", "segformer"]
NOMBRE_ARQ = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer",
              "sam_caja": "SAM (caja)", "sam_punto": "SAM (punto)"}
# Paleta categorica validada (slots 3, 7 y 4: los slots 1-2 ya codifican la polaridad en las figuras de SAM)
COLOR_ARQ = {"unet": "#1baf7a", "deeplabv3plus": "#6250d6", "segformer": "#eda100"}
GRIS_SAM = "#8a8984"
TIPOS_FALLO = ["no_detectada", "mismo_cuadrante", "otro_cuadrante"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analisis estadistico de las redes de segmentacion.")
    parser.add_argument("--evaluacion-dir", type=Path, required=True, help="Carpeta evaluacion_cnn.")
    parser.add_argument("--modelos-dir", type=Path, required=True, help="Carpeta cnn (historial.csv de cada red).")
    parser.add_argument("--sam", type=Path, required=True, help="resultados_sam_vit_b.csv")
    parser.add_argument("--output-dir", type=Path, default=None, help="Tablas (por defecto <evaluacion-dir>/analisis).")
    parser.add_argument("--figuras", type=Path, required=True)
    return parser.parse_args()


def cuadrante(fdi: str) -> int:
    """Cuadrante 1-4 (los temporales 5-8 se llevan a su lado: 5->1, ..., 8->4)."""
    q = int(str(fdi)[0])
    return q - 4 if q > 4 else q


def tipo_fallo(fila) -> str:
    if fila.fraccion_detectada < UMBRAL_DETECCION or not isinstance(fila.fdi_mayoritario, str) or not fila.fdi_mayoritario:
        return "no_detectada"
    return "mismo_cuadrante" if cuadrante(fila.fdi_mayoritario) == cuadrante(fila.fdi) else "otro_cuadrante"


def cargar(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    # solo las redes; los resultados de sam_desde_red.py (red+SAM y SAM con caja del GT) se analizan aparte
    tablas = [pd.read_csv(f, dtype={"paciente": str, "fdi": str, "fdi_mayoritario": str})
              for f in sorted(args.evaluacion_dir.glob("resultados_*_test.csv"))
              if "+sam" not in f.name and "sam_caja_gt" not in f.name]
    cnn = pd.concat(tablas, ignore_index=True)
    cnn["metodo"] = cnn.modelo
    sam = pd.read_csv(args.sam, dtype={"paciente": str, "fdi": str})
    sam = sam[sam.split == "test"].copy()
    sam["metodo"] = "sam_" + sam.prompt
    ident = pd.concat([pd.read_csv(f, dtype={"paciente": str})
                       for f in sorted(args.evaluacion_dir.glob("identificacion_*_test.csv"))], ignore_index=True)
    return pd.concat([cnn, sam], ignore_index=True), ident


def descriptivos(df: pd.DataFrame, ident: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (met, cfg, pol), sub in df.groupby(["metodo", "configuracion", "polaridad"]):
        # un generador por condicion: el IC no cambia al agregar o quitar redes del analisis
        rng = np.random.default_rng(SEMILLA)
        pac = sub.groupby("paciente").dice.mean()
        fallos = sub.assign(f=sub.dice < UMBRAL_FALLO).groupby("paciente").f.agg(["sum", "count"])
        idx = rng.integers(0, len(fallos), size=(N_BOOTSTRAP, len(fallos)))
        boot = fallos["sum"].values[idx].sum(1) / fallos["count"].values[idx].sum(1)
        temporal = sub.fdi.str[0].isin(list("5678"))
        fila = {"metodo": met, "configuracion": cfg, "polaridad": pol, "n_dientes": len(sub),
                "n_pacientes": len(pac), "dice_media": sub.dice.mean(), "dice_de": sub.dice.std(),
                "dice_mediana": sub.dice.median(), "dice_p25": sub.dice.quantile(.25),
                "dice_p75": sub.dice.quantile(.75), "iou_media": sub.iou.mean(),
                "dice_paciente_media": pac.mean(), "dice_paciente_de": pac.std(),
                "dice_paciente_mediana": pac.median(), "dice_temporales": sub[temporal].dice.mean(),
                "dice_permanentes": sub[~temporal].dice.mean(), "n_temporales": int(temporal.sum()),
                "tasa_fallo": (sub.dice < UMBRAL_FALLO).mean(),
                "tasa_fallo_ic_inf": np.quantile(boot, .025), "tasa_fallo_ic_sup": np.quantile(boot, .975)}
        if not met.startswith("sam_"):
            fallidos = sub[sub.dice < UMBRAL_FALLO]
            if "fraccion_detectada" in sub and sub.fraccion_detectada.notna().all():
                tipos = fallidos.apply(tipo_fallo, axis=1).value_counts()
                fila.update({f"fallo_{t}": int(tipos.get(t, 0)) for t in TIPOS_FALLO})
            ide = ident[(ident.modelo == met) & (ident.configuracion == cfg) & (ident.polaridad == pol)]
            tp, fp, fn = ide.tp.sum(), ide.fp.sum(), ide.fn.sum()
            fila.update({"id_precision": tp / (tp + fp), "id_sensibilidad": tp / (tp + fn),
                         "id_f1": 2 * tp / (2 * tp + fp + fn),
                         "id_radiografias_perfectas": ((ide.fp == 0) & (ide.fn == 0)).mean(),
                         "id_fp_por_radiografia": ide.fp.mean(), "id_fn_por_radiografia": ide.fn.mean()})
        filas.append(fila)
    return pd.DataFrame(filas)


def friedman_y_posthoc(ancho: pd.DataFrame, niveles: list, familia: str, estrato: str) -> list[dict]:
    cols = [ancho[n].values for n in niveles]
    chi2, p = stats.friedmanchisquare(*cols)
    n = len(cols[0])
    filas = [{"familia": f"{familia} (Friedman)", "estrato": estrato, "comparacion": " vs ".join(map(str, niveles)),
              "n": n, "estadistico": chi2, "p": p, "efecto": chi2 / (n * (len(niveles) - 1)),
              "medida_efecto": "W de Kendall"}]
    post = []
    for a, b in combinations(niveles, 2):
        w = wilcoxon_pareado(ancho[a].values, ancho[b].values)
        post.append({"familia": f"{familia} (post-hoc)", "estrato": estrato, "comparacion": f"{a} - {b}", "n": n,
                     "estadistico": w["estadistico"], "p": w["p"], "efecto": w["r_rb"],
                     "medida_efecto": "r rango-biserial", "mediana_dif": w["mediana_dif"],
                     "media_dif": float(np.mean(ancho[a].values - ancho[b].values)),
                     "pacientes_a_mejor": int((ancho[a] > ancho[b]).sum())})
    post = pd.DataFrame(post)
    post["p_holm"] = holm(post.p)
    return filas + post.to_dict("records")


def familia_wilcoxon(pares: list[tuple[str, pd.Series, pd.Series]], familia: str) -> list[dict]:
    fam = []
    for estrato, a, b in pares:
        w = wilcoxon_pareado(a.values, b.values)
        fam.append({"familia": familia, "estrato": estrato, "comparacion": "a - b", "n": len(a),
                    "estadistico": w["estadistico"], "p": w["p"], "efecto": w["r_rb"],
                    "medida_efecto": "r rango-biserial", "mediana_dif": w["mediana_dif"],
                    "media_dif": float(np.mean(a.values - b.values)), "pacientes_a_mejor": int((a > b).sum())})
    fam = pd.DataFrame(fam)
    fam["p_holm"] = holm(fam.p)
    return fam.to_dict("records")


def pruebas(df: pd.DataFrame) -> pd.DataFrame:
    ancho = df.groupby(["paciente", "metodo", "configuracion", "polaridad"]).dice.mean().unstack(
        ["metodo", "configuracion", "polaridad"])
    hay = set(ancho.columns)
    filas = []

    arqs = [a for a in ARQUITECTURAS if (a, "individual", "pos") in hay]
    if len(arqs) >= 3:
        sub = ancho[[(a, "individual", "pos") for a in arqs]]
        sub.columns = arqs
        filas += friedman_y_posthoc(sub, arqs, "arquitectura", "individual / pos")

    if all(("unet", c, p) in hay for c in CONFIGS for p in POLARIDADES):
        for pol in POLARIDADES:
            sub = ancho[[("unet", c, pol) for c in CONFIGS]]
            sub.columns = CONFIGS
            filas += friedman_y_posthoc(sub, CONFIGS, "organizacion U-Net", pol)
        filas += familia_wilcoxon([(c, ancho[("unet", c, "pos")], ancho[("unet", c, "neg")]) for c in CONFIGS],
                                  "polaridad U-Net (pos - neg)")

    # Redes frente a SAM en la misma condicion: una familia por indicacion de SAM
    for prompt in ("caja", "punto"):
        pares = [(f"{met} / {c} / {p}", ancho[(met, c, p)], ancho[(f"sam_{prompt}", c, p)])
                 for met, c, p in sorted(hay) if not met.startswith("sam_") and (f"sam_{prompt}", c, p) in hay]
        if pares:
            filas += familia_wilcoxon(pares, f"red - SAM {prompt}")
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figura_curvas(modelos_dir: Path, ruta: Path) -> None:
    """Dice de validacion y perdidas por epoca de las tres arquitecturas (individual positiva)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for arq in ARQUITECTURAS:
        h_ruta = modelos_dir / f"{arq}_individual_pos" / "historial.csv"
        if not h_ruta.exists():
            continue
        h = pd.read_csv(h_ruta)
        c = COLOR_ARQ[arq]
        mejor = h.loc[h.dice_val.idxmax()]
        axes[0].plot(h.epoca, h.dice_val, color=c, lw=2, label=NOMBRE_ARQ[arq])
        axes[0].plot(mejor.epoca, mejor.dice_val, marker="o", ms=8, color=c, mec="white", mew=2, zorder=3)
        axes[1].plot(h.epoca, h.perdida_train, color=c, lw=2, ls="--")
        axes[1].plot(h.epoca, h.perdida_val, color=c, lw=2, label=NOMBRE_ARQ[arq])
    axes[0].set_ylim(0.75, 0.96)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].set_ylabel(T["dice_val"])
    axes[1].set_ylabel(T["perdida"])
    axes[1].set_ylim(0, 0.6)
    for ax in axes:
        ax.set_xlabel(T["epoca"])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 2)))
    manejadores = [plt.Line2D([], [], color=COLOR_ARQ[a], lw=2) for a in ARQUITECTURAS]
    manejadores += [plt.Line2D([], [], color=TINTA_SEC, lw=2), plt.Line2D([], [], color=TINTA_SEC, lw=2, ls="--"),
                    plt.Line2D([], [], color=TINTA_SEC, marker="o", ms=7, ls="", mec="white", mew=2)]
    etiquetas = [NOMBRE_ARQ[a] for a in ARQUITECTURAS] + [T["validacion"], T["entrenamiento"], T["seleccionado"]]
    fig.legend(manejadores, etiquetas, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.07), fontsize=8,
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    guardar(fig, ruta)


def _caja(ax, datos, x, color, alpha=0.35):
    ax.boxplot(datos, positions=[x], widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=color, edgecolor=color, alpha=alpha, lw=1),
               medianprops=dict(color=color, lw=2), whiskerprops=dict(color=color, lw=1),
               capprops=dict(color=color, lw=1))
    ax.plot(x, np.mean(datos), marker="D", ms=4, color=TINTA, zorder=3)


def figura_arquitecturas(df: pd.DataFrame, desc: pd.DataFrame, ruta: Path) -> None:
    """Dice por paciente y fallos de las tres redes y de SAM en individual positiva."""
    metodos = [m for m in ARQUITECTURAS + ["sam_caja", "sam_punto"]
               if ((df.metodo == m) & (df.configuracion == "individual") & (df.polaridad == "pos")).any()]
    color = {**COLOR_ARQ, "sam_caja": GRIS_SAM, "sam_punto": GRIS_SAM}
    sub = df[(df.configuracion == "individual") & (df.polaridad == "pos")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for i, m in enumerate(metodos):
        datos = sub[sub.metodo == m].groupby("paciente").dice.mean().values
        _caja(axes[0], datos, i, color[m], alpha=0.2 if m.startswith("sam_") else 0.35)
        f = desc[(desc.metodo == m) & (desc.configuracion == "individual") & (desc.polaridad == "pos")].iloc[0]
        v, lo, hi = 100 * f.tasa_fallo, 100 * f.tasa_fallo_ic_inf, 100 * f.tasa_fallo_ic_sup
        axes[1].bar(i, v, width=0.6, color=color[m], alpha=0.55 if m.startswith("sam_") else 1,
                    edgecolor="white", linewidth=1)
        axes[1].errorbar(i, v, yerr=[[v - lo], [hi - v]], color=TINTA_SEC, lw=1, capsize=2)
        axes[1].annotate(coma(v, 1), (i, hi), xytext=(0, 2), textcoords="offset points", ha="center",
                         va="bottom", fontsize=7, color=TINTA_SEC)
    for ax in axes:
        ax.set_xticks(range(len(metodos)), [NOMBRE_ARQ[m] for m in metodos], rotation=25, ha="right")
        ax.axvline(len(ARQUITECTURAS) - 0.5, color=TINTA_SEC, lw=0.6, ls=":")
    axes[0].set_ylabel(T["dice_paciente"])
    axes[0].set_ylim(0.70, 1.0)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 2)))
    axes[1].set_ylabel(T["fallos"].format(u=coma(UMBRAL_FALLO, 1)))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.1)
    fig.tight_layout()
    guardar(fig, ruta)


def figura_configuraciones(df: pd.DataFrame, desc: pd.DataFrame, ruta: Path) -> None:
    """U-Net en las seis configuraciones: Dice por paciente y fallos, con la referencia de SAM caja."""
    sub = df[df.metodo == "unet"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for i, cfg in enumerate(CONFIGS):
        for j, pol in enumerate(POLARIDADES):
            x = i + (j - 0.5) * 0.36
            datos = sub[(sub.configuracion == cfg) & (sub.polaridad == pol)].groupby("paciente").dice.mean().values
            axes[0].boxplot(datos, positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                            boxprops=dict(facecolor=COLOR_POL[pol], edgecolor=COLOR_POL[pol], alpha=0.35, lw=1),
                            medianprops=dict(color=COLOR_POL[pol], lw=2),
                            whiskerprops=dict(color=COLOR_POL[pol], lw=1), capprops=dict(color=COLOR_POL[pol], lw=1))
            axes[0].plot(x, datos.mean(), marker="D", ms=4, color=TINTA, zorder=3)
            f = desc[(desc.metodo == "unet") & (desc.configuracion == cfg) & (desc.polaridad == pol)].iloc[0]
            v, lo, hi = 100 * f.tasa_fallo, 100 * f.tasa_fallo_ic_inf, 100 * f.tasa_fallo_ic_sup
            axes[1].bar(x, v, width=0.32, color=COLOR_POL[pol], edgecolor="white", linewidth=1)
            axes[1].errorbar(x, v, yerr=[[v - lo], [hi - v]], color=TINTA_SEC, lw=1, capsize=2)
            axes[1].annotate(coma(v, 1), (x, hi), xytext=(0, 2), textcoords="offset points", ha="center",
                             va="bottom", fontsize=7, color=TINTA_SEC)
    for ax in axes:
        ax.set_xticks(range(len(CONFIGS)), [NOMBRE_CONFIG[c] for c in CONFIGS])
    axes[0].set_ylabel(T["dice_paciente"])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 2)))
    axes[1].set_ylabel(T["fallos"].format(u=coma(UMBRAL_FALLO, 1)))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.12)
    manejadores = [plt.Rectangle((0, 0), 1, 1, fc=COLOR_POL[p], alpha=0.5, ec=COLOR_POL[p]) for p in POLARIDADES]
    manejadores.append(plt.Line2D([], [], marker="D", ls="", color=TINTA, ms=4))
    fig.legend(manejadores, [NOMBRE_POL[p] for p in POLARIDADES] + [T["media"]], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    guardar(fig, ruta)


def main() -> None:
    args = parse_args()
    salida = args.output_dir or args.evaluacion_dir / "analisis"
    salida.mkdir(parents=True, exist_ok=True)
    args.figuras.mkdir(parents=True, exist_ok=True)
    estilo()
    df, ident = cargar(args)
    desc = descriptivos(df, ident)
    prue = pruebas(df)
    desc.to_csv(salida / "descriptivos_cnn_test.csv", index=False)
    prue.to_csv(salida / "pruebas_cnn_test.csv", index=False)
    figura_curvas(args.modelos_dir, args.figuras / "cnn_curvas")
    figura_arquitecturas(df, desc, args.figuras / "cnn_arquitecturas")
    redes_unet = df[df.metodo == "unet"].groupby(["configuracion", "polaridad"]).ngroups
    if redes_unet == len(CONFIGS) * len(POLARIDADES):
        figura_configuraciones(df, desc, args.figuras / "cnn_configuraciones")
    print(f"{df[~df.metodo.str.startswith('sam_')].groupby(['metodo', 'configuracion', 'polaridad']).ngroups} redes; "
          f"tablas en {salida}, figuras en {args.figuras}")


if __name__ == "__main__":
    main()
