"""
Analisis estadistico de la evaluacion zero-shot de SAM (resultados de evaluar_sam.py).

Unidad de inferencia: el PACIENTE (Dice medio de sus dientes en cada condicion),
porque los dientes de un mismo paciente no son independientes. Los descriptivos
se informan por diente y por paciente.

  - Configuracion (individual / 1x4 / 2x2) dentro de cada prompt x polaridad:
    Friedman + W de Kendall; post-hoc Wilcoxon pareado con Holm.
  - Polaridad (pos vs neg) y prompt (caja vs punto): Wilcoxon pareado con Holm.
    Tamano de efecto: correlacion rango-biserial pareada (r_rb).
  - Tasa de fallos: % de dientes con Dice < UMBRAL_FALLO, IC 95 % por bootstrap de pacientes.

Todo se repite para el split de test (conjunto de la comparacion con la CNN).

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.evaluacion_sam.analizar_sam ^
        --resultados datos\\procesadas\\evaluacion_sam\\resultados_sam_vit_b.csv ^
        --output-dir datos\\procesadas\\evaluacion_sam\\analisis ^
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
from matplotlib.ticker import FuncFormatter
from scipy import stats

CONFIGS = ["individual", "1x4", "2x2"]
POLARIDADES = ["pos", "neg"]
PROMPTS = ["caja", "punto"]
UMBRAL_FALLO = 0.5
N_BOOTSTRAP = 2000
SEMILLA = 42

# Paleta categorica validada (dataviz, slots 1-2) y tinta de texto
COLOR_POL = {"pos": "#2a78d6", "neg": "#eb6834"}
NOMBRE_POL = {"pos": "Positiva", "neg": "Negativa"}
NOMBRE_PROMPT = {"caja": "Prompt caja", "punto": "Prompt punto"}
NOMBRE_CONFIG = {"individual": "Individual", "1x4": "Lienzo 1×4", "2x2": "Lienzo 2×2"}
TINTA, TINTA_SEC, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"

# Textos de las figuras. usar_idioma("en") los cambia en el lugar (tambien para analizar_cnn,
# que importa estos mismos diccionarios) y pasa a punto decimal.
IDIOMA = "es"
T = {"dice_paciente": "Dice medio por paciente", "fallos": "Dientes con Dice < {u} (%)", "media": "Media",
     "dice_val": "Dice de validación", "perdida": "Pérdida (CE + Dice)", "epoca": "Época",
     "validacion": "Validación", "entrenamiento": "Entrenamiento", "seleccionado": "Modelo seleccionado"}
_EN = {
    "T": {"dice_paciente": "Mean Dice per patient", "fallos": "Teeth with Dice < {u} (%)", "media": "Mean",
          "dice_val": "Validation Dice", "perdida": "Loss (CE + Dice)", "epoca": "Epoch",
          "validacion": "Validation", "entrenamiento": "Training", "seleccionado": "Selected model"},
    "NOMBRE_POL": {"pos": "Positive", "neg": "Negative"},
    "NOMBRE_PROMPT": {"caja": "Box prompt", "punto": "Point prompt"},
    "NOMBRE_CONFIG": {"individual": "Individual", "1x4": "1×4 canvas", "2x2": "2×2 canvas"},
}


def usar_idioma(idioma: str) -> None:
    global IDIOMA
    IDIOMA = idioma
    if idioma == "en":
        T.update(_EN["T"])
        NOMBRE_POL.update(_EN["NOMBRE_POL"])
        NOMBRE_PROMPT.update(_EN["NOMBRE_PROMPT"])
        NOMBRE_CONFIG.update(_EN["NOMBRE_CONFIG"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analisis estadistico de la evaluacion zero-shot de SAM.")
    parser.add_argument("--resultados", type=Path, required=True, help="resultados_sam_<modelo>.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="Carpeta de tablas CSV.")
    parser.add_argument("--figuras", type=Path, required=True, help="Carpeta de figuras (PDF + PNG).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Estadistica
# ---------------------------------------------------------------------------

def holm(p: pd.Series) -> pd.Series:
    """Correccion de Holm-Bonferroni."""
    orden = np.argsort(p.values)
    m = len(p)
    ajustado = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, (m - rango) * p.values[i])
        ajustado[i] = min(acumulado, 1.0)
    return pd.Series(ajustado, index=p.index)


def wilcoxon_pareado(x: np.ndarray, y: np.ndarray) -> dict:
    """Wilcoxon de rangos con signo (x - y) y correlacion rango-biserial pareada."""
    d = x - y
    d = d[d != 0]
    rangos = stats.rankdata(np.abs(d))
    w_pos, w_neg = rangos[d > 0].sum(), rangos[d < 0].sum()
    res = stats.wilcoxon(x, y, zero_method="wilcox")
    return {"estadistico": float(res.statistic), "p": float(res.pvalue),
            "r_rb": float((w_pos - w_neg) / (w_pos + w_neg)) if len(d) else 0.0,
            "mediana_dif": float(np.median(x - y))}


def por_paciente(df: pd.DataFrame) -> pd.DataFrame:
    """Dice medio y tasa de fallos por paciente y condicion (filas = paciente)."""
    g = df.groupby(["paciente", "configuracion", "polaridad", "prompt"])
    return pd.DataFrame({"dice": g.dice.mean(), "fallo": g.dice.apply(lambda s: (s < UMBRAL_FALLO).mean())})


def descriptivos(df: pd.DataFrame, pac: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    filas = []
    pacientes = df.paciente.unique()
    for (cfg, pol, pr), sub in df.groupby(["configuracion", "polaridad", "prompt"]):
        p = pac.xs((cfg, pol, pr), level=["configuracion", "polaridad", "prompt"])
        # IC 95 % de la tasa de fallos por bootstrap de pacientes (respeta la agrupacion de dientes)
        fallos = sub.assign(f=sub.dice < UMBRAL_FALLO).groupby("paciente").f.agg(["sum", "count"]).reindex(pacientes)
        idx = rng.integers(0, len(pacientes), size=(N_BOOTSTRAP, len(pacientes)))
        boot = fallos["sum"].values[idx].sum(1) / fallos["count"].values[idx].sum(1)
        filas.append({
            "configuracion": cfg, "polaridad": pol, "prompt": pr, "n_dientes": len(sub), "n_pacientes": len(p),
            "dice_media": sub.dice.mean(), "dice_de": sub.dice.std(), "dice_mediana": sub.dice.median(),
            "dice_p25": sub.dice.quantile(.25), "dice_p75": sub.dice.quantile(.75),
            "iou_media": sub.iou.mean(), "iou_mediana": sub.iou.median(),
            "dice_paciente_media": p.dice.mean(), "dice_paciente_mediana": p.dice.median(),
            "tasa_fallo": (sub.dice < UMBRAL_FALLO).mean(),
            "tasa_fallo_ic_inf": np.quantile(boot, .025), "tasa_fallo_ic_sup": np.quantile(boot, .975),
        })
    return pd.DataFrame(filas)


def pruebas(pac: pd.DataFrame) -> pd.DataFrame:
    filas = []
    ancho = pac.dice.unstack(["configuracion", "polaridad", "prompt"])

    # 1) Configuracion dentro de prompt x polaridad: Friedman + post-hoc
    for pr in PROMPTS:
        for pol in POLARIDADES:
            cols = [ancho[(c, pol, pr)].values for c in CONFIGS]
            chi2, p = stats.friedmanchisquare(*cols)
            n = len(cols[0])
            filas.append({"familia": "configuracion (Friedman)", "estrato": f"{pr} / {pol}",
                          "comparacion": "individual vs 1x4 vs 2x2", "n": n, "estadistico": chi2, "p": p,
                          "efecto": chi2 / (n * (len(CONFIGS) - 1)), "medida_efecto": "W de Kendall"})
            post = []
            for a, b in combinations(CONFIGS, 2):
                w = wilcoxon_pareado(ancho[(a, pol, pr)].values, ancho[(b, pol, pr)].values)
                post.append({"familia": "configuracion (post-hoc)", "estrato": f"{pr} / {pol}",
                             "comparacion": f"{a} - {b}", "n": n, "estadistico": w["estadistico"], "p": w["p"],
                             "efecto": w["r_rb"], "medida_efecto": "r rango-biserial",
                             "mediana_dif": w["mediana_dif"]})
            post = pd.DataFrame(post)
            post["p_holm"] = holm(post.p)
            filas.extend(post.to_dict("records"))

    # 2) Polaridad y 3) prompt: Wilcoxon pareado, Holm dentro de cada familia
    for familia, factor, a, b, otros in (
            ("polaridad", "polaridad", "pos", "neg", [(c, pr) for c in CONFIGS for pr in PROMPTS]),
            ("prompt", "prompt", "caja", "punto", [(c, pol) for c in CONFIGS for pol in POLARIDADES])):
        fam = []
        for o1, o2 in otros:
            if factor == "polaridad":
                xa, xb, estrato = ancho[(o1, a, o2)], ancho[(o1, b, o2)], f"{o1} / {o2}"
            else:
                xa, xb, estrato = ancho[(o1, o2, a)], ancho[(o1, o2, b)], f"{o1} / {o2}"
            w = wilcoxon_pareado(xa.values, xb.values)
            fam.append({"familia": familia, "estrato": estrato, "comparacion": f"{a} - {b}", "n": len(xa),
                        "estadistico": w["estadistico"], "p": w["p"], "efecto": w["r_rb"],
                        "medida_efecto": "r rango-biserial", "mediana_dif": w["mediana_dif"]})
        fam = pd.DataFrame(fam)
        fam["p_holm"] = holm(fam.p)
        filas.extend(fam.to_dict("records"))

    # 4) Tasa de fallos por paciente entre configuraciones (Friedman)
    fallo = pac.fallo.unstack(["configuracion", "polaridad", "prompt"])
    for pr in PROMPTS:
        for pol in POLARIDADES:
            cols = [fallo[(c, pol, pr)].values for c in CONFIGS]
            chi2, p = stats.friedmanchisquare(*cols)
            n = len(cols[0])
            filas.append({"familia": "fallos (Friedman)", "estrato": f"{pr} / {pol}",
                          "comparacion": "individual vs 1x4 vs 2x2", "n": n, "estadistico": chi2, "p": p,
                          "efecto": chi2 / (n * (len(CONFIGS) - 1)), "medida_efecto": "W de Kendall"})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def estilo() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TINTA_SEC, "axes.labelcolor": TINTA,
        "xtick.color": TINTA_SEC, "ytick.color": TINTA_SEC, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": REJILLA, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    })


def coma(valor: float, decimales: int) -> str:
    texto = f"{valor:.{decimales}f}"
    return texto if IDIOMA == "en" else texto.replace(".", ",")


def guardar(fig: plt.Figure, ruta: Path) -> None:
    fig.savefig(ruta.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(ruta.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_dice(pac: pd.DataFrame, ruta: Path) -> None:
    """Distribucion del Dice medio por paciente: paneles por prompt, cajas por configuracion y polaridad."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, pr in zip(axes, PROMPTS):
        for i, cfg in enumerate(CONFIGS):
            for j, pol in enumerate(POLARIDADES):
                datos = pac.xs((cfg, pol, pr), level=["configuracion", "polaridad", "prompt"]).dice.values
                x = i + (j - 0.5) * 0.36
                ax.boxplot(datos, positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=COLOR_POL[pol], edgecolor=COLOR_POL[pol], alpha=0.35, lw=1),
                           medianprops=dict(color=COLOR_POL[pol], lw=2), whiskerprops=dict(color=COLOR_POL[pol], lw=1),
                           capprops=dict(color=COLOR_POL[pol], lw=1))
                ax.plot(x, datos.mean(), marker="D", ms=4, color=TINTA, zorder=3)
        ax.set_xticks(range(len(CONFIGS)), [NOMBRE_CONFIG[c] for c in CONFIGS])
        ax.set_title(NOMBRE_PROMPT[pr], color=TINTA, fontsize=9.5)
        ax.set_ylabel(T["dice_paciente"] if pr == "caja" else "")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 2)))
    manejadores = [plt.Rectangle((0, 0), 1, 1, fc=COLOR_POL[p], alpha=0.5, ec=COLOR_POL[p]) for p in POLARIDADES]
    manejadores.append(plt.Line2D([], [], marker="D", ls="", color=TINTA, ms=4))
    fig.legend(manejadores, [NOMBRE_POL[p] for p in POLARIDADES] + [T["media"]], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    guardar(fig, ruta)


def figura_fallos(desc: pd.DataFrame, ruta: Path) -> None:
    """Tasa de fallos (Dice < umbral) por condicion con IC 95 % bootstrap; paneles por prompt."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, pr in zip(axes, PROMPTS):
        tope = 0
        for i, cfg in enumerate(CONFIGS):
            for j, pol in enumerate(POLARIDADES):
                f = desc[(desc.configuracion == cfg) & (desc.polaridad == pol) & (desc.prompt == pr)].iloc[0]
                x = i + (j - 0.5) * 0.36
                v, lo, hi = 100 * f.tasa_fallo, 100 * f.tasa_fallo_ic_inf, 100 * f.tasa_fallo_ic_sup
                ax.bar(x, v, width=0.32, color=COLOR_POL[pol], edgecolor="white", linewidth=1)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=TINTA_SEC, lw=1, capsize=2)
                ax.annotate(coma(v, 2 if v < 1 else 1), (x, hi), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, color=TINTA_SEC)
                tope = max(tope, hi)
        ax.set_ylim(0, tope * 1.18 + 0.2)
        ax.set_xticks(range(len(CONFIGS)), [NOMBRE_CONFIG[c] for c in CONFIGS])
        ax.set_title(NOMBRE_PROMPT[pr], color=TINTA, fontsize=9.5)
        ax.set_ylabel(T["fallos"].format(u=coma(UMBRAL_FALLO, 1)) if pr == "caja" else "")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 1) if v < 1 else coma(v, 0)))
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=COLOR_POL[p]) for p in POLARIDADES],
               [NOMBRE_POL[p] for p in POLARIDADES], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    guardar(fig, ruta)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figuras.mkdir(parents=True, exist_ok=True)
    estilo()
    df = pd.read_csv(args.resultados, dtype={"paciente": str})
    modelo = str(df.modelo.iloc[0]).removeprefix("sam_") if "modelo" in df else "sam"

    for nombre, sub in (("todos", df), ("test", df[df.split == "test"])):
        rng = np.random.default_rng(SEMILLA)
        pac = por_paciente(sub)
        desc = descriptivos(sub, pac, rng)
        prue = pruebas(pac)
        desc.to_csv(args.output_dir / f"descriptivos_{nombre}.csv", index=False)
        prue.to_csv(args.output_dir / f"pruebas_{nombre}.csv", index=False)
        n_pac, n_die = sub.paciente.nunique(), len(sub) // (len(CONFIGS) * len(POLARIDADES) * len(PROMPTS))
        sufijo = f"{n_pac} pacientes, {n_die} dientes"
        figura_dice(pac, args.figuras / f"sam_{modelo}_dice_{nombre}")
        figura_fallos(desc, args.figuras / f"sam_{modelo}_fallos_{nombre}")
        print(f"[{nombre}] {sufijo}: tablas en {args.output_dir}, figuras en {args.figuras}")


if __name__ == "__main__":
    main()
