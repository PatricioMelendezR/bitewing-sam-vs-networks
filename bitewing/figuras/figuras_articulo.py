"""
Figuras del articulo (en ingles, punto decimal), en la carpeta --salida-dir:

  fig2_ejemplo_dataset   radiografia original anonimizada, preprocesada (positivo y negativo),
                         ground truth con codigos FDI, mapa de etiquetas y lienzo 2x2 negativo
  fig3_distribucion_fdi  piezas anotadas por codigo FDI, en disposicion de odontograma
  fig4_sam_dice          SAM ViT-B sin entrenamiento: Dice por paciente (724 pacientes)
  fig5_arquitecturas     redes y SAM en individual positiva (test)
  fig6_configuraciones   U-Net segun organizacion y polaridad (test)
  fig_curvas_entrenamiento  curvas de aprendizaje de las tres arquitecturas

Las figuras de resultados reutilizan las funciones de analizar_sam.py y analizar_cnn.py.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.figuras.figuras_articulo --data-dir datos\\procesadas ^
        --originales-dir datos\\originales --salida-dir figuras --figura todas
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bitewing.redes.cnn import ruta_mapa
from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.comun.fdi import CLASE_IGNORAR, FDI_A_CLASE
from bitewing.comun.layouts import CONFIGURACIONES, INDICES_RADIOGRAFIA



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Figuras del articulo.")
    p.add_argument("--figura", choices=["ejemplo", "fdi", "resultados", "cualitativa", "todas"], default="todas")
    p.add_argument("--paciente", default="004", help="Paciente de la figura de ejemplo.")
    p.add_argument("--radiografia", type=int, default=2, help="Radiografia de la figura de ejemplo.")
    p.add_argument("--data-dir", type=Path, required=True, help="Carpeta de datos procesados.")
    p.add_argument("--originales-dir", type=Path, default=None,
                   help="Radiografias de entrada del preprocesamiento (solo para la figura de ejemplo).")
    p.add_argument("--salida-dir", type=Path, default=Path("figuras"))
    return p.parse_args()


def colores(n: int) -> list[tuple[float, float, float]]:
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10)[:3] for i in range(n)]


def superponer(img: np.ndarray, mascaras: list[np.ndarray], alpha: float = 0.35) -> np.ndarray:
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32) / 255
    for m, c in zip(mascaras, colores(len(mascaras))):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(c)
        contorno = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        rgb[contorno] = c
    return np.clip(rgb, 0, 1)


def guardar(fig: plt.Figure, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(ruta.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def figura_ejemplo(datos: Path, originales: Path, pid: str, k: int, ruta: Path) -> None:
    ind = CONFIGURACIONES["individual"]
    original = cv2.imread(str(originales / pid / f"{k}.jpg"), cv2.IMREAD_GRAYSCALE)
    # solo para la figura: bandas negras simetricas hasta un cuadrado, como en los demas paneles
    h, w = original.shape
    lado = max(h, w)
    arriba, izquierda = (lado - h) // 2, (lado - w) // 2
    original = cv2.copyMakeBorder(original, arriba, lado - h - arriba, izquierda, lado - w - izquierda,
                                  cv2.BORDER_CONSTANT, value=0)
    pos = cv2.imread(str(ind.ruta_imagen(datos, pid, "pos", k)), cv2.IMREAD_GRAYSCALE)
    neg = cv2.imread(str(ind.ruta_imagen(datos, pid, "neg", k)), cv2.IMREAD_GRAYSCALE)
    store = PatientAnnotationStore(datos / "segmentacion_sam_vith", pid)
    dientes = sorted(store.teeth_for_image(f"{pid}_{k}.jpg"), key=lambda t: t["bbox"][0])
    mascaras = [store.load_mask(t) for t in dientes]
    mapa = cv2.imread(str(ruta_mapa(datos / "ground_truth", ind, pid, k)), cv2.IMREAD_UNCHANGED)

    # lienzo 2x2 negativo con el ground truth de las cuatro radiografias trasladado
    l22 = CONFIGURACIONES["2x2"]
    lienzo = cv2.imread(str(l22.ruta_imagen(datos, pid, "neg")), cv2.IMREAD_GRAYSCALE)
    masc_lienzo = []
    for j in INDICES_RADIOGRAFIA:
        for t in store.teeth_for_image(f"{pid}_{j}.jpg"):
            m = np.zeros(lienzo.shape, bool)
            m[l22.region(j)] = store.load_mask(t)
            masc_lienzo.append(m)

    # mapa de etiquetas: fondo negro, cada clase un color, 255 en blanco
    # mismo color por pieza que en el panel (d)
    mapa_rgb = np.zeros((*mapa.shape, 3))
    for t, col in zip(dientes, colores(len(dientes))):
        mapa_rgb[mapa == FDI_A_CLASE[t["fdi"]]] = col
    mapa_rgb[mapa == CLASE_IGNORAR] = 1.0

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw=dict(wspace=0.04, hspace=0.18))
    paneles = [(original, "gray", "(a) Original (anonymized)"), (pos, "gray", "(b) Preprocessed"),
               (neg, "gray", "(c) Negative polarity"),
               (superponer(pos, mascaras), None, "(d) Ground truth (FDI)"), (mapa_rgb, None, "(e) Label map"),
               (superponer(lienzo, masc_lienzo, 0.3), None, "(f) 2×2 canvas, negative")]
    for ax, (im, cmap, titulo) in zip(axes.flat, paneles):
        ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(titulo, fontsize=8.5, loc="left")
        ax.axis("off")
    for t, m, c in zip(dientes, mascaras, colores(len(dientes))):
        ys, xs = np.nonzero(m)
        axes[1, 0].text(xs.mean(), ys.mean(), t["fdi"], color="white", fontsize=7, ha="center", va="center",
                        fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=c, ec="none", alpha=0.9))
    guardar(fig, ruta)
    print(f"{len(dientes)} piezas en {pid}_{k}: {[t['fdi'] for t in dientes]} -> {ruta}")


def figura_fdi(datos: Path, ruta: Path) -> None:
    """Piezas anotadas por codigo FDI en disposicion de odontograma (vista del observador):
    cuadrantes 1 y 4 a la izquierda (8 -> 1 hacia la linea media), 2 y 3 a la derecha."""
    import pandas as pd
    from bitewing.evaluacion_sam.analizar_sam import TINTA, TINTA_SEC, estilo
    estilo()
    r = pd.read_csv(datos / "ground_truth" / "resumen_gt.csv", dtype={"fdi": str})
    conteo = r.fdi.fillna("").str.split().explode().value_counts()
    PERM, TEMP = "#52514e", "#e87ba4"  # tinta neutra y slot 5 de la paleta validada (no usado en otras figuras)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.05, hspace=0.35))
    disposicion = {(0, 0): (1, 5, True), (0, 1): (2, 6, False), (1, 0): (4, 8, True), (1, 1): (3, 7, False)}
    nombres = {1: "Upper right (Q1/Q5)", 2: "Upper left (Q2/Q6)", 4: "Lower right (Q4/Q8)", 3: "Lower left (Q3/Q7)"}
    for (f, c), (qp, qt, invertir) in disposicion.items():
        ax = axes[f, c]
        posiciones = list(range(8, 0, -1)) if invertir else list(range(1, 9))
        for x, p in enumerate(posiciones):
            n_p = int(conteo.get(f"{qp}{p}", 0))
            n_t = int(conteo.get(f"{qt}{p}", 0)) if p <= 5 else 0
            ax.bar(x - 0.2, n_p, width=0.38, color=PERM, edgecolor="white", linewidth=1)
            if p <= 5 and n_t:
                ax.bar(x + 0.2, n_t, width=0.38, color=TEMP, edgecolor="white", linewidth=1)
                ax.annotate(str(n_t), (x + 0.2, n_t), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=6, color=TINTA_SEC)
        ax.set_xticks(range(8), [str(p) for p in posiciones])
        ax.set_title(nombres[qp], fontsize=8.5, color=TINTA, loc="left")
        if c == 0:
            ax.set_ylabel("Annotated teeth")
    fig.supxlabel("Tooth position (1 = central incisor, 8 = third molar)", fontsize=9, y=0.0)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=PERM), plt.Rectangle((0, 0), 1, 1, fc=TEMP)],
               ["Permanent", "Deciduous (labelled count)"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    guardar(fig, ruta)
    print("fig FDI ->", ruta)


def figuras_resultados(datos: Path, salida: Path) -> None:
    """Versiones en ingles de las figuras de SAM y de las redes (mismas funciones que analizar_sam y analizar_cnn)."""
    from types import SimpleNamespace

    import pandas as pd
    from bitewing.redes import analizar_cnn as AC
    from bitewing.evaluacion_sam import analizar_sam as AS
    AS.usar_idioma("en")
    AC.NOMBRE_ARQ.update({"sam_caja": "SAM (box)", "sam_punto": "SAM (point)"})
    AS.estilo()
    sam_csv = datos / "evaluacion_sam" / "resultados_sam_vit_b.csv"
    sam = pd.read_csv(sam_csv, dtype={"paciente": str})
    AS.figura_dice(AS.por_paciente(sam), salida / "fig4_sam_dice")
    df, ident = AC.cargar(SimpleNamespace(evaluacion_dir=datos / "evaluacion_cnn", sam=sam_csv))
    desc = AC.descriptivos(df, ident)
    AC.figura_arquitecturas(df, desc, salida / "fig5_arquitecturas")
    AC.figura_configuraciones(df, desc, salida / "fig6_configuraciones")
    AC.figura_curvas(datos / "cnn", salida / "fig_curvas_entrenamiento")
    print("figuras de resultados ->", salida)


CASOS_CUALITATIVOS = [("649", 2, "(a) Correct"), ("710", 2, "(b) Upper arch shifted"),
                      ("746", 4, "(c) Unannotated tooth"), ("288", 1, "(d) Gap (46) not recognized")]


def _color_fdi(fdi: str) -> tuple[float, float, float]:
    """Mismo color para el mismo codigo FDI en el ground truth y en la prediccion."""
    cmap = plt.get_cmap("tab20")
    return cmap((FDI_A_CLASE[fdi] * 7) % 20)[:3]


def _dibujar(ax, img: np.ndarray, regiones: list[tuple[str, np.ndarray]]) -> None:
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32) / 255
    for f, m in regiones:
        c = np.array(_color_fdi(f))
        rgb[m] = 0.6 * rgb[m] + 0.4 * c
        borde = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        rgb[borde] = c
    ax.imshow(np.clip(rgb, 0, 1))
    for f, m in regiones:
        ys, xs = np.nonzero(m)
        ax.text(xs.mean(), ys.mean(), f, color="white", fontsize=6.5, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc=_color_fdi(f), ec="none", alpha=0.9))
    ax.axis("off")


def figura_cualitativa(datos: Path, ruta: Path, arquitectura: str = "segformer") -> None:
    """Ground truth (fila superior) y prediccion de la red (fila inferior) en cuatro radiografias de test."""
    from bitewing.comun.fdi import CLASE_A_FDI
    ind = CONFIGURACIONES["individual"]
    fig, axes = plt.subplots(2, len(CASOS_CUALITATIVOS), figsize=(7.2, 3.9),
                             gridspec_kw=dict(wspace=0.03, hspace=0.06))
    for j, (pid, k, titulo) in enumerate(CASOS_CUALITATIVOS):
        img = cv2.imread(str(ind.ruta_imagen(datos, pid, "pos", k)), cv2.IMREAD_GRAYSCALE)
        st = PatientAnnotationStore(datos / "segmentacion_sam_vith", pid)
        gt = [(t["fdi"], st.load_mask(t)) for t in st.teeth_for_image(f"{pid}_{k}.jpg")]
        pred = cv2.imread(str(datos / "evaluacion_cnn" / "predicciones" / f"{arquitectura}_individual_pos" / f"{pid}_{k}.png"),
                          cv2.IMREAD_GRAYSCALE)
        regiones = []
        for c in [int(c) for c in np.unique(pred) if c != 0]:
            n, lab, stats, _ = cv2.connectedComponentsWithStats((pred == c).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= 300:
                    regiones.append((CLASE_A_FDI[c], lab == i))
        _dibujar(axes[0, j], img, gt)
        _dibujar(axes[1, j], img, regiones)
        axes[0, j].set_title(titulo, fontsize=8, loc="left")
    axes[0, 0].text(-0.04, 0.5, "Ground truth", transform=axes[0, 0].transAxes, rotation=90, va="center",
                    ha="right", fontsize=8)
    axes[1, 0].text(-0.04, 0.5, {"segformer": "SegFormer", "unet": "U-Net"}.get(arquitectura, arquitectura),
                    transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    guardar(fig, ruta)
    print("fig cualitativa ->", ruta)


def main() -> None:
    args = parse_args()
    if args.figura in ("ejemplo", "todas"):
        if args.originales_dir is None:
            raise SystemExit("La figura de ejemplo necesita --originales-dir.")
        figura_ejemplo(args.data_dir, args.originales_dir, args.paciente, args.radiografia, args.salida_dir / "fig2_ejemplo_dataset")
    if args.figura in ("fdi", "todas"):
        figura_fdi(args.data_dir, args.salida_dir / "fig3_distribucion_fdi")
    if args.figura in ("resultados", "todas"):
        figuras_resultados(args.data_dir, args.salida_dir)
    if args.figura in ("cualitativa", "todas"):
        figura_cualitativa(args.data_dir, args.salida_dir / "fig_cualitativa")


if __name__ == "__main__":
    main()
