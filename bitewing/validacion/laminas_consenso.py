"""Laminas para la revision conjunta de las discrepancias de numeracion (validacion independiente del ground truth).

Una lamina por radiografia con alguna pieza en discrepancia: radiografia grande con la pieza discutida en amarillo
(con una letra), las demas piezas en verde con su numero de referencia, las piezas omitidas marcadas por cada
evaluador (cruces), la serie completa en miniatura y una tabla con las tres lecturas (referencia, E1, E2).
Escribe en validacion_gt/consenso: laminas/*.png, laminas_consenso.pdf, consenso.csv (para completar) e
INSTRUCCIONES_consenso.md.

    python -m bitewing.validacion.laminas_consenso
"""
from __future__ import annotations

import argparse
import string
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

DATOS = Path(os.environ.get("BITEWING_DATOS", "datos/procesadas")) / "validacion_gt"
AMARILLO, VERDE = (255, 220, 0), (60, 200, 90)
CRUZ = {"E1": (255, 140, 0), "E2": (0, 200, 255)}


def contorno(mascara: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours((mascara > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return list(cs)


def centro(mascara: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mascara)
    return int(xs.mean()), int(ys.mean())


def texto(img: np.ndarray, t: str, xy: tuple[int, int], color, escala: float = 0.6, grosor: int = 2) -> None:
    (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    x, y = xy[0] - w // 2, xy[1] + h // 2
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar(paquete: Path, radiografia: str, piezas: pd.DataFrame, letras: dict[str, str],
            omitidas: pd.DataFrame, escala: int = 2) -> np.ndarray:
    gris = cv2.imread(str(paquete / "imagenes" / f"{radiografia}.png"), cv2.IMREAD_GRAYSCALE)
    img = cv2.cvtColor(cv2.resize(gris, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    for _, p in piezas.iterrows():
        m = cv2.imread(str(paquete / "mascaras" / radiografia / f"{p.id}.png"), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, None, fx=escala, fy=escala, interpolation=cv2.INTER_NEAREST)
        discutida = p.id in letras
        cv2.drawContours(img, contorno(m), -1, AMARILLO if discutida else VERDE, 3 if discutida else 2)
        cx, cy = centro(m)
        if discutida:
            texto(img, letras[p.id], (cx, cy), AMARILLO, 1.4, 3)
        else:
            texto(img, str(p.fdi), (cx, cy), VERDE, 1.0, 2)
    for _, o in omitidas.iterrows():
        x, y, c = int(o.x * escala), int(o.y * escala), CRUZ[o.evaluador]
        cv2.drawMarker(img, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 30, 7)
        cv2.drawMarker(img, (x, y), c, cv2.MARKER_CROSS, 30, 3)
        dy = -32 if o.evaluador == "E1" else 32
        texto(img, f"{o.evaluador}: {o.fdi_evaluador}", (min(max(x, 70), img.shape[1] - 70), y + dy), c, 0.8, 2)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--validacion-dir", type=Path, default=DATOS)
    args = p.parse_args()
    v = args.validacion_dir
    paquete, salida = v / "paquete", v / "consenso"
    (salida / "laminas").mkdir(parents=True, exist_ok=True)

    clave = pd.read_csv(v / "clave.csv", dtype={"paciente": str, "fdi": str})
    disc = pd.read_csv(v / "analisis" / "discrepancias.csv", dtype=str)
    omit = pd.read_csv(v / "analisis" / "omitidas.csv", dtype={"paciente": str, "fdi_evaluador": str})
    resp = {ev: pd.read_csv(v / "respuestas" / f"{ev}.csv", dtype={"paciente": str, "fdi_evaluador": str})
            for ev in ("E1", "E2")}
    marca_x = {ev: set(zip(r.radiografia[r.contorno_incorrecto == 1], r.id[r.contorno_incorrecto == 1]))
               for ev, r in resp.items()}

    filas = []
    radiografias = list(dict.fromkeys(disc.radiografia))
    with PdfPages(salida / "laminas_consenso.pdf") as pdf:
        for n, rad in enumerate(radiografias, 1):
            d = disc[disc.radiografia == rad].sort_values("id")
            letras = {pid: string.ascii_uppercase[i] for i, pid in enumerate(d.id)}
            pac = rad.split("_")[0]
            fig = plt.figure(figsize=(11.7, 8.3))
            gs = fig.add_gridspec(4, 2, width_ratios=[3, 1], height_ratios=[1, 1, 1, 1], wspace=0.05, hspace=0.12,
                                  left=0.02, right=0.98, top=0.93, bottom=0.05)
            ax = fig.add_subplot(gs[:3, 0])
            ax.imshow(dibujar(paquete, rad, clave[clave.radiografia == rad], letras, omit[omit.radiografia == rad]))
            ax.set_axis_off()
            fig.suptitle(f"Lámina {n} de {len(radiografias)} · paciente {pac} · radiografía {rad.split('_')[1]} de 4",
                         fontsize=14, fontweight="bold")
            for k in range(1, 5):
                r_k = f"{pac}_{k}"
                axm = fig.add_subplot(gs[k - 1, 1])
                gris = cv2.imread(str(paquete / "imagenes" / f"{r_k}.png"), cv2.IMREAD_GRAYSCALE)
                mini = dibujar(paquete, r_k, clave[clave.radiografia == r_k], {}, omit.iloc[0:0], escala=1)
                axm.imshow(mini if gris is not None else np.zeros((10, 10)))
                axm.set_title(f"Radiografía {k}" + ("  ◄ esta lámina" if r_k == rad else ""), fontsize=9,
                              fontweight="bold" if r_k == rad else "normal")
                axm.set_axis_off()
            axt = fig.add_subplot(gs[3, 0])
            axt.set_axis_off()
            tabla = []
            for _, f in d.iterrows():
                lec = {"Referencia": f.fdi_gt, "E1": f.E1, "E2": f.E2}
                for ev in ("E1", "E2"):
                    if lec[ev] == "NI":
                        lec[ev] = "no identificable"
                    if (rad, f.id) in marca_x[ev]:
                        lec[ev] += " (contorno incorrecto)"
                tabla.append([letras[f.id], lec["Referencia"], lec["E1"], lec["E2"], ""])
                filas.append({"lamina": n, "paciente": pac, "radiografia": rad, "id": f.id, "letra": letras[f.id],
                              "fdi_gt": f.fdi_gt, "E1": f.E1, "E2": f.E2, "consenso": "", "comentario": ""})
            t = axt.table(cellText=tabla, colLabels=["Pieza", "Referencia", "Evaluador 1", "Evaluador 2", "Consenso"],
                          loc="upper center", cellLoc="center", colWidths=[0.1, 0.2, 0.25, 0.25, 0.2])
            t.auto_set_font_size(False)
            t.set_fontsize(11)
            t.scale(1, 1.6)
            fig.text(0.02, 0.012,
                     "Amarillo: pieza en discusión (letra). Verde: número de referencia, sin discrepancia. "
                     "Cruces: pieza sin contorno marcada por E1 (naranja) o E2 (celeste).",
                     fontsize=9, va="bottom")
            fig.savefig(salida / "laminas" / f"{n:02d}_{rad}.png", dpi=110)
            pdf.savefig(fig)
            plt.close(fig)

    csv = salida / "consenso.csv"
    if csv.exists():
        print(f"{csv} ya existe: no se sobrescribe")
    else:
        pd.DataFrame(filas).to_csv(csv, index=False, encoding="utf-8")
    (salida / "INSTRUCCIONES_consenso.md").write_text(f"""# Revisión conjunta de discrepancias

Hay {len(filas)} piezas en {len(radiografias)} láminas (`laminas_consenso.pdf`, o las imágenes de `laminas/`).
En cada pieza, al menos una de las tres lecturas (referencia, evaluador 1 y evaluador 2) difiere de las otras.

1. Revisen juntos cada lámina. La serie completa está a la derecha para ver el contexto de las cuatro radiografías.
2. Acuerden el número FDI correcto de cada pieza en amarilla (letra A, B, ...). Puede coincidir con cualquiera
   de las tres lecturas o ser otro. Si no se puede identificar, escriban `NI`.
3. Anoten el número acordado en la columna `consenso` de `consenso.csv` (fila con la misma lámina y letra) y, si
   quieren, el motivo en `comentario`.

Los números en verde no están en discusión.
""", encoding="utf-8")
    print(f"{len(filas)} piezas en {len(radiografias)} laminas -> {salida}")


if __name__ == "__main__":
    main()
