"""
Control de calidad de las anotaciones: detecta inconsistencias automaticamente y
genera una imagen de revision por radiografia con alertas.

Chequeos por diente:
  - solapamiento alto con otro diente (>= 15 % de la mascara menor)
  - mascara fragmentada (varias regiones) o con huecos internos (p. ej. restauracion o camara pulpar excluida)
  - score SAM bajo
Chequeos por radiografia:
  - lado: radiografias 1-2 solo cuadrantes derechos (1, 4, 5, 8); 3-4 solo izquierdos (2, 3, 6, 7)
  - arcada: dientes superiores por encima de los inferiores
  - orden mesiodistal: posiciones FDI monotonas de izquierda a derecha en cada arcada
    (detecta numeros intercambiados, p. ej. 46 <-> 47)
Chequeo entre radiografias del mismo lado (1-2, 3-4):
  - un diente anotado en una y ausente en la otra, estando entre dos vecinos visibles

Uso:
    python -m bitewing.anotacion.revisar_anotaciones ^
        --data-dir "datos\\procesadas\\individuales" ^
        --annotations-dir "datos\\procesadas\\segmentacion_sam_vith" ^
        --output-dir "datos\\procesadas\\revision_anotaciones"
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.data_manager import PatientAnnotationStore, parse_individual_name

OVERLAP_ALERTA = 0.15
SCORE_ALERTA = 0.85
HUECOS_ALERTA = 0.02
FRAGMENTO_ALERTA = 0.03  # fraccion del area fuera de la region principal
FRAGMENTO_MIN_PX = 300   # o una region suelta de este tamano (las motas de pocos px son ruido irrelevante)
CUADRANTES_DERECHOS = {"1", "4", "5", "8"}
CUADRANTES_SUPERIORES = {"1", "2", "5", "6"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control de calidad de las anotaciones SAM.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Carpeta 'individuales'.")
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patients", nargs="+", default=None)
    parser.add_argument("--todas", action="store_true", help="Genera imagen de revision tambien sin alertas.")
    return parser.parse_args()


def alertas_de_diente(mask: np.ndarray, tooth: dict) -> list[str]:
    alertas = []
    m = mask.astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        secundarias = np.sort(areas)[:-1]
        if secundarias.max() >= FRAGMENTO_MIN_PX or secundarias.sum() / areas.sum() >= FRAGMENTO_ALERTA:
            alertas.append(f"fragmentada ({int(secundarias.sum())} px fuera de la region principal)")
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    relleno = np.zeros_like(m)
    cv2.drawContours(relleno, contornos, -1, 1, thickness=-1)
    huecos = int(relleno.sum()) - int(m.sum())
    if huecos / max(int(relleno.sum()), 1) >= HUECOS_ALERTA:
        alertas.append(f"huecos {huecos} px")
    if tooth["sam_score"] < SCORE_ALERTA:
        alertas.append(f"score {tooth['sam_score']:.2f}")
    return alertas


def centroide(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def alertas_de_radiografia(indice: int, dientes: list[tuple[dict, np.ndarray]]) -> list[str]:
    alertas = []
    lado_esperado = "derecho" if indice in (1, 2) else "izquierdo"
    for tooth, _ in dientes:
        es_derecho = tooth["fdi"][0] in CUADRANTES_DERECHOS
        if es_derecho != (lado_esperado == "derecho"):
            alertas.append(f"{tooth['fdi']} no corresponde al lado {lado_esperado}")

    centros = {t["fdi"]: centroide(m) for t, m in dientes}
    sup = [f for f in centros if f[0] in CUADRANTES_SUPERIORES]
    inf = [f for f in centros if f[0] not in CUADRANTES_SUPERIORES]
    if sup and inf:
        y_sup = np.mean([centros[f][1] for f in sup])
        for f in inf:
            if centros[f][1] < y_sup:
                alertas.append(f"{f} (inferior) esta por encima de la arcada superior")

    direcciones = {}
    for nombre, arcada in (("superior", sup), ("inferior", inf)):
        if len(arcada) < 3:
            continue
        posiciones = [int(f[1]) for f in sorted(arcada, key=lambda f: centros[f][0])]
        difs = np.sign(np.diff(posiciones))
        if np.all(difs > 0):
            direcciones[nombre] = 1
        elif np.all(difs < 0):
            direcciones[nombre] = -1
        else:
            orden = " ".join(sorted(arcada, key=lambda f: centros[f][0]))
            alertas.append(f"orden mesiodistal no monotono en arcada {nombre} (izq->der: {orden})")
    if len(set(direcciones.values())) > 1:
        alertas.append("arcadas superior e inferior ordenadas en sentidos opuestos")
    return alertas


def _cuadrante_y_posicion(fdi: str) -> tuple[int, int]:
    """Cuadrante permanente equivalente (5->1, 6->2, 7->3, 8->4) y posicion."""
    q = int(fdi[0])
    return (q - 4 if q > 4 else q), int(fdi[1])


def alertas_entre_radiografias(fdi_por_indice: dict[int, list[str]]) -> dict[int, list[str]]:
    """
    Compara las dos radiografias de un mismo lado (1-2 y 3-4): un diente anotado en una
    que queda entre dos dientes vecinos visibles en la otra deberia estar anotado en ambas.
    """
    alertas: dict[int, list[str]] = {k: [] for k in fdi_por_indice}
    for origen, destino in ((1, 2), (2, 1), (3, 4), (4, 3)):
        if origen not in fdi_por_indice or destino not in fdi_por_indice:
            continue
        posiciones_destino: dict[int, set[int]] = {}
        for fdi in fdi_por_indice[destino]:
            q, p = _cuadrante_y_posicion(fdi)
            posiciones_destino.setdefault(q, set()).add(p)
        for fdi in fdi_por_indice[origen]:
            q, p = _cuadrante_y_posicion(fdi)
            vecinos = posiciones_destino.get(q, set())
            if vecinos and min(vecinos) < p < max(vecinos) and p not in vecinos:
                alertas[destino].append(
                    f"{fdi} anotado en radiografia {origen} pero ausente aqui entre vecinos visibles"
                )
    return alertas


def dibujar(imagen_gris: np.ndarray, dientes: list[tuple[dict, np.ndarray]], alertas: list[str]) -> np.ndarray:
    lienzo = cv2.cvtColor(imagen_gris, cv2.COLOR_GRAY2BGR)
    for tooth, mask in dientes:
        hue = (int(tooth["fdi"]) * 37) % 180
        color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        capa = lienzo.copy()
        capa[mask] = color
        lienzo = cv2.addWeighted(lienzo, 0.78, capa, 0.22, 0)
        contornos, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(lienzo, contornos, -1, color, 1, cv2.LINE_AA)
        x, y = centroide(mask)
        cv2.putText(lienzo, tooth["fdi"], (int(x) - 9, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(lienzo, tooth["fdi"], (int(x) - 9, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for i, texto in enumerate(alertas[:8]):
        cv2.putText(lienzo, texto, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(lienzo, texto, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 180, 255), 1, cv2.LINE_AA)
    return lienzo


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filas = []

    for json_path in sorted(args.annotations_dir.glob("*/*_annotations.json")):
        patient_id = json_path.parent.name
        if args.patients and patient_id not in args.patients:
            continue
        store = PatientAnnotationStore(args.annotations_dir, patient_id)

        imagenes = {}
        for image_name in sorted(store.data["images"]):
            parsed = parse_individual_name(image_name)
            if parsed is not None:
                imagenes[parsed[1]] = image_name
        cruzadas = alertas_entre_radiografias(
            {k: [t["fdi"] for t in store.teeth_for_image(name)] for k, name in imagenes.items()}
        )

        for indice, image_name in sorted(imagenes.items()):
            dientes = [(t, store.load_mask(t)) for t in store.teeth_for_image(image_name)]
            alertas = alertas_de_radiografia(indice, dientes) + cruzadas[indice]

            for tooth, mask in dientes:
                for texto in alertas_de_diente(mask, tooth):
                    alertas.append(f"{tooth['fdi']}: {texto}")
                for otro, px, frac in store.overlaps(image_name, mask, exclude_fdi=tooth["fdi"]):
                    if frac >= OVERLAP_ALERTA and tooth["fdi"] < otro:
                        alertas.append(f"{tooth['fdi']} vs {otro}: solapamiento {frac:.0%} ({px} px)")

            filas.append({
                "paciente": patient_id, "imagen": image_name,
                "completada": store.is_completed(image_name),
                "n_dientes": len(dientes), "fdi": " ".join(t["fdi"] for t, _ in dientes),
                "n_alertas": len(alertas), "alertas": " | ".join(alertas),
            })
            if alertas or args.todas:
                imagen = cv2.imread(str(args.data_dir / image_name), cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(str(args.output_dir / f"{Path(image_name).stem}_revision.png"),
                            dibujar(imagen, dientes, alertas))

    with open(args.output_dir / "alertas.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["paciente", "imagen", "completada", "n_dientes", "fdi", "n_alertas", "alertas"])
        writer.writeheader()
        writer.writerows(filas)

    con_alertas = [r for r in filas if r["n_alertas"]]
    print(f"Radiografias revisadas: {len(filas)} | con alertas: {len(con_alertas)}")
    for r in con_alertas:
        print(f"  {r['imagen']}: {r['alertas']}")
    print(f"Imagenes de revision y alertas.csv en: {args.output_dir}")


if __name__ == "__main__":
    main()
