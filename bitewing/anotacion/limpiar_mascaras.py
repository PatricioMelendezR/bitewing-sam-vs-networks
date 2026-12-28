"""
Limpieza morfologica de las mascaras del ground truth.

Para cada diente conserva la region principal (componente conexo mayor,
conectividad 8, la misma definicion que revisar_anotaciones.py) y rellena sus
huecos internos (camara pulpar o restauracion excluidas por SAM). El contorno
exterior de la region principal no cambia.

Si los fragmentos sueltos suman al menos --max-fragmento del area, no se borran
(podria ser un diente partido por una superposicion): el diente queda en el
reporte como 'revisar' y solo se rellenan sus huecos.

Cada diente modificado guarda en el JSON "limpieza" (px quitados / rellenados y
fecha) y actualiza area_px y bbox. Sin --aplicar solo informa (simulacion).

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.anotacion.limpiar_mascaras ^
        --annotations-dir datos\\procesadas\\segmentacion_sam_vith ^
        --reporte datos\\procesadas\\revision_anotaciones\\qc_vith\\limpieza.csv --aplicar
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.data_manager import PatientAnnotationStore, bbox_from_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Region principal + relleno de huecos en las mascaras del GT.")
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--reporte", type=Path, required=True, help="CSV con los dientes modificados.")
    parser.add_argument("--max-fragmento", type=float, default=0.20,
                        help="Fraccion del area en fragmentos a partir de la cual no se borran (se marcan).")
    parser.add_argument("--aplicar", action="store_true", help="Escribe las mascaras y el JSON (si no, simulacion).")
    return parser.parse_args()


def limpiar(mask: np.ndarray, max_fragmento: float) -> tuple[np.ndarray, int, int, bool]:
    """Devuelve (mascara_limpia, px_fragmentos_quitados, px_huecos_rellenados, fragmentos_grandes)."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask, 0, 0, False
    areas = stats[1:, cv2.CC_STAT_AREA]
    principal = 1 + int(np.argmax(areas))
    fragmentos = int(areas.sum() - areas.max())
    grandes = fragmentos / areas.sum() >= max_fragmento
    base = m if grandes else (labels == principal).astype(np.uint8)

    contornos, _ = cv2.findContours(base, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    relleno = np.zeros_like(base)
    cv2.drawContours(relleno, contornos, -1, 1, thickness=-1)
    huecos = int(relleno.sum() - base.sum())
    return relleno.astype(bool), 0 if grandes else fragmentos, huecos, grandes


def main() -> None:
    args = parse_args()
    ahora = datetime.now().isoformat(timespec="seconds")
    filas = []
    for json_path in sorted(args.annotations_dir.glob("*/*_annotations.json")):
        store = PatientAnnotationStore(args.annotations_dir, json_path.parent.name)
        cambiado = False
        for image_name in sorted(store.data["images"]):
            for tooth in store.teeth_for_image(image_name):
                mask = store.load_mask(tooth)
                limpia, quitados, rellenados, grandes = limpiar(mask, args.max_fragmento)
                if not (quitados or rellenados or grandes):
                    continue
                filas.append({"paciente": store.patient_id, "radiografia": image_name, "fdi": tooth["fdi"],
                              "area_antes": int(mask.sum()), "area_despues": int(limpia.sum()),
                              "fragmentos_quitados_px": quitados, "huecos_rellenados_px": rellenados,
                              "revisar": int(grandes)})
                if args.aplicar and (quitados or rellenados):
                    cv2.imwrite(str(args.annotations_dir / tooth["mask_path"]), limpia.astype(np.uint8) * 255)
                    tooth["limpieza"] = {"fragmentos_quitados_px": quitados, "huecos_rellenados_px": rellenados,
                                         "fecha": ahora}
                    tooth["area_px"] = int(limpia.sum())
                    tooth["bbox"] = bbox_from_mask(limpia)
                    cambiado = True
        if cambiado:
            store._save()

    args.reporte.parent.mkdir(parents=True, exist_ok=True)
    campos = ["paciente", "radiografia", "fdi", "area_antes", "area_despues", "fragmentos_quitados_px",
              "huecos_rellenados_px", "revisar"]
    with open(args.reporte, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas)

    modificados = [f for f in filas if f["fragmentos_quitados_px"] or f["huecos_rellenados_px"]]
    print(f"{'Aplicado' if args.aplicar else 'Simulacion'}: {len(modificados)} dientes modificados "
          f"({sum(1 for f in filas if f['fragmentos_quitados_px'])} con fragmentos quitados, "
          f"{sum(1 for f in filas if f['huecos_rellenados_px'])} con huecos rellenados); "
          f"{sum(f['revisar'] for f in filas)} con fragmentos grandes para revisar. Reporte: {args.reporte}")


if __name__ == "__main__":
    main()
