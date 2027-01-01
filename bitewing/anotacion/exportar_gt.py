"""
Exporta el ground truth anotado en las radiografias individuales a las 6
configuraciones de entrada del estudio (individual, 1x4, 2x2 x positiva/negativa).

Solo se exportan pacientes con sus 4 radiografias marcadas como completadas.

Salida (en --output-dir):
    clases.json                           indice de clase <-> codigo FDI
    splits.json                           particion por paciente (se crea una vez y se reutiliza)
    mascaras/individuales/001_1.png       mapa de etiquetas 640x640   (uint8: 0 fondo, 1-52 FDI, 255 ignorar)
    mascaras/lienzos_1x4/001_1x4.png      mapa de etiquetas 640x2560
    mascaras/lienzos_2x2/001_2x2.png      mapa de etiquetas 1280x1280
    coco/<carpeta>.json                   instancias en formato COCO (RLE), una por carpeta de imagenes
    resumen_gt.csv                        dientes y solapamientos por radiografia

Los negativos comparten los mapas de etiquetas de su version positiva
(001_1_neg.jpg -> mascaras/individuales/001_1.png); en COCO tienen su propio archivo.

Uso:
    python -m bitewing.anotacion.exportar_gt ^
        --data-dir "datos\\procesadas" ^
        --annotations-dir "datos\\procesadas\\segmentacion_sam_vith" ^
        --output-dir "datos\\procesadas\\ground_truth"
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.data_manager import iter_complete_patients, list_incomplete_patients
from bitewing.comun.fdi import CLASE_A_FDI, CLASE_FONDO, CLASE_IGNORAR, FDI_A_CLASE
from bitewing.comun.layouts import CONFIGURACIONES, INDICES_RADIOGRAFIA, POLARIDADES, TAMANO_TILE, pegar_en_entrada
from bitewing.comun.splits import cargar_o_crear_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exporta el ground truth a mapas de etiquetas y COCO.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Carpeta de datos procesados.")
    parser.add_argument("--annotations-dir", type=Path, required=True, help="Salida del anotador (segmentacion_sam_vith).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Carpeta de destino del ground truth.")
    parser.add_argument(
        "--solapamiento", choices=["ignorar", "menor"], default="ignorar",
        help="Pixeles cubiertos por dos dientes en el mapa de etiquetas: 'ignorar' los marca con 255 "
             "(excluidos de perdida y metricas); 'menor' los asigna al diente de menor area.",
    )
    return parser.parse_args()


def mapa_de_etiquetas(dientes: list[tuple[dict, np.ndarray]], solapamiento: str) -> tuple[np.ndarray, int]:
    """Mapa uint8 640x640 con el indice de clase de cada pixel y cantidad de pixeles solapados."""
    mapa = np.full((TAMANO_TILE, TAMANO_TILE), CLASE_FONDO, dtype=np.uint8)
    cobertura = np.zeros((TAMANO_TILE, TAMANO_TILE), dtype=np.uint8)
    # De mayor a menor area: con la politica 'menor' el diente mas pequeno queda pintado encima.
    for tooth, mask in sorted(dientes, key=lambda d: -int(d[1].sum())):
        mapa[mask] = FDI_A_CLASE[tooth["fdi"]]
        cobertura += mask.astype(np.uint8)
    solapados = cobertura > 1
    if solapamiento == "ignorar":
        mapa[solapados] = CLASE_IGNORAR
    return mapa, int(solapados.sum())


def rle_sin_comprimir(mask: np.ndarray) -> dict:
    """RLE COCO sin comprimir (orden por columnas), legible con pycocotools."""
    plano = mask.flatten(order="F").astype(np.uint8)
    cambios = np.flatnonzero(np.diff(plano)) + 1
    corridas = np.diff(np.concatenate(([0], cambios, [plano.size]))).tolist()
    if plano[0] == 1:
        corridas = [0] + corridas
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": corridas}


def nuevo_coco(carpeta: str) -> dict:
    return {
        "info": {
            "description": f"Ground truth dientes FDI - {carpeta}",
            "date_created": date.today().isoformat(),
            "criterios": "Solo dientes FDI; parciales en el borde se anotan; "
                         "un diente visible en dos radiografias se anota en ambas.",
        },
        "images": [],
        "annotations": [],
        "categories": [
            {"id": clase, "name": fdi, "supercategory": "diente"} for clase, fdi in sorted(CLASE_A_FDI.items())
        ],
    }


def main() -> None:
    args = parse_args()
    if next(iter_complete_patients(args.annotations_dir), None) is None:
        raise SystemExit(f"Sin pacientes completos en {args.annotations_dir}: no se modifica {args.output_dir}.")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    splits = cargar_o_crear_splits(out / "splits.json", args.data_dir)

    # Carpetas 100% derivadas: se regeneran completas para no dejar archivos obsoletos.
    for sub in ("mascaras", "coco"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for config in CONFIGURACIONES.values():
        (out / "mascaras" / config.carpeta).mkdir(parents=True, exist_ok=True)
    (out / "coco").mkdir(parents=True, exist_ok=True)

    with open(out / "clases.json", "w", encoding="utf-8") as f:
        json.dump({
            "fondo": CLASE_FONDO,
            "ignorar": CLASE_IGNORAR,
            "politica_solapamiento": args.solapamiento,
            "fdi_a_clase": FDI_A_CLASE,
        }, f, indent=2)

    cocos = {
        (nombre, pol): nuevo_coco(config.carpeta_polaridad(pol))
        for nombre, config in CONFIGURACIONES.items() for pol in POLARIDADES
    }
    resumen_filas = []
    n_pacientes = 0

    for patient_id, dientes_por_indice in iter_complete_patients(args.annotations_dir):
        n_pacientes += 1
        split = splits.get(patient_id, "sin_split")

        mapas = {}
        for k in INDICES_RADIOGRAFIA:
            mapas[k], solapados = mapa_de_etiquetas(dientes_por_indice[k], args.solapamiento)
            resumen_filas.append({
                "paciente": patient_id, "split": split, "radiografia": k,
                "n_dientes": len(dientes_por_indice[k]),
                "fdi": " ".join(t["fdi"] for t, _ in dientes_por_indice[k]),
                "pixeles_solapados": solapados,
            })

        for nombre, config in CONFIGURACIONES.items():
            # Mapas de etiquetas
            if config.es_lienzo:
                lienzo = np.full(config.shape_entrada(), CLASE_FONDO, dtype=np.uint8)
                for k in INDICES_RADIOGRAFIA:
                    lienzo[config.region(k)] = mapas[k]
                cv2.imwrite(str(out / "mascaras" / config.carpeta / f"{patient_id}_{nombre}.png"), lienzo)
            else:
                for k in INDICES_RADIOGRAFIA:
                    cv2.imwrite(str(out / "mascaras" / config.carpeta / f"{patient_id}_{k}.png"), mapas[k])

            # Instancias COCO (las anotaciones se calculan una vez y se comparten entre polaridades)
            for entrada in config.entradas():
                alto, ancho = config.shape_entrada()
                anotaciones = []
                for k in entrada:
                    fila, col = config.offsets[k]
                    for tooth, mask in dientes_por_indice[k]:
                        x, y, w, h = tooth["bbox"]
                        mask_entrada = pegar_en_entrada(config, k, mask, fill=False) if config.es_lienzo else mask
                        anotaciones.append({
                            "category_id": FDI_A_CLASE[tooth["fdi"]],
                            "segmentation": rle_sin_comprimir(mask_entrada),
                            "area": int(mask.sum()),
                            "bbox": [x + col, y + fila, w, h],
                            "iscrowd": 0,
                            "fdi": tooth["fdi"],
                            "radiografia": k,
                        })

                for pol in POLARIDADES:
                    coco = cocos[(nombre, pol)]
                    image_id = len(coco["images"]) + 1
                    coco["images"].append({
                        "id": image_id,
                        "file_name": config.nombre_archivo(patient_id, pol, None if config.es_lienzo else entrada[0]),
                        "height": alto, "width": ancho,
                        "patient_id": patient_id, "split": split,
                    })
                    for ann in anotaciones:
                        coco["annotations"].append({**ann, "id": len(coco["annotations"]) + 1, "image_id": image_id})

    for (nombre, pol), coco in cocos.items():
        ruta = out / "coco" / f"{CONFIGURACIONES[nombre].carpeta_polaridad(pol)}.json"
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(coco, f)

    if resumen_filas:
        with open(out / "resumen_gt.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(resumen_filas[0]))
            writer.writeheader()
            writer.writerows(resumen_filas)

    incompletos = list_incomplete_patients(args.annotations_dir)
    print(f"Pacientes exportados: {n_pacientes}")
    if incompletos:
        print(f"Pacientes con anotacion incompleta (no exportados): {len(incompletos)} "
              f"-> {', '.join(f'{p}({n}/4)' for p, n in incompletos[:10])}{' ...' if len(incompletos) > 10 else ''}")
    print(f"Ground truth en: {out}")


if __name__ == "__main__":
    main()
