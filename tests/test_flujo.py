"""Recorre el flujo completo con 7 examenes sinteticos: preprocesamiento, anotacion, limpieza, control de calidad,
exportacion, entrenamiento y evaluacion. Una red minima sustituye a las reales: no descarga pesos ni usa GPU.

Uso: python -m unittest discover -s tests -t .
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch

from bitewing.anotacion import exportar_gt, limpiar_mascaras, revisar_anotaciones
from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.comun.fdi import FDI_A_CLASE
from bitewing.preprocesamiento import preprocesamiento_imagenes
from bitewing.redes import entrenar_cnn, evaluar_cnn

PIEZAS = {1: ("16", "46"), 2: ("15", "45"), 3: ("25", "35"), 4: ("26", "36")}  # superior e inferior por radiografia


def ejecutar(modulo, *args) -> None:
    with mock.patch.object(sys, "argv", ["x", *map(str, args)]):
        modulo.main()


def pieza(fila: int) -> np.ndarray:
    m = np.zeros((640, 640), np.uint8)
    cv2.ellipse(m, (320, fila), (70, 110), 0, 0, 360, 1, -1)
    return m.astype(bool)


def red_minima(*_args, **_kwargs) -> torch.nn.Module:
    return torch.nn.Conv2d(3, len(FDI_A_CLASE) + 1, 1)


class Flujo(unittest.TestCase):
    def test_flujo_completo(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.recorrer(Path(tmp))

    def recorrer(self, base: Path) -> None:
        azar = np.random.default_rng(0)
        datos, anotaciones, gt = base / "procesadas", base / "procesadas" / "segmentacion_sam_vith", base / "gt"
        superior, inferior = pieza(180), pieza(460)
        for pid in ("001", "002", "003", "004", "005", "006", "007", "008"):
            (base / "originales" / pid).mkdir(parents=True)
            for k in PIEZAS:
                img = azar.normal(60, 6, (640, 640))
                img[superior | inferior] += 110
                cv2.imwrite(str(base / "originales" / pid / f"{k}.jpg"), img.clip(0, 255).astype(np.uint8))

        ejecutar(preprocesamiento_imagenes, "--entrada", base / "originales", "--salida", datos, "--silencioso",
                 "--referencia", base / "originales" / "001" / "1.jpg", "--excluir", "008")
        self.assertEqual(len(list((datos / "lienzos_1x4").iterdir())), 7)

        for pid in ("001", "002", "003", "004", "005", "006", "007"):
            store = PatientAnnotationStore(anotaciones, pid)
            for k, (sup, inf) in PIEZAS.items():
                for fdi, mascara in ((sup, superior), (inf, inferior)):
                    store.add_tooth(f"{pid}_{k}.jpg", fdi, mascara, [[320, 180]], [1], .9, "sintetico")
                store.mark_completed(f"{pid}_{k}.jpg")
        ejecutar(limpiar_mascaras, "--annotations-dir", anotaciones, "--reporte", base / "limpieza.csv", "--aplicar")
        ejecutar(revisar_anotaciones, "--data-dir", datos / "individuales", "--annotations-dir", anotaciones,
                 "--output-dir", base / "revision")
        ejecutar(exportar_gt, "--data-dir", datos, "--annotations-dir", anotaciones, "--output-dir", gt)
        particion = json.loads((gt / "splits.json").read_text(encoding="utf-8"))
        self.assertEqual([len(particion[s]) for s in ("train", "val", "test")], [5, 1, 1])
        pid = particion["test"][0]
        mapa = cv2.imread(str(gt / "mascaras" / "lienzos_2x2" / f"{pid}_2x2.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(set(np.unique(mapa)), {0, *(FDI_A_CLASE[f] for par in PIEZAS.values() for f in par)})

        comunes = ("--data-dir", datos, "--gt-dir", gt, "--output-dir")
        with mock.patch.object(entrenar_cnn, "crear_modelo", red_minima), \
             mock.patch.object(evaluar_cnn, "crear_modelo", red_minima), \
             mock.patch.object(torch.cuda, "is_available", return_value=False):
            ejecutar(entrenar_cnn, "--arquitectura", "unet", "--config", "1x4", "--polaridad", "neg", "--epocas", 1,
                     "--lote", 1, "--workers", 1, *comunes, base / "cnn")
            ejecutar(evaluar_cnn, "--modelo-dir", base / "cnn" / "unet_1x4_neg", "--annotations-dir", anotaciones,
                     *comunes, base / "evaluacion")
            # el propio ground truth como prediccion debe dar un resultado perfecto
            ejecutar(evaluar_cnn, "--desde-pred", gt / "mascaras" / "individuales", "--nombre", "perfecta",
                     "--annotations-dir", anotaciones, *comunes, base / "evaluacion")
        self.assertEqual(len(pd.read_csv(base / "evaluacion" / "resultados_unet_1x4_neg_test.csv")), 8)
        perfecta = pd.read_csv(base / "evaluacion" / "resultados_perfecta_test.csv", dtype={"fdi": str, "fdi_mayoritario": str})
        self.assertTrue((perfecta.dice == 1).all() and (perfecta.fdi == perfecta.fdi_mayoritario).all())


if __name__ == "__main__":
    unittest.main()
