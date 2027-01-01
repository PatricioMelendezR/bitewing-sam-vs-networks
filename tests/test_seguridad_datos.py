"""Pruebas de que ningun script borra o sobrescribe trabajo sin avisar. Usan carpetas temporales y datos ficticios.

Uso: python -m unittest discover -s tests -t .
"""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from bitewing.anotacion import exportar_gt, limpiar_mascaras, ui_controller
from bitewing.comun import data_manager
from bitewing.evaluacion_sam import evaluar_sam
from bitewing.lineas_base import yolo_seg
from bitewing.redes import entrenar_cnn
from bitewing.validacion import validacion_gt
from bitewing.comun.data_manager import PatientAnnotationStore

IMG = "900_1.jpg"


def mascara(x: int = 10) -> np.ndarray:
    m = np.zeros((640, 640), bool)
    m[10:50, x:x + 40] = True
    return m


def ejecutar(modulo, *args) -> None:
    with mock.patch.object(sys, "argv", ["x", *map(str, args)]):
        modulo.main()


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        silencio = contextlib.redirect_stdout(io.StringIO())
        silencio.__enter__()
        self.addCleanup(silencio.__exit__, None, None, None)

    def almacen(self) -> PatientAnnotationStore:
        return PatientAnnotationStore(self.dir, "900")


class Mascaras(Base):
    def setUp(self):
        super().setUp()
        self.almacen().add_tooth(IMG, "16", mascara(), [[20, 20]], [1], .9, "sam")

    def aprobar(self, fdi: str) -> bool:
        estado = mock.Mock(editing_fdi="16", current_mask=mascara(100), points=[[120, 20]], labels=[1], current_score=.8)
        with mock.patch.object(ui_controller, "_ask_fdi_code", return_value=fdi), \
             mock.patch.object(ui_controller, "_confirm", return_value=True):
            return ui_controller._approve_current_mask(mock.Mock(model_name="sam"), self.almacen(), IMG, estado)

    def test_renombrar(self):
        self.assertTrue(self.aprobar("17"))
        dientes = self.almacen().teeth_for_image(IMG)
        self.assertEqual([t["fdi"] for t in dientes], ["17"])
        self.assertTrue((self.almacen().load_mask(dientes[0]) == mascara(100)).all())
        self.assertEqual([p.name for p in (self.dir / "900" / "900_1").iterdir()], ["17_mask.png"])

    def test_fallo_al_guardar_conserva_el_diente(self):
        for fdi in ("16", "17"):
            with self.subTest(fdi=fdi), mock.patch.object(data_manager.cv2, "imwrite", return_value=False):
                with self.assertRaises(OSError):
                    self.aprobar(fdi)
            dientes = self.almacen().teeth_for_image(IMG)
            self.assertEqual([t["fdi"] for t in dientes], ["16"])
            self.assertTrue((self.almacen().load_mask(dientes[0]) == mascara()).all())

    def test_limpieza_interrumpida_deja_json_y_mascaras_de_acuerdo(self):
        con_hueco = mascara(200)
        con_hueco[25:30, 215:220] = False
        s = self.almacen()
        for fdi in ("26", "27"):
            s.add_tooth(IMG, fdi, con_hueco, [[205, 20]], [1], .9, "sam")
        real, n = cv2.imwrite, []

        def segunda_falla(ruta, img):
            n.append(ruta)
            return real(ruta, img) if len(n) == 1 else False

        with mock.patch.object(cv2, "imwrite", segunda_falla), self.assertRaises(OSError):
            ejecutar(limpiar_mascaras, "--annotations-dir", self.dir, "--reporte", self.dir / "r.csv", "--aplicar")
        s = self.almacen()
        self.assertEqual(len(n), 2)
        for t in s.teeth_for_image(IMG):
            self.assertEqual(t["area_px"], int(s.load_mask(t).sum()))


class Exportar(Base):
    def test_sin_anotaciones_no_borra_la_referencia(self):
        previo = self.dir / "gt" / "mascaras" / "previo.png"
        previo.parent.mkdir(parents=True)
        previo.write_bytes(b"x")
        (self.dir / "gt" / "splits.json").write_text('{"train": [], "val": [], "test": []}')
        with self.assertRaises(SystemExit):
            ejecutar(exportar_gt, "--data-dir", self.dir, "--annotations-dir", self.dir / "no_existe",
                     "--output-dir", self.dir / "gt")
        self.assertTrue(previo.exists())


class Entrenamientos(Base):
    def test_red_terminada(self):
        d = self.dir / "unet_individual_pos"
        d.mkdir()
        (d / "mejor.pt").write_bytes(b"pesos")
        (d / "historial.csv").write_text("original")
        with self.assertRaisesRegex(SystemExit, "sobrescribir"):
            ejecutar(entrenar_cnn, "--arquitectura", "unet", "--config", "individual", "--polaridad", "pos",
                     "--data-dir", self.dir, "--gt-dir", self.dir, "--output-dir", self.dir, "--max-pasos", 1)
        self.assertEqual((d / "historial.csv").read_text(), "original")

    def test_yolo(self):
        YOLO = mock.Mock()
        YOLO.return_value.predict.return_value = []
        pesos = self.dir / "runs" / "yolo11m-seg" / "weights"
        pesos.mkdir(parents=True)
        (pesos / "last.pt").write_bytes(b"pesos")
        with mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=YOLO)}):
            with self.assertRaisesRegex(SystemExit, "sobrescribir"):
                ejecutar(yolo_seg, "entrenar", "--yolo-dir", self.dir, "--fraccion", .1)
            YOLO.return_value.train.assert_not_called()
            ejecutar(yolo_seg, "entrenar", "--yolo-dir", self.dir, "--sobrescribir")
            ejecutar(yolo_seg, "entrenar", "--yolo-dir", self.dir, "--nombre", "prueba2")
            self.assertEqual(YOLO.return_value.train.call_count, 2)
            ejecutar(yolo_seg, "predecir", "--yolo-dir", self.dir, "--nombre", "prueba2")
            self.assertEqual(Path(YOLO.call_args.args[0]), self.dir / "runs" / "prueba2" / "weights" / "best.pt")
            self.assertTrue((self.dir / "predicciones" / "prueba2_test").is_dir())
            ejecutar(yolo_seg, "predecir", "--yolo-dir", self.dir)
            self.assertEqual(Path(YOLO.call_args.args[0]), pesos / "best.pt")


class EvaluarSam(Base):
    def test_reanudar_distingue_el_prompt(self):
        pedidos = []

        def grupo(sam, config, polaridad, pid, split, dientes, prompts, data_dir):
            pedidos.append(list(prompts))
            return [{**dict.fromkeys(evaluar_sam.COLUMNAS, 0), "paciente": pid, "configuracion": config.nombre,
                     "polaridad": polaridad, "prompt": p} for p in prompts]

        with mock.patch.multiple(evaluar_sam, SAMSegmenter=mock.Mock(), evaluar_grupo=grupo,
                                 cargar_o_crear_splits=lambda *a: {"900": "test"},
                                 iter_complete_patients=lambda _: iter([("900", {})])):
            for prompts in (["caja"], ["caja", "punto"], ["caja", "punto"]):
                ejecutar(evaluar_sam, "--data-dir", self.dir, "--annotations-dir", self.dir, "--gt-dir", self.dir,
                         "--output-dir", self.dir, "--checkpoint", "x", "--configs", "individual",
                         "--polaridades", "pos", "--prompts", *prompts)
        self.assertEqual(pedidos, [["caja"], ["punto"]])


class Consenso(Base):
    def test_no_borra_el_consenso(self):
        (self.dir / "respuestas").mkdir()
        (self.dir / "analisis").mkdir()
        red = self.dir / "evaluacion_cnn"
        red.mkdir()
        pd.DataFrame({"paciente": ["900", "901"], "radiografia": ["900_1", "901_1"], "id": ["p01", "p01"],
                      "fdi": ["16", "26"], "tipo": "molar", "vecino_espacio": False, "borde": False,
                      }).to_csv(self.dir / "clave.csv", index=False)
        pd.DataFrame({"paciente": ["900", "901"], "radiografia": ["900_1", "901_1"], "id": ["p01", "p01"],
                      "fdi_evaluador": ["17", "26"], "no_identificable": 0, "contorno_incorrecto": 0,
                      }).to_csv(self.dir / "respuestas" / "E1.csv", index=False)
        for arq in validacion_gt.REDES.values():
            pd.DataFrame({"paciente": ["900", "901"], "radiografia": ["900_1.jpg", "901_1.jpg"], "fdi": ["16", "26"],
                          "fraccion_detectada": 1.0, "fdi_mayoritario": ["17", "26"],
                          }).to_csv(red / f"resultados_{arq}_individual_pos_test.csv", index=False)
        ruta = self.dir / "analisis" / "discrepancias.csv"
        with mock.patch.multiple(validacion_gt, VAL=self.dir, DATOS=self.dir, N_BOOT=3):
            ejecutar(validacion_gt, "analizar")
            tabla = pd.read_csv(ruta, dtype=str)
            self.assertEqual(len(tabla), 1)
            tabla["consenso"] = "17"
            tabla.to_csv(ruta, index=False)
            completado = ruta.read_bytes()
            ejecutar(validacion_gt, "analizar", "--consenso", ruta)
            ejecutar(validacion_gt, "analizar")
        self.assertEqual(ruta.read_bytes(), completado)
        redes = pd.read_csv(self.dir / "analisis" / "redes_con_consenso.csv")
        self.assertTrue((redes.bien_consenso_pct == 100).all())


if __name__ == "__main__":
    unittest.main()
