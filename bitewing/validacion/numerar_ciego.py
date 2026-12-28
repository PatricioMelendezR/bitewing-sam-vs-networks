"""
Numeracion FDI a ciegas para validar el ground truth.

El evaluador ve cada radiografia con los contornos de las piezas del ground truth, SIN su numero, y escribe el
codigo FDI de cada una. Tambien puede marcar piezas visibles que no tienen contorno (omitidas), contornos
incorrectos y piezas que no puede identificar. A la derecha se ven las cuatro radiografias de la serie.

El paquete (creado con `validacion_gt.py muestra`) no contiene ningun numero del ground truth. Solo requiere
numpy y opencv-python:

    python numerar_ciego.py --paquete <carpeta del paquete> --evaluador <iniciales>

Las respuestas se guardan tras cada cambio en <paquete>/respuestas/<evaluador>.json (y .csv al salir), y la
herramienta retoma donde se dejo.

Teclas
  0-9           escribir el codigo FDI            Enter        confirmar y pasar a la siguiente pieza
  Retroceso     borrar lo escrito                 D / A        pieza siguiente / anterior
  N             pieza no identificable            X            marcar / desmarcar contorno incorrecto
  M / B         radiografia siguiente / anterior  U            borrar la ultima pieza omitida de la radiografia
  Clic izq.     seleccionar la pieza bajo el cursor
  Clic der.     marcar una pieza omitida (visible y sin contorno); luego escribir su codigo y Enter
  H             mostrar / ocultar contornos       Q / Esc      guardar y salir
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

FDI_VALIDOS = {f"{q}{p}" for q in (1, 2, 3, 4) for p in range(1, 9)} | {f"{q}{p}" for q in (5, 6, 7, 8) for p in range(1, 6)}
POSICIONES = {1: "molar derecha", 2: "premolar derecha", 3: "premolar izquierda", 4: "molar izquierda"}
ESCALA = 1.3                     # 640 -> 832 px en pantalla (cabe en 1080 px)
MINI = 200                       # miniaturas de la serie (4 caben en 832 px)
BARRA = 70                       # alto de la barra de estado
VENTANA = "Numeracion a ciegas"


class Sesion:
    def __init__(self, paquete: Path, evaluador: str, semilla_orden: int | None = None):
        self.paquete = paquete
        self.evaluador = evaluador
        self.piezas = list(csv.DictReader(open(paquete / "piezas.csv", encoding="utf-8")))
        self.salida = paquete / "respuestas" / f"{evaluador}.json"
        self.salida.parent.mkdir(exist_ok=True)
        tmp = self.salida.with_suffix(".tmp")
        if tmp.exists() and (not self.salida.exists() or tmp.stat().st_mtime > self.salida.stat().st_mtime):
            os.replace(tmp, self.salida)  # un guardado interrumpido deja la version mas reciente en .tmp
        if self.salida.exists():
            self.estado = json.loads(self.salida.read_text(encoding="utf-8"))
        else:
            self.estado = {"evaluador": evaluador, "piezas": {}, "omitidas": {}, "tiempos": {}, "posicion": 0}
        # Orden de los pacientes: el del paquete, o uno aleatorio propio del evaluador (se guarda para retomar igual).
        # Las cuatro radiografias de cada serie se presentan juntas y en orden.
        if "orden_pacientes" not in self.estado:
            orden = list(dict.fromkeys(p["paciente"] for p in self.piezas))
            if semilla_orden is not None:
                orden = [orden[j] for j in np.random.default_rng(semilla_orden).permutation(len(orden))]
            self.estado["orden_pacientes"] = orden
            self.estado["semilla_orden"] = semilla_orden
        self.pacientes = self.estado["orden_pacientes"]
        rad = list(dict.fromkeys(p["radiografia"] for p in self.piezas))
        self.radiografias = [r for pid in self.pacientes for r in rad if r.rsplit("_", 1)[0] == pid]
        self.i = min(self.estado.get("posicion", 0), len(self.radiografias) - 1)
        self.buffer = ""
        self.mensaje = ""
        self.modo_omitida: tuple[int, int] | None = None
        self.mostrar = True
        self.cargar()

    # --- datos ---
    def cargar(self) -> None:
        r = self.radiografias[self.i]
        self.pid, k = r.rsplit("_", 1)
        self.k = int(k)
        self.img = cv2.imread(str(self.paquete / "imagenes" / f"{r}.png"), cv2.IMREAD_GRAYSCALE)
        self.ids = [p["id"] for p in self.piezas if p["radiografia"] == r]
        self.mascaras = {i: cv2.imread(str(self.paquete / "mascaras" / r / f"{i}.png"), cv2.IMREAD_GRAYSCALE) > 0
                         for i in self.ids}
        self.serie = [cv2.imread(str(self.paquete / "imagenes" / f"{self.pid}_{j}.png"), cv2.IMREAD_GRAYSCALE)
                      for j in range(1, 5)]
        pendientes = [j for j, i in enumerate(self.ids) if not self.respondida(self.estado["piezas"].get(self.clave(i), {}))]
        self.j = pendientes[0] if pendientes else 0
        self.estado["tiempos"].setdefault(r, {"inicio": time.time(), "segundos": 0.0})
        self.t0 = time.time()
        self.buffer, self.modo_omitida = "", None

    def clave(self, i: str) -> str:
        return f"{self.radiografias[self.i]}|{i}"

    def guardar(self) -> None:
        r = self.radiografias[self.i]
        self.estado["tiempos"][r]["segundos"] += time.time() - self.t0
        self.t0 = time.time()
        self.estado["posicion"] = self.i
        datos = json.dumps(self.estado, ensure_ascii=False, indent=1)
        tmp = self.salida.with_suffix(".tmp")
        # En Windows, el antivirus o el indexador pueden bloquear el archivo un instante: reintentar sin cerrar.
        for _ in range(20):
            try:
                tmp.write_text(datos, encoding="utf-8")
                os.replace(tmp, self.salida)
                return
            except PermissionError:
                time.sleep(0.1)
        try:
            self.salida.write_text(datos, encoding="utf-8")
        except OSError as e:
            self.mensaje = f"No se pudo guardar ({e.__class__.__name__}); se reintentara en el siguiente cambio"

    def exportar_csv(self) -> None:
        with open(self.salida.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["evaluador", "paciente", "radiografia", "id", "fdi_evaluador", "no_identificable",
                        "contorno_incorrecto"])
            for p in self.piezas:
                e = self.estado["piezas"].get(f"{p['radiografia']}|{p['id']}", {})
                w.writerow([self.evaluador, p["paciente"], p["radiografia"], p["id"], e.get("fdi", ""),
                            int(e.get("no_identificable", False)), int(e.get("contorno_incorrecto", False))])
        with open(self.salida.with_name(f"{self.evaluador}_omitidas.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["evaluador", "paciente", "radiografia", "x", "y", "fdi_evaluador"])
            for r, lista in self.estado["omitidas"].items():
                for o in lista:
                    w.writerow([self.evaluador, r.rsplit("_", 1)[0], r, o["x"], o["y"], o["fdi"]])

    def respuesta(self, i: str) -> dict:
        return self.estado["piezas"].setdefault(self.clave(i), {})

    def completas(self, r: str) -> int:
        return sum(self.respondida(self.estado["piezas"].get(f"{r}|{p['id']}", {}))
                   for p in self.piezas if p["radiografia"] == r)

    @staticmethod
    def respondida(e: dict) -> bool:
        return "fdi" in e or bool(e.get("no_identificable", False))

    # --- dibujo ---
    def dibujar(self) -> np.ndarray:
        base = cv2.cvtColor(self.img, cv2.COLOR_GRAY2BGR)
        base = cv2.resize(base, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_LINEAR)
        if self.mostrar:
            capa = base
            for j, i in enumerate(self.ids):
                m = cv2.resize(self.mascaras[i].astype(np.uint8), (base.shape[1], base.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
                cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                e = self.estado["piezas"].get(self.clave(i), {})
                hecho = self.respondida(e)
                if j == self.j:
                    capa[m > 0] = (0.65 * capa[m > 0] + 0.35 * np.array([0, 220, 255])).astype(np.uint8)
                    cv2.drawContours(capa, cont, -1, (0, 220, 255), 3)
                else:
                    cv2.drawContours(capa, cont, -1, (80, 200, 80) if hecho else (255, 180, 60), 1)
                etiqueta = e.get("fdi", "?" if e.get("no_identificable") else "")
                if e.get("contorno_incorrecto"):
                    etiqueta += " X"
                if etiqueta:
                    ys, xs = np.nonzero(m)
                    cx, cy = int(xs.mean()), int(ys.mean())
                    cv2.putText(capa, etiqueta, (cx - 18, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
                    cv2.putText(capa, etiqueta, (cx - 18, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 80), 2)
        for o in self.estado["omitidas"].get(self.radiografias[self.i], []):
            c = (int(o["x"] * ESCALA), int(o["y"] * ESCALA))
            cv2.drawMarker(base, c, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(base, o["fdi"] + " (omitida)", (c[0] + 10, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        if self.modo_omitida:
            c = (int(self.modo_omitida[0] * ESCALA), int(self.modo_omitida[1] * ESCALA))
            cv2.drawMarker(base, c, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 26, 2)

        lateral = np.full((base.shape[0], MINI + 20, 3), 40, np.uint8)
        for j, im in enumerate(self.serie):
            y0 = 10 + j * (MINI + 4)
            if y0 + MINI > lateral.shape[0]:
                break
            lateral[y0:y0 + MINI, 10:10 + MINI] = cv2.cvtColor(cv2.resize(im, (MINI, MINI)), cv2.COLOR_GRAY2BGR)
            color = (0, 220, 255) if j + 1 == self.k else (120, 120, 120)
            cv2.rectangle(lateral, (9, y0 - 1), (11 + MINI, y0 + MINI + 1), color, 2)
            cv2.putText(lateral, f"{j + 1}", (16, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        lienzo = np.hstack([base, lateral])

        barra = np.full((BARRA, lienzo.shape[1], 3), 25, np.uint8)
        r = self.radiografias[self.i]
        n_hechas = self.completas(r)
        txt1 = (f"Paciente {self.pacientes.index(self.pid) + 1}/{len(self.pacientes)}  |  radiografia {self.k} "
                f"({POSICIONES[self.k]})  |  pieza {self.j + 1}/{len(self.ids)}  |  numeradas {n_hechas}/{len(self.ids)}"
                f"  |  total {sum(self.completas(x) for x in self.radiografias)}/{len(self.piezas)}")
        prefijo = "Codigo de la pieza omitida: " if self.modo_omitida else "Codigo FDI: "
        txt2 = prefijo + (self.buffer or "_") + ("   " + self.mensaje if self.mensaje else "")
        cv2.putText(barra, txt1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        cv2.putText(barra, txt2, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
        return np.vstack([barra, lienzo])

    # --- acciones ---
    def ir_radiografia(self, paso: int) -> None:
        nuevo = self.i + paso
        if 0 <= nuevo < len(self.radiografias):
            self.guardar()
            self.i = nuevo
            self.cargar()
            self.mensaje = ""
        else:
            self.mensaje = "Fin de la muestra" if paso > 0 else "Primera radiografia"

    def confirmar(self) -> None:
        if self.buffer not in FDI_VALIDOS:
            self.mensaje = f"'{self.buffer}' no es un codigo FDI valido"
            self.buffer = ""
            return
        if self.modo_omitida:
            x, y = self.modo_omitida
            self.estado["omitidas"].setdefault(self.radiografias[self.i], []).append({"x": x, "y": y, "fdi": self.buffer})
            self.modo_omitida = None
            self.mensaje = f"Pieza omitida {self.buffer} marcada"
        else:
            e = self.respuesta(self.ids[self.j])
            e["fdi"] = self.buffer
            e.pop("no_identificable", None)
            self.siguiente_pendiente()
        self.buffer = ""
        self.guardar()

    def siguiente_pendiente(self) -> None:
        n = len(self.ids)
        for paso in range(1, n + 1):
            j = (self.j + paso) % n
            e = self.estado["piezas"].get(self.clave(self.ids[j]), {})
            if not self.respondida(e):
                self.j = j
                self.mensaje = ""
                return
        self.mensaje = "Radiografia completa: M para la siguiente"

    def clic(self, evento, x, y, flags, _param) -> None:
        if evento not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        xi, yi = int(x / ESCALA), int((y - BARRA) / ESCALA)
        if not (0 <= xi < self.img.shape[1] and 0 <= yi < self.img.shape[0]):
            return
        bajo = [j for j, i in enumerate(self.ids) if self.mascaras[i][yi, xi]]
        if evento == cv2.EVENT_LBUTTONDOWN and bajo:
            self.j, self.buffer, self.modo_omitida, self.mensaje = bajo[0], "", None, ""
        elif evento == cv2.EVENT_RBUTTONDOWN:
            if bajo:
                self.mensaje = "Ese punto ya tiene contorno: clic derecho solo sobre piezas sin contorno"
            else:
                self.modo_omitida, self.buffer, self.mensaje = (xi, yi), "", ""

    def tecla(self, t: int) -> bool:
        if t in (ord("q"), ord("Q"), 27):
            return False
        if ord("0") <= t <= ord("9"):
            self.buffer = (self.buffer + chr(t))[-2:]
        elif t == 8:
            self.buffer = self.buffer[:-1]
        elif t in (13, 10):
            self.confirmar()
        elif t in (ord("d"), ord("D"), 9):
            self.j, self.buffer = (self.j + 1) % len(self.ids), ""
        elif t in (ord("a"), ord("A")):
            self.j, self.buffer = (self.j - 1) % len(self.ids), ""
        elif t in (ord("n"), ord("N")) and not self.modo_omitida:
            e = self.respuesta(self.ids[self.j])
            e["no_identificable"] = True
            e.pop("fdi", None)
            self.siguiente_pendiente()
            self.guardar()
        elif t in (ord("x"), ord("X")) and not self.modo_omitida:
            e = self.respuesta(self.ids[self.j])
            e["contorno_incorrecto"] = not e.get("contorno_incorrecto", False)
            self.guardar()
        elif t in (ord("u"), ord("U")):
            lista = self.estado["omitidas"].get(self.radiografias[self.i], [])
            if lista:
                lista.pop()
                self.guardar()
        elif t in (ord("m"), ord("M")):
            self.ir_radiografia(1)
        elif t in (ord("b"), ord("B")):
            self.ir_radiografia(-1)
        elif t in (ord("h"), ord("H")):
            self.mostrar = not self.mostrar
        return True


def main() -> None:
    p = argparse.ArgumentParser(description="Numeracion FDI a ciegas de las piezas del ground truth.")
    p.add_argument("--paquete", type=Path, required=True, help="Carpeta del paquete (imagenes, mascaras, piezas.csv).")
    p.add_argument("--evaluador", required=True, help="Iniciales del evaluador (nombre del archivo de respuestas).")
    p.add_argument("--semilla-orden", type=int, default=None,
                   help="Presenta los pacientes en un orden aleatorio propio (por defecto, el orden del paquete).")
    args = p.parse_args()
    s = Sesion(args.paquete, args.evaluador, args.semilla_orden)
    cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
    def clic_seguro(*a):
        try:
            s.clic(*a)
        except Exception as e:
            s.mensaje = f"Error interno ({e.__class__.__name__}): avise al investigador"
            print(f"[aviso] {e!r}")
    cv2.setMouseCallback(VENTANA, clic_seguro)
    try:
        while True:
            try:
                cv2.imshow(VENTANA, s.dibujar())
            except Exception as e:  # un error de dibujo no debe cerrar la sesion
                s.mensaje = f"Error interno ({e.__class__.__name__}): avise al investigador"
                print(f"[aviso] {e!r}")
            t = cv2.waitKey(30)
            if t == -1:
                if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue
            try:
                if not s.tecla(t & 0xFF):
                    break
            except Exception as e:
                s.mensaje = f"Error interno ({e.__class__.__name__}): avise al investigador"
                print(f"[aviso] {e!r}")
    finally:
        s.guardar()
        s.exportar_csv()
        cv2.destroyAllWindows()
        print(f"Respuestas guardadas en {s.salida} y {s.salida.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
