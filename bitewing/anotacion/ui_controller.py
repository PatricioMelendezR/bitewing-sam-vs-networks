"""
Interfaz grafica (OpenCV) para segmentacion semiautomatica de dientes con SAM.

Gestiona el mouse, el teclado y el overlay visual; toda la inferencia se
delega a `sam_engine.SAMSegmenter` y toda la persistencia a
`data_manager.PatientAnnotationStore`.

Criterios de anotacion del estudio:
  - Clases: solo dientes, nomenclatura FDI.
  - Dientes parciales en el borde de la radiografia: se anotan siempre.
  - Un diente visible en dos radiografias se anota en ambas.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from bitewing.comun.data_manager import ImageEntry, PatientAnnotationStore
from bitewing.comun.fdi import FDI_A_CLASE, validar_fdi
from bitewing.comun.sam_engine import SAMSegmenter

WINDOW_NAME = "Anotador Dental SAM - FDI"
WINDOW_SIZE = 900

COLOR_POSITIVE = (0, 255, 0)
COLOR_NEGATIVE = (0, 0, 255)
COLOR_MASK = (255, 200, 0)
COLOR_TEXT = (255, 255, 255)

# Solapamiento (sobre la mascara mas pequena) a partir del cual se pide confirmacion:
# un solapamiento proximal pequeno es esperable en la proyeccion bitewing; uno grande
# suele indicar que SAM invadio el diente vecino.
OVERLAP_CONFIRM_FRACTION = 0.15

KEY_ENTER = 13
KEY_SPACE = 32
KEY_UNDO = ord("z")
KEY_CLEAR = ord("c")
KEY_DELETE = ord("d")
KEY_EDIT = ord("e")
KEY_NEXT = ord("n")
KEY_BACK = ord("b")
KEY_TOGGLE = ord("h")
KEY_QUIT = ord("q")
KEY_ESC = 27


class InteractionState:
    """Estado mutable (puntos, mascara vigente) de la anotacion en curso para la imagen actual."""

    def __init__(self) -> None:
        self.points: list[list[int]] = []
        self.labels: list[int] = []
        self.current_mask: Optional[np.ndarray] = None
        self.current_score: float = 0.0
        self.dirty: bool = False
        self.editing_fdi: Optional[str] = None

    def load_prompts(self, tooth: dict) -> None:
        """Recarga los clics guardados de un diente para corregir su mascara."""
        self.clear()
        self.points = [list(p) for p in tooth["prompt_points"]]
        self.labels = list(tooth["prompt_labels"])
        self.editing_fdi = tooth["fdi"]
        self.dirty = True

    def add_point(self, x: int, y: int, label: int) -> None:
        self.points.append([x, y])
        self.labels.append(label)
        self.dirty = True

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self.labels.pop()
            self.dirty = True

    def clear(self) -> None:
        self.points.clear()
        self.labels.clear()
        self.current_mask = None
        self.current_score = 0.0
        self.dirty = False
        self.editing_fdi = None

    def has_points(self) -> bool:
        return len(self.points) > 0


def _mouse_callback(event: int, x: int, y: int, flags: int, state: InteractionState) -> None:
    if event == cv2.EVENT_LBUTTONDOWN:
        state.add_point(x, y, 1)
    elif event == cv2.EVENT_RBUTTONDOWN:
        state.add_point(x, y, 0)


# ---------------------------------------------------------------------------
# Dialogos (tkinter, con la terminal como respaldo)
# ---------------------------------------------------------------------------

def _tk_root():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return root


def _ask_string(title: str, prompt: str, initial: Optional[str] = None) -> Optional[str]:
    try:
        from tkinter import simpledialog

        root = _tk_root()
        value = simpledialog.askstring(title, prompt, parent=root, initialvalue=initial)
        root.destroy()
    except Exception:
        value = input(f"{prompt} ").strip() or None
    return (value.strip() or None) if value is not None else None


def _confirm(title: str, message: str) -> bool:
    try:
        from tkinter import messagebox

        root = _tk_root()
        answer = messagebox.askyesno(title, message, parent=root)
        root.destroy()
        return bool(answer)
    except Exception:
        return input(f"{message} (s/n): ").strip().lower() == "s"


def _ask_fdi_code(
    prompt: str = "Ingrese el numero de diente FDI (ej. 24, 36):", initial: Optional[str] = None
) -> Optional[str]:
    """Pide un codigo FDI hasta que sea valido o el usuario cancele."""
    message = prompt
    while True:
        code = _ask_string("Nomenclatura FDI", message, initial)
        if code is None:
            return None
        warning = validar_fdi(code)
        if warning is None:
            return code
        message = f"{warning}\n\n{prompt}"


# ---------------------------------------------------------------------------
# Dibujo
# ---------------------------------------------------------------------------

def _color_for_fdi(fdi: str) -> tuple[int, int, int]:
    """Color estable por diente (el mismo FDI siempre tiene el mismo color)."""
    hue = (FDI_A_CLASE[fdi] * 47) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _put_text(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.5) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _build_approved_layer(store: PatientAnnotationStore, image_name: str) -> list[dict]:
    """Precalcula contornos y posicion de etiqueta de los dientes aprobados (se recalcula solo al cambiar)."""
    layer = []
    for tooth in store.teeth_for_image(image_name):
        mask = store.load_mask(tooth).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        moments = cv2.moments(mask, binaryImage=True)
        if moments["m00"]:
            anchor = (int(moments["m10"] / moments["m00"]) - 8, int(moments["m01"] / moments["m00"]) + 5)
        else:
            anchor = (tooth["bbox"][0], tooth["bbox"][1])
        layer.append({"fdi": tooth["fdi"], "contours": contours, "anchor": anchor})
    return layer


def _draw_overlay(
    image_bgr: np.ndarray,
    state: InteractionState,
    approved_layer: list[dict],
    show_approved: bool,
    header: str,
    nota: Optional[str] = None,
) -> np.ndarray:
    overlay = image_bgr.copy()

    if show_approved:
        for item in approved_layer:
            color = _color_for_fdi(item["fdi"])
            cv2.drawContours(overlay, item["contours"], -1, color, 1, cv2.LINE_AA)
            _put_text(overlay, item["fdi"], item["anchor"], color)

    if state.current_mask is not None:
        color_layer = np.zeros_like(overlay)
        color_layer[state.current_mask] = COLOR_MASK
        overlay = cv2.addWeighted(overlay, 1.0, color_layer, 0.45, 0)

    for (x, y), label in zip(state.points, state.labels):
        color = COLOR_POSITIVE if label == 1 else COLOR_NEGATIVE
        cv2.circle(overlay, (x, y), 4, color, -1, lineType=cv2.LINE_AA)

    status = f"score SAM: {state.current_score:.2f}" if state.current_mask is not None else "sin mascara"
    _put_text(overlay, header, (8, 18), COLOR_TEXT)
    _put_text(overlay, status, (8, 38), COLOR_TEXT)
    for i, linea in enumerate(nota.split(" | ") if nota else []):
        _put_text(overlay, linea, (8, 58 + 20 * i), (0, 255, 255))
    return overlay


def _print_controls() -> None:
    print("\n=== Controles ===")
    print("Clic izquierdo : punto positivo (incluir en la mascara)")
    print("Clic derecho   : punto negativo (excluir de la mascara)")
    print("Z              : deshacer ultimo punto")
    print("C              : limpiar puntos/mascara actual")
    print("Enter / Espacio: aprobar mascara -> pedir codigo FDI")
    print("E              : editar un diente aprobado (recarga sus clics; tambien permite corregir el FDI)")
    print("D              : borrar un diente ya aprobado")
    print("H              : mostrar/ocultar dientes aprobados")
    print("N              : marcar imagen como completada y pasar a la siguiente")
    print("B              : volver a la imagen anterior (sin marcarla)")
    print("Q / Esc        : salir (el avance queda guardado)")
    print("\nCriterios: solo dientes FDI | parciales en el borde SIEMPRE se anotan | "
          "un diente visible en dos radiografias se anota en ambas\n")


# ---------------------------------------------------------------------------
# Acciones
# ---------------------------------------------------------------------------

def _approve_current_mask(sam: SAMSegmenter, store: PatientAnnotationStore, image_name: str, state: InteractionState) -> bool:
    """Pide el FDI, valida reemplazos/solapamientos y guarda. Devuelve True si se guardo."""
    fdi = _ask_fdi_code(initial=state.editing_fdi)
    if fdi is None:
        print("[AVISO] Etiquetado cancelado.")
        return False

    if fdi != state.editing_fdi and store.has_tooth(image_name, fdi) and not _confirm(
        "Diente ya anotado", f"El diente {fdi} ya esta anotado en esta radiografia.\n¿Reemplazar su mascara?"
    ):
        return False

    overlaps = [
        o for o in store.overlaps(image_name, state.current_mask, exclude_fdi=fdi)
        if o[0] != state.editing_fdi  # al renombrar, la version anterior del mismo diente no cuenta
    ]
    for other_fdi, px, frac in overlaps:
        print(f"  [SOLAPAMIENTO] {fdi} vs {other_fdi}: {px} px ({frac:.0%} de la mascara menor)")
    worst = max(overlaps, key=lambda o: o[2], default=None)
    if worst and worst[2] >= OVERLAP_CONFIRM_FRACTION and not _confirm(
        "Solapamiento alto",
        f"La mascara se superpone un {worst[2]:.0%} con el diente {worst[0]}.\n"
        "Puede indicar que SAM invadio el diente vecino.\n¿Guardar de todas formas?",
    ):
        return False

    mask_path = store.add_tooth(
        image_name, fdi, state.current_mask, state.points, state.labels, state.current_score, sam.model_name,
    )
    if state.editing_fdi and fdi != state.editing_fdi:  # al final: si el guardado falla, el diente original se conserva
        store.delete_tooth(image_name, state.editing_fdi)
        print(f"  -> Diente {state.editing_fdi} renombrado a {fdi}.")
    print(f"  -> Diente {fdi} guardado en {mask_path}")
    return True


def _start_edit(store: PatientAnnotationStore, image_name: str, state: InteractionState) -> None:
    existing = [t["fdi"] for t in store.teeth_for_image(image_name)]
    if not existing:
        print("[AVISO] No hay dientes aprobados en esta radiografia.")
        return
    fdi = _ask_string("Editar diente", f"Dientes anotados: {', '.join(existing)}\n¿Que diente desea editar?")
    tooth = next((t for t in store.teeth_for_image(image_name) if t["fdi"] == fdi), None)
    if tooth is None:
        if fdi is not None:
            print(f"[AVISO] El diente '{fdi}' no esta anotado en esta radiografia.")
        return
    state.load_prompts(tooth)
    print(f"  Editando diente {fdi}: agrega/quita puntos (Z deshace) y aprueba con Enter "
          f"(puedes cambiar el numero FDI si estaba mal etiquetado).")


def _delete_tooth(store: PatientAnnotationStore, image_name: str) -> bool:
    existing = [t["fdi"] for t in store.teeth_for_image(image_name)]
    if not existing:
        print("[AVISO] No hay dientes aprobados en esta radiografia.")
        return False
    fdi = _ask_string("Borrar diente", f"Dientes anotados: {', '.join(existing)}\n¿Que diente desea borrar?")
    if fdi is None:
        return False
    if store.delete_tooth(image_name, fdi):
        print(f"  -> Diente {fdi} borrado.")
        return True
    print(f"[AVISO] El diente '{fdi}' no esta anotado en esta radiografia.")
    return False


def run_annotation_ui(
    sam: SAMSegmenter,
    image_entries: list[ImageEntry],
    output_root: Path,
    resume: bool = True,
    max_patients: Optional[int] = None,
    notas: Optional[dict[str, str]] = None,
) -> list[str]:
    """Bucle principal: recorre las imagenes y coordina mouse/teclado con la inferencia SAM.

    Devuelve las radiografias que se dieron por terminadas con N en esta sesion.
    """
    _print_controls()
    pasadas: list[str] = []

    store_cache: dict[str, PatientAnnotationStore] = {}
    for patient_id in dict.fromkeys(e.patient_id for e in image_entries):
        store_cache[patient_id] = PatientAnnotationStore(output_root, patient_id)

    if resume:
        total = len(image_entries)
        image_entries = [
            e for e in image_entries
            if not store_cache[e.patient_id].is_completed(e.image_path.name)
        ]
        omitidas = total - len(image_entries)
        if omitidas:
            print(f"[RESUME] Se omiten {omitidas} imagenes ya marcadas como completadas.")

    if max_patients is not None:
        lote = set(list(dict.fromkeys(e.patient_id for e in image_entries))[:max_patients])
        image_entries = [e for e in image_entries if e.patient_id in lote]
        if lote:
            print(f"[LOTE] Pacientes de esta sesion: {', '.join(sorted(lote))}")

    if not image_entries:
        print("No quedan imagenes pendientes por anotar.")
        return pasadas

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_SIZE, WINDOW_SIZE)

    state = InteractionState()
    cv2.setMouseCallback(WINDOW_NAME, _mouse_callback, state)
    show_approved = True

    idx = 0
    while idx < len(image_entries):
        entry = image_entries[idx]
        image_bgr = cv2.imread(str(entry.image_path))
        if image_bgr is None:
            print(f"[AVISO] No se pudo leer {entry.image_path}, se omite.")
            idx += 1
            continue

        sam.reset()
        sam.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        state.clear()

        store = store_cache[entry.patient_id]
        image_name = entry.image_path.name
        approved_layer = _build_approved_layer(store, image_name)

        print(f"[{idx + 1}/{len(image_entries)}] Paciente {entry.patient_id} - {image_name}")

        step = 0
        while step == 0:
            if state.dirty:
                if state.has_points():
                    state.current_mask, state.current_score = sam.predict(np.array(state.points), np.array(state.labels))
                else:
                    state.current_mask, state.current_score = None, 0.0
                state.dirty = False

            teeth = " ".join(item["fdi"] for item in approved_layer) or "-"
            header = f"[{idx + 1}/{len(image_entries)}] {image_name} | dientes: {teeth}"
            if state.editing_fdi:
                header += f" | EDITANDO {state.editing_fdi}"
            cv2.imshow(WINDOW_NAME, _draw_overlay(image_bgr, state, approved_layer, show_approved, header,
                                                    (notas or {}).get(image_name)))
            key = cv2.waitKey(20) & 0xFF

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                print("Ventana cerrada. Sesion finalizada (el avance queda guardado).")
                return pasadas

            if key in (KEY_ENTER, KEY_SPACE):
                if state.current_mask is None:
                    print("[AVISO] No hay mascara para aprobar. Agrega al menos un punto.")
                elif _approve_current_mask(sam, store, image_name, state):
                    approved_layer = _build_approved_layer(store, image_name)
                    state.clear()

            elif key == KEY_UNDO:
                state.undo()

            elif key == KEY_CLEAR:
                state.clear()

            elif key == KEY_EDIT:
                _start_edit(store, image_name, state)

            elif key == KEY_DELETE:
                if _delete_tooth(store, image_name):
                    approved_layer = _build_approved_layer(store, image_name)

            elif key == KEY_TOGGLE:
                show_approved = not show_approved

            elif key == KEY_NEXT:
                if approved_layer or _confirm(
                    "Sin dientes", "No hay dientes anotados en esta radiografia.\n¿Marcarla como completada igualmente?"
                ):
                    store.mark_completed(image_name)
                    if image_name not in pasadas:
                        pasadas.append(image_name)
                    step = 1

            elif key == KEY_BACK:
                if idx == 0:
                    print("[AVISO] Ya estas en la primera imagen de la sesion.")
                else:
                    step = -1

            elif key in (KEY_QUIT, KEY_ESC):
                cv2.destroyAllWindows()
                print("Sesion finalizada por el usuario (el avance queda guardado).")
                return pasadas

        idx += step

    cv2.destroyAllWindows()
    print("Todas las imagenes fueron procesadas.")
    return pasadas

