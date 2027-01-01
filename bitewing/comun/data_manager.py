"""
Gestion de datos: descubrimiento de imagenes preprocesadas y persistencia de
las anotaciones (mascaras PNG + JSON por paciente). Sin dependencias de SAM
ni de la interfaz grafica.

El ground truth se anota UNA sola vez sobre las radiografias individuales en
polaridad positiva; los lienzos 1x4/2x2 y los negativos se derivan de el
(ver `exportar_gt.py`).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
SCHEMA_VERSION = 2

# Nomenclatura de preprocesamiento_imagenes.py: individuales/<paciente>_<1-4>.jpg
_INDIVIDUAL_RE = re.compile(r"^(?P<pid>\d+)_(?P<idx>[1-4])$")


@dataclass(frozen=True)
class ImageEntry:
    patient_id: str
    image_index: int
    image_path: Path


def parse_individual_name(image_name: str) -> Optional[tuple[str, int]]:
    """'001_3.jpg' -> ('001', 3); None si no corresponde a una radiografia individual positiva."""
    match = _INDIVIDUAL_RE.match(Path(image_name).stem)
    if not match:
        return None
    return match["pid"], int(match["idx"])


def discover_images(root_dir: Path, extensions: tuple[str, ...] = IMAGE_EXTENSIONS) -> list[ImageEntry]:
    """
    Lista las radiografias individuales positivas (`individuales/001_1.jpg`).

    Lanza ValueError si la carpeta contiene archivos con otra nomenclatura
    (lienzos o negativos), ya que el ground truth solo se anota en individuales.
    """
    entries: list[ImageEntry] = []
    invalid: list[str] = []
    for path in sorted(Path(root_dir).iterdir()):
        if not (path.is_file() and path.suffix.lower() in extensions):
            continue
        parsed = parse_individual_name(path.name)
        if parsed is None:
            invalid.append(path.name)
        else:
            entries.append(ImageEntry(patient_id=parsed[0], image_index=parsed[1], image_path=path))

    if invalid:
        ejemplos = ", ".join(invalid[:5])
        raise ValueError(
            f"{len(invalid)} archivos no siguen el formato '<paciente>_<1-4>.jpg' (ej. {ejemplos}).\n"
            "El ground truth se anota solo en la carpeta 'individuales' (polaridad positiva); "
            "lienzos y negativos se generan despues con exportar_gt.py."
        )
    return entries


def bbox_from_mask(mask: np.ndarray) -> list[int]:
    """Bounding box [x, y, ancho, alto] de una mascara binaria."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


class PatientAnnotationStore:
    """
    Persiste, por paciente, un unico JSON con los dientes (FDI) anotados en cada
    radiografia: mascara PNG, bounding box, area y los prompts de SAM usados,
    de modo que cada mascara sea reproducible.
    """

    def __init__(self, output_root: Path, patient_id: str) -> None:
        self.output_root = Path(output_root)
        self.patient_id = patient_id
        self.patient_dir = self.output_root / patient_id
        self.json_path = self.patient_dir / f"{patient_id}_annotations.json"
        self.data = self._load()

    def _load(self) -> dict:
        if self.json_path.exists():
            with open(self.json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    f"{self.json_path} usa un formato de anotacion antiguo "
                    f"(schema_version={data.get('schema_version')}); se esperaba {SCHEMA_VERSION}."
                )
            return data
        return {
            "patient_id": self.patient_id,
            "schema_version": SCHEMA_VERSION,
            "images": {},
            "completed_images": [],
        }

    def _save(self) -> None:
        """Escritura atomica: un corte a mitad de guardado no deja el JSON corrupto."""
        self.patient_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.json_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, self.json_path)

    def _image_record(self, image_name: str) -> dict:
        return self.data["images"].get(image_name, {"image_size": None, "teeth": []})

    def teeth_for_image(self, image_name: str) -> list[dict]:
        return self._image_record(image_name)["teeth"]

    def has_tooth(self, image_name: str, fdi: str) -> bool:
        return any(t["fdi"] == fdi for t in self.teeth_for_image(image_name))

    def load_mask(self, tooth: dict) -> np.ndarray:
        mask = cv2.imread(str(self.output_root / tooth["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"No se encontro la mascara {tooth['mask_path']}")
        return mask > 127

    def is_completed(self, image_name: str) -> bool:
        return image_name in self.data["completed_images"]

    def mark_completed(self, image_name: str) -> None:
        """Marca una imagen como ya trabajada, para que una sesion futura la omita."""
        if image_name not in self.data["completed_images"]:
            self.data["completed_images"].append(image_name)
            self._save()

    def add_tooth(
        self,
        image_name: str,
        fdi: str,
        mask: np.ndarray,
        points: list[list[int]],
        labels: list[int],
        sam_score: float,
        sam_model: str,
    ) -> Path:
        """Guarda la mascara PNG del diente `fdi` (reemplaza si ya existia) y actualiza el JSON."""
        mask_dir = self.patient_dir / Path(image_name).stem
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_path = mask_dir / f"{fdi}_mask.png"
        guardar_mascara(mask_path, mask)

        record = self._image_record(image_name)
        record["image_size"] = [int(mask.shape[0]), int(mask.shape[1])]
        record["teeth"] = [t for t in record["teeth"] if t["fdi"] != fdi]
        tooth = {
            "fdi": fdi,
            "bbox": bbox_from_mask(mask),
            "area_px": int(mask.sum()),
            "mask_path": mask_path.relative_to(self.output_root).as_posix(),
            "sam_score": round(float(sam_score), 4),
            "sam_model": sam_model,
            "prompt_points": [[int(x), int(y)] for x, y in points],
            "prompt_labels": [int(l) for l in labels],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        record["teeth"].append(tooth)
        record["teeth"].sort(key=lambda t: t["fdi"])
        self.data["images"][image_name] = record

        self._save()
        return mask_path

    def delete_tooth(self, image_name: str, fdi: str) -> bool:
        record = self._image_record(image_name)
        tooth = next((t for t in record["teeth"] if t["fdi"] == fdi), None)
        if tooth is None:
            return False
        (self.output_root / tooth["mask_path"]).unlink(missing_ok=True)
        record["teeth"] = [t for t in record["teeth"] if t["fdi"] != fdi]
        self.data["images"][image_name] = record
        self._save()
        return True

    def overlaps(self, image_name: str, mask: np.ndarray, exclude_fdi: Optional[str] = None) -> list[tuple[str, int, float]]:
        """
        Solapamiento de `mask` con los dientes ya aprobados en la imagen.

        Returns:
            lista de (fdi, pixeles_solapados, fraccion_respecto_de_la_mascara_mas_pequena).
        """
        result = []
        for tooth in self.teeth_for_image(image_name):
            if tooth["fdi"] == exclude_fdi:
                continue
            other = self.load_mask(tooth)
            inter = int(np.logical_and(mask, other).sum())
            if inter:
                smaller = max(min(int(mask.sum()), int(other.sum())), 1)
                result.append((tooth["fdi"], inter, inter / smaller))
        return result


def guardar_mascara(path: Path, mask: np.ndarray) -> None:
    """Escribe la mascara como PNG 0/255. Si falla, lanza OSError y deja intacta la version anterior."""
    tmp_path = path.with_suffix(".tmp.png")
    if not cv2.imwrite(str(tmp_path), mask.astype(np.uint8) * 255):
        tmp_path.unlink(missing_ok=True)
        raise OSError(f"No se pudo guardar la mascara {path}")
    os.replace(tmp_path, path)


def iter_complete_patients(output_root: Path) -> Iterator[tuple[str, dict[int, list[tuple[dict, np.ndarray]]]]]:
    """
    Recorre las anotaciones y entrega solo los pacientes con sus 4 radiografias
    marcadas como completadas: (patient_id, {indice: [(registro_diente, mascara_bool), ...]}).
    """
    for json_path in sorted(Path(output_root).glob("*/*_annotations.json")):
        patient_id = json_path.parent.name
        store = PatientAnnotationStore(output_root, patient_id)

        by_index: dict[int, str] = {}
        for image_name in store.data["completed_images"]:
            parsed = parse_individual_name(image_name)
            if parsed is not None:
                by_index[parsed[1]] = image_name
        if sorted(by_index) != [1, 2, 3, 4]:
            continue

        yield patient_id, {
            idx: [(tooth, store.load_mask(tooth)) for tooth in store.teeth_for_image(name)]
            for idx, name in by_index.items()
        }


def list_incomplete_patients(output_root: Path) -> list[tuple[str, int]]:
    """Pacientes con anotacion iniciada pero sin las 4 radiografias completadas: (patient_id, n_completadas)."""
    result = []
    for json_path in sorted(Path(output_root).glob("*/*_annotations.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            done = {parse_individual_name(n) for n in json.load(f).get("completed_images", [])} - {None}
        if len(done) < 4:
            result.append((json_path.parent.name, len(done)))
    return result
