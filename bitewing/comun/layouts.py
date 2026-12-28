"""
Geometria de las configuraciones de entrada generadas por `preprocesamiento_imagenes.py`.

Los lienzos son la concatenacion exacta (pixel a pixel) de las radiografias
individuales de 640x640, por lo que una mascara anotada sobre la radiografia k
se traslada al lienzo sumando el offset de esa radiografia, sin reinterpolar.

    1x4  (640 x 2560):  [1][2][3][4]
    2x2  (1280 x 1280): [1][2]   fila superior: cuadrantes derechos
                        [3][4]   fila inferior: cuadrantes izquierdos
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

TAMANO_TILE = 640
INDICES_RADIOGRAFIA = (1, 2, 3, 4)
POLARIDADES = ("pos", "neg")


@dataclass(frozen=True)
class Configuracion:
    nombre: str
    carpeta: str
    alto: int
    ancho: int
    offsets: dict[int, tuple[int, int]]  # indice de radiografia -> (fila, columna) de su esquina superior izquierda

    @property
    def es_lienzo(self) -> bool:
        return self.nombre != "individual"

    def entradas(self) -> list[tuple[int, ...]]:
        """Radiografias contenidas en cada imagen de entrada de esta configuracion."""
        if self.es_lienzo:
            return [INDICES_RADIOGRAFIA]
        return [(k,) for k in INDICES_RADIOGRAFIA]

    def carpeta_polaridad(self, polaridad: str) -> str:
        return self.carpeta + ("_neg" if polaridad == "neg" else "")

    def nombre_archivo(self, patient_id: str, polaridad: str, indice: int | None = None, ext: str = ".jpg") -> str:
        sufijo = "_neg" if polaridad == "neg" else ""
        if self.es_lienzo:
            return f"{patient_id}_{self.nombre}{sufijo}{ext}"
        return f"{patient_id}_{indice}{sufijo}{ext}"

    def ruta_imagen(self, data_root: Path, patient_id: str, polaridad: str, indice: int | None = None) -> Path:
        return Path(data_root) / self.carpeta_polaridad(polaridad) / self.nombre_archivo(patient_id, polaridad, indice)

    def region(self, indice: int) -> tuple[slice, slice]:
        """Slices (filas, columnas) que ocupa la radiografia `indice` dentro de la imagen de entrada."""
        f, c = self.offsets[indice]
        return slice(f, f + TAMANO_TILE), slice(c, c + TAMANO_TILE)

    def shape_entrada(self) -> tuple[int, int]:
        return (self.alto, self.ancho) if self.es_lienzo else (TAMANO_TILE, TAMANO_TILE)

    def escala_sam(self) -> float:
        """Factor de reescalado que aplica SAM (lado mayor -> 1024 px). Covariable de resolucion efectiva."""
        return 1024 / max(self.shape_entrada())


CONFIGURACIONES: dict[str, Configuracion] = {
    "individual": Configuracion(
        "individual", "individuales", TAMANO_TILE, TAMANO_TILE,
        {k: (0, 0) for k in INDICES_RADIOGRAFIA},
    ),
    "1x4": Configuracion(
        "1x4", "lienzos_1x4", TAMANO_TILE, 4 * TAMANO_TILE,
        {1: (0, 0), 2: (0, TAMANO_TILE), 3: (0, 2 * TAMANO_TILE), 4: (0, 3 * TAMANO_TILE)},
    ),
    "2x2": Configuracion(
        "2x2", "lienzos_2x2", 2 * TAMANO_TILE, 2 * TAMANO_TILE,
        {1: (0, 0), 2: (0, TAMANO_TILE), 3: (TAMANO_TILE, 0), 4: (TAMANO_TILE, TAMANO_TILE)},
    ),
}


def pegar_en_entrada(config: Configuracion, indice: int, tile: np.ndarray, fill=0) -> np.ndarray:
    """Coloca un array de 640x640 (mascara o mapa) en su posicion dentro de la imagen de entrada."""
    salida = np.full(config.shape_entrada(), fill, dtype=tile.dtype)
    salida[config.region(indice)] = tile
    return salida
