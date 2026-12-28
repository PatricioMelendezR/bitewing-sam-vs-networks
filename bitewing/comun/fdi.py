"""
Nomenclatura FDI: validacion de codigos y mapeo a indices de clase contiguos
(necesarios para los mapas de etiquetas que consume una CNN de segmentacion).
"""
from __future__ import annotations

import re
from typing import Optional

PERMANENTES = [f"{q}{p}" for q in (1, 2, 3, 4) for p in range(1, 9)]
DECIDUOS = [f"{q}{p}" for q in (5, 6, 7, 8) for p in range(1, 6)]
CODIGOS_FDI = PERMANENTES + DECIDUOS

CLASE_FONDO = 0
CLASE_IGNORAR = 255  # pixeles excluidos de la perdida y de las metricas (p. ej. solapamientos)

# 11..48 -> 1..32 ; 51..85 -> 33..52
FDI_A_CLASE = {fdi: i + 1 for i, fdi in enumerate(CODIGOS_FDI)}
CLASE_A_FDI = {clase: fdi for fdi, clase in FDI_A_CLASE.items()}


def validar_fdi(code: str) -> Optional[str]:
    """Devuelve un mensaje de aviso si el codigo no es un FDI valido, o None si es valido."""
    if not re.fullmatch(r"[1-8][1-8]", code):
        return f"'{code}' no tiene formato FDI valido (2 digitos, cada uno entre 1 y 8)."
    if code not in FDI_A_CLASE:
        return f"'{code}': el cuadrante {code[0]} (denticion decidua) solo admite posiciones 1-5."
    return None
