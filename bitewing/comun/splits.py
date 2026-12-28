"""
Particion train/val/test a nivel de PACIENTE, fija y compartida por las 6
configuraciones (individual/1x4/2x2 x positiva/negativa).

Se define una sola vez sobre todas las series del dataset (no solo las ya
anotadas), de modo que no cambie a medida que avanza la anotacion. Asi ninguna
radiografia, lienzo o negativo de un paciente de entrenamiento aparece en test.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


def pacientes_del_dataset(data_root: Path) -> list[str]:
    """IDs de paciente con serie completa, tomados de los lienzos 1x4 generados por el preprocesado."""
    carpeta = Path(data_root) / "lienzos_1x4"
    pacientes = sorted(p.name.split("_")[0] for p in carpeta.glob("*_1x4.*"))
    if not pacientes:
        raise FileNotFoundError(f"No se encontraron lienzos 1x4 en {carpeta}")
    return pacientes


def cargar_o_crear_splits(
    ruta_json: Path,
    data_root: Path,
    semilla: int = 42,
    proporciones: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, str]:
    """Devuelve {patient_id: 'train'|'val'|'test'}. Si `ruta_json` existe se reutiliza tal cual."""
    ruta_json = Path(ruta_json)
    if ruta_json.exists():
        with open(ruta_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        pacientes = pacientes_del_dataset(data_root)
        random.Random(semilla).shuffle(pacientes)
        n_train = round(proporciones[0] * len(pacientes))
        n_val = round(proporciones[1] * len(pacientes))
        data = {
            "semilla": semilla,
            "proporciones": dict(zip(SPLITS, proporciones)),
            "nivel": "paciente",
            "train": sorted(pacientes[:n_train]),
            "val": sorted(pacientes[n_train:n_train + n_val]),
            "test": sorted(pacientes[n_train + n_val:]),
        }
        ruta_json.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[SPLITS] Particion creada en {ruta_json}: "
              + ", ".join(f"{s}={len(data[s])}" for s in SPLITS))

    return {pid: split for split in SPLITS for pid in data[split]}
