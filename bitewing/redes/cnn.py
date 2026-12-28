"""
Piezas compartidas por el entrenamiento y la evaluacion de las redes de segmentacion
semantica (53 clases: fondo + 52 codigos FDI; 255 = ignorar).

Usa la misma geometria de configuraciones (layouts.py), la misma particion
(ground_truth/splits.json) y los mapas de etiquetas de exportar_gt.py, de modo que
las redes y SAM se entrenan y evaluan sobre exactamente los mismos pacientes y pixeles.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from bitewing.comun.fdi import CLASE_IGNORAR, FDI_A_CLASE
from bitewing.comun.layouts import CONFIGURACIONES, INDICES_RADIOGRAFIA, Configuracion

N_CLASES = len(FDI_A_CLASE) + 1          # 53
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
DE = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255

ARQUITECTURAS = {
    # nombre: (clase de segmentation_models_pytorch, codificador)
    "unet": ("Unet", "resnet34"),
    "deeplabv3plus": ("DeepLabV3Plus", "resnet34"),
    "segformer": ("Segformer", "mit_b2"),
}

# Lote por configuracion: mismos pixeles por lote (4 x 640^2 = 1 x 1280^2 = 1 x 640x2560)
# y, por tanto, el mismo numero de pasos por epoca en las seis configuraciones. Con 8 imagenes
# individuales la memoria superaba los 8 GB de la GPU y se desbordaba a la RAM compartida.
LOTE = {"individual": 4, "1x4": 1, "2x2": 1}


def crear_modelo(arquitectura: str, preentrenado: bool = True, norma: str = "bn") -> torch.nn.Module:
    """norma="bn": BatchNorm normal. norma="gn": control independiente del lote (lote 1 en los lienzos):
    BatchNorm congelada con las estadisticas de ImageNet en el codificador y GroupNorm en el decodificador."""
    import segmentation_models_pytorch as smp

    clase, codificador = ARQUITECTURAS[arquitectura]
    modelo = getattr(smp, clase)(encoder_name=codificador, encoder_weights="imagenet" if preentrenado else None,
                                 in_channels=3, classes=N_CLASES)
    if norma == "gn":
        _reemplazar_bn(modelo.encoder, congelar=True)
        _reemplazar_bn(modelo.decoder, congelar=False)
    return modelo


def _grupos(canales: int) -> int:
    return 32 if canales % 32 == 0 and canales >= 64 else max(1, canales // 4)


def _reemplazar_bn(modulo: torch.nn.Module, congelar: bool) -> None:
    from torchvision.ops import FrozenBatchNorm2d

    for nombre, hijo in modulo.named_children():
        if isinstance(hijo, torch.nn.BatchNorm2d):
            if congelar:
                nuevo = FrozenBatchNorm2d(hijo.num_features, eps=hijo.eps)
                for b in ("weight", "bias", "running_mean", "running_var"):
                    getattr(nuevo, b).copy_(getattr(hijo, b).detach())
            else:
                nuevo = torch.nn.GroupNorm(_grupos(hijo.num_features), hijo.num_features, eps=hijo.eps)
            setattr(modulo, nombre, nuevo)
        else:
            _reemplazar_bn(hijo, congelar)


def pacientes_split(gt_dir: Path, split: str) -> list[str]:
    datos = json.loads((Path(gt_dir) / "splits.json").read_text(encoding="utf-8"))
    return sorted(datos[split])


def ruta_mapa(gt_dir: Path, config: Configuracion, patient_id: str, indice: int | None) -> Path:
    nombre = f"{patient_id}_{config.nombre}.png" if config.es_lienzo else f"{patient_id}_{indice}.png"
    return Path(gt_dir) / "mascaras" / config.carpeta / nombre


def muestras(data_dir: Path, gt_dir: Path, config: Configuracion, polaridad: str,
             pacientes: list[str]) -> list[tuple[Path, Path, str, int | None]]:
    """(imagen, mapa de etiquetas, paciente, indice) de cada imagen de entrada de la configuracion."""
    salida = []
    for pid in pacientes:
        indices = [None] if config.es_lienzo else list(INDICES_RADIOGRAFIA)
        for k in indices:
            salida.append((config.ruta_imagen(data_dir, pid, polaridad, k), ruta_mapa(gt_dir, config, pid, k), pid, k))
    return salida


def a_tensor(imagen_gris: np.ndarray) -> torch.Tensor:
    """Gris uint8 (H, W) -> tensor (3, H, W) normalizado como ImageNet."""
    x = np.repeat(imagen_gris[..., None].astype(np.float32), 3, axis=2)
    x = (x - MEDIA) / DE
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class DatasetSegmentacion(Dataset):
    """Imagen de entrada (individual o lienzo) y su mapa de etiquetas, con aumento opcional.

    Aumento sin volteos: un volteo horizontal intercambia los lados derecho e izquierdo y
    dejaria las etiquetas FDI incoherentes con la imagen.
    """

    def __init__(self, items: list[tuple[Path, Path, str, int | None]], aumentar: bool) -> None:
        self.items = items
        self.aumentar = aumentar

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        ruta_img, ruta_mapa_, _, _ = self.items[i]
        img = cv2.imread(str(ruta_img), cv2.IMREAD_GRAYSCALE)
        mapa = cv2.imread(str(ruta_mapa_), cv2.IMREAD_UNCHANGED)
        if self.aumentar:
            img, mapa = aumentar(img, mapa)
        return a_tensor(img), torch.from_numpy(mapa.astype(np.int64))


def aumentar(img: np.ndarray, mapa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Afin leve (rotacion +-10 grados, escala 0,9-1,1, traslacion +-5 %) y brillo/contraste/gamma."""
    h, w = img.shape
    angulo = random.uniform(-10, 10)
    escala = random.uniform(0.9, 1.1)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala)
    m[:, 2] += (random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    # lo que entra desde fuera de la imagen no tiene etiqueta conocida: se ignora
    mapa = cv2.warpAffine(mapa, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=CLASE_IGNORAR)

    x = img.astype(np.float32) / 255
    x = np.clip((x - 0.5) * random.uniform(0.85, 1.15) + 0.5 + random.uniform(-0.1, 0.1), 0, 1)
    x = x ** random.uniform(0.8, 1.25)
    return (x * 255).astype(np.uint8), mapa


@torch.no_grad()
def predecir(modelo: torch.nn.Module, imagen_gris: np.ndarray, dispositivo: str) -> np.ndarray:
    """Mapa de clases (H, W) de una imagen de entrada completa."""
    x = a_tensor(imagen_gris)[None].to(dispositivo)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
        logits = modelo(x)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def dice_validacion(pred: torch.Tensor, gt: torch.Tensor, config: Configuracion) -> list[float]:
    """Dice por (radiografia, clase presente), excluyendo los pixeles 255: aproxima el Dice por diente."""
    valores = []
    for b in range(pred.shape[0]):
        for k in INDICES_RADIOGRAFIA if config.es_lienzo else (None,):
            if k is None:
                p, g = pred[b], gt[b]
            else:
                filas, cols = config.region(k)
                p, g = pred[b, filas, cols], gt[b, filas, cols]
            validos = g != CLASE_IGNORAR
            for c in torch.unique(g[validos]).tolist():
                if c == 0:
                    continue
                pc, gc = (p == c) & validos, g == c
                tp = (pc & gc).sum().item()
                valores.append(2 * tp / max(pc.sum().item() + gc.sum().item(), 1))
    return valores


def coseno_con_calentamiento(paso: int, total: int, calentamiento: int) -> float:
    if paso < calentamiento:
        return (paso + 1) / calentamiento
    progreso = (paso - calentamiento) / max(1, total - calentamiento)
    return 0.5 * (1 + math.cos(math.pi * progreso))


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


__all__ = ["ARQUITECTURAS", "CONFIGURACIONES", "DatasetSegmentacion", "LOTE", "N_CLASES", "crear_modelo",
           "dice_validacion", "muestras", "pacientes_split", "predecir", "ruta_mapa", "coseno_con_calentamiento",
           "fijar_semilla"]
