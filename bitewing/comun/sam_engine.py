"""
Motor de inferencia SAM (Segment Anything Model).

Aisla la carga del modelo, la gestion de VRAM/CUDA y la prediccion de mascaras
por puntos o por caja, sin ninguna dependencia de OpenCV ni de la interfaz de usuario.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:
    from segment_anything import SamPredictor, sam_model_registry
except ImportError as exc:
    raise ImportError(
        "El paquete 'segment-anything' no esta instalado. Instalalo con:\n"
        "  pip install git+https://github.com/facebookresearch/segment-anything.git"
    ) from exc


class SAMSegmenter:
    """Envuelve SamPredictor: carga del checkpoint y prediccion por puntos positivos/negativos o caja."""

    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "vit_h",
        device: Optional[str] = None,
        use_fp16: bool = True,
    ) -> None:
        checkpoint_path_p = Path(checkpoint_path)
        if not checkpoint_path_p.exists():
            raise FileNotFoundError(f"No se encontro el checkpoint de SAM en: {checkpoint_path_p}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            print("[SAM][AVISO] Ejecutando en CPU: cada imagen tardara varios segundos. "
                  "Verifica que PyTorch tenga soporte CUDA (torch.cuda.is_available()).")
        # Media precision via autocast: convertir el modelo con .half() rompe el prompt encoder
        # (mezcla float32/float16 en la codificacion posicional de los puntos).
        self.use_fp16 = use_fp16 and self.device == "cuda"
        self.model_name = f"sam_{model_type}"

        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path_p))
        sam.to(device=self.device)
        sam.eval()

        self.model = sam
        self.predictor = SamPredictor(sam)
        self._image_loaded = False

        print(
            f"[SAM] Modelo '{model_type}' cargado en '{self.device}'"
            f"{' (fp16 autocast)' if self.use_fp16 else ''}."
        )

    def _autocast(self):
        if self.use_fp16:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def set_image(self, image: np.ndarray) -> None:
        """Calcula y cachea el embedding de la imagen actual (una sola vez por imagen). Acepta gris o RGB."""
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        with torch.inference_mode(), self._autocast():
            self.predictor.set_image(image)
        self._image_loaded = True

    def predict(
        self,
        points: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        box: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], float]:
        """
        Genera una mascara a partir de puntos y/o una caja.

        Args:
            points: array (N, 2) con coordenadas (x, y) en pixeles de la imagen.
            labels: array (N,) con 1 = incluir, 0 = excluir.
            box: array (4,) [x0, y0, x1, y1] en pixeles.

        Con un unico punto (prompt ambiguo) se piden 3 mascaras y se elige la de mayor
        score; con varios puntos o caja se pide una sola, como recomienda SAM.

        Returns:
            (mascara_binaria_bool, score) o (None, 0.0) si no hay prompt o imagen cargada.
        """
        has_points = points is not None and len(points) > 0
        if not self._image_loaded or (not has_points and box is None):
            return None, 0.0

        multimask = has_points and len(points) == 1 and box is None
        with torch.inference_mode(), self._autocast():
            masks, scores, _ = self.predictor.predict(
                point_coords=points.astype(np.float32) if has_points else None,
                point_labels=labels.astype(np.int32) if has_points else None,
                box=box.astype(np.float32) if box is not None else None,
                multimask_output=multimask,
            )
        best_idx = int(np.argmax(scores))
        return masks[best_idx], float(scores[best_idx])

    def reset(self) -> None:
        """Libera el estado interno del predictor antes de cargar una nueva imagen."""
        self.predictor.reset_image()
        self._image_loaded = False
