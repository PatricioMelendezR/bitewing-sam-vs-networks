"""
Linea base de segmentacion por instancias (YOLO11-seg, Ultralytics) con el mismo ground truth,
la misma particion por paciente y la misma evaluacion por diente que las redes semanticas.

Subcomandos (desde la raiz del repositorio):
    preparar : exporta las radiografias individuales (positivas) y un poligono por pieza (formato YOLO).
    entrenar : ajusta yolo11m-seg (preentrenado en COCO) sin volteos ni mosaico.
    predecir : convierte las instancias predichas en un mapa de clases por radiografia (<pid>_<k>.png),
               que luego evalua evaluar_cnn.py --desde-pred.

    python -m bitewing.lineas_base.yolo_seg preparar --data-dir datos\\procesadas ^
        --annotations-dir datos\\procesadas\\segmentacion_sam_vith --gt-dir datos\\procesadas\\ground_truth ^
        --yolo-dir datos\\procesadas\\yolo
    python -m bitewing.lineas_base.yolo_seg entrenar --yolo-dir datos\\procesadas\\yolo
    python -m bitewing.lineas_base.yolo_seg predecir --yolo-dir datos\\procesadas\\yolo --split test
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.data_manager import PatientAnnotationStore
from bitewing.comun.fdi import CLASE_A_FDI, CODIGOS_FDI, FDI_A_CLASE

MODELO = "yolo11m-seg"


def preparar(args: argparse.Namespace) -> None:
    splits = json.loads((args.gt_dir / "splits.json").read_text(encoding="utf-8"))
    n_inst = 0
    for split in ("train", "val", "test"):
        d_img, d_lab = args.yolo_dir / "images" / split, args.yolo_dir / "labels" / split
        d_img.mkdir(parents=True, exist_ok=True)
        d_lab.mkdir(parents=True, exist_ok=True)
        for pid in sorted(splits[split]):
            store = PatientAnnotationStore(args.annotations_dir, pid)
            for k in (1, 2, 3, 4):
                nombre = f"{pid}_{k}"
                shutil.copyfile(args.data_dir / "individuales" / f"{nombre}.jpg", d_img / f"{nombre}.jpg")
                lineas = []
                for tooth in store.teeth_for_image(f"{nombre}.jpg"):
                    m = store.load_mask(tooth).astype(np.uint8)
                    h, w = m.shape
                    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    c = max(contornos, key=cv2.contourArea)  # mascaras limpias: una region principal
                    c = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2)
                    if len(c) < 3:
                        continue
                    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in c)
                    lineas.append(f"{FDI_A_CLASE[tooth['fdi']] - 1} {coords}")
                    n_inst += 1
                (d_lab / f"{nombre}.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    nombres = "\n".join(f"  {i}: '{fdi}'" for i, fdi in enumerate(CODIGOS_FDI))
    (args.yolo_dir / "dataset.yaml").write_text(
        f"path: {args.yolo_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{nombres}\n", encoding="utf-8")
    print(f"{n_inst} instancias exportadas en {args.yolo_dir}")


def entrenar(args: argparse.Namespace) -> None:
    pesos = args.yolo_dir / "runs" / args.nombre / "weights"
    if any(pesos.glob("*.pt")) and not args.sobrescribir:
        raise SystemExit(f"{pesos} ya tiene un modelo entrenado. Use otro --nombre o --sobrescribir.")
    from ultralytics import YOLO

    modelo = YOLO(f"checkpoints/{MODELO}.pt")  # pesos COCO; Ultralytics los descarga si faltan
    modelo.train(
        data=str(args.yolo_dir / "dataset.yaml"), epochs=args.epocas, imgsz=640, batch=args.lote, seed=42,
        deterministic=True, workers=6, project=str((args.yolo_dir / "runs").resolve()), name=args.nombre, exist_ok=True,
        fraction=args.fraccion,
        # sin volteos (intercambian lados y FDI) ni mosaico (mezcla radiografias); afin leve como las redes semanticas
        fliplr=0.0, flipud=0.0, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
        degrees=10.0, translate=0.05, scale=0.1, shear=0.0, perspective=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
        patience=args.epocas, plots=True,
    )


def predecir(args: argparse.Namespace) -> None:
    """Mapa de clases: una instancia por codigo FDI (la de mayor confianza); donde dos instancias se
    solapan prevalece la de mayor confianza."""
    from ultralytics import YOLO

    pesos = args.yolo_dir / "runs" / args.nombre / "weights" / "best.pt"
    modelo = YOLO(str(pesos))
    salida = args.yolo_dir / "predicciones" / f"{args.nombre}_{args.split}"
    salida.mkdir(parents=True, exist_ok=True)
    imagenes = sorted((args.yolo_dir / "images" / args.split).glob("*.jpg"))
    for i in range(0, len(imagenes), 16):
        for r in modelo.predict([str(p) for p in imagenes[i:i + 16]], imgsz=640, conf=args.conf, iou=0.7,
                                retina_masks=True, max_det=100, verbose=False):
            mapa = np.zeros(r.orig_shape, np.uint8)
            if r.masks is not None:
                clases = r.boxes.cls.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()
                mascaras = r.masks.data.cpu().numpy() > 0.5
                mejor: dict[int, int] = {}
                for j, c in enumerate(clases):
                    if c not in mejor or confs[j] > confs[mejor[c]]:
                        mejor[c] = j
                for j in sorted(mejor.values(), key=lambda j: confs[j]):  # la mas confiable se pinta al final
                    mapa[mascaras[j]] = FDI_A_CLASE[CLASE_A_FDI[clases[j] + 1]]
            cv2.imwrite(str(salida / (Path(r.path).stem + ".png")), mapa)
    print(f"{len(imagenes)} mapas en {salida}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("preparar")
    a.add_argument("--data-dir", type=Path, required=True)
    a.add_argument("--annotations-dir", type=Path, required=True)
    a.add_argument("--gt-dir", type=Path, required=True)
    a.add_argument("--yolo-dir", type=Path, required=True)
    b = sub.add_parser("entrenar")
    b.add_argument("--yolo-dir", type=Path, required=True)
    b.add_argument("--epocas", type=int, default=100)
    b.add_argument("--lote", type=int, default=8)
    b.add_argument("--fraccion", type=float, default=1.0, help="Fraccion del entrenamiento (solo pruebas).")
    b.add_argument("--nombre", default=MODELO)
    b.add_argument("--sobrescribir", action="store_true", help="Reemplaza un modelo ya entrenado con ese nombre.")
    c = sub.add_parser("predecir")
    c.add_argument("--yolo-dir", type=Path, required=True)
    c.add_argument("--nombre", default=MODELO, help="El mismo --nombre usado en entrenar.")
    c.add_argument("--split", default="test")
    c.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    {"preparar": preparar, "entrenar": entrenar, "predecir": predecir}[args.cmd](args)


if __name__ == "__main__":
    main()
