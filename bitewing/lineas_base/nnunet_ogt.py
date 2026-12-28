"""
Linea base nnU-Net v2 (2D) con el mismo ground truth, la misma particion por paciente y la misma
evaluacion por diente que las demas redes.

Cambios respecto de la configuracion por defecto, necesarios para la numeracion FDI:
  - sin volteos en entrenamiento ni en inferencia (un volteo intercambia los lados derechos e izquierdos);
  - rotacion de +-10 grados en vez de +-180 (con parches cuadrados, nnU-Net rota hasta 180 grados,
    lo que confunde la arcada superior con la inferior);
  - una sola particion train/val, la de splits.json, en vez de la validacion cruzada en 5 pliegues;
  - numero de epocas reducido (--epocas; 250 iteraciones por epoca, como nnU-Net).
Los pixeles solapados (255) se declaran como etiqueta "ignore".

Subcomandos (desde la raiz del repositorio):
    preparar  : escribe nnUNet_raw/Dataset501_Bitewing, instala el entrenador y fija la particion.
    entrenar  : plan + preprocesamiento + entrenamiento del pliegue 0 (configuracion 2d).
    predecir  : predice el split de test y deja <pid>_<k>.png para evaluar_cnn.py --desde-pred.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from bitewing.comun.fdi import CLASE_IGNORAR, CODIGOS_FDI

DATASET_ID, DATASET = 501, "Dataset501_Bitewing"
TRAINER = "nnUNetTrainer_OGT"
IGNORAR = len(CODIGOS_FDI) + 1  # 53: nnU-Net exige que "ignore" sea la etiqueta mas alta

CODIGO_TRAINER = '''import numpy as np
import torch

from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_OGT(nnUNetTrainer):
    """Sin volteos, rotacion +-10 grados y EPOCAS epocas (bitewings con numeracion FDI)."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = EPOCAS

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        _, do_dummy_2d_data_aug, _, _ = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        rotacion = (-10. / 360 * 2. * np.pi, 10. / 360 * 2. * np.pi)
        patch_size = self.configuration_manager.patch_size
        initial_patch_size = get_patch_size(patch_size[-len(patch_size):], rotacion, rotacion, rotacion, (0.85, 1.25))
        self.inference_allowed_mirroring_axes = None
        return rotacion, do_dummy_2d_data_aug, initial_patch_size, None
'''


def entorno(raiz: Path) -> dict:
    env = dict(os.environ)
    for k, sub in (("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"), ("nnUNet_results", "results")):
        env[k] = str((raiz / sub).resolve())
        (raiz / sub).mkdir(parents=True, exist_ok=True)
    env.setdefault("nnUNet_n_proc_DA", "6")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def caso(pid: str, k: int) -> str:
    return f"bw_{pid}_{k}"


def preparar(args: argparse.Namespace) -> None:
    splits = json.loads((args.gt_dir / "splits.json").read_text(encoding="utf-8"))
    base = args.nnunet_dir / "raw" / DATASET
    for d in ("imagesTr", "labelsTr", "imagesTs"):
        (base / d).mkdir(parents=True, exist_ok=True)
    n = 0
    for split in ("train", "val", "test"):
        for pid in sorted(splits[split]):
            for k in (1, 2, 3, 4):
                img = cv2.imread(str(args.data_dir / "individuales" / f"{pid}_{k}.jpg"), cv2.IMREAD_GRAYSCALE)
                if split == "test":
                    cv2.imwrite(str(base / "imagesTs" / f"{caso(pid, k)}_0000.png"), img)
                    continue
                cv2.imwrite(str(base / "imagesTr" / f"{caso(pid, k)}_0000.png"), img)
                mapa = cv2.imread(str(args.gt_dir / "mascaras" / "individuales" / f"{pid}_{k}.png"), cv2.IMREAD_UNCHANGED)
                mapa = mapa.copy()
                mapa[mapa == CLASE_IGNORAR] = IGNORAR
                cv2.imwrite(str(base / "labelsTr" / f"{caso(pid, k)}.png"), mapa)
                n += 1
    etiquetas = {"background": 0, **{fdi: i + 1 for i, fdi in enumerate(CODIGOS_FDI)}, "ignore": IGNORAR}
    (base / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "gray"}, "labels": etiquetas, "numTraining": n, "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO"}, indent=2), encoding="utf-8")
    # particion fija: un solo pliegue con train/val de splits.json
    pre = args.nnunet_dir / "preprocessed" / DATASET
    pre.mkdir(parents=True, exist_ok=True)
    pliegue = [{"train": [caso(p, k) for p in sorted(splits["train"]) for k in (1, 2, 3, 4)],
                "val": [caso(p, k) for p in sorted(splits["val"]) for k in (1, 2, 3, 4)]}]
    (pre / "splits_final.json").write_text(json.dumps(pliegue, indent=1), encoding="utf-8")
    instalar_trainer(args.epocas)
    print(f"{n} casos de entrenamiento/validacion y {4 * len(splits['test'])} de test en {base}")


def instalar_trainer(epocas: int) -> None:
    import nnunetv2

    destino = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "variants" / f"{TRAINER}.py"
    destino.write_text(CODIGO_TRAINER.replace("EPOCAS", str(epocas)), encoding="utf-8")


def ejecutar(cmd: list[str], env: dict) -> None:
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def entrenar(args: argparse.Namespace) -> None:
    env = entorno(args.nnunet_dir)
    scripts = Path(sys.executable).parent
    instalar_trainer(args.epocas)
    if not (args.nnunet_dir / "preprocessed" / DATASET / "nnUNetPlans.json").exists():
        ejecutar([sys.executable, "-c", "from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import "
                  "plan_and_preprocess_entry; plan_and_preprocess_entry()", "-d", str(DATASET_ID), "-c", "2d",
                  "--verify_dataset_integrity", "-np", "6"], env)
    cmd = [sys.executable, "-c", "from nnunetv2.run.run_training import run_training_entry; run_training_entry()",
           str(DATASET_ID), "2d", "0", "-tr", TRAINER]
    if (args.nnunet_dir / "results" / DATASET / f"{TRAINER}__nnUNetPlans__2d" / "fold_0" / "checkpoint_latest.pth").exists():
        cmd.append("--c")
    ejecutar(cmd, env)


def predecir(args: argparse.Namespace) -> None:
    env = entorno(args.nnunet_dir)
    crudo = args.nnunet_dir / "predicciones" / "crudo"
    ejecutar([sys.executable, "-c", "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; "
              "predict_entry_point()", "-i", str(args.nnunet_dir / "raw" / DATASET / "imagesTs"), "-o", str(crudo),
              "-d", str(DATASET_ID), "-c", "2d", "-f", "0", "-tr", TRAINER, "-chk", "checkpoint_best.pth",
              "--disable_tta", "-npp", "2", "-nps", "2"], env)
    salida = args.nnunet_dir / "predicciones" / "nnunet_2d_test"
    salida.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in crudo.glob("bw_*.png"):
        mapa = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        mapa[mapa == IGNORAR] = 0
        cv2.imwrite(str(salida / (p.stem[3:] + ".png")), mapa.astype(np.uint8))
        n += 1
    print(f"{n} mapas en {salida}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for nombre in ("preparar", "entrenar", "predecir"):
        s = sub.add_parser(nombre)
        s.add_argument("--nnunet-dir", type=Path, required=True)
        s.add_argument("--epocas", type=int, default=100)
        if nombre == "preparar":
            s.add_argument("--data-dir", type=Path, required=True)
            s.add_argument("--gt-dir", type=Path, required=True)
    args = p.parse_args()
    {"preparar": preparar, "entrenar": entrenar, "predecir": predecir}[args.cmd](args)


if __name__ == "__main__":
    main()
