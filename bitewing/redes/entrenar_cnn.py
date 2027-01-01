"""
Entrena una red de segmentacion semantica por pieza (53 clases) en una configuracion de entrada.

Perdida: entropia cruzada + Dice multiclase, ambas ignorando los pixeles 255 (solapamientos
proximales y bordes introducidos por el aumento). AdamW, coseno con calentamiento, bfloat16.
Se conserva el modelo con mejor Dice de validacion (por radiografia y clase presente).

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.redes.entrenar_cnn --arquitectura unet --config individual --polaridad pos ^
        --data-dir datos\\procesadas --gt-dir datos\\procesadas\\ground_truth ^
        --output-dir datos\\procesadas\\cnn
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bitewing.redes.cnn import (ARQUITECTURAS, CONFIGURACIONES, LOTE, DatasetSegmentacion, coseno_con_calentamiento, crear_modelo,
                 dice_validacion, fijar_semilla, muestras, pacientes_split)
from bitewing.comun.fdi import CLASE_IGNORAR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento de una red de segmentacion por pieza dentaria.")
    parser.add_argument("--arquitectura", choices=list(ARQUITECTURAS), required=True)
    parser.add_argument("--config", choices=list(CONFIGURACIONES), required=True)
    parser.add_argument("--polaridad", choices=["pos", "neg"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Carpeta de datos procesados.")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Carpeta ground_truth (mascaras + splits.json).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epocas", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--peso-decaimiento", type=float, default=1e-4)
    parser.add_argument("--lote", type=int, default=None,
                        help="Imagenes por lote (por defecto el de cnn.LOTE para la configuracion).")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-pasos", type=int, default=None, help="Corta tras N pasos (medir velocidad).")
    parser.add_argument("--norma", choices=["bn", "gn"], default="bn",
                        help="gn: BatchNorm congelada en el codificador y GroupNorm en el decodificador.")
    parser.add_argument("--sufijo", default="", help="Sufijo del nombre del modelo (controles y ablaciones).")
    parser.add_argument("--sobrescribir", action="store_true", help="Reemplaza un modelo ya entrenado con ese nombre.")
    return parser.parse_args()


def semilla_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def main() -> None:
    args = parse_args()
    fijar_semilla(args.semilla)
    torch.backends.cudnn.benchmark = True
    config = CONFIGURACIONES[args.config]
    nombre = f"{args.arquitectura}_{args.config}_{args.polaridad}{args.sufijo}"
    salida = args.output_dir / nombre
    if (salida / "mejor.pt").exists() and not args.sobrescribir:
        raise SystemExit(f"{salida} ya tiene un modelo entrenado. Use otro --sufijo o --sobrescribir.")
    salida.mkdir(parents=True, exist_ok=True)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    train = muestras(args.data_dir, args.gt_dir, config, args.polaridad, pacientes_split(args.gt_dir, "train"))
    val = muestras(args.data_dir, args.gt_dir, config, args.polaridad, pacientes_split(args.gt_dir, "val"))
    lote = args.lote or LOTE[args.config]
    cargador = DataLoader(DatasetSegmentacion(train, aumentar=True), batch_size=lote, shuffle=True, drop_last=True,
                          num_workers=args.workers, pin_memory=True, persistent_workers=True,
                          worker_init_fn=semilla_worker, generator=torch.Generator().manual_seed(args.semilla))
    cargador_val = DataLoader(DatasetSegmentacion(val, aumentar=False), batch_size=lote, shuffle=False,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)

    import segmentation_models_pytorch as smp
    modelo = crear_modelo(args.arquitectura, norma=args.norma).to(dispositivo)
    ce = torch.nn.CrossEntropyLoss(ignore_index=CLASE_IGNORAR)
    dice_loss = smp.losses.DiceLoss("multiclass", ignore_index=CLASE_IGNORAR)
    optim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=args.peso_decaimiento)
    total = args.epocas * len(cargador)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda p: coseno_con_calentamiento(p, total, len(cargador)))

    meta = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "codificador": ARQUITECTURAS[args.arquitectura][1], "lote": lote, "pasos_por_epoca": len(cargador),
            "n_train": len(train), "n_val": len(val), "parametros_M": sum(p.numel() for p in modelo.parameters()) / 1e6}
    (salida / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{nombre}] {len(train)} imagenes de entrenamiento, {len(val)} de validacion, lote {lote}, "
          f"{len(cargador)} pasos/epoca, {meta['parametros_M']:.1f} M parametros")

    registro = open(salida / "historial.csv", "w", newline="", encoding="utf-8")
    escritor = csv.writer(registro)
    escritor.writerow(["epoca", "perdida_train", "perdida_val", "dice_val", "lr", "segundos"])
    mejor, paso = -1.0, 0
    for epoca in range(1, args.epocas + 1):
        t0 = time.time()
        modelo.train()
        perdidas = []
        for x, y in cargador:
            x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                logits = modelo(x)
            logits = logits.float()
            perdida = ce(logits, y) + dice_loss(logits, y)
            optim.zero_grad(set_to_none=True)
            perdida.backward()
            optim.step()
            sched.step()
            perdidas.append(perdida.item())
            paso += 1
            if args.max_pasos and paso == 10:
                t_medida = time.time()  # los primeros pasos incluyen arranque de workers y cudnn.benchmark
            if args.max_pasos and paso >= args.max_pasos:
                dt = (time.time() - t_medida) / (paso - 10)
                print(f"Benchmark: {dt:.3f} s/paso -> {dt * len(cargador) / 60:.1f} min/epoca, "
                      f"memoria maxima {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
                return

        modelo.eval()
        perdidas_val, dices = [], []
        with torch.no_grad():
            for x, y in cargador_val:
                x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                    logits = modelo(x)
                logits = logits.float()
                perdidas_val.append((ce(logits, y) + dice_loss(logits, y)).item())
                dices.extend(dice_validacion(logits.argmax(1), y, config))
        dice_val = float(np.mean(dices))
        fila = [epoca, np.mean(perdidas), np.mean(perdidas_val), dice_val, sched.get_last_lr()[0], time.time() - t0]
        escritor.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in fila])
        registro.flush()
        marca = ""
        if dice_val > mejor:
            mejor = dice_val
            torch.save({"modelo": modelo.state_dict(), "epoca": epoca, "dice_val": dice_val, "meta": meta},
                       salida / "mejor.pt")
            marca = " *"
        print(f"[{nombre}] epoca {epoca}/{args.epocas}: perdida {fila[1]:.4f} / val {fila[2]:.4f}, "
              f"Dice val {dice_val:.4f} ({fila[5]:.0f} s){marca}", flush=True)
    registro.close()
    print(f"[{nombre}] mejor Dice de validacion: {mejor:.4f}")


if __name__ == "__main__":
    main()
