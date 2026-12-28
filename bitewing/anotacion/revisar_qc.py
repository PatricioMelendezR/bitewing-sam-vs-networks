"""
Revision por lotes de las alertas del control de calidad que requieren criterio clinico.

Lee el alertas.csv de revisar_anotaciones.py y selecciona las radiografias con
alertas de etiquetado (lado, arcada, orden mesiodistal sin deciduos, diente
ausente entre vecinos) o de mascara con fragmentos grandes. Las abre en el
anotador con la alerta escrita en pantalla; las terminadas con N se registran en
<qc-dir>\\qc_revisadas.txt y no vuelven a aparecer.

Ejemplo (desde la raiz del repositorio):
    python -m bitewing.anotacion.revisar_qc ^
        --data-dir datos\\procesadas\\individuales ^
        --annotations-dir datos\\procesadas\\segmentacion_sam_vith ^
        --qc-dir datos\\procesadas\\revision_anotaciones\\qc_vith_2 ^
        --checkpoint checkpoints\\sam_vit_h_4b8939.pth
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from bitewing.comun.data_manager import discover_images
from bitewing.comun.sam_engine import SAMSegmenter
from bitewing.anotacion.ui_controller import run_annotation_ui

DECIDUOS = re.compile(r"\b[5-8][1-5]\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Revision por lotes de las alertas de QC con criterio clinico.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Carpeta 'individuales'.")
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--qc-dir", type=Path, required=True, help="Salida de revisar_anotaciones.py (alertas.csv).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-type", choices=["vit_h", "vit_l", "vit_b"], default="vit_h")
    parser.add_argument("--lote", type=int, default=20)
    return parser.parse_args()


def alerta_relevante(alerta: str) -> bool:
    """Alertas que piden criterio: etiquetado (salvo orden con deciduos, esperable en denticion mixta) y fragmentos."""
    if "fragmentada" in alerta:
        return True
    if any(k in alerta for k in ("score", "huecos", "solapamiento")):
        return False
    if "orden mesiodistal" in alerta and DECIDUOS.search(alerta.split("(")[-1]):
        return False
    return True


def main() -> None:
    args = parse_args()
    revisadas_path = args.qc_dir / "qc_revisadas.txt"
    revisadas = set(revisadas_path.read_text(encoding="utf-8").split()) if revisadas_path.exists() else set()

    notas: dict[str, str] = {}
    with open(args.qc_dir / "alertas.csv", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            relevantes = [a for a in fila["alertas"].split(" | ") if a and alerta_relevante(a)]
            if relevantes and fila["imagen"] not in revisadas:
                notas[fila["imagen"]] = "QC: " + " | ".join(relevantes)

    pendientes = sorted(notas)
    print(f"Radiografias con alertas de QC por revisar: {len(pendientes)}")
    if not pendientes:
        return
    lote = set(pendientes[:args.lote])
    entries = [e for e in discover_images(args.data_dir) if e.image_path.name in lote]
    sam = SAMSegmenter(str(args.checkpoint), args.model_type)
    pasadas = run_annotation_ui(sam, entries, args.annotations_dir, resume=False, notas=notas)

    revisadas.update(pasadas)
    revisadas_path.write_text("\n".join(sorted(revisadas)) + "\n", encoding="utf-8")
    print(f"\nRevisadas en esta sesion: {len(pasadas)} | quedan: {len(pendientes) - len(set(pasadas) & set(pendientes))}")


if __name__ == "__main__":
    main()
