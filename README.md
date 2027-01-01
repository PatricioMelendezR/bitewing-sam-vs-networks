# Segment Anything versus trained networks for tooth segmentation and FDI numbering in bitewing series

Code accompanying the manuscript *Segment Anything versus trained networks for tooth segmentation and FDI numbering in
bitewing series* (Meléndez Rojas P, Esparza Ávila T, Tapia López C, Rodríguez Luengo M, Villalobos Dellafiori MF,
Niklander Ebensperguer S, Jamett Rojas J, Veloz Baeza A). The study compares the Segment Anything Model (SAM) without training against trained
semantic segmentation networks, an instance segmentation baseline and nnU-Net, and separates errors of delineation from
errors of numbering.

It covers the whole workflow of the study: quality-gated preprocessing of bitewing series, tooth annotation assisted by the
Segment Anything Model (SAM) with FDI numbering, quality control, export of the ground truth to six input configurations,
zero-shot evaluation of SAM, training and evaluation of U-Net, DeepLabV3+ and SegFormer, the YOLO11-seg and nnU-Net
baselines, control experiments (raw images, batch size, normalization on the canvases and on individual radiographs), statistical analysis and figures.

> **This repository contains no data.** Radiographs, reports, masks, the patient-level partition, result tables and trained
> weights are not included. The radiographs belong to the Dental Clinic of Universidad Andrés Bello (Viña del Mar, Chile) and
> were provided already anonymized and were used under Bioethics Evaluation Record No. 19/2026 (Faculty of Medicine,
> Universidad de Valparaíso). The authorization does not allow the data to be published or shared.

Code comments, option names and messages are in Spanish.

## Structure

| Folder | Stage | Main scripts |
|---|---|---|
| `bitewing/preprocesamiento` | 1. Preprocessing | `preprocesamiento_imagenes`, `generar_crudas` |
| `bitewing/anotacion` | 2. Annotation, quality control and export | `anotador`, `revisar_anotaciones`, `revisar_qc`, `limpiar_mascaras`, `exportar_gt` |
| `bitewing/evaluacion_sam` | 3. SAM without training | `evaluar_sam`, `analizar_sam` |
| `bitewing/redes` | 4. Trained networks | `entrenar_cnn`, `evaluar_cnn`, `analizar_cnn`, `analizar_numeracion`, `postproceso`, `ablacion_postproceso`, `sam_desde_red`, `analizar_semillas`, `analizar_examen` |
| `bitewing/lineas_base` | 5. Baselines and controls | `yolo_seg`, `nnunet_ogt`, `analizar_lineas_base` |
| `bitewing/validacion` | 6. Independent validation of the numbering | `validacion_gt`, `numerar_ciego`, `laminas_consenso` |
| `bitewing/figuras` | 7. Figures of the article | `figuras_articulo` |
| `bitewing/comun` | Shared modules | layouts, FDI codes, metrics, partition, annotation storage, SAM wrapper |
| `tests` | Tests with synthetic data | `test_seguridad_datos` (existing annotations, ground truth and trained weights are not lost), `test_flujo` (the workflow end to end) |
| `scripts` | Batch runs | `entrenar_y_evaluar.ps1` (eight networks), `semillas.ps1` (two further seeds), `lineas_base_y_controles.ps1` (baselines and controls) |

## Installation

Developed on Windows 11 with Python 3.14, PyTorch 2.11 (CUDA 12.8) and an NVIDIA RTX 5060 Laptop GPU (8 GB).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download the official SAM weights to `checkpoints/`:
[`sam_vit_h_4b8939.pth`](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) (annotation) and
[`sam_vit_b_01ec64.pth`](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) (evaluation).

## Expected data

```
datos/
├── referencia.jpg              reference radiograph for histogram matching
├── originales/                 anonymized examinations
│   └── 001/                    1.jpg right molar, 2.jpg right premolar, 3.jpg left premolar, 4.jpg left molar
├── crudas/individuales/        raw radiographs with the geometry of the preprocessing (ablation)
└── procesadas/                 created by the scripts
    ├── individuales[_neg]/     640 × 640
    ├── lienzos_1x4[_neg]/      640 × 2560
    ├── lienzos_2x2[_neg]/      1280 × 1280
    ├── segmentacion_sam_vith/  binary mask per tooth and one JSON file per patient
    ├── ground_truth/           label maps, COCO files, clases.json and splits.json
    ├── evaluacion_sam/         results of SAM
    ├── cnn/                    trained networks
    ├── yolo/, nnunet/          datasets, runs and predictions of the baselines
    └── evaluacion_cnn/         results of the networks (lineas_base/ and controles/ for the baselines and controls)
```

`datos/` is ignored by Git. The input images must already be anonymized: these scripts do not remove identifiers.

## Tests

The tests use synthetic images, so they need neither the clinical data nor a GPU:

```powershell
python -m unittest discover -s tests -t .
```

## Usage

Run all commands from the root of the repository. `--help` describes the options of each script. The analysis scripts without
options read `datos/procesadas`, or the folder given in the environment variable `BITEWING_DATOS`.

### 1. Preprocessing

```powershell
python -m bitewing.preprocesamiento.preprocesamiento_imagenes --entrada datos\originales --salida datos\procesadas --referencia datos\referencia.jpg --silencioso
```

`--excluir` takes the folders to leave out, such as duplicate examinations (the study left out one).

### 2. Annotation and ground truth

```powershell
# Annotate each tooth on the individual positive radiographs
python -m bitewing.anotacion.anotador --data-dir datos\procesadas\individuales --output-dir datos\procesadas\segmentacion_sam_vith --checkpoint checkpoints\sam_vit_h_4b8939.pth --model-type vit_h

# Flag inconsistencies, then review them
python -m bitewing.anotacion.revisar_anotaciones --data-dir datos\procesadas\individuales --annotations-dir datos\procesadas\segmentacion_sam_vith --output-dir datos\procesadas\revision
python -m bitewing.anotacion.revisar_qc --data-dir datos\procesadas\individuales --annotations-dir datos\procesadas\segmentacion_sam_vith --qc-dir datos\procesadas\revision --checkpoint checkpoints\sam_vit_h_4b8939.pth

# Keep the main region of each mask and fill its holes (simulation unless --aplicar is given)
python -m bitewing.anotacion.limpiar_mascaras --annotations-dir datos\procesadas\segmentacion_sam_vith --reporte datos\procesadas\revision\limpieza.csv --aplicar

# Export the label maps and COCO files of the six configurations
python -m bitewing.anotacion.exportar_gt --data-dir datos\procesadas --annotations-dir datos\procesadas\segmentacion_sam_vith --output-dir datos\procesadas\ground_truth
```

Keys of the annotation tool:

| Key | Action | Key | Action |
|---|---|---|---|
| Left / right click | positive / negative point | D | delete an approved tooth |
| Z | undo the last point | H | show or hide approved teeth |
| C | clear | N | mark as complete and go to the next |
| Enter / Space | approve the mask and enter the FDI code | B | previous radiograph |
| E | edit an approved tooth | Q / Esc | quit |

### 3. SAM without training

```powershell
python -m bitewing.evaluacion_sam.evaluar_sam --data-dir datos\procesadas --annotations-dir datos\procesadas\segmentacion_sam_vith --gt-dir datos\procesadas\ground_truth --output-dir datos\procesadas\evaluacion_sam --checkpoint checkpoints\sam_vit_b_01ec64.pth --model-type vit_b --split todos
python -m bitewing.evaluacion_sam.analizar_sam --resultados datos\procesadas\evaluacion_sam\resultados_sam_vit_b.csv --output-dir datos\procesadas\evaluacion_sam\analisis --figuras figuras
```

### 4. Trained networks

```powershell
.\scripts\entrenar_y_evaluar.ps1 -Datos datos\procesadas
python -m bitewing.redes.analizar_cnn --evaluacion-dir datos\procesadas\evaluacion_cnn --modelos-dir datos\procesadas\cnn --sam datos\procesadas\evaluacion_sam\resultados_sam_vit_b.csv --figuras figuras
```

| Network | Encoder | Configurations | Batch |
|---|---|---|---|
| U-Net | ResNet-34 | the six configurations | 4 individual radiographs or 1 canvas |
| DeepLabV3+ | ResNet-34 | individual, positive | 4 |
| SegFormer | MiT-B2 | individual, positive | 2 |

All networks: 40 epochs, AdamW (learning rate 3e-4, weight decay 1e-4), one warm-up epoch and cosine decay,
cross-entropy + Dice loss, seed 42. The epoch with the highest validation Dice is kept.

To measure the variability due to the seed, the three architectures in the individual positive configuration are retrained
with seeds 43 and 44 and compared within each seed and on the per-patient mean over the three seeds:

```powershell
.\scripts\semillas.ps1 -Datos datos\procesadas
python -m bitewing.redes.analizar_semillas
```

`analizar_examen` compares the contours of correctly numbered teeth with SAM given the ground-truth box on the same teeth,
and reports numbering per examination (teeth not correctly numbered and examinations without any numbering error).

### 5. Baselines and control experiments

```powershell
.\scripts\lineas_base_y_controles.ps1 -Datos datos\procesadas -Originales datos\originales
```

| Experiment | Model | Settings |
|---|---|---|
| Instance segmentation baseline | YOLO11m-seg (COCO weights) | 52 classes, 640 px, 100 epochs, batch 8; no flips or mosaic (they would break FDI numbering), rotation ±10°; one instance per FDI code (highest confidence) |
| Self-configuring baseline | nnU-Net v2, 2D | `nnUNetTrainer_OGT`: 100 epochs × 250 iterations, one fold (the training/validation partition of the study), no mirroring, rotation ±10°; inference without test-time mirroring |
| Preprocessing ablation | U-Net ResNet-34 | raw radiographs resized and padded with the same geometry as the preprocessed images, so the ground truth is reused |
| Batch-size control | U-Net ResNet-34 | individual radiographs with batch 1, as in the canvases |
| Normalization control | U-Net ResNet-34 | 1×4 and 2×2 canvases and individual radiographs (batch 4) with frozen BatchNorm in the encoder and GroupNorm in the decoder |

`evaluar_cnn --desde-pred` evaluates label maps produced outside this package (YOLO and nnU-Net) with the same metrics as the
networks. `nnunet_ogt preparar` installs the custom trainer in the `nnunetv2` package of the active environment.

### 6. Independent validation of the numbering

A stratified sample of test patients is renumbered blind by two radiologists, who see the reference contours without their
FDI numbers; agreement (Cohen's kappa, patient-bootstrap CI) is computed with the reference and between raters, and the
networks are re-scored against the consensus.

```powershell
python -m bitewing.validacion.validacion_gt muestra          # package for the raters + key (not given to them)
python numerar_ciego.py --paquete . --evaluador E1           # run by each rater inside the package
python -m bitewing.validacion.validacion_gt analizar
python -m bitewing.validacion.laminas_consenso             # one sheet per radiograph with discrepancies, for the joint review
python -m bitewing.validacion.validacion_gt analizar --consenso datos\procesadas\validacion_gt\consenso\consenso.csv
```

`numerar_ciego` needs only NumPy and OpenCV, so the package can be run on another computer.

### 7. Figures

```powershell
python -m bitewing.figuras.figuras_articulo --data-dir datos\procesadas --originales-dir datos\originales --salida-dir figuras
```

The qualitative figure shows four test patients of the study: with other data, change `CASOS_CUALITATIVOS` in the script.

## Reproducibility notes

- The partition (506 / 109 / 109 patients) is stored in `ground_truth/splits.json` and shared by all experiments. One duplicate
  examination was removed after the partition was drawn, so generating it again from the final 724 examinations gives a
  different assignment.
- The ground truth is annotated once, on the individual positive radiographs. Canvases are exact concatenations and negative
  images share the label map of their positive version, so no re-annotation is needed.
- Pixels shared by two teeth are labelled 255 and ignored in training.
- Annotation (ViT-H) and evaluation (ViT-B) use different SAM encoders to limit circularity.
- The only geometric step of the preprocessing is the aspect-preserving resize with centred padding, which `generar_crudas`
  applies to the raw radiographs; it reports the agreement with the preprocessed images in `verificacion_geometria.csv`.

## Citation

If you use this code, please cite the article (reference to be completed on publication) and the archived release of
this repository (v1.0.0, https://doi.org/10.5281/zenodo.25884063); `CITATION.cff` contains the metadata.

## License

The code is released under the MIT License (see `LICENSE`). The SAM weights, the pretrained encoders and the third-party
packages keep their own licenses.
