# Baselines (YOLO11-seg, nnU-Net 2D) and control experiments (raw images, batch size 1, batch-independent
# normalization on the canvases and on individual radiographs). Requires the ground truth and the eight networks of entrenar_y_evaluar.ps1.
# Usage, from the repository root:  .\scripts\lineas_base_y_controles.ps1 [-Datos datos\procesadas] [-Originales datos\originales]
# Steps that already have a results file are skipped.
param([string]$Datos = "datos\procesadas", [string]$Originales = "datos\originales", [string]$Crudas = "datos\crudas")
$ErrorActionPreference = "Stop"
$gt = "$Datos\ground_truth"
$anot = "$Datos\segmentacion_sam_vith"
$lb = "$Datos\evaluacion_cnn\lineas_base"
$ct = "$Datos\evaluacion_cnn\controles"
New-Item -ItemType Directory -Force $lb, $ct | Out-Null

function Invoke-Paso([string]$descripcion, [string[]]$argumentos) {
    Write-Output "[$descripcion]"
    python @argumentos
    if ($LASTEXITCODE -ne 0) { throw "[$descripcion] failed" }
}

# ---------- Baselines ----------
if (-not (Test-Path "$lb\resultados_yolo11m-seg_test.csv")) {
    Invoke-Paso "YOLO11-seg: dataset" @("-m", "bitewing.lineas_base.yolo_seg", "preparar", "--data-dir", $Datos,
        "--annotations-dir", $anot, "--gt-dir", $gt, "--yolo-dir", "$Datos\yolo")
    Invoke-Paso "YOLO11-seg: training" @("-m", "bitewing.lineas_base.yolo_seg", "entrenar", "--yolo-dir", "$Datos\yolo", "--sobrescribir")
    Invoke-Paso "YOLO11-seg: prediction" @("-m", "bitewing.lineas_base.yolo_seg", "predecir", "--yolo-dir", "$Datos\yolo", "--split", "test")
    Invoke-Paso "YOLO11-seg: evaluation" @("-m", "bitewing.redes.evaluar_cnn", "--desde-pred", "$Datos\yolo\predicciones\yolo11m-seg_test",
        "--nombre", "yolo11m-seg", "--data-dir", $Datos, "--annotations-dir", $anot, "--gt-dir", $gt, "--output-dir", $lb)
}
if (-not (Test-Path "$lb\resultados_nnunet_2d_test.csv")) {
    Invoke-Paso "nnU-Net: dataset" @("-m", "bitewing.lineas_base.nnunet_ogt", "preparar", "--nnunet-dir", "$Datos\nnunet",
        "--data-dir", $Datos, "--gt-dir", $gt)
    Invoke-Paso "nnU-Net: training" @("-m", "bitewing.lineas_base.nnunet_ogt", "entrenar", "--nnunet-dir", "$Datos\nnunet")
    Invoke-Paso "nnU-Net: prediction" @("-m", "bitewing.lineas_base.nnunet_ogt", "predecir", "--nnunet-dir", "$Datos\nnunet")
    Invoke-Paso "nnU-Net: evaluation" @("-m", "bitewing.redes.evaluar_cnn", "--desde-pred", "$Datos\nnunet\predicciones\nnunet_2d_test",
        "--nombre", "nnunet_2d", "--data-dir", $Datos, "--annotations-dir", $anot, "--gt-dir", $gt, "--output-dir", $lb)
}

# ---------- Controls ----------
if (-not (Test-Path "$Crudas\individuales")) {
    Invoke-Paso "raw images" @("-m", "bitewing.preprocesamiento.generar_crudas", "--entrada", $Originales,
        "--procesadas", $Datos, "--gt-dir", $gt, "--salida", $Crudas)
}
$controles = @(
    @("unet_individual_pos_crudas", "individual", $Crudas, @("--sufijo", "_crudas")),
    @("unet_1x4_pos_gn", "1x4", $Datos, @("--norma", "gn", "--sufijo", "_gn")),
    @("unet_2x2_pos_gn", "2x2", $Datos, @("--norma", "gn", "--sufijo", "_gn")),
    @("unet_individual_pos_gn", "individual", $Datos, @("--norma", "gn", "--sufijo", "_gn")),
    @("unet_individual_pos_lote1", "individual", $Datos, @("--lote", "1", "--sufijo", "_lote1"))
)
foreach ($c in $controles) {
    $nombre, $config, $dir, $opciones = $c
    if (Test-Path "$ct\resultados_${nombre}_test.csv") { Write-Output "[$nombre] already evaluated"; continue }
    Invoke-Paso "${nombre}: training" (@("-m", "bitewing.redes.entrenar_cnn", "--arquitectura", "unet", "--config", $config,
        "--polaridad", "pos", "--data-dir", $dir, "--gt-dir", $gt, "--output-dir", "$Datos\cnn", "--sobrescribir") + $opciones)
    Invoke-Paso "${nombre}: evaluation" @("-m", "bitewing.redes.evaluar_cnn", "--modelo-dir", "$Datos\cnn\$nombre", "--data-dir", $dir,
        "--annotations-dir", $anot, "--gt-dir", $gt, "--output-dir", $ct)
}

$env:BITEWING_DATOS = $Datos
python -m bitewing.lineas_base.analizar_lineas_base
