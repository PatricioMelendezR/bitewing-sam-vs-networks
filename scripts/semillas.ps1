# Variability across random seeds: U-Net, DeepLabV3+ and SegFormer in the individual positive configuration, retrained
# with seeds 43 and 44 and otherwise the settings of the reference models (seed 42, from entrenar_y_evaluar.ps1).
# Usage, from the repository root:  .\scripts\semillas.ps1 [-Datos datos\procesadas]
# Steps that already have a results file are skipped. Then:  python -m bitewing.redes.analizar_semillas
param([string]$Datos = "datos\procesadas", [int[]]$Semillas = @(43, 44))
$ErrorActionPreference = "Stop"
$gt = "$Datos\ground_truth"
$anot = "$Datos\segmentacion_sam_vith"
$se = "$Datos\evaluacion_cnn\semillas"
New-Item -ItemType Directory -Force $se | Out-Null

function Invoke-Paso([string]$descripcion, [string[]]$argumentos) {
    Write-Output "[$descripcion]"
    python @argumentos
    if ($LASTEXITCODE -ne 0) { throw "[$descripcion] failed" }
}

$redes = @(@("unet", 4), @("deeplabv3plus", 4), @("segformer", 2))
foreach ($semilla in $Semillas) {
    foreach ($r in $redes) {
        $arq, $lote = $r
        $nombre = "${arq}_individual_pos_s$semilla"
        if (Test-Path "$se\resultados_${nombre}_test.csv") { Write-Output "[$nombre] already evaluated"; continue }
        Invoke-Paso "$nombre training" @("-m", "bitewing.redes.entrenar_cnn", "--arquitectura", $arq, "--config", "individual",
            "--polaridad", "pos", "--lote", "$lote", "--semilla", "$semilla", "--sufijo", "_s$semilla",
            "--data-dir", $Datos, "--gt-dir", $gt, "--output-dir", "$Datos\cnn", "--sobrescribir")
        Invoke-Paso "$nombre evaluation" @("-m", "bitewing.redes.evaluar_cnn", "--modelo-dir", "$Datos\cnn\$nombre",
            "--data-dir", $Datos, "--annotations-dir", $anot, "--gt-dir", $gt, "--output-dir", $se)
    }
}
