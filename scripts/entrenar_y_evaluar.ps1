# Trains and evaluates on the test set the eight networks of the article.
# Usage, from the repository root:  .\scripts\entrenar_y_evaluar.ps1 [-Datos datos\procesadas]
# Networks that already have a results file are skipped. An interrupted network starts again.
param([string]$Datos = "datos\procesadas")
$ErrorActionPreference = "Stop"

$redes = @(
    @("unet", "individual", "pos", 4),
    @("deeplabv3plus", "individual", "pos", 4),
    @("segformer", "individual", "pos", 2),
    @("unet", "individual", "neg", 4),
    @("unet", "1x4", "pos", 1),
    @("unet", "1x4", "neg", 1),
    @("unet", "2x2", "pos", 1),
    @("unet", "2x2", "neg", 1)
)
foreach ($red in $redes) {
    $arq, $config, $pol, $lote = $red
    $nombre = "${arq}_${config}_${pol}"
    if (Test-Path "$Datos\evaluacion_cnn\resultados_${nombre}_test.csv") { Write-Output "[$nombre] already evaluated"; continue }
    python -m bitewing.redes.entrenar_cnn --arquitectura $arq --config $config --polaridad $pol --lote $lote `
        --data-dir $Datos --gt-dir "$Datos\ground_truth" --output-dir "$Datos\cnn" --sobrescribir
    if ($LASTEXITCODE -ne 0) { throw "[$nombre] training failed" }
    python -m bitewing.redes.evaluar_cnn --modelo-dir "$Datos\cnn\$nombre" --data-dir $Datos `
        --annotations-dir "$Datos\segmentacion_sam_vith" --gt-dir "$Datos\ground_truth" --output-dir "$Datos\evaluacion_cnn"
    if ($LASTEXITCODE -ne 0) { throw "[$nombre] evaluation failed" }
}
