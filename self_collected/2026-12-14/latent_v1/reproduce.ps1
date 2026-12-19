param([string]$Python="",[string]$Lab=$env:EYE_LAB,[string]$Device="cuda")
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
if (-not $Python) {
    $Python = Join-Path $HOME ".conda/envs/eye_gaze/python.exe"
    if (-not (Test-Path -LiteralPath $Python)) { $Python = "python" }
}
if (-not $Lab) {
    $Lab = "E:/work/Programming/Eyegaze_data_generator"
    if (-not (Test-Path -LiteralPath $Lab)) { $Lab = Join-Path $PSScriptRoot "../../../Eyegaze_data_generator" }
}
$Lab = (Resolve-Path -LiteralPath $Lab).Path
$env:PYTHONIOENCODING='utf-8'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:EYE_LAB=$Lab
function Invoke-LatentStage {
    & $Python -B -u @args
    if ($LASTEXITCODE -ne 0) { throw "Stage failed $args" }
}
if (-not (Test-Path generated/capture_profile.json)) { Invoke-LatentStage common.py }
if (-not (Test-Path generated/simulation.json)) { Invoke-LatentStage (Join-Path $Lab 'src/speck_lab/simulate.py') generated }
if (-not (Test-Path generated/em_by_record.csv)) { Invoke-LatentStage latent.py }
foreach ($seed in 42,43,44) {
    if (-not (Test-Path "run$seed/complete.json")) { Invoke-LatentStage train.py --name "run$seed" --seed $seed --device $Device }
}
Invoke-LatentStage check.py
foreach ($seed in 42,43,44) { Invoke-LatentStage evaluate.py --name "run$seed" }
Invoke-LatentStage aggregate.py
Invoke-LatentStage uncertainty.py
Invoke-LatentStage plots.py
Invoke-LatentStage control.py
