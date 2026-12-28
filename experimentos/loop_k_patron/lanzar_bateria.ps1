# Lanza la batería de looping uno detrás de otro en Windows. Desde la raíz del repositorio:
#   .\experimentos\loop_k_patron\lanzar_bateria.ps1 -Smoke                 # 10 pasos y 1 checkpoint por run
#   .\experimentos\loop_k_patron\lanzar_bateria.ps1                        # los 6 runs de verdad
#   .\experimentos\loop_k_patron\lanzar_bateria.ps1 -Runs k3_ciclo,k3_capa # solo esos
# Sin torch.compile por defecto (Triton suele fallar en Windows); -Compile lo activa.
# Si un run se corta, volver a lanzarlo sigue desde su último checkpoint.
param(
    [ValidatePattern('^k[1-4]_(ciclo|capa)$')]
    [string[]]$Runs = @('k2_ciclo', 'k2_capa', 'k3_ciclo', 'k3_capa', 'k4_ciclo', 'k4_capa'),
    [switch]$Smoke,
    [switch]$Compile,
    [ValidateSet('bf16', 'fp16')][string]$Dtype = 'bf16',
    [int]$Microbatch = 16
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..\..')

foreach ($run in $Runs) {
    $k = $run.Substring(1, 1)
    $patron = $run.Split('_')[1]
    $trainArgs = @('experimentos/loop_k_patron/train.py', '--loops', $k, '--patron', $patron,
                   '--dtype', $Dtype, '--microbatch', $Microbatch)
    if (-not $Compile) { $trainArgs += '--no-compile' }
    if ($Smoke) {
        $out = "resultados/loop_k_patron/smoke/$run"
        if (Test-Path $out) { Remove-Item -Recurse -Force $out }
        $trainArgs += @('--pasos', '10', '--solo-checkpoint-final')
    } else {
        $out = "resultados/loop_k_patron/$run"
    }
    $trainArgs += @('--salida', $out)
    Write-Host "=== $run -> $out"
    & python @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "falló $run (código $LASTEXITCODE)" }
}
Write-Host "=== hecho: $($Runs -join ', ')"
