$env:CUDA_VISIBLE_DEVICES = "-1"
$py = "C:\Users\pksiam\mg_prueba\venv\Scripts\python.exe"
$tests = @(
    "C:\Users\pksiam\mg_prueba\repo\experimentos\mhc_stream\test_mhc_stream.py",
    "C:\Users\pksiam\mg_prueba\repo\experimentos\mor_loop_moe\test_mor_loop_moe.py",
    "C:\Users\pksiam\mg_prueba\repo\experimentos\soft_mtp\test_soft_mtp.py",
    "C:\Users\pksiam\mg_prueba\repo\experimentos\deltanet_hibrido\test_deltanet_hibrido.py"
)
foreach ($t in $tests) {
    $dir = Split-Path $t -Parent
    $file = Split-Path $t -Leaf
    Write-Host "=== TEST $file ==="
    Set-Location $dir
    & $py $file -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
