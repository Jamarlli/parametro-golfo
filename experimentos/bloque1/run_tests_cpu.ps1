$env:CUDA_VISIBLE_DEVICES = "-1"
$py = "C:\Users\pksiam\mg_prueba\venv\Scripts\python.exe"
Set-Location C:\Users\pksiam\mg_prueba\repo\experimentos\moe_engram
& $py test_moe_engram.py -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Set-Location C:\Users\pksiam\mg_prueba\repo\experimentos\loom_moe
& $py test_loom_moe.py -v
exit $LASTEXITCODE
