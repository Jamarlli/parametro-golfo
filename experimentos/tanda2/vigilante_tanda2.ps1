$ErrorActionPreference = "Continue"
$base = "C:\Users\pksiam\mg_prueba"
$repo = "$base\repo"
$py = "$base\venv\Scripts\python.exe"
$env:PATH = "$base\venv\Scripts;$env:PATH"
$env:HF_HOME = "$base\cache\hf"
$env:HF_HUB_CACHE = "$base\cache\hf\hub"
$env:HF_DATASETS_CACHE = "$base\cache\hf\datasets"
$env:PIP_CACHE_DIR = "$base\cache\pip"
$env:TORCH_HOME = "$base\cache\torch"
$env:XDG_CACHE_HOME = "$base\cache\xdg"
$env:TRITON_CACHE_DIR = "$base\cache\triton"
$env:TMP = "$base\tmp"
$env:TEMP = "$base\tmp"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$logFile = "$base\logs\tanda2.log"
$statusFile = "$base\logs\status_tanda2.txt"
$waitFile = "C:\cola_torre\bloque1b.hecho"
$doneFile = "C:\cola_torre\minigolfo2.hecho"

function Write-Status([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    $line | Out-File -FilePath $statusFile -Append -Encoding utf8
}

function Wait-GpuFree([int]$checks, [string]$tag) {
    $freeStreak = 0
    while ($true) {
        $memRaw = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($memRaw) { $memRaw = $memRaw.Trim() }
        $mem = 99999
        if ($memRaw -match '^\d+$') { $mem = [int]$memRaw }
        if ($mem -lt 4096) {
            $freeStreak++
            if ($freeStreak -eq 1) { Write-Status "GPU_FREE_${tag} mem=${mem}MiB streak=1/$checks" }
            if ($freeStreak -ge $checks) {
                Write-Status "GPU_READY_${tag} mem=${mem}MiB streak=$checks/$checks"
                return
            }
        } else {
            if ($freeStreak -gt 0) { Write-Status "STREAK_RESET_${tag} mem=${mem}MiB" }
            $freeStreak = 0
        }
        Start-Sleep -Seconds 30
    }
}

function Invoke-Logged([string]$cmdLine) {
    "=== CMD $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): $cmdLine" | Out-File -FilePath $logFile -Append -Encoding utf8
    cmd /c "$cmdLine >> `"$logFile`" 2>&1"
    return $LASTEXITCODE
}

function Eval-Run([string]$runDir, [string]$extraModelArgs, [string]$batchSize) {
    $cuts = @("010", "025", "050", "075", "100")
    foreach ($c in $cuts) {
        $ck = "$runDir\ck_$c"
        if (-not (Test-Path "$ck\config.json")) { continue }
        $dest = "$runDir\lm_eval\ck_$c"
        $existing = Get-ChildItem -Path $dest -Recurse -Filter "results_*.json" -ErrorAction SilentlyContinue
        if ($existing) { continue }
        $margs = "pretrained=$ck,prefix_token_id=1"
        if ($extraModelArgs) { $margs = "$margs,$extraModelArgs" }
        $rc = Invoke-Logged "`"$py`" -m lm_eval --model hf --model_args $margs --tasks spanislm_bpb_heldout --include_path `"$repo\evals\bpb_heldout\tasks`" --batch_size $batchSize --output_path `"$dest`""
        if ($rc -ne 0) { return $rc }
    }
    return 0
}

"START_WATCHER $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') waiting=$waitFile + 10min_gpu<4GB" | Out-File -FilePath $statusFile -Encoding utf8

try {
    # 1. Esperar C:\cola_torre\dory_imo.hecho Y 10 minutos seguidos (20 x 30s) con GPU < 4096 MiB
    # NO se mira WSL nunca; solo memoria real de GPU.
    $freeStreak = 0
    while ($true) {
        if (Test-Path $waitFile) {
            $memRaw = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null).Trim()
            $mem = 99999
            if ($memRaw -match '^\d+$') { $mem = [int]$memRaw }
            if ($mem -lt 4096) {
                $freeStreak++
                if ($freeStreak -eq 1) { Write-Status "SIGNAL_SEEN_GPU_FREE mem=${mem}MiB streak=1/20" }
                if ($freeStreak -ge 20) {
                    Write-Status "READY_TO_RUN mem=${mem}MiB streak=20/20"
                    break
                }
            } else {
                if ($freeStreak -gt 0) { Write-Status "STREAK_RESET mem=${mem}MiB" }
                $freeStreak = 0
            }
        }
        Start-Sleep -Seconds 30
    }

    Set-Location $repo

    # Comprobar si fla-core esta instalado (si no, usar fallback PyTorch --permitir-sin-fla)
    & $py -c "import fla" 2>$null
    $flaFlag = if ($LASTEXITCODE -eq 0) { "" } else { "--permitir-sin-fla" }
    Write-Status "FLA_CHECK flag='$flaFlag'"

    # Lista ordenada de 8 runs (NO borra ningun checkpoint: regla de conservacion de modelos)
    $jobs = @(
        @{
            Name = "k4_capa"
            WorkDir = $repo
            TrainCmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\experimentos\loop_k_patron\lanzar_bateria.ps1 -Runs k4_capa -Microbatch 32"
            OutDir = "$repo\resultados\loop_k_patron\k4_capa"
            EvalExtra = ""
            EvalBatch = "auto"
        },
        @{
            Name = "n1_doryneon_sin_loop"
            WorkDir = "$repo\experimentos\tanda2\neon"
            TrainCmd = "`"$py`" -m parametrominigolfo.train --sin-loop --no-compile $flaFlag --semilla 101 --microbatch 16 --salida `"$repo\resultados\tanda2\n1_doryneon_sin_loop`""
            OutDir = "$repo\resultados\tanda2\n1_doryneon_sin_loop"
            EvalExtra = "dtype=bfloat16,trust_remote_code=True"
            EvalBatch = "16"
        },
        @{
            Name = "n2_doryneon_sin_attnres"
            WorkDir = "$repo\experimentos\tanda2\neon"
            TrainCmd = "`"$py`" -m parametrominigolfo.train --sin-loop --sin-attnres --no-compile $flaFlag --semilla 101 --microbatch 16 --salida `"$repo\resultados\tanda2\n2_doryneon_sin_attnres`""
            OutDir = "$repo\resultados\tanda2\n2_doryneon_sin_attnres"
            EvalExtra = "dtype=bfloat16,trust_remote_code=True"
            EvalBatch = "16"
        },
        @{
            Name = "l1_tbptt"
            WorkDir = $repo
            TrainCmd = "`"$py`" experimentos\tanda2\loop_nuevo\train.py --etapa minigolfo --prelude 2 --core 4 --coda 2 --loops 2 --lora-rank 0 --opt muon --muon-lr 2e-3 --lr 1e-3 --truncate-bptt --no-compile --microbatch 16 --salida `"$repo\resultados\tanda2\l1_tbptt`""
            OutDir = "$repo\resultados\tanda2\l1_tbptt"
            EvalExtra = ""
            EvalBatch = "auto"
        },
        @{
            Name = "l2_input_injection"
            WorkDir = $repo
            TrainCmd = "`"$py`" experimentos\tanda2\loop_nuevo\train.py --etapa minigolfo --prelude 2 --core 4 --coda 2 --loops 2 --lora-rank 0 --opt muon --muon-lr 2e-3 --lr 1e-3 --input-injection --no-compile --microbatch 16 --salida `"$repo\resultados\tanda2\l2_input_injection`""
            OutDir = "$repo\resultados\tanda2\l2_input_injection"
            EvalExtra = "trust_remote_code=True"
            EvalBatch = "auto"
        },
        @{
            Name = "l3_grt_gate"
            WorkDir = $repo
            TrainCmd = "`"$py`" experimentos\tanda2\loop_nuevo\train.py --etapa minigolfo --prelude 2 --core 4 --coda 2 --loops 2 --lora-rank 0 --opt muon --muon-lr 2e-3 --lr 1e-3 --grt-gate --no-compile --microbatch 16 --salida `"$repo\resultados\tanda2\l3_grt_gate`""
            OutDir = "$repo\resultados\tanda2\l3_grt_gate"
            EvalExtra = "trust_remote_code=True"
            EvalBatch = "auto"
        },
        @{
            Name = "g1_ld20_e80"
            WorkDir = $repo
            TrainCmd = "`"$py`" experimentos\tanda2\grokking\train.py --layer-drop-max 0.20 --layer-drop-end 0.80 --microbatch 32 --no-compile --salida `"$repo\resultados\tanda2\g1_ld20_e80`""
            OutDir = "$repo\resultados\tanda2\g1_ld20_e80"
            EvalExtra = ""
            EvalBatch = "auto"
        },
        @{
            Name = "g2_oec_lr0.0009"
            WorkDir = $repo
            TrainCmd = "`"$py`" experimentos\tanda2\grokking\train.py --oec-center --lr 9e-4 --microbatch 32 --no-compile --salida `"$repo\resultados\tanda2\g2_oec_lr0.0009`""
            OutDir = "$repo\resultados\tanda2\g2_oec_lr0.0009"
            EvalExtra = ""
            EvalBatch = "auto"
        }
    )

    foreach ($job in $jobs) {
        $name = $job.Name
        if (Test-Path "$($job.OutDir)\resumen.json") {
            Write-Status "SKIP_ALREADY_DONE_$name"
            continue
        }
        Write-Status "START_$name"
        Set-Location $job.WorkDir
        $rc = Invoke-Logged $job.TrainCmd
        if ($rc -ne 0) {
            Write-Status "ERROR_FIRST_TRY_$name code=$rc -> waiting GPU free for 1 automatic retry"
            Wait-GpuFree 10 "RETRY_$name"
            Write-Status "RETRY_START_$name"
            $rc = Invoke-Logged $job.TrainCmd
        }
        if ($rc -ne 0) {
            Write-Status "ERROR_TRAIN_$name code=$rc"
            continue
        }
        Write-Status "TRAIN_DONE_$name"
        Set-Location $repo
        $erc = Eval-Run $job.OutDir $job.EvalExtra $job.EvalBatch
        if ($erc -ne 0) {
            Write-Status "ERROR_EVAL_$name code=$erc"
            continue
        }
        Write-Status "DONE_$name"
    }

    Set-Location $repo
    Invoke-Logged "`"$py`" experimentos\tanda2\resumir_tanda2.py" | Out-Null
    Write-Status "ALL_DONE"
} catch {
    Write-Status "FATAL_ERROR $_"
} finally {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $last = if (Test-Path $statusFile) { Get-Content $statusFile -Tail 1 } else { "SIN_STATUS" }
    New-Item -ItemType Directory -Force -Path "C:\cola_torre" | Out-Null
    "$ts | $last" | Out-File -FilePath $doneFile -Encoding utf8
    Write-Status "WROTE_DONE_FILE $doneFile"
}
