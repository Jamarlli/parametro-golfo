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

New-Item -ItemType Directory -Force -Path "$base\logs" | Out-Null
$logFile = "$base\logs\cauce_ngramas.log"
$statusFile = "$base\logs\status_cauce_ngramas.txt"
$waitFile = "C:\cola_torre\amd_b.hecho"
$doneFile = "C:\cola_torre\cauce.hecho"

function Write-Status([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    $line | Out-File -FilePath $statusFile -Append -Encoding utf8
}

function Invoke-Logged([string]$cmdLine) {
    "=== CMD $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): $cmdLine" | Out-File -FilePath $logFile -Append -Encoding utf8
    cmd /c "$cmdLine >> `"$logFile`" 2>&1"
    return $LASTEXITCODE
}

function Eval-Run([string]$runDir) {
    $cuts = @("010", "025", "050", "075", "100")
    foreach ($c in $cuts) {
        $ck = "$runDir\ck_$c"
        if (-not (Test-Path "$ck\config.json")) { continue }
        $dest = "$runDir\lm_eval\ck_$c"
        $existing = Get-ChildItem -Path $dest -Recurse -Filter "results_*.json" -ErrorAction SilentlyContinue
        if ($existing) { continue }
        $margs = "pretrained=$ck,prefix_token_id=1,dtype=bfloat16,trust_remote_code=True"
        $rc = Invoke-Logged "`"$py`" -m lm_eval --model hf --model_args $margs --tasks spanislm_bpb_heldout --include_path `"$repo\evals\bpb_heldout\tasks`" --batch_size 16 --output_path `"$dest`""
        if ($rc -ne 0) { return $rc }
    }
    return 0
}

"START_WATCHER $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') pid=$PID waiting=$waitFile + 5min_gpu<4GB" | Out-File -FilePath $statusFile -Encoding utf8

try {
    # 1. Esperar C:\cola_torre\amd_b.hecho Y 5 minutos seguidos (10 x 30s) con GPU < 4096 MiB
    # Solo se mira nvidia-smi; nunca WSL.
    $freeStreak = 0
    while ($true) {
        if (Test-Path $waitFile) {
            $memRaw = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null).Trim()
            $mem = 99999
            if ($memRaw -match '^\d+$') { $mem = [int]$memRaw }
            if ($mem -lt 4096) {
                $freeStreak++
                if ($freeStreak -eq 1) { Write-Status "SIGNAL_SEEN_GPU_FREE mem=${mem}MiB streak=1/10" }
                if ($freeStreak -ge 10) {
                    Write-Status "READY_TO_RUN mem=${mem}MiB streak=10/10"
                    break
                }
            } else {
                if ($freeStreak -gt 0) { Write-Status "STREAK_RESET mem=${mem}MiB" }
                $freeStreak = 0
            }
        }
        Start-Sleep -Seconds 30
    }

    $tRunStart = Get-Date
    Set-Location $repo

    $jobs = @(
        @{
            Name = "cauce_engram_s101"
            Modo = "engram"
            OutDir = "$repo\resultados\cauce_ngramas\cauce_engram_s101"
        },
        @{
            Name = "cauce_ple_s101"
            Modo = "ple"
            OutDir = "$repo\resultados\cauce_ngramas\cauce_ple_s101"
        }
    )

    foreach ($job in $jobs) {
        $name = $job.Name
        $elapsedMin = ((Get-Date) - $tRunStart).TotalMinutes
        if ($elapsedMin -gt 210) {
            Write-Status "SKIP_TIME_BUDGET $name elapsed=${elapsedMin}min"
            break
        }
        Write-Status "START_$name elapsed=$([math]::Round($elapsedMin,1))min"
        $cmd = "`"$py`" experimentos\cauce_ngramas\train.py --modo $($job.Modo) --semilla 101 --micro 25 --sin-compilar --salida `"$($job.OutDir)`""
        $rc = Invoke-Logged $cmd
        if ($rc -ne 0) {
            Write-Status "ERROR_TRAIN_$name code=$rc"
            continue
        }
        Write-Status "TRAIN_DONE_$name"
        $erc = Eval-Run $job.OutDir
        if ($erc -ne 0) {
            Write-Status "ERROR_EVAL_$name code=$erc"
            continue
        }
        Write-Status "DONE_$name"
    }

    Set-Location $repo
    Invoke-Logged "`"$py`" experimentos\cauce_ngramas\resumir_cauce.py" | Out-Null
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
