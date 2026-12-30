$ErrorActionPreference = "Continue"
$base = "C:\Users\pksiam\mg_prueba"
$repo = "$base\repo"
$py = "$base\venv\Scripts\python.exe"
$env:PATH = "$base\venv\Scripts;C:\Windows\System32;$env:PATH"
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
$logFile = "$base\logs\bloque1b.log"
$statusFile = "$base\logs\status_bloque1b.txt"
$waitFile = "C:\cola_torre\bloque1.hecho"
$doneFile = "C:\cola_torre\bloque1b.hecho"
$nvidiaSmi = "C:\Windows\System32\nvidia-smi.exe"
if (-not (Test-Path $nvidiaSmi)) { $nvidiaSmi = "nvidia-smi" }

function Write-Status([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    $line | Out-File -FilePath $statusFile -Append -Encoding utf8
}

function Invoke-Logged([string]$cmdLine) {
    "=== CMD $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): $cmdLine" | Out-File -FilePath $logFile -Append -Encoding utf8
    cmd /c "$cmdLine >> `"$logFile`" 2>&1"
    return $LASTEXITCODE
}

function Free-GB-C() {
    return [math]::Round(((Get-PSDrive C).Free / 1GB), 2)
}

function Has-Enough-Disk([string]$tag) {
    $gb = Free-GB-C
    if ($gb -lt 15.0) {
        Write-Status "SKIP_LOW_DISK $tag free_gb=$gb (<15GB)"
        return $false
    }
    return $true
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

"START_WATCHER_1B $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') pid=$PID waiting=$waitFile + 10min_gpu<4GB" | Out-File -FilePath $statusFile -Encoding utf8

try {
    # 1. Esperar C:\cola_torre\bloque1.hecho Y 10 minutos seguidos (20 x 30s) con GPU < 4096 MiB
    # Solo nvidia-smi; nunca WSL.
    $freeStreak = 0
    while ($true) {
        if (Test-Path $waitFile) {
            $memRaw = (& $nvidiaSmi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ($memRaw) { $memRaw = $memRaw.Trim() }
            $mem = 99999
            if ($memRaw -match '^\d+$') { $mem = [int]$memRaw }
            if ($mem -lt 4096) {
                $freeStreak++
                if ($freeStreak -eq 1) { Write-Status "SIGNAL_SEEN_GPU_FREE mem=${mem}MiB streak=1/20" }
                if ($freeStreak -ge 20) {
                    Write-Status "READY_TO_RUN mem=${mem}MiB streak=20/20 free_gb=$(Free-GB-C)"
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
    $outRoot = "$repo\resultados\bloque1"
    New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

    # --- PASO 1: loom-moe completo (si bloque1 no llegó a correrlo) ---
    $loomDir = "$outRoot\loom_moe_48e_s101"
    $elapsedMin = ((Get-Date) - $tRunStart).TotalMinutes
    if (-not (Test-Path "$loomDir\resumen.json")) {
        if ($elapsedMin -lt 340 -and (Has-Enough-Disk "loom_moe_full")) {
            Write-Status "START_LOOM_MOE_FULL elapsed=$([math]::Round($elapsedMin,1))min free_gb=$(Free-GB-C)"
            $rc = Invoke-Logged "`"$py`" experimentos\loom_moe\train.py --core-experts 48 --micro-batch 16 --semilla 101 --salida `"$loomDir`""
            if ($rc -eq 0) {
                Write-Status "TRAIN_DONE_LOOM_MOE_FULL"
                $erc = Eval-Run $loomDir
                Write-Status "EVAL_DONE_LOOM_MOE_FULL rc=$erc"
            } else {
                Write-Status "ERROR_LOOM_MOE_FULL rc=$rc"
            }
        }
    } else {
        Write-Status "SKIP_LOOM_MOE_ALREADY_DONE"
        $erc = Eval-Run $loomDir
        Write-Status "EVAL_CHECK_LOOM_MOE rc=$erc"
    }

    # --- PASO 2: moe-engram + morfobyte completo (solo si cabe dentro del tope de 8 h y disco >= 15 GB) ---
    $morfoDir = "$outRoot\moe_engram_engram_morfobyte_s101"
    $elapsedMin = ((Get-Date) - $tRunStart).TotalMinutes
    if (-not (Test-Path "$morfoDir\resumen.json")) {
        if ($elapsedMin -lt 340 -and (Has-Enough-Disk "moe_engram_morfobyte_full")) {
            Write-Status "START_MOE_ENGRAM_MORFOBYTE_FULL elapsed=$([math]::Round($elapsedMin,1))min free_gb=$(Free-GB-C)"
            $rc = Invoke-Logged "`"$py`" experimentos\moe_engram\train.py --ngram-mode engram --morfobyte --micro-batch 16 --semilla 101 --salida `"$morfoDir`""
            if ($rc -eq 0) {
                Write-Status "TRAIN_DONE_MOE_ENGRAM_MORFOBYTE_FULL"
                $erc = Eval-Run $morfoDir
                Write-Status "EVAL_DONE_MOE_ENGRAM_MORFOBYTE_FULL rc=$erc"
            } else {
                Write-Status "ERROR_MOE_ENGRAM_MORFOBYTE_FULL rc=$rc"
            }
        } else {
            Write-Status "SKIP_MORFOBYTE_TIME_OR_DISK elapsed=$([math]::Round($elapsedMin,1))min free_gb=$(Free-GB-C)"
        }
    } else {
        Write-Status "SKIP_MORFOBYTE_ALREADY_DONE"
    }

    Write-Status "ALL_DONE_1B total_min=$([math]::Round(((Get-Date) - $tRunStart).TotalMinutes, 1))"
} catch {
    Write-Status "FATAL_ERROR $_"
} finally {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $last = if (Test-Path $statusFile) { Get-Content $statusFile -Tail 1 } else { "SIN_STATUS" }
    New-Item -ItemType Directory -Force -Path "C:\cola_torre" | Out-Null
    "$ts | $last" | Out-File -FilePath $doneFile -Encoding utf8
    Write-Status "WROTE_DONE_FILE $doneFile"
}
