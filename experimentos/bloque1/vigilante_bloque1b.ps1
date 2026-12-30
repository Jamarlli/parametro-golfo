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

function Wait-GpuFree([int]$checks, [string]$tag) {
    # Solo nvidia-smi; nunca WSL. Cada check = 30s.
    $freeStreak = 0
    while ($true) {
        $memRaw = (& $nvidiaSmi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($memRaw) { $memRaw = $memRaw.Trim() }
        $mem = 99999
        if ($memRaw -match '^\d+$') { $mem = [int]$memRaw }
        if ($mem -lt 4096) {
            $freeStreak++
            if ($freeStreak -eq 1) { Write-Status "GPU_FREE_${tag} mem=${mem}MiB streak=1/$checks" }
            if ($freeStreak -ge $checks) {
                Write-Status "GPU_READY_${tag} mem=${mem}MiB streak=$checks/$checks free_gb=$(Free-GB-C)"
                return
            }
        } else {
            if ($freeStreak -gt 0) { Write-Status "STREAK_RESET_${tag} mem=${mem}MiB" }
            $freeStreak = 0
        }
        Start-Sleep -Seconds 30
    }
}

function Invoke-TrainWithRetry([string]$tag, [string]$cmdLine) {
    $rc = Invoke-Logged $cmdLine
    if ($rc -eq 0) { return 0 }
    Write-Status "ERROR_FIRST_TRY_${tag} rc=$rc -> waiting GPU free for 1 automatic retry"
    Wait-GpuFree 10 "RETRY_${tag}"
    if (-not (Has-Enough-Disk "retry_$tag")) { return $rc }
    Write-Status "RETRY_START_${tag}"
    $rc2 = Invoke-Logged $cmdLine
    if ($rc2 -ne 0) {
        Write-Status "ERROR_AFTER_RETRY_${tag} rc=$rc2 -> skipping"
    }
    return $rc2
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
    while (-not (Test-Path $waitFile)) {
        Start-Sleep -Seconds 30
    }
    Wait-GpuFree 20 "INITIAL"

    $tRunStart = Get-Date
    Set-Location $repo
    $outRoot = "$repo\resultados\bloque1"
    New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

    # --- PASO 1: loom-moe completo (con reanudación automática y 1 reintento) ---
    $loomDir = "$outRoot\loom_moe_48e_s101"
    if (-not (Test-Path "$loomDir\resumen.json")) {
        if (Has-Enough-Disk "loom_moe_full") {
            Write-Status "START_LOOM_MOE_FULL free_gb=$(Free-GB-C)"
            $cmdLoom = "`"$py`" experimentos\loom_moe\train.py --core-experts 48 --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$loomDir`""
            $rc = Invoke-TrainWithRetry "LOOM_MOE" $cmdLoom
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

    # --- PASO 2: moe-engram + morfobyte completo (sin corte de 340 min; solo disco y GPU libre) ---
    $morfoDir = "$outRoot\moe_engram_engram_morfobyte_s101"
    if (-not (Test-Path "$morfoDir\resumen.json")) {
        if (Has-Enough-Disk "moe_engram_morfobyte_full") {
            Wait-GpuFree 4 "PRE_MORFO"
            Write-Status "START_MOE_ENGRAM_MORFOBYTE_FULL free_gb=$(Free-GB-C)"
            $cmdMorfo = "`"$py`" experimentos\moe_engram\train.py --ngram-mode engram --morfobyte --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$morfoDir`""
            $rc = Invoke-TrainWithRetry "MOE_ENGRAM_MORFOBYTE" $cmdMorfo
            if ($rc -eq 0) {
                Write-Status "TRAIN_DONE_MOE_ENGRAM_MORFOBYTE_FULL"
                $erc = Eval-Run $morfoDir
                Write-Status "EVAL_DONE_MOE_ENGRAM_MORFOBYTE_FULL rc=$erc"
            } else {
                Write-Status "ERROR_MOE_ENGRAM_MORFOBYTE_FULL rc=$rc"
            }
        }
    } else {
        Write-Status "SKIP_MORFOBYTE_ALREADY_DONE"
        $erc = Eval-Run $morfoDir
        Write-Status "EVAL_CHECK_MORFOBYTE rc=$erc"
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
