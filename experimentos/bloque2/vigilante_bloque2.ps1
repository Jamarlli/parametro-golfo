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
$logFile = "$base\logs\bloque2.log"
$statusFile = "$base\logs\status_bloque2.txt"
$waitFile = "C:\cola_torre\dory_imo.hecho"
$doneFile = "C:\cola_torre\bloque2.hecho"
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
    # Solo nvidia-smi; nunca WSL. Cada check = 30s (2 checks = 1 min).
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
    Wait-GpuFree 4 "RETRY_${tag}"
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

"START_WATCHER_B2 $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') pid=$PID waiting=$waitFile + 1min_gpu<4GB" | Out-File -FilePath $statusFile -Encoding utf8

try {
    # 1. Esperar C:\cola_torre\dory_imo.hecho Y 1 minuto (2 x 30s) con GPU < 4096 MiB
    while (-not (Test-Path $waitFile)) {
        Start-Sleep -Seconds 30
    }
    Wait-GpuFree 2 "INITIAL"

    $tRunStart = Get-Date
    Set-Location $repo
    $outRoot = "$repo\resultados\bloque2"
    New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

    $jobs = @(
        @{
            Name = "mhc_stream_s101"
            PilotCmd = "`"$py`" experimentos\mhc_stream\train.py --pasos 250 --micro-batch 16 --sin-checkpoints --salida `"$outRoot\piloto_mhc_stream`""
            FullCmd  = "`"$py`" experimentos\mhc_stream\train.py --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$outRoot\mhc_stream_s101`""
            OutDir   = "$outRoot\mhc_stream_s101"
        },
        @{
            Name = "mor_loop_moe_s101"
            PilotCmd = "`"$py`" experimentos\mor_loop_moe\train.py --pasos 250 --micro-batch 16 --sin-checkpoints --salida `"$outRoot\piloto_mor_loop_moe`""
            FullCmd  = "`"$py`" experimentos\mor_loop_moe\train.py --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$outRoot\mor_loop_moe_s101`""
            OutDir   = "$outRoot\mor_loop_moe_s101"
        },
        @{
            Name = "soft_mtp_s101"
            PilotCmd = "`"$py`" experimentos\soft_mtp\train.py --pasos 250 --micro-batch 16 --sin-checkpoints --salida `"$outRoot\piloto_soft_mtp`""
            FullCmd  = "`"$py`" experimentos\soft_mtp\train.py --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$outRoot\soft_mtp_s101`""
            OutDir   = "$outRoot\soft_mtp_s101"
        },
        @{
            Name = "deltanet_hibrido_s101"
            PilotCmd = "`"$py`" experimentos\deltanet_hibrido\train.py --pasos 250 --micro-batch 16 --sin-checkpoints --salida `"$outRoot\piloto_deltanet_hibrido`""
            FullCmd  = "`"$py`" experimentos\deltanet_hibrido\train.py --micro-batch 16 --semilla 101 --reanudar --guardar-cada-seg 900 --guardar-cada-pasos 500 --salida `"$outRoot\deltanet_hibrido_s101`""
            OutDir   = "$outRoot\deltanet_hibrido_s101"
        }
    )

    foreach ($job in $jobs) {
        $name = $job.Name
        if (Test-Path "$($job.OutDir)\resumen.json") {
            Write-Status "SKIP_ALREADY_DONE_$name"
            $erc = Eval-Run $job.OutDir
            Write-Status "EVAL_CHECK_${name} rc=$erc"
            continue
        }
        if (-not (Has-Enough-Disk $name)) { continue }
        Wait-GpuFree 2 "PRE_$name"
        Write-Status "START_PILOT_$name free_gb=$(Free-GB-C)"
        $prc = Invoke-Logged $job.PilotCmd
        if ($prc -ne 0) {
            Write-Status "ERROR_PILOT_$name rc=$prc -> skipping full run"
            continue
        }
        Write-Status "START_FULL_$name free_gb=$(Free-GB-C)"
        $rc = Invoke-TrainWithRetry $name $job.FullCmd
        if ($rc -eq 0) {
            Write-Status "TRAIN_DONE_$name"
            $erc = Eval-Run $job.OutDir
            Write-Status "EVAL_DONE_${name} rc=$erc"
        } else {
            Write-Status "ERROR_FULL_$name rc=$rc"
        }
    }

    Write-Status "ALL_DONE_B2 total_min=$([math]::Round(((Get-Date) - $tRunStart).TotalMinutes, 1))"
} catch {
    Write-Status "FATAL_ERROR $_"
} finally {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $last = if (Test-Path $statusFile) { Get-Content $statusFile -Tail 1 } else { "SIN_STATUS" }
    New-Item -ItemType Directory -Force -Path "C:\cola_torre" | Out-Null
    "$ts | $last" | Out-File -FilePath $doneFile -Encoding utf8
    Write-Status "WROTE_DONE_FILE $doneFile"
}
