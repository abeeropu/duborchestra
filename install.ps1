# DubOrchestra one-command installer (Windows, PowerShell 5.1+)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Say($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }

# 1) Find a Python 3.10-3.12 launcher
$candidates = @(
  @{ exe = "py";    pre = @("-3.12") },
  @{ exe = "py";    pre = @("-3.11") },
  @{ exe = "py";    pre = @("-3.10") },
  @{ exe = "python"; pre = @() }
)
$py = $null
foreach ($c in $candidates) {
  $cmd = Get-Command $c.exe -ErrorAction SilentlyContinue
  if (-not $cmd) { continue }
  try {
    $ver = & $cmd.Source @($c.pre) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($ver -match '^3\.(10|11|12)$') { $py = $c; break }
  } catch { }
}
if (-not $py) {
  Write-Host "Need Python 3.10-3.12 (https://www.python.org/downloads/)." -ForegroundColor Red
  exit 1
}
$pyExe = (Get-Command $py.exe).Source
Say ("Using Python: " + (& $pyExe @($py.pre) --version))

# 2) ffmpeg
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "ffmpeg not found. Install it first:  winget install Gyan.FFmpeg" -ForegroundColor Red
  exit 1
}

Say "Creating virtualenv .venv"
& $pyExe @($py.pre) -m venv .venv
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install -q -U pip wheel

Say "Detecting GPU for the right PyTorch build"
$torchIndex = ""
try {
  $nv = Get-Command nvidia-smi -ErrorAction SilentlyContinue
  if ($nv) {
    $cc = (& $nv.Source --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($cc) { $cc = "$cc".Trim() }
    if ($cc -match '^(5|6)\.' -or $cc -in @('7.0', '7.5')) { $torchIndex = "https://download.pytorch.org/whl/cu126" }
    else { $torchIndex = "https://download.pytorch.org/whl/cu128" }
  } else {
    $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
    if ($gpus | Where-Object { $_.Name -match 'AMD|Radeon' }) {
      Write-Host "AMD GPU on Windows: no official ROCm PyTorch wheel - using the CPU build (llama.cpp Vulkan can still be used)." -ForegroundColor Yellow
    } elseif ($gpus | Where-Object { $_.Name -match 'Intel' }) {
      $torchIndex = "https://download.pytorch.org/whl/xpu"
    }
  }
} catch { Write-Host "GPU detection skipped: $_" -ForegroundColor Yellow }
if ($torchIndex) {
  Say "Installing PyTorch GPU build ($torchIndex)"
  & $vpy -m pip install -q torch --index-url $torchIndex
  if ($LASTEXITCODE -ne 0) { Write-Host "GPU torch wheel failed - will use the CPU build" -ForegroundColor Yellow }
}

Say "Installing DubOrchestra + stage backends (5-15 min the first time)"
& $vpy -m pip install -q -e ".[asr,diarize,translate,tts,draft,shots,ui]"

if (-not (Test-Path (Join-Path $PSScriptRoot "config.yaml"))) {
  Copy-Item (Join-Path $PSScriptRoot "config.example.yaml") (Join-Path $PSScriptRoot "config.yaml")
  Write-Host "created config.yaml from config.example.yaml"
}

Say "Done."
Write-Host @"

Next steps:
  .\.venv\Scripts\Activate.ps1
  duborchestra                         # plug and play: opens the web UI on http://127.0.0.1:7860
  # or: duborchestra run -i episode.mp4
  # before every job it auto-updates if a safe update exists and auto-installs missing deps
  `$env:HF_TOKEN = "hf_xxx"            # free token; accept pyannote/speaker-diarization-community-1 terms once
  python scripts\download_models.py    # optional: pre-fetch ~12-15 GB of weights now instead of on first job
"@
