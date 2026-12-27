# DubOrchestra - one-line launcher for Windows (PowerShell 5.1+)
#
#   irm https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.ps1 | iex
#
# With arguments (e.g. dub one file headless):
#   iex "& { $(irm https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.ps1) } run episode.mp4"
#
# It downloads quickstart.py (the Python bootstrapper), which installs DubOrchestra and starts it:
# no arguments = the web UI opens in your browser.

# No global $ErrorActionPreference here: this script usually runs inside the user's own session via `iex`,
# and changing that setting would leak into their shell. Errors are handled where they can happen.

$url = if ($env:DUBORCHESTRA_QUICKSTART_URL) { $env:DUBORCHESTRA_QUICKSTART_URL } else { "https://raw.githubusercontent.com/abeeropu/duborchestra/main/quickstart.py" }

function Find-DubPython {
  $cands = @(
    @{ exe = "py";      pre = @("-3.12") },
    @{ exe = "py";      pre = @("-3.11") },
    @{ exe = "py";      pre = @("-3.10") },
    @{ exe = "py";      pre = @("-3") },
    @{ exe = "python";  pre = @() },
    @{ exe = "python3"; pre = @() }
  )
  foreach ($c in $cands) {
    $cmd = Get-Command $c.exe -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    try {
      $out = & $cmd.Source @($c.pre) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
      if ("$out".Trim() -match '^3\.(1[0-9])$') { return @{ exe = $cmd.Source; pre = $c.pre } }
    } catch { }
  }
  return $null
}

$py = Find-DubPython
if (-not $py) {
  Write-Host "[duborchestra] Python 3.10+ not found - installing Python 3.12 with winget..." -ForegroundColor Yellow
  $wg = Get-Command winget -ErrorAction SilentlyContinue
  if ($wg) {
    try { & winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements | Out-Null } catch { }
    $py = Find-DubPython
    if (-not $py) {
      $p = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
      if (Test-Path $p) { $py = @{ exe = $p; pre = @() } }
    }
  }
  if (-not $py) {
    Write-Host "[duborchestra] Python 3.10+ is required. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run this line again." -ForegroundColor Red
    return
  }
}

$tmp = Join-Path $env:TEMP "duborchestra-quickstart.py"
try {
  Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $tmp -ErrorAction Stop
} catch {
  Write-Host "[duborchestra] download failed - check your internet connection ($($_.Exception.Message))" -ForegroundColor Red
  return
}

& $py.exe @($py.pre) $tmp @args
$code = $LASTEXITCODE
if ($code -ne 0) {
  # no `exit` here: when this script runs through `iex` it would close the user's PowerShell window
  Write-Host "[duborchestra] finished with exit code $code" -ForegroundColor Yellow
}
