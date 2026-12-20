<#
.SYNOPSIS
  One-time setup on a Windows VM: .venv, pinned packages, checks, unit tests,
  speed benchmark.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\setup.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File vm\setup.ps1 -Python "C:\Python312\python.exe"
.EXAMPLE
  # NVIDIA GPU only (not needed: these DRL jobs run faster on CPU). Copy the
  # index URL for your CUDA version from https://pytorch.org/get-started/
  powershell -ExecutionPolicy Bypass -File vm\setup.ps1 -TorchIndex https://download.pytorch.org/whl/cu128
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$TorchIndex = "",
    [switch]$SkipTests
)
# Windows PowerShell 5.1 turns anything a native program writes to stderr
# (pip notices, "Python not found") into a terminating error under "Stop".
# Every native call below checks $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo
Write-Host "Repository: $Repo"

function Test-PyVersion([string]$Exe, [string[]]$PreArgs) {
    $null = & $Exe @PreArgs -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>&1
    return ($LASTEXITCODE -eq 0)
}

# Python 3.11-3.14; the py launcher is tried first, 3.12 first.
$PyExe = $null
$PyArgs = @()
if ($Python) {
    if (Test-PyVersion $Python @()) { $PyExe = $Python }
} else {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in @("3.12", "3.13", "3.11", "3.14")) {
            if (Test-PyVersion "py" @("-$v")) { $PyExe = "py"; $PyArgs = @("-$v"); break }
        }
    }
    if (-not $PyExe) {
        $plain = Get-Command python -ErrorAction SilentlyContinue
        if ($plain -and (Test-PyVersion $plain.Source @())) { $PyExe = $plain.Source }
    }
}
if (-not $PyExe) {
    Write-Error "Python 3.11 or newer not found. Install Python 3.12 from https://www.python.org (tick 'Add python.exe to PATH'), then run this script again."
    exit 1
}
& $PyExe @PyArgs -c "import sys; print('Using Python', sys.version.split()[0], 'at', sys.executable)"

$VenvPy = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating .venv ..."
    & $PyExe @PyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Error "venv creation failed"; exit 1 }
}

& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Write-Error "pip upgrade failed"; exit 1 }
if ($TorchIndex) {
    & $VenvPy -m pip install "torch==2.11.0" --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) { Write-Error "torch install from $TorchIndex failed"; exit 1 }
}
& $VenvPy -m pip install -r vm\requirements-vm.txt
if ($LASTEXITCODE -ne 0) { Write-Error "package install failed"; exit 1 }

Write-Host ""
Write-Host "=== Checks ==="
& $VenvPy -m vm.runner doctor --save-dir auto
$doctorExit = $LASTEXITCODE

if (-not $SkipTests) {
    Write-Host ""
    Write-Host "=== Unit tests (about one minute) ==="
    $env:PYTHONPATH = $Repo
    & $VenvPy -m unittest discover -s federated/tests -p "test_*.py"
    if ($LASTEXITCODE -ne 0) { Write-Error "unit tests failed"; exit 1 }
}

Write-Host ""
Write-Host "=== Speed of this machine ==="
& $VenvPy -m vm.runner bench

Write-Host ""
if ($doctorExit -ne 0) {
    Write-Warning "doctor reported a problem (see above). Fix it before the full run."
}
Write-Host "Next (about 5 minutes): powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign smoke -Schedule smoke -Foreground"
