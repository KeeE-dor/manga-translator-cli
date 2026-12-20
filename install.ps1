<#
.SYNOPSIS
    One-click installer for manga-translator-cli on Windows (PowerShell 5.1+).

.DESCRIPTION
    Sets up a Python 3.12 Conda environment (or .venv fallback), installs PyTorch
    (CUDA or CPU) and project dependencies, installs manga-translator-cli in
    editable mode, initializes config/cli_config.json, and runs `doctor`.

.PARAMETER EnvName
    Conda environment name (default: manga-env).

.PARAMETER CudaVersion
    PyTorch wheel variant: cu124, cu121, or cpu (default: cu124).

.PARAMETER UseMirror
    Use China mirrors for PyPI (Tsinghua) and HuggingFace (hf-mirror.com). Default: $true.

.PARAMETER SkipTorch
    Skip installing PyTorch (useful if already installed).

.PARAMETER CliOnly
    Install lightweight CLI-only dependencies without GPU/ML backend packages.

.EXAMPLE
    .\install.ps1
.EXAMPLE
    .\install.ps1 -CudaVersion cpu -UseMirror:$false
.EXAMPLE
    .\install.ps1 -CliOnly
#>

[CmdletBinding()]
param(
    [string]$EnvName = "manga-env",
    [ValidateSet("cu124", "cu121", "cpu")]
    [string]$CudaVersion = "cu124",
    [bool]$UseMirror = $true,
    [switch]$SkipTorch,
    [switch]$CliOnly
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "=== $Message ===" -ForegroundColor Cyan
}

function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    Write-Host "> $FilePath $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "manga-translator-cli Windows Installer (KeeE-dor/manga-translator-cli)" -ForegroundColor Green
Write-Host "Repository: $RepoRoot"
Write-Host "Options   : EnvName=$EnvName, CudaVersion=$CudaVersion, UseMirror=$UseMirror, CliOnly=$CliOnly"

if ($UseMirror) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    $PipIndexArgs = @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple")
    Write-Host "Mirrors   : PyPI=Tsinghua, HF_ENDPOINT=https://hf-mirror.com" -ForegroundColor Yellow
} else {
    $PipIndexArgs = @()
}

# 1. Detect Conda or fallback to Python venv
Write-Step "1/5 Preparing Python 3.12 environment"
$CondaCmd = Get-Command conda -ErrorAction SilentlyContinue
$PythonExe = $null

if ($CondaCmd) {
    Write-Host "Found Conda: $($CondaCmd.Source)"
    $envList = (& conda env list 2>$null) -join "`n"
    if ($envList -notmatch "(?m)^\s*$([regex]::Escape($EnvName))\s+") {
        Invoke-Checked "conda" @("create", "-n", $EnvName, "python=3.12", "-y")
    } else {
        Write-Host "Reusing existing Conda environment '$EnvName'."
    }
    $envInfoJson = (& conda info --json | ConvertFrom-Json)
    foreach ($dir in $envInfoJson.envs) {
        if ((Split-Path -Leaf $dir) -ieq $EnvName) {
            $candidate = Join-Path $dir "python.exe"
            if (Test-Path -LiteralPath $candidate) {
                $PythonExe = $candidate
                break
            }
        }
    }
    if (-not $PythonExe) {
        throw "Could not locate python.exe inside Conda environment '$EnvName'."
    }
} else {
    Write-Host "Conda not found; falling back to local Python .venv ..." -ForegroundColor Yellow
    $SysPy = Get-Command python -ErrorAction SilentlyContinue
    if (-not $SysPy) {
        throw "Neither conda nor python was found on PATH. Please install Miniconda or Python 3.12 first."
    }
    $VenvDir = Join-Path $RepoRoot ".venv"
    if (-not (Test-Path -LiteralPath $VenvDir)) {
        Invoke-Checked $SysPy.Source @("-m", "venv", $VenvDir)
    }
    $PythonExe = Join-Path $VenvDir "Scripts\python.exe"
}

Write-Host "Using Python: $PythonExe" -ForegroundColor Green
Invoke-Checked $PythonExe (@("-m", "pip", "install", "--upgrade", "pip") + $PipIndexArgs)

# 2. Install PyTorch (unless -CliOnly or -SkipTorch)
if (-not $CliOnly -and -not $SkipTorch) {
    Write-Step "2/5 Installing PyTorch ($CudaVersion)"
    $TorchUrl = switch ($CudaVersion) {
        "cu124" { "https://download.pytorch.org/whl/cu124" }
        "cu121" { "https://download.pytorch.org/whl/cu121" }
        "cpu"   { "https://download.pytorch.org/whl/cpu" }
    }
    Invoke-Checked $PythonExe @("-m", "pip", "install", "torch", "torchvision", "--index-url", $TorchUrl)
} else {
    Write-Step "2/5 Skipping PyTorch installation"
}

# 3. Install project & CLI dependencies
Write-Step "3/5 Installing project dependencies and manga-translator-cli"
if (-not $CliOnly) {
    $PyProjectFile = Join-Path $RepoRoot "pyproject.toml"
    if (Test-Path -LiteralPath $PyProjectFile) {
        $DepScript = @'
import sys, tomllib
from pathlib import Path
data = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
deps = data.get("project", {}).get("dependencies", [])
for d in deps:
    print(d)
'@
        $prevEapDep = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $DepLines = @(& $PythonExe -c $DepScript $PyProjectFile 2>$null | Where-Object { $_ -and $_.Trim() -ne "" })
        $depExit = $LASTEXITCODE
        $ErrorActionPreference = $prevEapDep
        if ($depExit -eq 0 -and $DepLines.Count -gt 0) {
            Invoke-Checked $PythonExe (@("-m", "pip", "install") + $DepLines + $PipIndexArgs)
        }
    }
} else {
    Invoke-Checked $PythonExe (@("-m", "pip", "install", "pyyaml", "pillow", "numpy", "opencv-python-headless") + $PipIndexArgs)
}

$HarnessDir = Join-Path $RepoRoot "agent-harness"
Invoke-Checked $PythonExe (@("-m", "pip", "install", "-e", $HarnessDir) + $PipIndexArgs)

# 4. Initialize config/config.json without overwriting existing config
Write-Step "4/5 Initializing engine & CLI configuration"
$EngCfg = Join-Path $RepoRoot "config\config.json"
$EngExample = Join-Path $RepoRoot "config\config-example.json"
if (-not (Test-Path -LiteralPath $EngCfg) -and (Test-Path -LiteralPath $EngExample)) {
    Copy-Item -LiteralPath $EngExample -Destination $EngCfg
    Write-Host "Created $EngCfg from config-example.json." -ForegroundColor Green
} else {
    Write-Host "Keeping existing engine config at $EngCfg."
}

# 5. Run doctor check
Write-Step "5/5 Running environment self-check (doctor)"
& $PythonExe -m cli_anything.manga_translator doctor --no-gemlatch
$DoctorExit = $LASTEXITCODE

Write-Host ""
Write-Host "Installation finished!" -ForegroundColor Green
if ($CondaCmd) {
    Write-Host "Activate environment with: conda activate $EnvName"
} else {
    Write-Host "Activate environment with: .\.venv\Scripts\Activate.ps1"
}
Write-Host "Run CLI with: manga-translator-cli --help"
exit $DoctorExit
