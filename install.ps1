<#
.SYNOPSIS
    One-click uv-based installer for manga-translator-cli on Windows (PowerShell 5.1+).

.DESCRIPTION
    Ensures `uv` is installed, creates/syncs a locked Python 3.12 virtual environment
    via `uv sync --no-default-groups --group <Backend>` (honoring `[tool.uv.sources]`
    prebuilt wheels such as `pydensecrf` and matching PyTorch/ONNXRuntime backends),
    installs `manga-translator-cli` in editable mode, initializes `config/config.json`,
    and runs `doctor`.

.PARAMETER Backend
    Compute backend dependency group from pyproject.toml: cuda13.0, cuda12.6, or cpu
    (default: cuda13.0).

.PARAMETER CudaVersion
    Legacy alias for -Backend (cu130 -> cuda13.0, cu126/cu124/cu121 -> cuda12.6, cpu -> cpu).

.PARAMETER UseMirror
    Use China mirrors for PyPI (Tsinghua) and HuggingFace (hf-mirror.com). Default: $true.

.PARAMETER CliOnly
    Install lightweight CLI-only dependencies without GPU/ML backend packages.

.EXAMPLE
    .\install.ps1
.EXAMPLE
    .\install.ps1 -Backend cuda12.6
.EXAMPLE
    .\install.ps1 -Backend cpu -UseMirror:$false
.EXAMPLE
    .\install.ps1 -CliOnly
#>

[CmdletBinding()]
param(
    [ValidateSet("cuda13.0", "cuda12.6", "cpu")]
    [string]$Backend = "cuda13.0",
    [ValidateSet("", "cu130", "cu126", "cu124", "cu121", "cpu")]
    [string]$CudaVersion = "",
    [bool]$UseMirror = $true,
    [switch]$CliOnly,
    [ValidateSet("Full", "MTU", "Koharu", "Lite")]
    [string]$EngineProfile = "Full",
    [switch]$ShowPlan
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

# Map legacy -CudaVersion parameter when explicitly provided
if ($CudaVersion -and -not $PSBoundParameters.ContainsKey("Backend")) {
    $Backend = switch ($CudaVersion) {
        "cu130" { "cuda13.0" }
        "cu126" { "cuda12.6" }
        "cu124" { "cuda12.6" }
        "cu121" { "cuda12.6" }
        "cpu"   { "cpu" }
        default { "cuda13.0" }
    }
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $RepoRoot "engine_profile.ps1")
if ($CliOnly) {
    if ($PSBoundParameters.ContainsKey("EngineProfile")) { throw "Use either -CliOnly or -EngineProfile." }
    $EngineProfile = "Koharu"
}
$components = Get-MangaEngineProfile -Name $EngineProfile
if ($ShowPlan) { $components | ConvertTo-Json -Compress; return }
Set-Location $RepoRoot

Write-Host "manga-translator-cli Windows Installer (KeeE-dor/manga-translator-cli)" -ForegroundColor Green
Write-Host "Repository: $RepoRoot"
Write-Host "Options   : Backend=$Backend, UseMirror=$UseMirror, CliOnly=$CliOnly"

if ($UseMirror) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    $env:UV_DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
    Write-Host "Mirrors   : UV_DEFAULT_INDEX=Tsinghua, HF_ENDPOINT=https://hf-mirror.com" -ForegroundColor Yellow
}

# 1. Locate or install uv
Write-Step "1/4 Checking uv package manager"
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $UvCmd) {
    $LocalUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path -LiteralPath $LocalUv) {
        $UvExe = $LocalUv
    } else {
        Write-Host "uv not found; installing uv..." -ForegroundColor Yellow
        $SysPy = Get-Command python -ErrorAction SilentlyContinue
        if ($SysPy) {
            $pipArgs = @("-m", "pip", "install", "--user", "uv")
            if ($UseMirror) { $pipArgs += @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple") }
            Invoke-Checked $SysPy.Source $pipArgs
        } else {
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        }
        $UvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if ($UvCmd) {
            $UvExe = $UvCmd.Source
        } elseif (Test-Path -LiteralPath $LocalUv) {
            $UvExe = $LocalUv
        } else {
            throw "uv installation completed but uv.exe was not found on PATH. Restart PowerShell and re-run .\install.ps1."
        }
    }
} else {
    $UvExe = $UvCmd.Source
}
Write-Host "Using uv: $UvExe" -ForegroundColor Green

# 2. Sync locked Python 3.12 environment & install manga-translator-cli
$EnvName = if ($CliOnly -or $components.MTU) { ".venv" } else { (".venv-" + $EngineProfile.ToLowerInvariant()) }
$VenvDir = Join-Path $RepoRoot $EnvName
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$HarnessDir = Join-Path $RepoRoot "agent-harness"
$KoharuHarnessDir = Join-Path $RepoRoot "koharu-harness"

if ($components.MTU) {
    Write-Step "2/4 Syncing Python 3.12 environment with uv (group=$Backend)"
    $SyncArgs = @("sync", "--python", "3.12", "--no-default-groups", "--group", $Backend)
    if (Test-Path -LiteralPath (Join-Path $RepoRoot "uv.lock")) {
        $SyncArgs += "--frozen"
    }
    Invoke-Checked $UvExe $SyncArgs
    Invoke-Checked $UvExe @("pip", "install", "--python", $PythonExe, "--no-deps", "-e", $HarnessDir)
    if ($components.Koharu) {
        Invoke-Checked $UvExe @("pip", "install", "--python", $PythonExe, "--no-deps", "-e", $KoharuHarnessDir)
    }
} else {
    Write-Step "2/4 Creating lightweight CLI-only Python 3.12 environment"
    if (-not (Test-Path -LiteralPath $VenvDir)) {
        Invoke-Checked $UvExe @("venv", "--python", "3.12", $VenvDir)
    }
    Invoke-Checked $UvExe @("pip", "install", "--python", $PythonExe, "pyyaml", "pillow", "numpy", "opencv-python-headless", "-e", $HarnessDir)
    if ($components.Koharu) {
        Invoke-Checked $UvExe @("pip", "install", "--python", $PythonExe, "-e", $KoharuHarnessDir)
    }
}

# 3. Initialize config/config.json without overwriting existing config
Write-Step "3/4 Initializing engine & CLI configuration"
$EngCfg = Join-Path $RepoRoot "config\config.json"
$EngExample = Join-Path $RepoRoot "config\config-example.json"
if (-not (Test-Path -LiteralPath $EngCfg) -and (Test-Path -LiteralPath $EngExample)) {
    if ($EngineProfile -eq "Koharu" -and -not $CliOnly) {
        Invoke-Checked $PythonExe @("-c", "import json,sys,pathlib; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8-sig')); d.setdefault('agent_cli',{})['engine']='koharu'; pathlib.Path(sys.argv[2]).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')", $EngExample, $EngCfg)
    } else {
        Copy-Item -LiteralPath $EngExample -Destination $EngCfg
    }
    Write-Host "Created $EngCfg from config-example.json." -ForegroundColor Green
} else {
    Write-Host "Keeping existing config at $EngCfg."
}

# 4. Run doctor check
Write-Step "4/4 Running environment self-check (doctor)"
if ($components.MTU) {
    & $PythonExe -m cli_anything.manga_translator doctor --no-gemlatch --no-api
} else {
    if ($components.Koharu) { Invoke-Checked $PythonExe @("-c", "import cli_anything.koharu.core.pipeline") }
    & $PythonExe -m cli_anything.manga_translator --help
}
$DoctorExit = $LASTEXITCODE

Write-Host ""
Write-Host "Installation finished!" -ForegroundColor Green
Write-Host "Activate environment with: .\$EnvName\Scripts\Activate.ps1"
Write-Host "Run CLI with            : manga-translator-cli --help"
Write-Host "Open visual config UI   : .\打开调参面板.bat"
exit $DoctorExit
