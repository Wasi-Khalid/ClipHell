$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Version = $env:VANCROFT_VERSION
if (-not $Version) {
    $Toml = Get-Content (Join-Path $Root "pyproject.toml") -Raw
    if ($Toml -match 'version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "2.0.0"
    }
}
$Version = $Version.TrimStart("v")

python scripts/make_icons.py

$IconArgs = @()
$IcoPath = Join-Path $Root "build\icons\vancroft.ico"
if (Test-Path $IcoPath) {
    $IconArgs = @("--icon", $IcoPath)
}

python -m PyInstaller `
    --noconfirm --clean --windowed `
    --name Vancroft `
    --add-data "static;static" `
    --add-data "fonts;fonts" `
    --add-data "pyproject.toml;." `
    --collect-data cv2 `
    --hidden-import vancroft.api `
    --hidden-import vancroft.desktop `
    @IconArgs `
    vancroft_app.py

$BinDir = Join-Path $Root "dist\Vancroft\_internal\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
foreach ($Tool in @("ffmpeg", "ffprobe")) {
    $Cmd = Get-Command $Tool -ErrorAction SilentlyContinue
    if ($Cmd) {
        Copy-Item $Cmd.Source -Destination $BinDir -Force
    }
}

$Iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
if (-not $Iscc) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) {
        $Iscc = $DefaultIscc
    }
}
if (-not $Iscc) {
    throw "Inno Setup (ISCC.exe) not found."
}

& $Iscc "/DMyAppVersion=$Version" "scripts\vancroft.iss"
Write-Host "Built dist\Vancroft-v$Version-Windows-x64-Setup.exe"
