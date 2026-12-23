$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Version = $env:VANCROFT_VERSION
if (-not $Version) {
    $Toml = Get-Content (Join-Path $Root "pyproject.toml") -Raw
    if ($Toml -match 'version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "2.0.2"
    }
}
$Version = $Version.TrimStart("v")

$BuildDir = Join-Path $Root "build"
$BinStage = Join-Path $BuildDir "win_bin"
New-Item -ItemType Directory -Force -Path $BinStage | Out-Null

# Bundle self-contained static ffmpeg/ffprobe (includes libass)
if (-not (Test-Path (Join-Path $BinStage "ffmpeg.exe"))) {
    $FfZip = Join-Path $BuildDir "ffmpeg.zip"
    $FfExtract = Join-Path $BuildDir "ffmpeg_tmp"
    Write-Host "Downloading static ffmpeg essentials (with libass)..."
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfZip
    if (Test-Path $FfExtract) { Remove-Item $FfExtract -Recurse -Force }
    Expand-Archive -Path $FfZip -DestinationPath $FfExtract -Force
    $FfBin = Get-ChildItem -Path $FfExtract -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    $FpBin = Get-ChildItem -Path $FfExtract -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
    if (-not $FfBin -or -not $FpBin) { throw "ffmpeg.exe or ffprobe.exe not found in archive" }
    Copy-Item $FfBin.FullName (Join-Path $BinStage "ffmpeg.exe") -Force
    Copy-Item $FpBin.FullName (Join-Path $BinStage "ffprobe.exe") -Force
    Remove-Item $FfZip, $FfExtract -Recurse -Force -ErrorAction SilentlyContinue
}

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
    --collect-all faster_whisper `
    --collect-all ctranslate2 `
    --collect-all yt_dlp_ejs `
    --collect-all webview `
    --hidden-import vancroft.api `
    --hidden-import vancroft.desktop `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.protocols.websockets.auto `
    --hidden-import uvicorn.lifespan.on `
    @IconArgs `
    vancroft_app.py

$OutBin = Join-Path $Root "dist\Vancroft\_internal\bin"
New-Item -ItemType Directory -Force -Path $OutBin | Out-Null
Copy-Item (Join-Path $BinStage "ffmpeg.exe") $OutBin -Force
Copy-Item (Join-Path $BinStage "ffprobe.exe") $OutBin -Force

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
