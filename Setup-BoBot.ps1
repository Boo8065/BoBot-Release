$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$adb = Join-Path $projectRoot "dependencies\platform-tools\adb.exe"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (!(Test-Path -LiteralPath $adb -PathType Leaf)) {
    throw "Bundled ADB was not found: $adb"
}

if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & $pyLauncher.Source -3.13 -c "import struct, sys; assert sys.version_info[:2] == (3, 13); assert struct.calcsize('P') == 8"
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.13 (64-bit) was not found. Install it, then run Setup-BoBot.ps1 again."
        }

        & $pyLauncher.Source -3.13 -m venv (Join-Path $projectRoot ".venv")
    }
    else {
        $pythonLauncher = Get-Command python.exe -ErrorAction SilentlyContinue
        if (!$pythonLauncher) {
            throw "Python 3.13 (64-bit) is required. Install it, then run Setup-BoBot.ps1 again."
        }

        & $pythonLauncher.Source -c "import struct, sys; assert sys.version_info[:2] == (3, 13); assert struct.calcsize('P') == 8"
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.13 (64-bit) was not found. Install it, then run Setup-BoBot.ps1 again."
        }

        & $pythonLauncher.Source -m venv (Join-Path $projectRoot ".venv")
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the BoBot virtual environment."
    }
}

& $python -c "import struct, sys; assert sys.version_info[:2] == (3, 13); assert struct.calcsize('P') == 8"
if ($LASTEXITCODE -ne 0) {
    throw "The existing .venv must use 64-bit Python 3.13. Recreate it with Python 3.13, then rerun Setup-BoBot.ps1."
}

& $python -m pip install -r (Join-Path $projectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Could not install BoBot runtime dependencies. Check your internet connection and rerun Setup-BoBot.ps1."
}

& $adb version
if ($LASTEXITCODE -ne 0) {
    throw "The bundled ADB could not start."
}

Write-Host "BoBot setup is complete. Run Open-BoBot-GUI.vbs to open the Dashboard." -ForegroundColor Green
