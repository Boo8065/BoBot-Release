# ==========================================================
# BOBOT - LIVE LAUNCHER
# Dynamic Build Identity / Automatic 2x Loot OCR
# ==========================================================

$ErrorActionPreference = "Stop"

# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$adb = Join-Path $projectRoot "dependencies\platform-tools\adb.exe"
$device = "emulator-5554"

# ==========================================================
# LIVE ENVIRONMENT
# ==========================================================

$env:BOBOT_PROJECT_ROOT = $projectRoot
$env:BOBOT_DEVICE_ID = $device
$env:BOBOT_ENABLE_DEVICE_INTERACTION = "1"
$env:BOBOT_ATTACK_PROFILE = "dragon"
$env:BOBOT_ENABLE_LIVE_DEPLOYMENT = "1"
$env:BOBOT_ENABLE_BATTLE_MONITOR = "1"
$env:BOBOT_HUD_VERIFY_ONLY = "0"

# ==========================================================
# HEADER
# ==========================================================

Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "          BOBOT LIVE LAUNCHER" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# ==========================================================
# FILE VALIDATION
# ==========================================================

Write-Host "`n===== FILE VALIDATION ====="

foreach ($file in @(
    $python,
    $adb,
    (Join-Path $projectRoot "main.py"),
    (Join-Path $projectRoot "version.py")
)) {
    if (!(Test-Path $file)) {
        throw "Required file not found: $file"
    }
}

Write-Host "[PASS] Required files found." -ForegroundColor Green

# ==========================================================
# PYTHON VALIDATION
# ==========================================================

Write-Host "`n===== PYTHON VERSION ====="

$pythonVersion = & $python -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"

if ($LASTEXITCODE -ne 0) {
    throw "Unable to execute project Python."
}

Write-Host "Python: $pythonVersion"

if ($pythonVersion -notmatch '^3\.13\.') {
    throw "BoBot requires Python 3.13. Detected: $pythonVersion"
}

Write-Host "[PASS] Python 3.13 verified." -ForegroundColor Green

# ==========================================================
# DYNAMIC BUILD IDENTITY
# ==========================================================

Write-Host "`n===== BUILD IDENTITY ====="

$metadataLines = @(
    & $python -c "import version; print(version.PROJECT_NAME); print(version.VERSION); print(version.BUILD_NUMBER); print(version.BUILD_ID); print(version.RELEASE_STATUS)"
)

if ($LASTEXITCODE -ne 0) {
    throw "Unable to retrieve build metadata."
}

if ($metadataLines.Count -ne 5) {
    throw "Unexpected build metadata format."
}

$buildInfo = [PSCustomObject]@{
    project_name  = [string]$metadataLines[0]
    version       = [string]$metadataLines[1]
    build_number  = [string]$metadataLines[2]
    build_id      = [string]$metadataLines[3]
    release_status = [string]$metadataLines[4]
}

if ($buildInfo.project_name -ne "BoBot") {
    throw "Unexpected project name."
}

if ([string]::IsNullOrWhiteSpace($buildInfo.version)) {
    throw "Project version is missing."
}

if ($buildInfo.build_number -notmatch '^\d+$') {
    throw "Invalid build number."
}

$buildNumber = [int]$buildInfo.build_number
$expectedBuildId = "{0:D4}" -f $buildNumber

if ($buildInfo.build_id -ne $expectedBuildId) {
    throw "Build ID mismatch. Expected $expectedBuildId."
}

Write-Host "Project       : $($buildInfo.project_name)"
Write-Host "Version       : $($buildInfo.version)"
Write-Host "Build Number  : $($buildInfo.build_number)"
Write-Host "Build ID      : $($buildInfo.build_id)"
Write-Host "Release Status: $($buildInfo.release_status)"

Write-Host "[PASS] Build identity verified." -ForegroundColor Green
# AUTOMATIC 2X LOOT OCR VALIDATION
# ==========================================================

Write-Host "`n===== AUTOMATIC 2X OCR CHECK ====="

& $python -c "import vision.scouting.enemy_loot_ocr as m; assert callable(m._classify_2x); assert callable(m._read_2x_loot); assert callable(m._read_normal_loot); print('Enemy loot OCR:', m.__file__); print('Automatic classifier: AVAILABLE'); print('Normal loot OCR: AVAILABLE'); print('2x loot OCR: AVAILABLE')"

if ($LASTEXITCODE -ne 0) {
    throw "Automatic 2x OCR integration check failed."
}

Write-Host "[PASS] Normal and 2x OCR functions available." -ForegroundColor Green

# ==========================================================
# LIVE CONFIGURATION
# ==========================================================

Write-Host "`n===== LIVE CONFIGURATION ====="

Write-Host "Project Root       : $env:BOBOT_PROJECT_ROOT"
Write-Host "Python             : $pythonVersion"
Write-Host "Attack Profile     : $env:BOBOT_ATTACK_PROFILE"
Write-Host "Device Interaction : $env:BOBOT_ENABLE_DEVICE_INTERACTION"
Write-Host "Live Deployment    : $env:BOBOT_ENABLE_LIVE_DEPLOYMENT"
Write-Host "Battle Monitor     : $env:BOBOT_ENABLE_BATTLE_MONITOR"
Write-Host "HUD Verify Only    : $env:BOBOT_HUD_VERIFY_ONLY"
Write-Host "2x Loot OCR        : ENABLED"

# ==========================================================
# ADB VALIDATION
# ==========================================================

Write-Host "`n===== ADB DEVICE CHECK ====="

& $adb devices -l

if ($LASTEXITCODE -ne 0) {
    throw "ADB device discovery failed."
}

$stateOutput = & $adb -s $device get-state
$adbExitCode = $LASTEXITCODE
$state = ($stateOutput | Out-String).Trim()

if ($adbExitCode -ne 0 -or $state -ne "device") {
    throw "Target device $device is not connected or ready."
}

Write-Host "[PASS] Target device connected." -ForegroundColor Green

# ==========================================================
# CLASH OF CLANS PACKAGE CHECK
# ==========================================================

Write-Host "`n===== GAME PACKAGE CHECK ====="

$packages = & $adb -s $device shell pm list packages

if ($LASTEXITCODE -ne 0) {
    throw "Unable to inspect installed packages."
}

$game = $packages | Where-Object {
    $_.Trim() -eq "package:com.supercell.clashofclans"
}

if (!$game) {
    throw "Clash of Clans package not detected."
}

Write-Host $game
Write-Host "[PASS] Clash of Clans detected." -ForegroundColor Green

# ==========================================================
# DISPLAY CONFIGURATION
# ==========================================================

Write-Host "`n===== DISPLAY RESOLUTION ====="

& $adb -s $device shell wm size

if ($LASTEXITCODE -ne 0) {
    throw "Display resolution check failed."
}

Write-Host "`n===== DISPLAY DENSITY ====="

& $adb -s $device shell wm density

if ($LASTEXITCODE -ne 0) {
    throw "Display density check failed."
}

# ==========================================================
# LIVE EXECUTION CONFIRMATION
# ==========================================================

Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "       WARNING: LIVE GAMEPLAY" -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Cyan

Write-Host "Project        : $($buildInfo.project_name)"
Write-Host "Version        : $($buildInfo.version)"
Write-Host "Build          : $($buildInfo.build_id)"
Write-Host "Attack Profile : $env:BOBOT_ATTACK_PROFILE"
Write-Host "Device         : $device"
Write-Host "Deployment     : ENABLED" -ForegroundColor Yellow
Write-Host "Battle Monitor : ENABLED"
Write-Host "HUD Verify     : DISABLED"
Write-Host "2x Loot OCR    : ENABLED"

Write-Host ""
Write-Host "Actual troop deployment is enabled." -ForegroundColor Yellow
Write-Host "Verify your active account and game state before continuing." -ForegroundColor Yellow

$confirmation = Read-Host "`nType START to launch BoBot"

if ($confirmation -cne "START") {
    Write-Host "`nLaunch cancelled." -ForegroundColor Yellow
    return
}

# ==========================================================
# LIVE EXECUTION
# ==========================================================

Write-Host "`nLaunching $($buildInfo.project_name) Build $($buildInfo.build_id)..." -ForegroundColor Green

& $python (Join-Path $projectRoot "main.py")
$botExitCode = $LASTEXITCODE

if ($botExitCode -ne 0) {
    throw "BoBot exited with error code $botExitCode. Review diagnostic logs."
}

Write-Host "`n=========================================" -ForegroundColor Green
Write-Host "       BOBOT EXECUTION COMPLETED" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Green

Write-Host "Build      : $($buildInfo.build_id)"
Write-Host "Exit Code  : $botExitCode"

