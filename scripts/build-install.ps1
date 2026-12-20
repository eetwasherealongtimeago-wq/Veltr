# Builds Veltr from its source code on this PC and installs it, without waiting for a release.
#
#   irm https://raw.githubusercontent.com/eetwasherealongtimeago-wq/Veltr/HEAD/scripts/build-install.ps1 | iex
#
# No Visual Studio or administrator rights needed. Into %LOCALAPPDATA%\Veltr\build it downloads the
# source (the default branch unless $env:VELTR_REF is set), uv from its GitHub releases (checked
# against the published SHA-256), which provides Python 3.12, and NSIS from its official release if
# makensis isn't installed. It installs Veltr's Python packages and PyInstaller, builds the installer and
# runs it with install.ps1, which installs for your user account only and runs Veltr's start-up check.
# The web UI is rebuilt when Node.js 20 or later is installed; otherwise the build committed with the
# source is used. Allow 5 to 15 minutes and about 3 GB of free space; the build folder is deleted
# afterwards (uv, Python and NSIS are kept for next time).
#
# Options, set before running:  $env:VELTR_REF = '<branch, tag or commit>'   $env:VELTR_KEEP_BUILD = '1'
# Run it from a checkout (.\scripts\build-install.ps1) to build that checkout instead.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Windows PowerShell's progress bar makes downloads far slower
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

& {
  function Fail($msg) { Write-Host "Veltr build failed: $msg" -ForegroundColor Red; throw $msg }
  function Run($what, $exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$what failed (see above)" }
  }
  function Get-Verified($url, $file, $expected) {
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $file
    $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($actual -ne $expected.ToUpperInvariant()) { Remove-Item -LiteralPath $file -Force; Fail "checksum mismatch for $url. Nothing was installed; run this again." }
  }

  if (-not [Environment]::Is64BitOperatingSystem) { Fail 'Veltr needs 64-bit Windows.' }
  $repo = if ($env:VELTR_REPO) { $env:VELTR_REPO } else { 'eetwasherealongtimeago-wq/Veltr' }
  $ref = if ($env:VELTR_REF) { $env:VELTR_REF } else { 'HEAD' }
  $work = if ($env:VELTR_BUILD_DIR) { $env:VELTR_BUILD_DIR } else { Join-Path $env:LOCALAPPDATA 'Veltr\build' }
  New-Item -ItemType Directory -Force -Path $work | Out-Null

  # Source: this checkout when run from one, otherwise a fresh download.
  $src = $null
  $downloaded = $false
  if ($env:VELTR_SOURCE) { $src = $env:VELTR_SOURCE }
  elseif ($PSCommandPath -and (Test-Path (Join-Path $PSScriptRoot '..\pyproject.toml'))) {
    $d = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
    if ((Get-Content (Join-Path $d 'pyproject.toml') -Raw) -match '(?m)^name = "veltr"') { $src = $d }
  }
  if (-not $src) {
    $src = Join-Path $work 'src'
    $downloaded = $true
    Write-Host "Downloading the Veltr source ($ref)..."
    if (Test-Path $src) { Remove-Item -LiteralPath $src -Recurse -Force }
    $zip = Join-Path $work 'source.zip'
    try { Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/$repo/archive/$ref.zip" -OutFile $zip } catch { Fail "couldn't download the source for $ref from github.com/$repo" }
    $unpacked = Join-Path $work 'source-unpacked'
    if (Test-Path $unpacked) { Remove-Item -LiteralPath $unpacked -Recurse -Force }
    Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
    $top = Get-ChildItem -LiteralPath $unpacked -Directory | Select-Object -First 1
    if (-not $top) { Fail 'the source download was empty' }
    Move-Item -LiteralPath $top.FullName -Destination $src
    Remove-Item -LiteralPath $unpacked, $zip -Recurse -Force
  }
  Write-Host "Building from $src"

  # uv: installs Python and the packages, only for building.
  $uvDir = Join-Path $work 'uv'
  $uv = Join-Path $uvDir 'uv.exe'
  if (-not (Test-Path $uv)) {
    Write-Host 'Downloading uv, used only to build Veltr...'
    $name = 'uv-x86_64-pc-windows-msvc.zip'
    $base = 'https://github.com/astral-sh/uv/releases/latest/download'
    # Saved to a file and read as text: GitHub serves it as binary, which Invoke-WebRequest returns as bytes.
    $sumFile = Join-Path $work "$name.sha256"
    Invoke-WebRequest -UseBasicParsing -Uri "$base/$name.sha256" -OutFile $sumFile
    $sum = ([IO.File]::ReadAllText($sumFile).Trim() -split '\s+')[0]
    Remove-Item -LiteralPath $sumFile -Force
    if ($sum -notmatch '^[0-9a-fA-F]{64}$') { Fail "couldn't read the checksum of $name" }
    $uvZip = Join-Path $work $name
    Get-Verified "$base/$name" $uvZip $sum
    if (Test-Path $uvDir) { Remove-Item -LiteralPath $uvDir -Recurse -Force }
    Expand-Archive -LiteralPath $uvZip -DestinationPath $uvDir
    Remove-Item -LiteralPath $uvZip -Force
    $found = Get-ChildItem -LiteralPath $uvDir -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if (-not $found) { Fail 'the uv download contains no uv.exe' }
    if ($found.FullName -ne $uv) { Move-Item -LiteralPath $found.FullName -Destination $uv }
  }
  $env:UV_PYTHON_INSTALL_DIR = Join-Path $work 'python'
  $env:UV_CACHE_DIR = Join-Path $work 'uv-cache'

  # NSIS (makensis) builds the setup program.
  $makensis = (Get-Command makensis -ErrorAction SilentlyContinue).Source
  foreach ($c in @("${env:ProgramFiles(x86)}\NSIS\makensis.exe", "$env:ProgramFiles\NSIS\makensis.exe", (Join-Path $work 'nsis\makensis.exe'))) {
    if (-not $makensis -and $c -and (Test-Path $c)) { $makensis = $c }
  }
  if (-not $makensis) {
    Write-Host 'Downloading NSIS, used only to build the Veltr installer...'
    # The official NSIS 3.11 zip from SourceForge. Its SHA-256 is pinned here (the file's SHA-1,
    # ef7ff767e5cbd9edd22add3a32c9b8f4500bb10d, matches the one SourceForge publishes), so a changed file is refused.
    $nsisVer = '3.11'
    $nsisSha = 'c7d27f780ddb6cffb4730138cd1591e841f4b7edb155856901cdf5f214394fa1'
    $nsisZip = Join-Path $work "nsis-$nsisVer.zip"
    Invoke-WebRequest -UseBasicParsing -UserAgent 'curl' -Uri "https://downloads.sourceforge.net/project/nsis/NSIS%203/$nsisVer/nsis-$nsisVer.zip" -OutFile $nsisZip
    $got = (Get-FileHash -LiteralPath $nsisZip -Algorithm SHA256).Hash
    if ($got -ne $nsisSha.ToUpperInvariant()) { Remove-Item -LiteralPath $nsisZip -Force; Fail "NSIS checksum mismatch (got $got). Install NSIS from nsis.sourceforge.io, then run this again." }
    $nsisTmp = Join-Path $work 'nsis-unpacked'
    if (Test-Path $nsisTmp) { Remove-Item -LiteralPath $nsisTmp -Recurse -Force }
    Expand-Archive -LiteralPath $nsisZip -DestinationPath $nsisTmp
    $nsisDir = Join-Path $work 'nsis'
    if (Test-Path $nsisDir) { Remove-Item -LiteralPath $nsisDir -Recurse -Force }
    Move-Item -LiteralPath (Get-ChildItem -LiteralPath $nsisTmp -Directory | Select-Object -First 1).FullName -Destination $nsisDir
    Remove-Item -LiteralPath $nsisTmp, $nsisZip -Recurse -Force
    $makensis = Join-Path $nsisDir 'makensis.exe'
  }
  $env:Path = "$(Split-Path $makensis);$env:Path"

  $venv = Join-Path $work 'venv'
  $py = Join-Path $venv 'Scripts\python.exe'
  Write-Host "Preparing Python 3.12 and Veltr's packages..."
  if (Test-Path $venv) { Remove-Item -LiteralPath $venv -Recurse -Force }
  Run 'Setting up Python 3.12' $uv @('venv', '--quiet', '--python', '3.12', $venv)
  Push-Location $src
  try {
    Run 'Installing the Python packages' $uv @('pip', 'install', '--quiet', '--python', $py, '.[all]', 'pyinstaller', 'certifi')
    $front = @('--skip-frontend')
    if (Get-Command npm.cmd -ErrorAction SilentlyContinue) {
      $major = [int]((& node -p "process.versions.node.split('.')[0]") | Out-String).Trim()
      if ($major -ge 20) { $front = @() }
    }
    Write-Host 'Building...'
    Run 'The build' $py (@('packaging\build.py') + $front)
    $setup = Get-ChildItem -Path (Join-Path $src 'dist') -Filter 'Veltr-*-win-x64-setup.exe' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $setup) { Fail "the build made no installer in $src\dist" }

    Write-Host 'Installing...'
    $env:VELTR_INSTALLER = $setup.FullName
    $env:VELTR_INSTALLER_SHA256 = (Get-FileHash -LiteralPath $setup.FullName -Algorithm SHA256).Hash
    try { & (Join-Path $src 'install.ps1') } finally { Remove-Item Env:VELTR_INSTALLER, Env:VELTR_INSTALLER_SHA256 -ErrorAction SilentlyContinue }
  } finally {
    Pop-Location
  }
  if (-not $env:VELTR_KEEP_BUILD) {
    Remove-Item -LiteralPath $venv, $env:UV_CACHE_DIR -Recurse -Force -ErrorAction SilentlyContinue
    if ($downloaded) { Remove-Item -LiteralPath $src -Recurse -Force -ErrorAction SilentlyContinue }
    else { Remove-Item -LiteralPath (Join-Path $src 'build\pyinstaller') -Recurse -Force -ErrorAction SilentlyContinue }
  }
}
