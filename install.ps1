# Veltr installer for Windows.
#
#   irm https://github.com/eetwasherealongtimeago-wq/Veltr/releases/latest/download/install.ps1 | iex
#
# What it does:
#   1. Downloads the Veltr installer from the project's GitHub releases, plus the
#      release's SHA256SUMS.txt, and stops if the checksum differs.
#   2. Runs the installer silently for your user account only: it goes to
#      %LOCALAPPDATA%\Programs\Veltr, needs no administrator rights, and changes
#      no system security settings.
#   3. Starts Veltr once in a hidden self-check before reporting success.
# Settings, caches and logs live in %LOCALAPPDATA%\Veltr and projects in Documents\Veltr Projects;
# neither is touched.
#
# Options, set before running:  $env:VELTR_VERSION = '1.2.3'   $env:VELTR_CHANNEL = 'beta'
#   $env:VELTR_UNINSTALL = '1' (add $env:VELTR_PURGE = '1' to also delete settings, caches and logs)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Windows PowerShell's progress bar makes downloads far slower
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Fail($msg) { Write-Host "Veltr install failed: $msg" -ForegroundColor Red; throw $msg }

$repo = if ($env:VELTR_REPO) { $env:VELTR_REPO } else { 'eetwasherealongtimeago-wq/Veltr' }
$installDir = Join-Path $env:LOCALAPPDATA 'Programs\Veltr'
$exe = Join-Path $installDir 'Veltr.exe'
$dataDir = Join-Path $env:LOCALAPPDATA 'Veltr'

function Get-VeltrProcess {
  Get-Process -Name 'Veltr', 'veltr-cli' -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith("$installDir\", [StringComparison]::OrdinalIgnoreCase) }
}

if ($env:VELTR_UNINSTALL) {
  if (Get-VeltrProcess) { Fail 'Veltr is running. Quit it, then run this again.' }
  $un = Join-Path $installDir 'Uninstall Veltr.exe'
  if (Test-Path -LiteralPath $un) {
    Start-Process -FilePath $un -ArgumentList '/S', "_?=$installDir" -Wait | Out-Null
    Remove-Item -LiteralPath $installDir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host 'Veltr was removed.'
  } else { Write-Host 'Veltr is not installed for this user.' }
  Remove-Item -LiteralPath "$installDir.previous" -Recurse -Force -ErrorAction SilentlyContinue
  if ($env:VELTR_PURGE) { Remove-Item -LiteralPath $dataDir -Recurse -Force -ErrorAction SilentlyContinue; Write-Host "Deleted Veltr's settings, caches and logs." }
  else { Write-Host "Settings, caches and logs in $dataDir were kept. Set `$env:VELTR_PURGE = '1' to delete them too." }
  Write-Host 'Your projects were not touched.'
  return
}

if (-not [Environment]::Is64BitOperatingSystem) { Fail 'Veltr needs 64-bit Windows.' }
if ([Environment]::OSVersion.Version.Major -lt 10) { Fail 'Veltr needs Windows 10 or later.' }

# Smart App Control blocks every app without a paid code-signing certificate and has no per-app
# exception. Veltr does not turn it off; say so plainly instead of failing obscurely.
try {
  $sac = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' -Name VerifiedAndReputablePolicyState -ErrorAction Stop).VerifiedAndReputablePolicyState
  if ($sac -eq 1) { Write-Host 'Note: Smart App Control is on. It blocks apps that are not commercially signed, including Veltr, and Windows offers no exception for single apps.' -ForegroundColor Yellow }
} catch { }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("veltr-install-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
  if ($env:VELTR_INSTALLER) {
    # Local build (used by CI and build-install.ps1)
    $setup = $env:VELTR_INSTALLER
    $expected = $env:VELTR_INSTALLER_SHA256
    $version = 'local'
  } else {
    $headers = @{ 'User-Agent' = 'veltr-install'; 'Accept' = 'application/vnd.github+json' }
    $api = "https://api.github.com/repos/$repo/releases"
    Write-Host 'Finding the Veltr release...'
    try {
      if ($env:VELTR_VERSION) { $rel = Invoke-RestMethod -Headers $headers -Uri "$api/tags/v$($env:VELTR_VERSION.TrimStart('v'))" }
      elseif ($env:VELTR_CHANNEL -eq 'beta') { $rel = (Invoke-RestMethod -Headers $headers -Uri "$api`?per_page=1")[0] }
      else { $rel = Invoke-RestMethod -Headers $headers -Uri "$api/latest" }
    } catch { Fail "no release found on github.com/$repo ($($_.Exception.Message))" }
    $version = $rel.tag_name.TrimStart('v')
    $name = "Veltr-$version-win-x64-setup.exe"
    $asset = $rel.assets | Where-Object { $_.name -eq $name } | Select-Object -First 1
    $sums = $rel.assets | Where-Object { $_.name -eq 'SHA256SUMS.txt' } | Select-Object -First 1
    if (-not $asset) { Fail "release $($rel.tag_name) has no $name" }
    if (-not $sums) { Fail "release $($rel.tag_name) has no SHA256SUMS.txt, so it can't be verified" }
    Write-Host "Downloading Veltr $version ($([math]::Round($asset.size / 1MB)) MB)..."
    $setup = Join-Path $tmp $name
    Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $setup
    $sumFile = Join-Path $tmp 'SHA256SUMS.txt'
    Invoke-WebRequest -UseBasicParsing -Uri $sums.browser_download_url -OutFile $sumFile
    $line = Get-Content -LiteralPath $sumFile | Where-Object { $_ -match "^[0-9a-fA-F]{64}\s+\*?$([regex]::Escape($name))$" } | Select-Object -First 1
    if (-not $line) { Fail "SHA256SUMS.txt has no entry for $name" }
    $expected = $line.Substring(0, 64)
  }

  if ($expected) {
    $actual = (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash
    if ($actual -ne $expected.ToUpperInvariant()) { Fail "checksum mismatch (expected $expected, got $actual). Nothing was installed." }
    Write-Host 'Checksum verified.'
  }

  Get-VeltrProcess | ForEach-Object {
    Write-Host 'Closing the running copy of Veltr...'
    $_.CloseMainWindow() | Out-Null
    if (-not $_.WaitForExit(20000)) { $_ | Stop-Process -Force }
  }

  Write-Host 'Installing...'
  $p = Start-Process -FilePath $setup -ArgumentList '/S' -Wait -PassThru
  if ($p.ExitCode -ne 0) { Fail "the installer exited with code $($p.ExitCode)" }
  if (-not (Test-Path -LiteralPath $exe)) { Fail "Veltr.exe was not found in $installDir after installing" }
  if ($version -eq 'local') { $v = (Get-Item -LiteralPath $exe).VersionInfo.ProductVersion; if ($v) { $version = $v } }

  # Start once, hidden, and check the solvers, the local server and the window toolkit work.
  $report = Join-Path $tmp 'selftest.json'
  $env:VELTR_SELF_TEST_OUT = $report
  $t = Start-Process -FilePath $exe -ArgumentList '--self-test' -Wait -PassThru
  Remove-Item Env:\VELTR_SELF_TEST_OUT
  if ($t.ExitCode -ne 0) {
    Write-Host 'Warning: Veltr installed, but its start-up check reported a problem:' -ForegroundColor Yellow
    if (Test-Path -LiteralPath $report) { Get-Content -LiteralPath $report | Write-Host }
  } elseif (Test-Path -LiteralPath $report) {
    $r = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    foreach ($w in $r.warnings) { Write-Host "Note: $w" -ForegroundColor Yellow }
  }

  Write-Host ''
  Write-Host "Veltr $version is installed in $installDir" -ForegroundColor Green
  Write-Host 'Open it from the Start menu. To update later, use Settings, Updates inside Veltr, or run this command again.'
  if (-not $env:VELTR_NO_OPEN) { Start-Process -FilePath $exe }
} finally {
  Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
