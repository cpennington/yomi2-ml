# Starts, stops or restarts the training dashboard (python/dashboard.py) on all interfaces, port 8765, so it is reachable over the LAN or a VPN
# (http://<this machine>:8765). It only ever stops the process it started: the one whose id is in data/full/dashboard.pid.
#   powershell -File scripts\dashboard.ps1 restart     (or start | stop | status)
param([string]$Action = "status")
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root "data\full\dashboard.pid"
function Get-DashPid { if (Test-Path $pidFile) { $p = [int](Get-Content $pidFile); if (Get-Process -Id $p -ErrorAction SilentlyContinue) { return $p } } return $null }
function Stop-Dash {
  $p = Get-DashPid
  if ($p) { Stop-Process -Id $p -Force; Write-Output "stopped dashboard (pid $p)" } else { Write-Output "no dashboard of ours running" }
  Remove-Item $pidFile -ErrorAction SilentlyContinue
}
function Start-Dash {
  if (Get-DashPid) { Write-Output "already running (pid $(Get-DashPid))"; return }
  $listen = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
  if ($listen) { Write-Output "port 8765 is held by pid $($listen[0].OwningProcess), which this script did not start; stop it yourself first"; return }
  # detached from this shell's job (scripts/detach.py), so it survives the terminal or session that started it
  $py = Join-Path $root ".venv\Scripts\python.exe"
  $id = & $py (Join-Path $root "scripts\detach.py") $pidFile (Join-Path $root "data\full\dashboard.out") (Join-Path $root "data\full\dashboard.err") -- $py (Join-Path $root "python\dashboard.py") --host 0.0.0.0
  $p = [pscustomobject]@{ Id = [int]$id }
  Write-Output "started dashboard (pid $($p.Id)) on 0.0.0.0:8765"
}
switch ($Action) {
  "start" { Start-Dash }
  "stop" { Stop-Dash }
  "restart" { Stop-Dash; Start-Sleep 2; Start-Dash }
  default { $p = Get-DashPid; if ($p) { Write-Output "running (pid $p)" } else { Write-Output "not running (or not started by this script)" } }
}
