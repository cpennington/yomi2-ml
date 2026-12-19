# Creates (or replaces) the two scheduled tasks that keep the training supervisor and the dashboard up: see scripts/ensure_service.py.
# Run as the training user, no elevation needed:   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_tasks.ps1   (add -Remove to delete them)
param([switch]$Remove)
$root = Split-Path -Parent $PSScriptRoot
$pyw = Join-Path $root ".venv\Scripts\pythonw.exe"
$names = @{ "Yomi2 league" = "league"; "Yomi2 dashboard" = "dashboard" }
foreach ($n in $names.Keys) {
  Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue
  if ($Remove) { continue }
  $action = New-ScheduledTaskAction -Execute $pyw -Argument ('"{0}" {1}' -f (Join-Path $root "scripts\ensure_service.py"), $names[$n]) -WorkingDirectory $root
  $triggers = @(
    (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME),
    (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5))
  )
  $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
      -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -Hidden
  $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
  Register-ScheduledTask -TaskName $n -Action $action -Trigger $triggers -Settings $settings -Principal $principal | Out-Null
  Write-Output "task '$n' registered"
}
