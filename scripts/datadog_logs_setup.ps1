# Lets the local Datadog Agent take the league's result lines (python/dd_logs.py) on 127.0.0.1:10518. Run once, as administrator:
#   powershell -ExecutionPolicy Bypass -File scripts\datadog_logs_setup.ps1
# Turns on logs_enabled in datadog.yaml (a copy is kept as datadog.yaml.before-yomi), adds conf.d\yomi2.d\conf.yaml, restarts the Agent. It prints nothing from datadog.yaml.
$ErrorActionPreference = "Stop"
$dir = Join-Path $env:ProgramData "Datadog"; $main = Join-Path $dir "datadog.yaml"
Copy-Item $main "$main.before-yomi" -Force
$text = [IO.File]::ReadAllText($main)
if ($text -match "(?m)^logs_enabled:") { $text = $text -replace "(?m)^logs_enabled:[^\r\n]*", "logs_enabled: true" } else { $text = $text.TrimEnd() + "`r`nlogs_enabled: true`r`n" }
[IO.File]::WriteAllText($main, $text)
$conf = Join-Path $dir "conf.d\yomi2.d"; New-Item -ItemType Directory -Force $conf | Out-Null
[IO.File]::WriteAllText((Join-Path $conf "conf.yaml"), "logs:`n  - type: tcp`n    port: 10518`n    service: yomi-results`n    source: yomi2`n")
Restart-Service datadogagent -Force
Start-Sleep 8
if (Get-NetTCPConnection -LocalPort 10518 -State Listen -ErrorAction SilentlyContinue) { "The Agent takes result lines on port 10518." } else { "The Agent restarted, but port 10518 is not open yet. Check again in a minute." }
