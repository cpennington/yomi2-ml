# Disk hygiene for finished rounds (run by the supervisor after each round): drop mid-round ema-0*/net-* copies and NTFS-compress big metrics.jsonl (3:1, transparent to readers).
# A round folder counts as finished when it holds last.pt and nothing in it changed for 3 hours.
$F = Join-Path (Split-Path -Parent $PSScriptRoot) "data\full"; $cut = (Get-Date).AddHours(-3)
Get-ChildItem $F -Directory -Recurse -Depth 2 | Where-Object { $_.Name -match '^r\d' -or $_.Name -match '^e\d-g\d+-c\d+$' -or $_.FullName -like "*\exp\*" } | ForEach-Object {
  if (-not (Test-Path "$($_.FullName)\last.pt")) { return }
  $fs = Get-ChildItem $_.FullName -File
  if ($fs | Where-Object { $_.LastWriteTime -gt $cut }) { return }
  $fs | Where-Object { $_.Name -match '^(ema-0|net-)' } | Remove-Item -Force
  $fs | Where-Object { $_.Name -like '*.jsonl' -and $_.Length -gt 1MB -and -not ($_.Attributes -band [IO.FileAttributes]::Compressed) } | ForEach-Object { compact /c /i /q $_.FullName | Out-Null }
}
