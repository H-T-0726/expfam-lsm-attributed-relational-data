param($Out, $StopFile)
"time,available_mb,committed_mb,commit_limit_mb,commit_headroom_mb,pages_per_sec,python_procs,python_commit_mb_total,python_commit_mb_max" | Out-File -Encoding utf8 $Out
while (-not (Test-Path $StopFile)) {
  $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
  $p = @(Get-Process python* -ErrorAction SilentlyContinue)
  $s = ($p | Measure-Object PagedMemorySize64 -Sum -Maximum)
  $line = "{0},{1},{2},{3},{4},{5},{6},{7},{8}" -f (Get-Date -Format s), $m.AvailableMBytes, [int]($m.CommittedBytes/1MB), [int]($m.CommitLimit/1MB), [int](($m.CommitLimit-$m.CommittedBytes)/1MB), $m.PagesPersec, $p.Count, [int]($s.Sum/1MB), [int]($s.Maximum/1MB)
  $line | Out-File -Append -Encoding utf8 $Out
  Start-Sleep -Seconds 15
}
