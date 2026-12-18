# Sample Windows GPU process memory for the specified server or benchmark directory.
param(
    [Parameter(Mandatory)][string[]]$BinDir,
    [Parameter(Mandatory)][string]$Output,
    [int]$Minutes = 45
)
$ErrorActionPreference = 'Stop'
$dirs = $BinDir | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
$timer = [Diagnostics.Stopwatch]::StartNew()
$visits = @{}
if (Test-Path -LiteralPath $Output) { throw 'Choose a new CSV output file.' }
'seconds,run,program,dedicated_mib,shared_mib' | Set-Content -LiteralPath $Output -Encoding ascii
while ($timer.Elapsed.TotalMinutes -lt $Minutes) {
    $processes = Get-Process -Name 'llama-server','llama-bench' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $dirs -contains (Split-Path -Parent $_.Path) }
    if (!$processes) { Start-Sleep -Seconds 1; continue }
    $mem = Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
    foreach ($app in $processes) {
        $rows = $mem.CounterSamples | Where-Object { $_.InstanceName -like "pid_$($app.Id)_*" }
        if (!$rows) { continue }
        $key = "$($app.Id)-$($app.StartTime.Ticks)"
        if (!$visits.ContainsKey($key)) { $visits[$key] = $visits.Count + 1 }
        $values = foreach ($kind in 'dedicated','shared') {
            $total = ($rows | Where-Object Path -Like "*\$kind usage" | Measure-Object CookedValue -Sum).Sum
            [math]::Round($total / 1MB,1).ToString([Globalization.CultureInfo]::InvariantCulture)
        }
        ("{0},{1},{2},{3},{4}" -f [int]$timer.Elapsed.TotalSeconds,$visits[$key],$app.ProcessName,$values[0],$values[1]) |
            Add-Content -LiteralPath $Output -Encoding ascii
    }
}
