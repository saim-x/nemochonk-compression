param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Server = "llama-server.exe",
    [int]$Context = 2048,
    [ValidateRange(0,40)][int]$CpuMoe = 0,
    [ValidateRange(-1,1048576)][int]$ReasoningBudget = -1,
    [ValidateSet('none','mmap')][string]$LoadMode = 'none',
    [int]$Port = 8080
)
$ErrorActionPreference = 'Stop'
$weights = (Resolve-Path -LiteralPath $Model).Path
$options = @('-m', $weights, '-np', '1', '-c', $Context, '-ngl', '99', '-fa', 'on',
    '-b', '256', '-ub', '128', '--jinja', '--fit', 'off', '--cache-ram', '0', '--ctx-checkpoints', '0',
    '--host', '127.0.0.1', '--port', $Port, '-lm', $LoadMode, '-t', '6')
if ($CpuMoe -gt 0) {
    $options += @('--n-cpu-moe', $CpuMoe)
}
if ($ReasoningBudget -ge 0) {
    $options += @('--reasoning-budget', $ReasoningBudget)
}
& $Server @options
exit $LASTEXITCODE
