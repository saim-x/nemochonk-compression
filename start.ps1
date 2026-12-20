# Windows x64. Requires Python 3.11+ with requests and huggingface_hub, and an NVIDIA CUDA 12.4+ driver.
param(
    [Parameter(Mandatory)][string]$WorkDir,
    [int]$Port = 8080,
    [int]$Context = 2048,
    [ValidateSet('160E','192E','224E','160E-v3','192E-v3','224E-MXFP4')][string]$Variant = '160E',
    [ValidateRange(0,40)][int]$CpuMoe = 0,
    [ValidateRange(0,128)][int]$Threads = 0,
    [ValidateSet('','f16','q8_0','q4_0')][string]$CacheTypeK = '',
    [ValidateSet('','f16','q8_0','q4_0')][string]$CacheTypeV = '',
    [ValidateRange(-1,1048576)][int]$ReasoningBudget = -1,
    [switch]$Upgrade,
    [switch]$PrepareOnly,
    [switch]$RuntimeOnly
)
$ErrorActionPreference = 'Stop'
$root = (New-Item -ItemType Directory -Force -Path $WorkDir).FullName
$bin = Join-Path $root 'bin-rc1'
$base = 'https://github.com/ggml-org/llama.cpp/releases/download/b13435'
$release = 'v0.1.0-rc.1'
$name = 'nemochonk-win-x64-avx2.zip'
$runtimeHash = 'fabef794a3795454103e79d9c2381d5f11c950469e0fab434cc5f13d62fea5a1'

function Get-CheckedZip([string]$File, [string]$Digest, [string]$Url) {
    $dest = Join-Path $root $File
    if (!(Test-Path -LiteralPath $dest)) {
        if ($Url) {
            & curl.exe -fL --retry 4 -C - --output "$dest.partial" $Url
            if ($LASTEXITCODE) { throw "Download failed for $File" }
        } else {
            $publicUrl = "https://github.com/saim-x/nemochonk-compression/releases/download/$release/$File"
            & curl.exe -fsSL --retry 2 --output "$dest.partial" $publicUrl 2>$null
            if ($LASTEXITCODE) {
                Remove-Item -Force -ErrorAction SilentlyContinue "$dest.partial"
                if (!(Get-Command gh -ErrorAction SilentlyContinue)) {
                    throw "Direct download failed for $File and GitHub CLI (gh) is not installed for private repo fallback."
                }
                & gh release download $release --repo saim-x/nemochonk-compression --pattern $File --output "$dest.partial" --clobber
                if ($LASTEXITCODE) { throw "Download failed for $File" }
            }
        }
        if ((Get-FileHash -LiteralPath "$dest.partial").Hash -ne $Digest) { throw "SHA-256 mismatch for $File" }
        Move-Item -LiteralPath "$dest.partial" -Destination $dest
    }
    if ((Get-FileHash -LiteralPath $dest).Hash -ne $Digest) { throw "SHA-256 mismatch for $File" }
    & tar.exe -xf $dest -C $bin @args
    if ($LASTEXITCODE) { throw "Could not extract $File" }
}

# Use a dedicated directory. ggml loads compatible backends from the binary folder.
New-Item -ItemType Directory -Force -Path $bin | Out-Null
Get-CheckedZip $name $runtimeHash ''
function Test-LocalDll([string]$Name, [string]$Hash) {
    $path = Join-Path $bin $Name
    return (Test-Path -LiteralPath $path) -and (Get-FileHash -LiteralPath $path).Hash -eq $Hash
}
if (!(Test-LocalDll 'ggml-cuda.dll' 'CE6325762995A07DC6A049BFE6E0C72EF71B3DA600C444490450C48C0C46BF60')) {
    Get-CheckedZip 'cuda.zip' 'e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5' "$base/llama-b13435-bin-win-cuda-12.4-x64.zip" 'ggml-cuda.dll'
}
if (!(Test-LocalDll 'cublas64_12.dll' 'E40202FE4223C1CD2D2DCE7BEEC59E1ED61C7801BD827309183BE9B50E358F4C') -or
    !(Test-LocalDll 'cublasLt64_12.dll' '2A896460BEF60ED57EF32B0875812F355A6984E671D638BB632F5E8C1D7A831F') -or
    !(Test-LocalDll 'cudart64_12.dll' 'D28E42265DA7462162A54DA6B7A99EA4FA2CAF8139D862BB500DB875D0B32DFC')) {
    Get-CheckedZip 'cudart.zip' '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6' "$base/cudart-llama-bin-win-cuda-12.4-x64.zip" 'cublas64_12.dll' 'cublasLt64_12.dll' 'cudart64_12.dll'
}
$server = Join-Path $bin 'llama-server.exe'
$devices = & $server --list-devices 2>&1
$devices | Out-Host
if ($LASTEXITCODE -or "$devices" -notmatch 'CUDA0:') { throw 'CUDA0 unavailable' }
if ($RuntimeOnly) { return }
if ($Upgrade) { $Variant = '192E' }
$aliases = @{ '160E-v3' = '160E'; '192E-v3' = '192E'; '224E-MXFP4' = '224E' }
if ($aliases.ContainsKey($Variant)) { $Variant = $aliases[$Variant] }
$variantMap = @{
    '160E' = @{ File = 'NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf'; CpuMoe = 16 }
    '192E' = @{ File = 'NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf'; CpuMoe = 20 }
    '224E' = @{ File = 'NemoChonk-224E-MXFP4-Q8_0-v2.gguf';  CpuMoe = 26 }
}
$selected = $variantMap[$Variant]
if (!$PSBoundParameters.ContainsKey('CpuMoe')) {
    $CpuMoe = $selected.CpuMoe
    if ($Variant -eq '192E' -and $Context -gt 2048) { $CpuMoe = 22 }
}
if ($Context -gt 2048 -and !$CacheTypeK -and !$CacheTypeV) {
    $CacheTypeK = 'q8_0'
    $CacheTypeV = 'q8_0'
}
$model = $selected.File
$target = Join-Path $root "models/$model"
if ($Variant -eq '192E' -and !(Test-Path -LiteralPath $target)) {
    $source = Join-Path $root 'models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf'
    if (!(Test-Path -LiteralPath $source)) {
        & python "$PSScriptRoot/scripts/fetch.py" 'NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf' "$root/models" --manifest "$PSScriptRoot/SHA256SUMS"
        if ($LASTEXITCODE) { throw 'Base 160E download failed' }
    }
    & python "$PSScriptRoot/scripts/fetch.py" 'upgrades/160-to-192-v3.ncd' "$root/models/upgrades" --manifest "$PSScriptRoot/SHA256SUMS"
    if ($LASTEXITCODE) { throw 'Upgrade patch download failed' }
    & python "$PSScriptRoot/scripts/upgrade.py" apply $source $target "$root/models/upgrades/160-to-192-v3.ncd"
} else {
    & python "$PSScriptRoot/scripts/fetch.py" $model "$root/models" --manifest "$PSScriptRoot/SHA256SUMS"
}
if ($LASTEXITCODE) { throw 'Model verification failed' }
if ($PrepareOnly) { return }
$runArgs = @{
    Model           = $target
    Server          = $server
    Context         = $Context
    CpuMoe          = $CpuMoe
    Port            = $Port
    ReasoningBudget = $ReasoningBudget
}
if ($Threads -gt 0) { $runArgs.Threads = $Threads }
if ($CacheTypeK) { $runArgs.CacheTypeK = $CacheTypeK }
if ($CacheTypeV) { $runArgs.CacheTypeV = $CacheTypeV }
& "$PSScriptRoot/scripts/run_3060.ps1" @runArgs
