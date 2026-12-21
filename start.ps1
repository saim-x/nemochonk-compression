# Windows x64. Requires Python 3.11+ with requests, huggingface_hub, and psutil, and an NVIDIA CUDA 12.4+ driver.
param(
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$WorkDir,
    [ValidateRange(1,65535)][int]$Port = 8080,
    [ValidateRange(256,131072)][int]$Context = 2048,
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
$manifest = Join-Path $PSScriptRoot 'SHA256SUMS'
$python = if ($env:NEMOCHONK_PYTHON) { $env:NEMOCHONK_PYTHON } else { 'python' }

$coreRuntimeFiles = [ordered]@{
    'llama-server.exe'          = '00E8F1B51A8AAC06D6848F1F6263CAC70ECA507C34E2B5F4F1960949579BF5DB'
    'llama-server-impl.dll'     = 'F23D8775A23291CBE3893754581F24F0E2A31C8E952A41AC8676A1B8DBF311F3'
    'llama-bench.exe'           = '500D07D374A25A86AC0538CFC3E10FEC31F0F6D93CC2268F8DCCBDE0286AF2A8'
    'llama-bench-impl.dll'      = '862168B07772B8DD22110E1DD6DAF94FBDA335B05D187CE31B764A1B3E56E1C4'
    'llama-completion.exe'      = '7323F27BB12F617EB2C1BB98545BEC05702B2D2B3003332D3C057C622D0E4053'
    'llama-completion-impl.dll' = '2317ECFAC25461A1B4A5F003520766344B112ED1F0C82C4E95DCAD8319C8F58B'
    'llama.dll'                 = '055E363290088F2DA2503F01C76567B4E42FBAB9502D4BDEE94588574F2CE7B5'
    'llama-common.dll'          = '661C4148793314A295BECAF44FB98BA233C3E35677B0BB97498FD3EEEC08D113'
    'ggml.dll'                  = '2DAAA766C3E81B6DCD5D4BD532A01415775DC0E3FCBB255FC066D5416C37A620'
    'ggml-base.dll'             = '2FAAA3D7E30C29A7968D6770EF114AD6042315D5AE1E1FDC29674A14FA7D3D09'
    'ggml-cpu.dll'              = '02AE12DCDEB3FC521B8BDDE49DDD5BABFCE29C62534E71734C61D61D64F73AE7'
    'mtmd.dll'                  = 'D38EB95FE0A112207B72B88120608ACA3C857A51AC8274885CEF6397163D1528'
}
$cudaDlls = [ordered]@{
    'ggml-cuda.dll' = 'CE6325762995A07DC6A049BFE6E0C72EF71B3DA600C444490450C48C0C46BF60'
}
$cudartDlls = [ordered]@{
    'cublas64_12.dll'   = 'E40202FE4223C1CD2D2DCE7BEEC59E1ED61C7801BD827309183BE9B50E358F4C'
    'cublasLt64_12.dll' = '2A896460BEF60ED57EF32B0875812F355A6984E671D638BB632F5E8C1D7A831F'
    'cudart64_12.dll'   = 'D28E42265DA7462162A54DA6B7A99EA4FA2CAF8139D862BB500DB875D0B32DFC'
}
$allowedGgmlBackends = @('ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll')

function Test-LocalFileHash([string]$FileName, [string]$Hash) {
    $path = Join-Path $bin $FileName
    return (Test-Path -LiteralPath $path -PathType Leaf) -and
        ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ieq $Hash)
}

function Test-LocalFileSet($FileMap) {
    foreach ($entry in $FileMap.GetEnumerator()) {
        if (!(Test-LocalFileHash $entry.Key $entry.Value)) { return $false }
    }
    return $true
}

function Assert-LocalFileSet($FileMap, [string]$Label) {
    foreach ($entry in $FileMap.GetEnumerator()) {
        if (!(Test-LocalFileHash $entry.Key $entry.Value)) {
            throw "Integrity check failed for $Label file '$($entry.Key)' in $bin"
        }
    }
}

function Assert-NoUnexpectedGgmlBackends {
    foreach ($dll in (Get-ChildItem -LiteralPath $bin -Filter 'ggml-*.dll' -File -ErrorAction SilentlyContinue)) {
        if ($allowedGgmlBackends -notcontains $dll.Name.ToLowerInvariant()) {
            throw "Unexpected GGML backend DLL found in ${bin}: $($dll.Name). Remove untrusted DLLs before launching."
        }
    }
}

function Get-CheckedZip([string]$File, [string]$Digest, [string]$Url) {
    $dest = Join-Path $root $File
    $partial = "$dest.partial"
    if (!(Test-Path -LiteralPath $dest -PathType Leaf)) {
        if (Test-Path -LiteralPath $dest) { throw "Destination path is not a file: $dest" }
        if ($Url) {
            & curl.exe -fL --retry 4 -C - --output $partial $Url
            if ($LASTEXITCODE) {
                Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
                throw "Download failed for $File"
            }
        } else {
            $publicUrl = "https://github.com/saim-x/nemochonk-compression/releases/download/$release/$File"
            & curl.exe -fsSL --retry 2 --output $partial $publicUrl 2>$null
            if ($LASTEXITCODE) {
                Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
                if (!(Get-Command gh -ErrorAction SilentlyContinue)) {
                    throw "Direct download failed for $File and GitHub CLI (gh) is not installed for private repo fallback."
                }
                & gh release download $release --repo saim-x/nemochonk-compression --pattern $File --output $partial --clobber
                if ($LASTEXITCODE) {
                    Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
                    throw "Download failed for $File"
                }
            }
        }
        if (!(Test-Path -LiteralPath $partial -PathType Leaf) -or
            ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ine $Digest)) {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for downloaded archive $File (removed corrupt partial file)"
        }
        Move-Item -LiteralPath $partial -Destination $dest -Force
    }
    if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ine $Digest) {
        throw "SHA-256 mismatch for existing archive $dest. Remove or replace the corrupted file and retry."
    }
    & tar.exe -xf $dest -C $bin @args
    if ($LASTEXITCODE) { throw "Could not extract $File" }
}

# Use a dedicated directory. ggml loads compatible backends from the binary folder.
New-Item -ItemType Directory -Force -Path $bin | Out-Null
Assert-NoUnexpectedGgmlBackends

if (!(Test-LocalFileSet $coreRuntimeFiles)) {
    Get-CheckedZip $name $runtimeHash ''
    Assert-LocalFileSet $coreRuntimeFiles 'runtime'
}
if (!(Test-LocalFileSet $cudaDlls)) {
    Get-CheckedZip 'cuda.zip' 'e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5' "$base/llama-b13435-bin-win-cuda-12.4-x64.zip" 'ggml-cuda.dll'
    Assert-LocalFileSet $cudaDlls 'CUDA backend'
}
if (!(Test-LocalFileSet $cudartDlls)) {
    Get-CheckedZip 'cudart.zip' '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6' "$base/cudart-llama-bin-win-cuda-12.4-x64.zip" 'cublas64_12.dll' 'cublasLt64_12.dll' 'cudart64_12.dll'
    Assert-LocalFileSet $cudartDlls 'CUDA runtime'
}
Assert-NoUnexpectedGgmlBackends

$server = Join-Path $bin 'llama-server.exe'
$devices = & $server --list-devices 2>&1
$devices | Out-Host
if ($LASTEXITCODE -or "$devices" -notmatch 'CUDA0:') { throw 'CUDA0 unavailable' }
if ($RuntimeOnly) { return }

if (!(Test-Path -LiteralPath $manifest -PathType Leaf)) {
    throw "Release manifest not found: $manifest"
}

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
if ($Context -gt 2048) {
    if (!$CacheTypeK) { $CacheTypeK = 'q8_0' }
    if (!$CacheTypeV) { $CacheTypeV = 'q8_0' }
}
$model = $selected.File
$modelsDir = Join-Path $root 'models'
$target = Join-Path $modelsDir $model

if ($Variant -eq '192E') {
    if (Test-Path -LiteralPath $target) {
        # Reconstructed 192E is not hosted directly on HF; verify offline against SHA256SUMS.
        & $python "$PSScriptRoot/scripts/fetch.py" $model $modelsDir --manifest $manifest --verify-only
        if ($LASTEXITCODE) { throw "Offline SHA-256 verification failed for existing $model" }
    } else {
        $source = Join-Path $modelsDir 'NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf'
        $upgradesDir = Join-Path $modelsDir 'upgrades'
        $patch = Join-Path $upgradesDir '160-to-192-v3.ncd'
        # Always verify base 160E and upgrade patch against SHA256SUMS (offline-first if present).
        & $python "$PSScriptRoot/scripts/fetch.py" 'NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf' $modelsDir --manifest $manifest
        if ($LASTEXITCODE) { throw 'Base 160E verification or download failed' }
        & $python "$PSScriptRoot/scripts/fetch.py" 'upgrades/160-to-192-v3.ncd' $upgradesDir --manifest $manifest
        if ($LASTEXITCODE) { throw 'Upgrade patch verification or download failed' }
        & $python "$PSScriptRoot/scripts/upgrade.py" apply $source $target $patch --manifest $manifest
        if ($LASTEXITCODE) { throw '192E reconstruction failed' }
        # Independently verify the reconstructed 192E file against external SHA256SUMS.
        & $python "$PSScriptRoot/scripts/fetch.py" $model $modelsDir --manifest $manifest --verify-only
        if ($LASTEXITCODE) { throw "Post-reconstruction SHA-256 verification failed for $model" }
    }
} else {
    & $python "$PSScriptRoot/scripts/fetch.py" $model $modelsDir --manifest $manifest
    if ($LASTEXITCODE) { throw "Model verification or download failed for $model" }
}
if ($PrepareOnly) { return }
& $python "$PSScriptRoot/scripts/headroom.py" $Variant --context $Context --cpu-moe $CpuMoe --advisory
if ($LASTEXITCODE) { Write-Warning 'Could not check available RAM and VRAM.' }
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
exit $LASTEXITCODE
