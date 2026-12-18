# Run from an x64 Visual Studio Developer PowerShell with CMake and Ninja on PATH.
param([Parameter(Mandatory)][string]$WorkDir)
$ErrorActionPreference = 'Stop'
$revision = (Get-Content -LiteralPath "$PSScriptRoot/../configs/source.json" -Raw | ConvertFrom-Json).runtime
$root = (New-Item -ItemType Directory -Path $WorkDir -Force).FullName
$base = 'https://github.com/ggml-org/llama.cpp/releases/download/b13435'
function Get-VerifiedArchive([string]$Url, [string]$FileName, [string]$Digest) {
    $file = Join-Path $root $FileName
    if (!(Test-Path -LiteralPath $file)) {
        & curl.exe -fL --retry 4 --output "$file.partial" $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $FileName" }
        if ((Get-FileHash -LiteralPath "$file.partial").Hash -ne $Digest) { throw "Invalid archive $FileName" }
        Move-Item -LiteralPath "$file.partial" -Destination $file
    }
    if ((Get-FileHash -LiteralPath $file).Hash -ne $Digest) { throw "Invalid archive $FileName" }
    return $file
}
$source = Get-VerifiedArchive "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$revision" 'llama.tar.gz' 'c2e7be05391cacc63103292a7863b37753739980aced39de2fd9b71e18a97b05'
$backend = Get-VerifiedArchive "$base/llama-b13435-bin-win-cuda-12.4-x64.zip" 'cuda.zip' 'e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5'
$runtime = Get-VerifiedArchive "$base/cudart-llama-bin-win-cuda-12.4-x64.zip" 'cudart.zip' '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
& tar.exe -xf $source -C $root
if ($LASTEXITCODE -ne 0) { throw 'Source extraction failed' }
$build = Join-Path $root 'build'
$src = Join-Path $root "llama.cpp-$revision"
& cmake -S $src -B $build -G Ninja -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
if ($LASTEXITCODE -ne 0) { throw 'Configuration failed' }
& cmake --build $build --target llama-server llama-bench llama-completion -j 3
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
Expand-Archive -LiteralPath $runtime -DestinationPath "$root/runtime" -Force
Expand-Archive -LiteralPath $backend -DestinationPath "$root/backend" -Force
foreach ($file in 'cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll') {
    Copy-Item -LiteralPath "$root/runtime/$file" -Destination "$build/bin"
}
Copy-Item -LiteralPath "$root/backend/ggml-cuda.dll" -Destination "$build/bin"
& "$build/bin/llama-server.exe" --list-devices
if ($LASTEXITCODE -ne 0) { throw 'Device discovery failed' }
