param(
    [Parameter(Mandatory = $true)][string]$QvacSource,
    [Parameter(Mandatory = $true)][string]$LlamaImportLibrary,
    [Parameter(Mandatory = $true)][string]$GgmlImportLibrary,
    [Parameter(Mandatory = $true)][string]$GgmlBaseImportLibrary,
    [string]$Output = "build"
)

$ErrorActionPreference = "Stop"
$source = Join-Path (Split-Path -Parent $PSScriptRoot) "src/vulkan_worker.cpp"
$qvac = (Resolve-Path -LiteralPath $QvacSource).Path
$llama = (Resolve-Path -LiteralPath $LlamaImportLibrary).Path
$ggml = (Resolve-Path -LiteralPath $GgmlImportLibrary).Path
$base = (Resolve-Path -LiteralPath $GgmlBaseImportLibrary).Path
$outputDirectory = (New-Item -Path $Output -ItemType Directory -Force).FullName
Push-Location $outputDirectory
try {
    $flags = @("/nologo", "/std:c++17", "/EHsc", "/O2", "/MD", "/utf-8", "/W4",
               "/I$qvac/include", "/I$qvac/ggml/include", "/Fe:vulkan-worker.exe")
    & cl.exe @flags $source $llama $ggml $base
    if ($LASTEXITCODE -ne 0) {
        throw "Could not build the Windows Vulkan worker"
    }
} finally {
    Pop-Location
}
