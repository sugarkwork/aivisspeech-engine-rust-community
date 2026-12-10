param(
    [switch]$Offline,
    [switch]$Test,
    [string]$RemapRoot = $PSScriptRoot
)
$ErrorActionPreference = 'Stop'

$installed = rustc -vV
if ($LASTEXITCODE -ne 0 -or $installed -notcontains 'host: x86_64-pc-windows-msvc') {
    throw 'Use the x64 Windows MSVC Rust toolchain.'
}
$source = (Resolve-Path -LiteralPath $RemapRoot).Path
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
$options = @('--locked', '--release', '--manifest-path', $manifest)
if ($Offline) {
    $options += '--offline'
}
$previous = $env:CARGO_ENCODED_RUSTFLAGS
try {
    $env:CARGO_ENCODED_RUSTFLAGS = @(
        '-C', 'target-feature=+crt-static',
        '-C', 'link-arg=/Brepro',
        '-C', 'link-arg=/PDBALTPATH:aivmx-quantize.pdb',
        "--remap-path-prefix=$source=/aivmx-build"
    ) -join [char]31
    cargo build @options
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
    if ($Test) {
        cargo test @options
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed ($LASTEXITCODE)" }
    }
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $previous
}

