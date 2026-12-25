param([ValidateSet("run", "check", "probe", "build")][string]$Action = "run")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$previous = @{}
foreach ($key in "Path","CARGO_HOME","RUSTUP_HOME","LIBRARY_PATH") {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key)
}
function Invoke-DesktopCargo {
    & cargo @args
    if ($LASTEXITCODE -ne 0) { throw "cargo $args failed ($LASTEXITCODE)" }
}
Push-Location (Join-Path $root "apps/desktop")
try {
    if (Test-Path -LiteralPath "$root/.study/cargo/bin/cargo.exe") {
        $env:CARGO_HOME = "$root\.study\cargo"
        $env:RUSTUP_HOME = "$root\.study\rustup"
        $env:Path = "$env:CARGO_HOME\bin;$root\.study\mingw64\bin;$env:Path"
        $env:LIBRARY_PATH = "$root\.study\mingw64\lib"
    }
    switch ($Action) {
        "check" {
            Invoke-DesktopCargo fmt --check
            Invoke-DesktopCargo clippy --locked --all-targets "--" -D warnings
            Invoke-DesktopCargo test --locked
        }
        "build" { Invoke-DesktopCargo build --locked }
        "probe" { Invoke-DesktopCargo run --locked "--" --probe }
        "run" { Invoke-DesktopCargo run --locked }
    }
} finally {
    Pop-Location
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
}
