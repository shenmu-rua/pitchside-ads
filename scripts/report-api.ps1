param(
    [string]$Workspace = (Join-Path $PSScriptRoot ".."),
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [switch]$WithLlm,
    [switch]$Cuda,
    [switch]$Check
)
$ErrorActionPreference = "Stop"
$code = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$homeDir = (Resolve-Path -LiteralPath $Workspace).Path
if (-not (Test-Path -LiteralPath (Join-Path $homeDir "pitchside-workspace.yaml") -PathType Leaf)) {
    throw "Missing pitchside-workspace.yaml in the selected workspace."
}
$api = Join-Path $code ".venv/Scripts/pitchside-api.exe"
if (-not (Test-Path -LiteralPath $api -PathType Leaf)) {
    throw "Initialize the API environment with uv sync --locked --all-packages --extra infer --extra train."
}
$saved = @{}
foreach ($name in "PITCHSIDE_HOME","PITCHSIDE_FOOTBALL_LLM_ENABLED","PITCHSIDE_FOOTBALL_LLM_URL","PITCHSIDE_FOOTBALL_LLM_MODEL","PITCHSIDE_FOOTBALL_LLM_KEY","PYTHONPATH") {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$secret = $null
Push-Location -LiteralPath $code
try {
    $env:PITCHSIDE_HOME = $homeDir
    $env:PITCHSIDE_FOOTBALL_LLM_ENABLED = "0"
    if ($Cuda) {
        # Only the code checkout can supply Python packages. Never load code from -Workspace.
        $overlay = Join-Path $code "cache/cu126"
        if (Test-Path -LiteralPath (Join-Path $overlay "torch/__init__.py") -PathType Leaf) {
            $env:PYTHONPATH = (@($overlay, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
        }
        $python = Join-Path $code ".venv/Scripts/python.exe"
        & $python -c "import torch, torchvision, sys; torch.cuda.is_available() or sys.exit('CUDA unavailable'); print('PyTorch', torch.__version__, '/', torch.cuda.get_device_name(0))"
        if ($LASTEXITCODE -ne 0) { throw "CUDA check failed. Check the GPU environment or omit -Cuda for CPU." }
    }
    if ($Check) {
        & $api --help
    } else {
        if ($WithLlm) {
            $env:PITCHSIDE_FOOTBALL_LLM_URL = Read-Host "Full HTTPS Chat Completions URL"
            $env:PITCHSIDE_FOOTBALL_LLM_MODEL = Read-Host "Model ID"
            $secret = Read-Host "Provider API key" -AsSecureString
            $env:PITCHSIDE_FOOTBALL_LLM_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
            $env:PITCHSIDE_FOOTBALL_LLM_ENABLED = "1"
        }
        & $api --host 127.0.0.1 --port $Port --alarm-class board
    }
    if ($LASTEXITCODE -ne 0) { throw "API exited with code $LASTEXITCODE" }
} finally {
    foreach ($name in $saved.Keys) {
        if ($null -eq $saved[$name]) {
            [Environment]::SetEnvironmentVariable($name, [System.Management.Automation.Language.NullString]::Value)
        } else {
            [Environment]::SetEnvironmentVariable($name, $saved[$name])
        }
    }
    if ($null -ne $secret) { $secret.Dispose() }
    Pop-Location
}
