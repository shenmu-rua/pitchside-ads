param(
    [ValidateSet("Studio","Replay","Check")][string]$Mode="Studio",
    [ValidateRange(1,65535)][int]$Port=18759,
    [string]$Workspace="cache/speed-review",
    [string]$ModelConfig="cache/reject/final.json",
    [string]$Layout="configs/football/cup-scoreboard.json"
)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Push-Location $root
$previous=@{}
function Set-DefenseEnvironment([string]$Key,[string]$Value) {
    if (!$previous.ContainsKey($Key)) { $previous[$Key]=[Environment]::GetEnvironmentVariable($Key) }
    [Environment]::SetEnvironmentVariable($Key,$Value)
}
function Get-DefenseCatalog {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/v1/football/catalog" -TimeoutSec 6 -MaximumRedirection 0
    } catch { $null }
}
try {
    $exe=(Resolve-Path "cache/defense/pitchside-desktop.exe").Path
    Set-DefenseEnvironment PITCHSIDE_API_PORT "$Port"
    if ($Mode -eq "Replay") {
        Start-Process -FilePath $exe -ArgumentList "--demo" -WindowStyle Normal
        return
    }
    $video=(Resolve-Path "cache/match-bv1es/workflow-sample.mp4").Path
    $gallery=(Resolve-Path "cache/match-bv1es/match-gallery.zip").Path
    $api=(Resolve-Path ".venv/Scripts/pitchside-api.exe").Path
    $homeDir=(Resolve-Path -LiteralPath $Workspace).Path
    if (!(Test-Path -LiteralPath "$homeDir/pitchside-workspace.yaml")) { throw "Invalid workspace" }
    if ((Get-FileHash -LiteralPath $video).Hash -ne "D5FB835B1B58E4DEAD32792EA6739B475D4C2DDF654B053C674F8602E4986339") { throw "Unexpected demo clip" }
    Get-Command ffmpeg.exe -ErrorAction Stop | Out-Null
    if (Test-Path "cache/cu126/torch/__init__.py") {
        Set-DefenseEnvironment PYTHONPATH (Resolve-Path "cache/cu126").Path
    }
    if ($Mode -eq "Check") {
        $check=Start-Process -FilePath $exe -ArgumentList "--verify-demo" -WindowStyle Hidden -Wait -PassThru
        if ($check.ExitCode -ne 0) { throw "Replay verification failed" }
        & .venv/Scripts/python.exe -c "import torch,torchvision,sys; print('CUDA available',torch.cuda.is_available());sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) { throw "CUDA unavailable. Use -Mode Replay." }
    }
    $catalog=Get-DefenseCatalog
    if (!$catalog) {
        if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
            throw "Port occupied. Check the existing service before retrying."
        }
        Set-DefenseEnvironment PITCHSIDE_HOME $homeDir
        Set-DefenseEnvironment PITCHSIDE_FOOTBALL_MODEL_CONFIG (Resolve-Path -LiteralPath $ModelConfig).Path
        Set-DefenseEnvironment PITCHSIDE_FOOTBALL_SCOREBOARD (Resolve-Path -LiteralPath $Layout).Path
        # Same visibility policy as docs/football-vote-review.md.
        Set-DefenseEnvironment PITCHSIDE_FOOTBALL_BOARD_MIN_RATIO "0.001"
        Set-DefenseEnvironment PITCHSIDE_FOOTBALL_EDGE_RECHECK "1"
        Set-DefenseEnvironment PITCHSIDE_FOOTBALL_EDGE_REVIEW "1"
        $service=Start-Process -FilePath $api -ArgumentList "--host 127.0.0.1 --port $Port --alarm-class board" -WindowStyle Hidden -PassThru -RedirectStandardError "cache/defense-api-$Port.err" -RedirectStandardOutput "cache/defense-api-$Port.out"
        for ($i=0;$i -lt 30 -and !$service.HasExited;$i++) {
            Start-Sleep -Milliseconds 500
            $catalog=Get-DefenseCatalog
            if ($catalog) { break }
        }
    }
    if (!$catalog -or $catalog.role -notin @("admin","operate") -or $catalog.board.id -notcontains "bundle:board-main" -or $catalog.logo.id -notcontains "bundle:logo-main") {
        throw "Local model service unavailable. Check the workspace or use -Mode Replay."
    }
    if ($Mode -eq "Check") {
        Write-Output "Ready: sample, replay, FFmpeg, CUDA, API and both detector bundles."
        return
    }
    Set-DefenseEnvironment PITCHSIDE_DEFENSE "1"
    Start-Process -FilePath $exe -ArgumentList ('--import "{0}" "{1}"' -f $video,$gallery) -WindowStyle Normal
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key,$previous[$key]) }
    Pop-Location
}
