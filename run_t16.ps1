<#
.SYNOPSIS
  Launch Qwen4-35B-A3B-GDN-SAPO v1.1.1 Abliterated (t16 HQ-GDN 14.12 GiB) + DFlash2 via tools/launch_hf.py.
  Automatically checks disk space, downloads missing weights from Hugging Face (sharing PLE-Q4 with v2),
  packs .q4iq, and starts the OpenAI-compatible server for OpenCode (http://127.0.0.1:18091/v1).
  Uses optional gitignored local_config.json when present to skip downloads for pre-packed local files.
#>
[CmdletBinding()]
param(
    [int]$Port = 18091,
    [string]$BindHost = "127.0.0.1",
    [string]$ModelsDir = "",
    [string]$CacheDir = "",
    [int]$MaxSeq = 65536,
    [ValidateSet("bf16", "int8", "int4")]
    [string]$Kv = "int8",
    [ValidateSet("xhigh", "high", "low", "off")]
    [string]$ReasoningEffort = "low",
    [ValidateSet("hybrid", "dflash2", "nospec")]
    [string]$Mode = "hybrid",
    [int]$VramReserveMb = 768,
    [int]$MaxTokens = 16384,
    [string]$ModelId = "qwen4-fast-t16",
    [switch]$DynamicCtx = $true,
    [int]$KvVramMb = 128,
    [int]$KvRamMb = -1,
    [string]$KvSsdDir = "",
    [int]$KvSsdMb = 0,
    [switch]$KvTrimIdle,
    [switch]$AutoGrowOutput,
    [switch]$DeleteRawShard1,
    [switch]$DryRun,
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$RepoDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $RepoDir "tools\launch_hf.py"

function Resolve-Python3 {
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                $ver = & $cmd.Source -c "import sys; print(sys.version_info.major)" 2>$null
                if ($ver -eq "3") { return $cmd.Source }
            } catch {}
        }
    }
    throw "Python 3 not found on PATH. Install Python 3.10+ and re-run."
}

$PyExe = Resolve-Python3
$PyArgs = @(
    "-u", $Launcher,
    "--preset", "t16",
    "--host", $BindHost,
    "--port", "$Port",
    "--kv", $Kv,
    "--reasoning-effort", $ReasoningEffort,
    "--mode", $Mode,
    "--vram-reserve-mb", "$VramReserveMb",
    "--max-tokens", "$MaxTokens",
    "--model-id", $ModelId
)
if (-not $DynamicCtx -or $PSBoundParameters.ContainsKey("MaxSeq")) {
    $PyArgs += @("--max-seq", "$MaxSeq")
}
if ($ModelsDir)       { $PyArgs += @("--models-dir", $ModelsDir) }
if ($CacheDir)        { $PyArgs += @("--cache-dir", $CacheDir) }
if ($DynamicCtx) {
    $PyArgs += "--dynamic-ctx"
    if ($KvVramMb -ne -1) { $PyArgs += @("--kv-vram-mb", "$KvVramMb") }
    if ($KvRamMb -ne -1)  { $PyArgs += @("--kv-ram-mb", "$KvRamMb") }
    if ($KvSsdDir)        { $PyArgs += @("--kv-ssd-dir", $KvSsdDir) }
    if ($KvSsdMb -gt 0)   { $PyArgs += @("--kv-ssd-mb", "$KvSsdMb") }
    if ($KvTrimIdle)      { $PyArgs += "--kv-trim-idle" }
}
if ($AutoGrowOutput)  { $PyArgs += "--auto-grow-output" }
if ($DeleteRawShard1) { $PyArgs += "--delete-raw-shard1" }
if ($DryRun)          { $PyArgs += "--dry-run" }
if ($OpenBrowser)     { $PyArgs += "--open" }

& $PyExe @PyArgs
exit $LASTEXITCODE
