#Requires -Version 5.1
<#
.SYNOPSIS
  One-line Windows setup & launcher for qwen4_fast (RTX 3060 / 3080 Ti / 3090 / 40xx / 50xx / A100 / H100).
  Run in PowerShell:
    irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex

.DESCRIPTION
  Fast, resumable, zero-double-download Windows onboarding:
    1. Detects highest-VRAM NVIDIA GPU & VRAM automatically.
    2. Syncs latest launcher scripts (serve.py, scaffold.py, download_weights.py, chat_ui.html).
    3. Collects your client/harness, project folder, and phone QR choices UP FRONT (~8s)
       and installs missing CLI tools before the big weight download.
    4. Downloads SHA-256-verified prebuilt Windows engine + CUDA runtime DLLs (zero Visual Studio
       / CUDA Toolkit) with tag-tracked automatic upgrades & .prev backup before swap.
    5. Downloads weights into a shared cache (~/.qwen4_fast/models) with true GiB / MB/s / ETA
       and automatic resume (never downloads twice even if re-run or re-cloned).
#>

& {
param(
    [string[]]$CliArgs = @()
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13 } catch { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }
Push-Location
try {

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Read-StateBinaryTag([string]$StatePath) {
    if (-not (Test-Path $StatePath)) { return "" }
    try {
        $raw = Get-Content -Path $StatePath -Raw -Encoding UTF8
        if (-not $raw -or -not $raw.Trim()) { return "" }
        $obj = $raw | ConvertFrom-Json
        if ($obj -and $obj.PSObject.Properties["binary_release_tag"] -and $obj.binary_release_tag) {
            return ([string]$obj.binary_release_tag).Trim()
        }
        if ($obj -and $obj.PSObject.Properties["engine_version"] -and $obj.engine_version) {
            return ([string]$obj.engine_version).Trim()
        }
    } catch {}
    return ""
}

function Write-StateBinaryTag([string]$StatePath, [string]$Tag) {
    $dir = Split-Path -Parent $StatePath
    if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $obj = $null
    if (Test-Path $StatePath) {
        try {
            $raw = Get-Content -Path $StatePath -Raw -Encoding UTF8
            if ($raw -and $raw.Trim()) { $obj = $raw | ConvertFrom-Json }
        } catch {}
    }
    if (-not $obj -or ($obj -isnot [PSCustomObject])) {
        $obj = [PSCustomObject]@{}
    }
    $obj | Add-Member -NotePropertyName "binary_release_tag" -NotePropertyValue $Tag -Force
    $json = ($obj | ConvertTo-Json -Depth 10) + "`n"
    $tmp = "$StatePath.tmp"
    [System.IO.File]::WriteAllText($tmp, $json, (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -Path $tmp -Destination $StatePath -Force
}

function Resolve-LatestRelease([string]$Owner, [string]$Name, [string]$PinnedTag) {
    $apiUrl = if ($PinnedTag) {
        "https://api.github.com/repos/$Owner/$Name/releases/tags/$PinnedTag"
    } else {
        "https://api.github.com/repos/$Owner/$Name/releases/latest"
    }
    try {
        $rel = Invoke-RestMethod -Uri $apiUrl -Headers @{"User-Agent"="qwen4_fast"; "Accept"="application/vnd.github+json"} -TimeoutSec 10
        if ($rel -and $rel.tag_name) {
            $asset = $rel.assets | Where-Object { $_.name -match "windows.*\.zip$" } | Select-Object -First 1
            $sumsAsset = $rel.assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1
            if ($asset) {
                return @{
                    Tag          = ([string]$rel.tag_name).Trim()
                    AssetName    = [string]$asset.name
                    AssetUrl     = [string]$asset.browser_download_url
                    AssetSize    = [int64]$asset.size
                    SumsUrl      = if ($sumsAsset) { [string]$sumsAsset.browser_download_url } else { "" }
                    HasSumsKnown = $true
                }
            }
        }
    } catch {}

    # Fallback: resolve redirect without GitHub API rate limits
    $tag = $PinnedTag
    if (-not $tag) {
        try {
            $req = [System.Net.HttpWebRequest]::Create("https://github.com/$Owner/$Name/releases/latest")
            $req.Method = "HEAD"
            $req.AllowAutoRedirect = $true
            $req.Timeout = 10000
            $req.UserAgent = "qwen4_fast"
            $resp = $req.GetResponse()
            $finalUri = $resp.ResponseUri.AbsoluteUri
            $resp.Close()
            if ($finalUri -match "/releases/tag/([^/?#]+)") {
                $tag = $Matches[1]
            }
        } catch {}
    }
    if (-not $tag) { return $null }

    $defaultAsset = "qwen4_fast-windows-x86_64.zip"
    return @{
        Tag          = $tag
        AssetName    = $defaultAsset
        AssetUrl     = "https://github.com/$Owner/$Name/releases/download/$tag/$defaultAsset"
        AssetSize    = 0
        SumsUrl      = "https://github.com/$Owner/$Name/releases/download/$tag/SHA256SUMS.txt"
        HasSumsKnown = $false
    }
}

function Verify-ReleaseSha256($ReleaseInfo, [string]$AssetName, [string]$LocalFile) {
    $tagLabel = if ($ReleaseInfo.Tag) { $ReleaseInfo.Tag } else { "latest" }
    if ($ReleaseInfo.HasSumsKnown -and (-not $ReleaseInfo.SumsUrl)) {
        Write-Host "  WARNING: Release $tagLabel does not include SHA256SUMS.txt (older release); skipping SHA-256 verification." -ForegroundColor Yellow
        return
    }
    $sumsUrl = $ReleaseInfo.SumsUrl
    $sumsText = $null
    $savedProg = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $sumsUrl -Headers @{"User-Agent"="qwen4_fast"} -TimeoutSec 20
        if ($resp.Content -is [byte[]]) {
            $sumsText = [System.Text.Encoding]::UTF8.GetString($resp.Content)
        } else {
            $sumsText = [string]$resp.Content
        }
    } catch {
        $statusCode = $null
        if ($_.Exception -and $_.Exception.Response) {
            try { $statusCode = [int]$_.Exception.Response.StatusCode } catch {}
        }
        if ($statusCode -eq 404) {
            Write-Host "  WARNING: Release $tagLabel lacks SHA256SUMS.txt (older release); skipping SHA-256 verification." -ForegroundColor Yellow
            return
        }
        throw "SHA-256 verification failed: could not download SHA256SUMS.txt from $sumsUrl ($($_.Exception.Message))."
    } finally {
        $ProgressPreference = $savedProg
    }

    $expected = ""
    foreach ($rawLine in ($sumsText -split "`r?`n")) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$") {
            $digest = $Matches[1].ToLowerInvariant()
            $fname = $Matches[2].Trim()
            if ($fname -eq $AssetName -or ([System.IO.Path]::GetFileName($fname) -eq $AssetName)) {
                $expected = $digest
                break
            }
        }
    }
    if (-not $expected) {
        throw "SHA-256 verification failed: SHA256SUMS.txt on release $tagLabel has no entry for $AssetName."
    }

    $actual = (Get-FileHash -Path $LocalFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        Remove-Item -Path $LocalFile -Force -ErrorAction SilentlyContinue
        throw "SHA-256 checksum mismatch for $AssetName! Expected: $expected, Actual: $actual. Refusing unverified binary."
    }
    Write-Host "  SHA-256 verified ($($actual.Substring(0, 12))...)" -ForegroundColor Green
}

function Backup-AndSwapFile([string]$SrcFile, [string]$DestFile) {
    if (Test-Path $DestFile) {
        $prevFile = "$DestFile.prev"
        if (Test-Path $prevFile) {
            Remove-Item -Path $prevFile -Force -ErrorAction SilentlyContinue
        }
        Move-Item -Path $DestFile -Destination $prevFile -Force
    }
    Move-Item -Path $SrcFile -Destination $DestFile -Force
}

$RepoOwner    = if ($env:QWEN4_REPO_OWNER) { $env:QWEN4_REPO_OWNER } else { "chenwainuo" }
$RepoName     = if ($env:QWEN4_REPO_NAME)  { $env:QWEN4_REPO_NAME }  else { "qwen4_fast" }
$HfRepo       = if ($env:QWEN4_HF_REPO)    { $env:QWEN4_HF_REPO }    else { "chenwainuo/Qwen4-35B-A3B-qwen4_fast" }
$InstallDir   = if ($env:QWEN4_DIR)        { $env:QWEN4_DIR }        else { Join-Path $HOME "qwen4_fast" }
$Port         = if ($env:QWEN4_PORT)       { $env:QWEN4_PORT }       else { "8080" }
$PinnedTag    = if ($env:QWEN4_RELEASE_TAG) { $env:QWEN4_RELEASE_TAG.Trim() } else { "" }
$ForceUpgrade = ($env:QWEN4_FORCE_BINARY_UPDATE -eq "1") -or ($CliArgs -contains "--force-upgrade") -or ($CliArgs -contains "-ForceUpgrade")
$RawBase      = "https://raw.githubusercontent.com/$RepoOwner/$RepoName/main"

Write-Host ""
Write-Host "=== qwen4_fast Windows Setup ===" -ForegroundColor Green

# 1. Detect highest-VRAM NVIDIA GPU via nvidia-smi
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    $fallbackSmi = "C:\Windows\System32\nvidia-smi.exe"
    if (Test-Path $fallbackSmi) { $nvidiaSmi = $fallbackSmi }
}
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. Please install the latest NVIDIA GeForce driver for your GPU first."
}

$gpuLines = & $nvidiaSmi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits
$best = $null
foreach ($ln in $gpuLines) {
    $t = $ln.Trim()
    if (-not $t) { continue }
    $p = $t -split ","
    $v = [int][double]$p[2].Trim()
    if (-not $best -or $v -gt $best.VramMb) {
        $best = @{ Index = $p[0].Trim(); Name = $p[1].Trim(); VramMb = $v; CcRaw = $p[3].Trim() }
    }
}
$GpuName = $best.Name
$VramMb  = $best.VramMb
$CcRaw   = $best.CcRaw
$CcMajor = [int]($CcRaw -split "\.")[0]
$CcMinor = [int]($CcRaw -split "\.")[1]
$SmNum   = "$CcMajor$CcMinor"

Write-Host "  Device : $GpuName ($VramMb MiB VRAM, sm_$SmNum)" -ForegroundColor Cyan
if ($VramMb -lt 7000) {
    throw "Qwen4-35B-A3B requires at least 8 GB NVIDIA VRAM (detected $VramMb MiB on $GpuName)."
}
if ($VramMb -lt 11000) {
    Write-Host "  8 GB GPU tier detected ($VramMb MiB): hot-VRAM/cold-UVA IQ3_XXS + 32K INT8 KV (32 GB+ system RAM recommended)." -ForegroundColor Yellow
}

if ($CcMajor -ge 12 -and $VramMb -ge 28000) {
    $Track = "nvfp4"
    $BinName = "qwen4_fast.exe"
    $ExtraServeArgs = "--track nvfp4 --fp6"
} elseif ($VramMb -ge 22000) {
    $Track = "ud_iq4_xs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track ud_iq4_xs"
} else {
    $Track = "iq3_xxs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track iq3_xxs"
}
Write-Host "  Track  : $Track (auto-matched to your GPU)"

# 2. Sync launcher & UI scripts (always ensure scaffold.py & download_weights.py exist!)
if (Test-Path (Join-Path (Get-Location) ".git")) {
    if (Test-Path (Join-Path (Get-Location) "tools\scaffold.py")) {
        $InstallDir = (Get-Location).Path
    }
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "tools") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "profiles") | Out-Null

$prevProg = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'
if (-not (Test-Path (Join-Path $InstallDir ".git"))) {
    Write-Host "[1/4] Syncing latest launcher scripts into $InstallDir ..."
    foreach ($rel in @("tools/serve.py", "tools/scaffold.py", "tools/download_weights.py", "tools/chat_ui.html", "profiles/expert_profile_q4ep.bin")) {
        $dest = Join-Path $InstallDir ($rel -replace "/", "\")
        Invoke-WebRequest -UseBasicParsing "$RawBase/$rel" -OutFile $dest
    }
}
$ProgressPreference = $prevProg
Set-Location $InstallDir

# 3. Ensure Python 3 + lightweight tokenizer deps (no PyTorch, no transformers!)
function Find-Python {
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                $ver = & $cmd.Source -c "import sys; print(sys.version_info.major)" 2>$null
                if ($ver -eq "3") { return $cmd.Source }
            } catch {}
        }
    }
    return $null
}

$Py = Find-Python
if (-not $Py) {
    Write-Host "[1/4] Python 3 not found — installing Python 3.12 via winget..."
    $winget = Get-Command "winget" -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Python 3 not found and winget unavailable. Install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH') and re-run."
    }
    & winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $Py = Find-Python
    if (-not $Py) {
        throw "Python 3.12 installed! Please close and reopen PowerShell, then run this command one more time."
    }
}

# 4. Collect interactive harness / project / phone choices UP FRONT (~8s) before large downloads!
$StateDir = Join-Path $HOME ".qwen4_fast"
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$StateFile = Join-Path $StateDir "state.json"
$ChoicesFile = Join-Path $StateDir "pending_choices.json"
& $Py (Join-Path $InstallDir "tools\scaffold.py") --collect-choices $ChoicesFile
Assert-Ok "Interactive setup"

# 5. Install lightweight tokenizer deps + SHA-256-verified prebuilt Windows engine binary (with auto-upgrade)
Write-Host ""
Write-Host "[2/4] Setting up lightweight tokenizer packages & Windows engine ($BinName)..."
& $Py -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $Py -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
    Assert-Ok "Installing tokenizers, jinja2 & hf-xet"
}

$BinPath = Join-Path $InstallDir $BinName
$InstalledTag = Read-StateBinaryTag $StateFile
$ReleaseInfo = Resolve-LatestRelease -Owner $RepoOwner -Name $RepoName -PinnedTag $PinnedTag
$LatestTag = if ($ReleaseInfo) { $ReleaseInfo.Tag } else { "" }

$NeedDownload = $false
$IsUpgrade = $false
if (-not (Test-Path $BinPath)) {
    $NeedDownload = $true
} elseif ($ForceUpgrade) {
    $NeedDownload = $true
    $IsUpgrade = $true
    $fromLabel = if ($InstalledTag) { $InstalledTag } else { "untracked" }
    $toLabel = if ($LatestTag) { $LatestTag } else { "latest" }
    Write-Host "  Forcing binary upgrade for $BinName ($fromLabel -> $toLabel)..."
} elseif (-not $LatestTag) {
    $tagSuffix = if ($InstalledTag) { " ($InstalledTag)" } else { "" }
    Write-Host "  Reusing existing $BinName$tagSuffix (offline / release check skipped)"
} elseif ($InstalledTag -eq $LatestTag) {
    Write-Host "  Up to date: $BinName ($InstalledTag)" -ForegroundColor Green
} else {
    $NeedDownload = $true
    $IsUpgrade = $true
    $fromLabel = if ($InstalledTag) { $InstalledTag } else { "untracked" }
    Write-Host "  New release available for $BinName ($fromLabel -> $LatestTag)" -ForegroundColor Cyan
}

if ($NeedDownload) {
    $downloaded = $false
    $zipPath = Join-Path $InstallDir ".qwen4_upgrade_$PID.zip"
    $stageDir = Join-Path $InstallDir ".qwen4_stage_$PID"
    $downloadOk = $false

    try {
        if ($ReleaseInfo -and $ReleaseInfo.AssetUrl) {
            $sizeNote = if ($ReleaseInfo.AssetSize -gt 0) { " ($([math]::Round($ReleaseInfo.AssetSize / 1MB, 1)) MB)" } else { "" }
            Write-Host "  Downloading $($ReleaseInfo.AssetName)$sizeNote from $($ReleaseInfo.Tag)..."
            $curlExe = Get-Command "curl.exe" -ErrorAction SilentlyContinue
            if ($curlExe) {
                & $curlExe.Source -fL --retry 2 --retry-delay 1 --progress-bar $ReleaseInfo.AssetUrl -o $zipPath
                if ($LASTEXITCODE -eq 0 -and (Test-Path $zipPath)) { $downloadOk = $true }
            } else {
                $ProgressPreference = 'SilentlyContinue'
                Invoke-WebRequest -UseBasicParsing $ReleaseInfo.AssetUrl -OutFile $zipPath
                $ProgressPreference = $prevProg
                if (Test-Path $zipPath) { $downloadOk = $true }
            }
        }
    } catch {
        $ProgressPreference = $prevProg
        Write-Host "  Prebuilt Windows release download failed ($($_.Exception.Message))." -ForegroundColor Yellow
        Remove-Item -Path $zipPath -Force -ErrorAction SilentlyContinue
    }

    if ($downloadOk) {
        try {
            # SHA-256 verification runs OUTSIDE fallback catch so mismatch ALWAYS hard-fails!
            Verify-ReleaseSha256 -ReleaseInfo $ReleaseInfo -AssetName $ReleaseInfo.AssetName -LocalFile $zipPath

            if (Test-Path $stageDir) { Remove-Item -Path $stageDir -Recurse -Force }
            New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
            Expand-Archive -Path $zipPath -DestinationPath $stageDir -Force

            $stagedBin = Join-Path $stageDir $BinName
            if (-not (Test-Path $stagedBin)) {
                throw "Expected binary $BinName not found inside $($ReleaseInfo.AssetName)."
            }

            foreach ($item in (Get-ChildItem -Path $stageDir -File)) {
                $destFile = Join-Path $InstallDir $item.Name
                if ($item.Extension -ieq ".exe") {
                    Backup-AndSwapFile -SrcFile $item.FullName -DestFile $destFile
                } else {
                    Move-Item -Path $item.FullName -Destination $destFile -Force
                }
            }
            if (Test-Path $BinPath) {
                $downloaded = $true
                if ($ReleaseInfo.Tag) {
                    Write-StateBinaryTag -StatePath $StateFile -Tag $ReleaseInfo.Tag
                }
                if ($IsUpgrade) {
                    Write-Host "  Upgraded $BinName -> $($ReleaseInfo.Tag) (previous binary saved as $BinName.prev)" -ForegroundColor Green
                } else {
                    Write-Host "  Ready: $BinName ($($ReleaseInfo.Tag))" -ForegroundColor Green
                }
            }
        } finally {
            Remove-Item -Path $zipPath -Force -ErrorAction SilentlyContinue
            Remove-Item -Path $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $downloaded) {
        if ($IsUpgrade -and (-not $ForceUpgrade) -and (Test-Path $BinPath)) {
            Write-Host "  WARNING: Upgrade download unavailable; keeping existing $BinName." -ForegroundColor Yellow
        } elseif ($IsUpgrade -and $ForceUpgrade) {
            throw "Force upgrade requested, but could not download prebuilt $BinName from https://github.com/$RepoOwner/$RepoName/releases."
        } else {
            $nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue
            if (-not $nvcc) {
                throw "Could not fetch prebuilt $BinName and nvcc was not found. Check https://github.com/$RepoOwner/$RepoName/releases or install CUDA Toolkit + VS C++ Build Tools."
            }
            if (-not (Test-Path (Join-Path $InstallDir "csrc\engine_iq.cu"))) {
                throw "Local build requires full git repo: git clone https://github.com/$RepoOwner/$RepoName.git; cd $RepoName; powershell -ExecutionPolicy Bypass -File .\deploy.ps1"
            }
            Write-Host "  Compiling $BinName locally for sm_$SmNum..."
            if ($Track -eq "nvfp4") {
                & nvcc -O3 -std=c++17 -Icsrc "-gencode=arch=compute_120a,code=sm_120a" --use_fast_math csrc\engine.cu -o qwen4_fast.exe.new -lcudart
                Assert-Ok "Compiling qwen4_fast.exe"
                Backup-AndSwapFile -SrcFile (Join-Path $InstallDir "qwen4_fast.exe.new") -DestFile $BinPath
            } else {
                & nvcc -O3 -std=c++17 -Icsrc --use_fast_math "-gencode=arch=compute_$SmNum,code=sm_$SmNum" csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe.new
                Assert-Ok "Compiling qwen4_fast_iq.exe"
                Backup-AndSwapFile -SrcFile (Join-Path $InstallDir "qwen4_fast_iq.exe.new") -DestFile $BinPath
            }
            Write-StateBinaryTag -StatePath $StateFile -Tag "local-source"
        }
    }
}

# 6. Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
Write-Host ""
Write-Host "[3/4] Checking & downloading pre-packed $Track weights..."
$resJson = & $Py (Join-Path $InstallDir "tools\download_weights.py") --track $Track --resolve-only | ConvertFrom-Json
$ModelsDir = $resJson.models_dir
& $Py (Join-Path $InstallDir "tools\download_weights.py") --repo $HfRepo --track $Track --models-dir $ModelsDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 7. Install Day-2 `qwen4.cmd` shim + UTF-8 Desktop shortcut
& $Py (Join-Path $InstallDir "tools\scaffold.py") --install-shim | Out-Null
$Desktop = [Environment]::GetFolderPath("Desktop")
if ($Desktop -and (Test-Path $Desktop)) {
    $CmdPath = Join-Path $Desktop "Start qwen4_fast.cmd"
    $CmdContent = "@echo off`r`nchcp 65001 >nul`r`ncd /d `"$InstallDir`"`r`n`"$Py`" tools\scaffold.py --models-dir `"$ModelsDir`" $ExtraServeArgs --port $Port`r`npause`r`n"
    [System.IO.File]::WriteAllText($CmdPath, $CmdContent, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "  Desktop launcher saved: $CmdPath" -ForegroundColor Green
}

Write-Host ""
Write-Host "[4/4] Booting local server & launching your selected client..." -ForegroundColor Green
& $Py (Join-Path $InstallDir "tools\scaffold.py") --models-dir $ModelsDir --track $Track --port $Port --apply-choices $ChoicesFile
Assert-Ok "Launching qwen4_fast"
} finally {
    Pop-Location
}
} $args
