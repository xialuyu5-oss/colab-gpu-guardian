[CmdletBinding()]
param(
    [string]$ConfigPath = "",
    [string]$Preset = "",
    [switch]$Once,
    [switch]$Wake,
    [switch]$ReleaseNow,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$env:COLAB_CLI_ASSIGN_RETRIES = "0"
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = [Console]::OutputEncoding
} catch {}

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ConfigPath) {
    $LocalCfg = Join-Path $RepoRoot "config\config.local.json"
    $ExampleCfg = Join-Path $RepoRoot "config\config.example.json"
    $ConfigPath = if (Test-Path -LiteralPath $LocalCfg) { $LocalCfg } else { $ExampleCfg }
}
if (-not (Test-Path -LiteralPath $ConfigPath)) {
    Write-Error "Config file not found: $ConfigPath"
    exit 1
}

$PolicyEngine = Join-Path $PSScriptRoot "policy_engine.py"
$DeployTemplate = Join-Path $PSScriptRoot "deploy_vllm_remote.py"
$HeartbeatTemplate = Join-Path $PSScriptRoot "remote_heartbeat.py"
$AdoptScript = Join-Path $PSScriptRoot "adopt_orphan.py"

$PythonExe = "python"
$ColabCliPython = Join-Path $env:APPDATA "uv\tools\google-colab-cli\Scripts\python.exe"

function Resolve-UserPath {
    param([string]$RawPath, [string]$BaseDir)
    if (-not $RawPath) { return "" }
    if ($RawPath -eq "~") { return $HOME }
    if ($RawPath -match '^~[/\\](.+)$') {
        return (Join-Path $HOME $Matches[1])
    }
    if ([System.IO.Path]::IsPathRooted($RawPath)) { return $RawPath }
    return (Join-Path $BaseDir $RawPath)
}

$EngineArgs = @($PolicyEngine, "--config", $ConfigPath)
if ($Preset) { $EngineArgs += @("--preset", $Preset) }

$ValOut = (& $PythonExe @EngineArgs "--validate" 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0) {
    Write-Error "Config validation failed:`n$ValOut"
    exit 1
}

$MergedRaw = (& $PythonExe @EngineArgs "--print-merged" 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to load merged config:`n$MergedRaw"
    exit 1
}
$Cfg = $MergedRaw | ConvertFrom-Json

$EndpointPath = Resolve-UserPath ([string]$Cfg.output.endpoint_config_path) $RepoRoot
$StatePath = Resolve-UserPath ([string]$Cfg.output.state_path) $RepoRoot
$LogFile = Resolve-UserPath ([string]$Cfg.output.log_path) $RepoRoot
$StateDir = Split-Path -Parent $StatePath
$PidFile = Join-Path $StateDir "guardian.pid"

if ($StateDir -and -not (Test-Path -LiteralPath $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}
$EndpointDir = Split-Path -Parent $EndpointPath
if ($EndpointDir -and -not (Test-Path -LiteralPath $EndpointDir)) {
    New-Item -ItemType Directory -Path $EndpointDir -Force | Out-Null
}

$TzOffsetHours = [double]($Cfg.keepalive.schedule.timezone_offset_hours)
$KeepaliveSeconds = [int]($Cfg.gpu.keepalive_seconds)
$GrabRetrySeconds = [int]($Cfg.gpu.grab_retry_seconds)
$SessionPrefix = [string]$Cfg.gpu.session_prefix
$GpuOrder = @($Cfg.gpu.order | ForEach-Object { ([string]$_).Trim().ToUpperInvariant() } | Where-Object { $_ })
$ServedModel = [string]$Cfg.model.served_model_name
$ModelRepo = [string]$Cfg.model.repo_id
$ServePort = [int]$Cfg.model.port
$AdoptOrphans = [bool]$Cfg.gpu.adopt_orphans
$NotifyEnabled = [bool]$Cfg.output.desktop_notifications

function Get-ConfigNow {
    return [DateTime]::UtcNow.AddHours($TzOffsetHours)
}

function Write-GuardianLog {
    param([string]$Message, [string]$Color = "Gray")
    $nowStr = (Get-ConfigNow).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$nowStr] $Message"
    Write-Host $line -ForegroundColor $Color
    try {
        $logDir = Split-Path -Parent $LogFile
        if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
            New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        }
        if ((Test-Path -LiteralPath $LogFile) -and (Get-Item -LiteralPath $LogFile).Length -gt 2MB) {
            $tail = Get-Content -LiteralPath $LogFile -Tail 500
            [System.IO.File]::WriteAllLines($LogFile, $tail, [System.Text.UTF8Encoding]::new($false))
        }
        Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
    } catch {}
}

function Send-GuardianNotification {
    param([string]$Title, [string]$Text)
    if (-not $NotifyEnabled) { return }
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $ni = New-Object System.Windows.Forms.NotifyIcon
        $ni.Icon = [System.Drawing.SystemIcons]::Information
        $ni.BalloonTipTitle = $Title
        $ni.BalloonTipText = $Text
        $ni.Visible = $true
        $ni.ShowBalloonTip(8000)
        Start-Sleep -Milliseconds 400
        $ni.Dispose()
    } catch {}
}

function Update-EndpointConfig {
    param([string]$TunnelUrl, [string]$SessionName, [string]$Gpu)
    $obj = [ordered]@{
        base_url   = $TunnelUrl
        api_key    = "dummy"
        model      = $ServedModel
        hf_repo    = $ModelRepo
        session    = $SessionName
        gpu        = $Gpu
        updated_at = (Get-ConfigNow).ToString("yyyy-MM-ddTHH:mm:ss")
    }
    $json = $obj | ConvertTo-Json -Depth 4
    $tmp = "$EndpointPath.tmp"
    [System.IO.File]::WriteAllText($tmp, $json + "`n", [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tmp -Destination $EndpointPath -Force
    Write-GuardianLog "[CFG] Updated $EndpointPath -> $TunnelUrl (Session=$SessionName, GPU=$Gpu)" "Green"
}

function Read-EndpointUrl {
    try {
        if (Test-Path -LiteralPath $EndpointPath) {
            $obj = ([System.IO.File]::ReadAllText($EndpointPath, [System.Text.UTF8Encoding]::new($false)) | ConvertFrom-Json)
            if ($obj -and $obj.base_url) { return [string]$obj.base_url }
        }
    } catch {}
    return ""
}

function Test-TunnelModels {
    param([string]$BaseUrl)
    if (-not $BaseUrl -or $BaseUrl -notmatch '^https?://') { return $false }
    try {
        $resp = Invoke-RestMethod -Uri "$($BaseUrl.TrimEnd('/'))/v1/models" -TimeoutSec 12
        return [bool]($resp -and $resp.data -and ($resp.data.id -contains $ServedModel))
    } catch {
        return $false
    }
}

function Get-ActiveGpuSessions {
    $raw = (& colab sessions 2>&1 | Out-String)
    $exit = $LASTEXITCODE
    $sessions = @()
    foreach ($line in ($raw -split "`r?`n")) {
        $trimmed = $line.Trim()
        if ($trimmed -match '^\[([^\]]+)\]\s+(\S+).*Hardware:\s*([A-Za-z0-9_]+)') {
            $sessions += [pscustomobject]@{
                Name     = $Matches[1].Trim()
                Vm       = $Matches[2].Trim()
                Hardware = $Matches[3].Trim().ToUpperInvariant()
                Raw      = $trimmed
            }
        }
    }
    return [pscustomobject]@{
        ExitCode = $exit
        Raw      = $raw
        Sessions = $sessions
    }
}

function Find-ManagedSession {
    param([array]$Sessions)
    $candidates = @($Sessions | Where-Object { $GpuOrder -contains $_.Hardware })
    if ($candidates.Count -eq 0) { return $null }
    $preferred = $candidates | Where-Object { $_.Name -like "$SessionPrefix-*" } | Select-Object -First 1
    if ($preferred) { return $preferred }
    $named = $candidates | Where-Object { $_.Name -and $_.Name -ne "?" } | Select-Object -First 1
    if ($named) { return $named }
    return ($candidates | Select-Object -First 1)
}

function Invoke-ColabExecWithRetry {
    param([string]$SessionName, [string[]]$ExecArgs)
    $out = (& colab @ExecArgs 2>&1 | Out-String)
    $code = $LASTEXITCODE
    if ($code -ne 0 -and $out -match 'Connection was lost') {
        Write-GuardianLog "[WARN] $SessionName WebSocket lost; restarting kernel once and retrying..." "Yellow"
        & colab restart-kernel -s $SessionName 2>&1 | Out-Null
        Start-Sleep -Seconds 3
        $out = (& colab @ExecArgs 2>&1 | Out-String)
        $code = $LASTEXITCODE
    }
    return [pscustomobject]@{ ExitCode = $code; Output = $out }
}

function Invoke-KernelHeartbeat {
    param([string]$SessionName)
    $tmpHb = [System.IO.Path]::GetTempFileName() + ".py"
    try {
        $rawHb = [System.IO.File]::ReadAllText($HeartbeatTemplate, [System.Text.UTF8Encoding]::new($false))
        $envPrefix = "import os`nos.environ['GUARDIAN_PORT'] = '$ServePort'`nos.environ['GUARDIAN_SERVED_MODEL'] = '$ServedModel'`n"
        [System.IO.File]::WriteAllText($tmpHb, $envPrefix + $rawHb, [System.Text.UTF8Encoding]::new($false))
        $res = Invoke-ColabExecWithRetry -SessionName $SessionName -ExecArgs @("exec", "-s", $SessionName, "--timeout", "45", "--file", $tmpHb)
    } finally {
        Remove-Item -LiteralPath $tmpHb -ErrorAction SilentlyContinue
    }
    if ($res.ExitCode -eq 0 -and $res.Output -match 'HB_JSON=(\{[^\r\n]+\})') {
        try {
            $parsed = $Matches[1] | ConvertFrom-Json
            return $parsed
        } catch {}
    }
    return [pscustomobject]@{
        healthy = $false
        reason  = "kernel_unreachable"
        vllm    = 0
        cf      = 0
        url     = "none"
        metrics = [pscustomobject]@{ running = 0; waiting = 0; prompt_tokens = $null; gen_tokens = $null }
    }
}

function Invoke-AutoDeploy {
    param([string]$SessionName, [string]$Gpu)
    Write-GuardianLog "[DEPLOY] Starting $ModelRepo (vLLM) on $SessionName ($Gpu)..." "Cyan"
    $deployJson = ($Cfg.model | ConvertTo-Json -Depth 10 -Compress)
    $tmpDeploy = [System.IO.Path]::GetTempFileName() + ".py"
    try {
        $tpl = [System.IO.File]::ReadAllText($DeployTemplate, [System.Text.UTF8Encoding]::new($false))
        $rendered = $tpl.Replace("__COLAB_GUARDIAN_DEPLOY_JSON__", $deployJson)
        [System.IO.File]::WriteAllText($tmpDeploy, $rendered, [System.Text.UTF8Encoding]::new($false))
        $depRes = Invoke-ColabExecWithRetry -SessionName $SessionName -ExecArgs @("exec", "-s", $SessionName, "--timeout", "2400", "--file", $tmpDeploy)
    } finally {
        Remove-Item -LiteralPath $tmpDeploy -ErrorAction SilentlyContinue
    }

    if ($depRes.Output -match 'DEPLOY_URL=(https://[-a-zA-Z0-9]+\.trycloudflare\.com)') {
        $tunnelUrl = $Matches[1]
        $verified = $false
        for ($i = 1; $i -le 6; $i++) {
            if (Test-TunnelModels -BaseUrl $tunnelUrl) { $verified = $true; break }
            Start-Sleep -Seconds 3
        }
        Update-EndpointConfig -TunnelUrl $tunnelUrl -SessionName $SessionName -Gpu $Gpu
        if ($verified) {
            Write-GuardianLog "[DEPLOY] Success! $tunnelUrl verified HTTP 200." "Green"
        } else {
            Write-GuardianLog "[WARN] Tunnel saved ($tunnelUrl); DNS propagation still warming." "Yellow"
        }
        Send-GuardianNotification -Title "Colab GPU Online ($Gpu)" -Text "Model: $ServedModel`nSession: $SessionName`n$tunnelUrl"
        return $true
    }

    $tail = ($depRes.Output -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 8) -join " | "
    Write-GuardianLog "[ERROR] Auto-deploy failed on $SessionName (exit=$($depRes.ExitCode)): $tail" "Red"
    return $false
}

function Stop-ColabSessionSafely {
    param([string]$SessionName, [string]$Reason)
    if ($DryRun) {
        Write-GuardianLog "[DRY_RUN] Would stop session '$SessionName' ($Reason)." "Yellow"
        return
    }
    Write-GuardianLog "[RELEASE] Stopping session '$SessionName' ($Reason)..." "Yellow"
    $stopOut = (& colab stop -s $SessionName 2>&1 | Out-String).Trim()
    Write-GuardianLog "[RELEASE] Stopped '$SessionName': $stopOut" "Yellow"
    Send-GuardianNotification -Title "Colab GPU Released" -Text "Session: $SessionName`nReason: $Reason"
}

if ($Wake) {
    $wakeOut = (& $PythonExe @EngineArgs "--state" $StatePath "--wake" 2>&1 | Out-String).Trim()
    Write-GuardianLog "[WAKE] $wakeOut" "Cyan"
}

if ($ReleaseNow) {
    $sessInfo = Get-ActiveGpuSessions
    foreach ($s in $sessInfo.Sessions) {
        if ($GpuOrder -contains $s.Hardware) {
            Stop-ColabSessionSafely -SessionName $s.Name -Reason "manual_release"
        }
    }
    if (-not $Once) { exit 0 }
}

# Single-instance check (skip when running one-shot)
if (-not $Once -and -not $DryRun) {
    if (Test-Path -LiteralPath $PidFile) {
        $oldPidStr = (Get-Content -LiteralPath $PidFile -Raw -ErrorAction SilentlyContinue).Trim()
        if ($oldPidStr -match '^\d+$' -and [int]$oldPidStr -ne $PID) {
            $oldProc = Get-CimInstance Win32_Process -Filter "ProcessId = $oldPidStr" -ErrorAction SilentlyContinue
            if ($oldProc -and $oldProc.CommandLine -like "*colab_guardian.ps1*") {
                Write-GuardianLog "Another guardian instance is running (PID=$oldPidStr). Exiting." "Yellow"
                exit 0
            }
        }
    }
    [System.IO.File]::WriteAllText($PidFile, "$PID`n", [System.Text.UTF8Encoding]::new($false))
}

Write-GuardianLog "Guardian started (PID=$PID) | Mode=$($Cfg.keepalive.mode) | Order=$($GpuOrder -join ' -> ') | Model=$ModelRepo | Keepalive=${KeepaliveSeconds}s | DryRun=$DryRun" "Cyan"

$tunnelFailCount = 0
$round = 0

while ($true) {
    $round++
    $sessInfo = Get-ActiveGpuSessions
    $managed = Find-ManagedSession -Sessions $sessInfo.Sessions

    if ($AdoptOrphans -and $managed -and $managed.Name -eq "?" -and (Test-Path -LiteralPath $AdoptScript) -and (Test-Path -LiteralPath $ColabCliPython)) {
        Write-GuardianLog "[ADOPT] Detected orphaned $($managed.Hardware) ($($managed.Vm)); adopting..." "Cyan"
        $adoptOut = (& $ColabCliPython $AdoptScript --gpus ($GpuOrder -join ",") --prefix $SessionPrefix 2>&1 | Out-String).Trim()
        Write-GuardianLog "[ADOPT] $adoptOut" "Green"
        $sessInfo = Get-ActiveGpuSessions
        $managed = Find-ManagedSession -Sessions $sessInfo.Sessions
    }

    $usageFile = [System.IO.Path]::GetTempFileName()
    $hb = $null
    try {
        (& colab usage 2>&1 | Out-String) | Set-Content -LiteralPath $usageFile -Encoding UTF8

        $hasSessionFlag = if ($managed) { 1 } else { 0 }
        $metricsArg = ""
        if ($managed) {
            $hb = Invoke-KernelHeartbeat -SessionName $managed.Name
            if ($hb -and $hb.metrics) {
                $metricsArg = ($hb.metrics | ConvertTo-Json -Compress)
            }
        }

        $evalArgs = $EngineArgs + @("--state", $StatePath, "--evaluate", "--has-session", "$hasSessionFlag", "--usage-file", $usageFile)
        if ($managed -and $managed.Name) { $evalArgs += @("--session-name", $managed.Name) }
        if ($metricsArg) { $evalArgs += @("--metrics-json", $metricsArg) }
        $evalRaw = (& $PythonExe @evalArgs 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) {
            Write-GuardianLog "[ERROR] policy_engine failed: $evalRaw" "Red"
            if ($Once) { break }
            Start-Sleep -Seconds $KeepaliveSeconds
            continue
        }
        $decision = $evalRaw | ConvertFrom-Json
    } finally {
        Remove-Item -LiteralPath $usageFile -ErrorAction SilentlyContinue
    }

    if ($decision.alert) {
        Write-GuardianLog "[ALERT] $($decision.alert)" "Red"
        Send-GuardianNotification -Title "Colab Balance Alert" -Text ([string]$decision.alert)
    }

    $action = [string]$decision.action
    $reason = [string]$decision.reason

    $nextSleep = $KeepaliveSeconds
    switch -Wildcard ($action) {
        "RELEASE_*" {
            $tunnelFailCount = 0
            if ($managed) {
                Stop-ColabSessionSafely -SessionName $managed.Name -Reason "$action ($reason)"
            }
        }
        "WAIT_*" {
            $tunnelFailCount = 0
            Write-GuardianLog "[$action] $reason" "DarkGray"
        }
        "GRAB" {
            $tunnelFailCount = 0
            if ($DryRun) {
                Write-GuardianLog "[DRY_RUN] Would grab GPU from order: $($GpuOrder -join ' -> ') ($reason)" "Cyan"
                $nextSleep = $GrabRetrySeconds
            } else {
                $acquired = $false
                foreach ($gpu in $GpuOrder) {
                    $nowStr = (Get-ConfigNow).ToString("yyyyMMdd-HHmmss")
                    $sessName = "$SessionPrefix-$($gpu.ToLowerInvariant())-$nowStr"
                    Write-GuardianLog "[Round $round] Requesting $gpu -> colab new -s $sessName --gpu $gpu" "White"
                    $out = (& colab new -s $sessName --gpu $gpu 2>&1 | Out-String)
                    $code = $LASTEXITCODE
                    if ($code -eq 0) {
                        Write-GuardianLog "[ACQUIRED] $gpu -> $sessName" "Green"
                        [void](Invoke-AutoDeploy -SessionName $sessName -Gpu $gpu)
                        $acquired = $true
                        break
                    } else {
                        $summary = ($out -split "`r?`n" | Where-Object { $_.Trim() -and $_ -notmatch 'enable_update_check|A new version of Colab CLI' } | Select-Object -Last 3) -join " | "
                        Write-GuardianLog "[MISS] $gpu unavailable (exit=$code): $summary" "DarkYellow"
                    }
                }
                $nextSleep = if ($acquired) { $KeepaliveSeconds } else { $GrabRetrySeconds }
            }
        }
        "KEEPALIVE" {
            if ($hb -and $hb.healthy) {
                $curUrl = Read-EndpointUrl
                if ($hb.url -and $hb.url -ne "none" -and $hb.url -ne $curUrl) {
                    if (Test-TunnelModels -BaseUrl $hb.url) {
                        Update-EndpointConfig -TunnelUrl $hb.url -SessionName $managed.Name -Gpu $managed.Hardware
                        $curUrl = $hb.url
                    }
                }
                if ($curUrl -and (Test-TunnelModels -BaseUrl $curUrl)) {
                    $tunnelFailCount = 0
                    $spent = $decision.next_state.daily_units_spent
                    $bal = $decision.next_state.last_seen_balance
                    Write-GuardianLog "[KEEPALIVE ${KeepaliveSeconds}s] Session=$($managed.Name) ($($managed.Hardware)) | vllm=OK | tunnel=OK | bal=$bal | day_spent=$spent ($reason)" "DarkGray"
                } else {
                    $tunnelFailCount++
                    Write-GuardianLog "[WARN] Tunnel check failed ($tunnelFailCount/2): $curUrl" "Yellow"
                    if (-not $DryRun -and (-not $curUrl -or $tunnelFailCount -ge 2)) {
                        $tunnelFailCount = 0
                        [void](Invoke-AutoDeploy -SessionName $managed.Name -Gpu $managed.Hardware)
                    }
                }
            } else {
                $hbReason = if ($hb) { $hb.reason } else { "unknown" }
                Write-GuardianLog "[RECOVER] Session=$($managed.Name) unhealthy ($hbReason); redeploying..." "Yellow"
                $tunnelFailCount = 0
                if (-not $DryRun) {
                    [void](Invoke-AutoDeploy -SessionName $managed.Name -Gpu $managed.Hardware)
                }
            }
        }
        default {
            Write-GuardianLog "[INFO] Action=$action | Reason=$reason" "Gray"
        }
    }

    if ($Once) { break }
    Start-Sleep -Seconds $nextSleep
}
