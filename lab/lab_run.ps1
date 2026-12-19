# Runs the paper-style generation test with local DeepSeek-R1 models in Ollama.
# Needs ONLY Ollama and the models. No Python is needed on the lab PC.
# Each answer is saved at once, so you can stop with Ctrl+C and start again: it continues where it stopped.
param(
    [string]$Models = "deepseek-r1:1.5b,deepseek-r1:7b,deepseek-r1:14b",
    [int]$Limit = 20,
    [string]$Out = "results\lab_generation.jsonl",
    [string]$Prompts = "lab\lab_prompts.json",
    [string]$Methods = "",
    [int]$Timeout = 900
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# Keep the PC awake while this window runs (no admin needed; normal again when it closes).
try {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)
} catch { Write-Host "Could not block sleep. Set Windows sleep to Never if you can." -ForegroundColor Yellow }

try {
    $tags = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 5
} catch {
    Write-Host "Ollama is not running. Open the Ollama app (or run: ollama serve), then run this again." -ForegroundColor Red
    exit 1
}
$have = @($tags.models | ForEach-Object { $_.name })
$plist = Get-Content $Prompts -Raw -Encoding UTF8 | ConvertFrom-Json
$plist = @($plist | ForEach-Object { $_ })     # flatten (Windows PowerShell 5.1 returns the array as one object)
if ($Methods) {
    $keep = @($Methods.Split(",") | ForEach-Object { $_.Trim() })
    $plist = @($plist | Where-Object { $keep -contains $_.method })
}
$ids = @($plist | ForEach-Object { $_.id } | Select-Object -Unique | Select-Object -First $Limit)

$done = @{}
if (Test-Path $Out) {
    Get-Content $Out -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim([char]0xFEFF).Trim()
        if ($line) { $o = $line | ConvertFrom-Json; $done["$($o.model)|$($o.method)|$($o.id)"] = 1 }
    }
}
$start = Get-Date
$todo = 0
foreach ($model in $Models.Split(",")) {
    foreach ($p in $plist) {
        if (($ids -contains $p.id) -and -not $done.ContainsKey("$($model.Trim())|$($p.method)|$($p.id)")) { $todo++ }
    }
}
Write-Host "Answers to make in this run: $todo" -ForegroundColor Cyan
$made = 0
foreach ($model in $Models.Split(",")) {
    $model = $model.Trim()
    if (-not ($have -contains $model)) {
        Write-Host "Model $model is not downloaded. Run: ollama pull $model   (skipping it)" -ForegroundColor Yellow
        continue
    }
    Write-Host "=== $model ===" -ForegroundColor Cyan
    foreach ($p in $plist) {
        if (-not ($ids -contains $p.id)) { continue }
        $key = "$model|$($p.method)|$($p.id)"
        if ($done.ContainsKey($key)) { continue }
        $body = @{
            model    = $model
            messages = $p.messages
            stream   = $false
            think    = $true
            options  = @{ temperature = 0.6; num_predict = 2048; num_ctx = 8192 }
        } | ConvertTo-Json -Depth 6
        $sw = [Diagnostics.Stopwatch]::StartNew()
        try {
            $r = Invoke-RestMethod -Uri "http://localhost:11434/api/chat" -Method Post `
                -Body ([Text.Encoding]::UTF8.GetBytes($body)) -ContentType "application/json; charset=utf-8" -TimeoutSec $Timeout
        } catch {
            Write-Host "  error on $key : $($_.Exception.Message)" -ForegroundColor Yellow
            continue
        }
        $sw.Stop()
        $rec = [ordered]@{
            model          = $model
            method         = $p.method
            id             = $p.id
            answer         = $r.message.content
            thinking_chars = $(if ($r.message.thinking) { $r.message.thinking.Length } else { 0 })
            seconds        = [math]::Round($sw.Elapsed.TotalSeconds, 1)
            eval_tokens    = $r.eval_count
            done_reason    = $r.done_reason
        }
        ($rec | ConvertTo-Json -Compress -Depth 4) | Add-Content -Path $Out -Encoding UTF8
        $made++
        $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
        Write-Host ("{0,-18} {1,-14} {2}  {3,6}s   (total {4} min, done {5}/{6})" -f $model, $p.method, $p.id, $rec.seconds, $mins, $made, $todo)
    }
}
Write-Host ""
Write-Host "Finished this part. Results are in $Out" -ForegroundColor Green
