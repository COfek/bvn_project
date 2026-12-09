# Keeps run_fast_engines_2026_12.ps1 going (Ofek, 2026-12-08: "if anything ... make it stop make sure to
# recover and start the run"). Every 2 min: if the launcher is gone and the run has neither DONE.marker nor
# FAILED.txt, relaunch it; steps already done are skipped. Checks one process id, so it costs nothing.
# A reboot ends the watchdog too (no scheduled task was created).
param([string]$Root = 'run/fast_engines_2026_12')
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$wlog = "$Root/watchdog.log"
function W($m) { Add-Content $wlog ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }
W "watchdog started"
while ($true) {
    Start-Sleep -Seconds 120
    if ((Test-Path "$Root/DONE.marker") -or (Test-Path "$Root/FAILED.txt")) { W "run finished, watchdog exits"; break }
    $alive = $false
    if (Test-Path "$Root/launcher_pid.txt") {
        $lp = [int](Get-Content "$Root/launcher_pid.txt")
        $alive = [bool](Get-Process -Id $lp -ErrorAction SilentlyContinue)
    }
    if (-not $alive) {
        # a python step left running by a dead launcher would run beside the relaunched one: stop it
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match 'main\.py|src\.workloads' } |
            ForEach-Object { W "stopping orphaned step $($_.ProcessId)"; Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        W "launcher not running: relaunching"
        Start-Process pwsh -ArgumentList '-NoProfile', '-File', "$Repo\experiments\run_fast_engines_2026_12.ps1", '-Root', $Root -WindowStyle Hidden
        Start-Sleep -Seconds 30
    }
}
