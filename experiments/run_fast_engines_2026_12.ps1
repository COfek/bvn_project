# The campaigns again with the fast engines of 2026-12-08 (src/algorithms/sorted_array_matching.py and
# wwfa.py: GW Static, GW Dynamic and WWFA without the wasted scans; agent_scripts/fast_engines.py).
# Ofek, 2026-12-08: "this is the last run we are able to do, run all of the runs we need with the new
# engines"; decided the same night: one sweep, Euler on all 1000 matrices, Hungarian kept from the
# November campaigns (its engine did not change), the workloads rerun.
#
# Same matrices and settings as the November campaigns: n=256 k=256 max_weight=64 seed 42.
#   1. Radix, bases 2 4 8 16, 1000 matrices:  heavy, heavy_static, wwfa
#   2. unsplit baseline, 1000 matrices:       heavy_bvn, heavy_static_bvn, wwfa_bvn
#   3. workloads (time every engine):         tm, moe, radix_scale
#   4. Euler, depths 1-4, heuristic_ruined, 1000 matrices in blocks of 200, back to back; then merged.
#      Engines heavy, heavy_static, wwfa.
#
# THE COMPUTER MUST BE FREE FOR THE WHOLE RUN. Start it only once Ofek has confirmed that.
# Output: run/fast_engines_2026_12/sweep1/{radix,baseline,euler}/<engine>/, tm_workload/, moe_workload/,
#         radix_scale/, campaign.log, environment.json, FAILED.txt (if any), DONE.marker.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','experiments\run_fast_engines_2026_12.ps1' -WindowStyle Hidden
# Smoke test: -RadixSamples 7 -EulerTotal 60 -Root run/_smoke_fast -SkipWorkloads
param([int]$RadixSamples = 1000, [int]$EulerTotal = 1000,
      [string]$Root = 'run/fast_engines_2026_12', [switch]$SkipWorkloads)
$ErrorActionPreference = 'Continue'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001u) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$py   = (Join-Path $Repo '.venv\Scripts\python.exe')
$root = $Root
New-Item -ItemType Directory -Force -Path $root | Out-Null
$master = "$root/campaign.log"
$failed = @()

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Output $line
    Add-Content -Path $master -Value $line
}
function LoadNow {
    try {
        $cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
        return "cpu_load=${cpu}% processes=$((Get-Process).Count)"
    } catch { return "load unavailable" }
}
function Step($label, $log, [scriptblock]$cmd) {
    # a step that campaign.log records as done with exit 0 is skipped, so a relaunch resumes the run;
    # a step that fails is tried once more
    if ((Test-Path $master) -and
        (Select-String -Path $master -Pattern ("\] " + [regex]::Escape($label) + "  done in .* exit 0$") -Quiet)) {
        return
    }
    foreach ($try in 1, 2) {
        Say "$label  starting  $(LoadNow)"
        Set-Content -Path "$root/current_step.txt" -Value "$label|$log"   # read by watch_fast_engines.ps1
        $t = Get-Date
        & $cmd *>> $log
        $code = $LASTEXITCODE
        Say ("$label  done in {0:N1} min  exit $code" -f ((Get-Date) - $t).TotalMinutes)
        if ($code -eq 0) { return }
    }
    $script:failed += "$label (exit $code, log $log)"
}
Set-Content -Path "$root/launcher_pid.txt" -Value $PID   # read by the watchdog

$envFile = if (Test-Path "$root/environment.json") { "$root/environment_$(Get-Date -Format 'yyyyMMdd_HHmmss').json" } else { "$root/environment.json" }
& $py -c @"
import json, platform, sys, os, subprocess
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
info = {'python': sys.version.split()[0], 'platform': platform.platform(),
        'processor': platform.processor(), 'machine': platform.machine(),
        'cpu_count': os.cpu_count(), 'commit': git('rev-parse', '--short', 'HEAD'),
        'dirty_files': [l for l in git('status', '--porcelain', '--', 'src', 'main.py', 'experiments').splitlines()]}
for m in ('numpy', 'scipy', 'numba', 'pandas'):
    try:
        info[m] = __import__(m).__version__
    except Exception as e:
        info[m] = f'unavailable ({e})'
print(json.dumps(info, indent=2))
"@ > $envFile 2>&1
Say "environment recorded -> $envFile"

$t0 = Get-Date
foreach ($eng in @('heavy', 'heavy_static', 'wwfa')) {
    Step "radix $eng" "$root/radix_${eng}.log" {
        & $py main.py -n 256 -k 256 --max-weight 64 -s $RadixSamples --engine $eng `
            --random-seed 42 --no-plot --radix-bases 2 4 8 16 -o "$root/sweep1/radix/$eng" }
}
foreach ($eng in @('heavy', 'heavy_static', 'wwfa')) {
    Step "baseline $eng" "$root/baseline_${eng}.log" {
        & $py main.py -n 256 -k 256 --max-weight 64 -s $RadixSamples --engine "${eng}_bvn" `
            --random-seed 42 --no-plot --radix-bases -o "$root/sweep1/baseline/$eng" }
}
if (-not $SkipWorkloads) {
    $env:BVN_RUN_ROOT = $root
    Step "workload tm" "$root/workload_tm.log" { & $py -m src.workloads.tm_workload_experiment }
    Step "workload moe" "$root/workload_moe.log" { & $py -m src.workloads.moe_trace_experiment }
    Step "workload radix_scale" "$root/workload_radix_scale.log" { & $py -m src.workloads.radix_scale_campaign }
}
# Euler in blocks of 200 kept matrices, back to back (no waiting, no CPU check: Ofek, 2026-12-08).
# Block a runs --random-seed 42+a on 205 matrices and keeps a+5 .. a+204, as run_euler_1000.ps1.
foreach ($eng in @('heavy', 'heavy_static', 'wwfa')) {
    for ($a = 0; $a -lt ($EulerTotal - 5); $a += 200) {
        $n = [Math]::Min(205, $EulerTotal - $a)
        $out = "$root/sweep1/euler/$eng/block_$a"
        Step "euler $eng block $a" "$root/euler_${eng}_$a.log" {
            & $py main.py -n 256 -k 256 --max-weight 64 -s $n --engine euler_bvn --euler-leaf-engine $eng `
                --euler-depths 1 2 3 4 --euler-split-method heuristic_ruined --random-seed (42 + $a) `
                --no-plot -o $out }
    }
}
Step "euler merge" "$root/euler_merge.log" { & $py -m src.workloads.merge_euler_blocks $root $EulerTotal 5 }

Say ("=== all campaigns finished in {0:N2} hours ===" -f ((Get-Date) - $t0).TotalHours)
if ($failed.Count) {
    $failed | Set-Content "$root/FAILED.txt"
    Say "FAILED: $($failed.Count) step(s), see FAILED.txt"
} else {
    New-Item -ItemType File "$root/DONE.marker" -Force | Out-Null
}
[Win32.Power]::SetThreadExecutionState(0x80000000u) | Out-Null
