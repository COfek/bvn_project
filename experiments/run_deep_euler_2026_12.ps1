# Euler splitting from depth 1 to full depth with the current (fast) engines, for the appendix on deeper
# splits of the shortened SAND copy (Ofek, 2026-12-10: "maybe we should just move this to an appendix put the
# image of the deeper split there and explain there that time stops falling after a certain depth"; "the
# computer is free so you can do it right now"). Replaces run/deep_euler_2026_11 (older GW engines).
# Paper's weighted-sum workload: n=256 k=256 max_weight=64 seed 42, 105 matrices (5 warm-up), so the 100
# kept are the first 100 of the paper's 995; split heuristic_ruined; every engine at depths 1-8, 10, 12, 14
# (and the unsplit baseline, depth 0, which main.py always runs). At depth 14 every component has S <= 1.
#
# THE COMPUTER MUST BE FREE FOR THE WHOLE RUN.
#
# Output: run/deep_euler_2026_12/<engine>/, campaign.log, environment.json, DONE.marker.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','experiments\run_deep_euler_2026_12.ps1' -WindowStyle Hidden
param([int]$Samples = 105, [string]$Root = 'run/deep_euler_2026_12')
$ErrorActionPreference = 'Continue'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001u) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$py = (Join-Path $Repo '.venv\Scripts\python.exe')
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$master = "$Root/campaign.log"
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

& $py -c @"
import json, platform, sys, os, subprocess
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
info = {'python': sys.version.split()[0], 'platform': platform.platform(),
        'processor': platform.processor(), 'machine': platform.machine(),
        'cpu_count': os.cpu_count(), 'commit': git('rev-parse', '--short', 'HEAD'),
        'dirty_files': [l for l in git('status', '--porcelain', '--', 'src', 'main.py', 'experiments').splitlines()]}
for m in ('numpy', 'scipy', 'numba', 'pandas'):
    info[m] = __import__(m).__version__
print(json.dumps(info, indent=2))
"@ > "$Root/environment.json" 2>&1

$jobs = @(
    @{ Eng = 'heavy_static'; Depths = @(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14) },
    @{ Eng = 'heavy';        Depths = @(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14) },
    @{ Eng = 'wwfa';         Depths = @(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14) },
    @{ Eng = 'maximum';      Depths = @(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14) }
)
$t0 = Get-Date
foreach ($j in $jobs) {
    $eng = $j.Eng
    Say "euler $eng depths $($j.Depths -join ' ')  starting  $(LoadNow)"
    $t = Get-Date
    $args_ = @('main.py', '-n', '256', '-k', '256', '--max-weight', '64', '-s', "$Samples",
               '--engine', 'euler_bvn', '--euler-leaf-engine', $eng, '--euler-depths') +
             ($j.Depths | ForEach-Object { "$_" }) +
             @('--euler-split-method', 'heuristic_ruined', '--random-seed', '42', '--no-plot',
               '-o', "$Root/$eng")
    & $py @args_ *>> "$Root/euler_$eng.log"
    $code = $LASTEXITCODE
    Say ("euler $eng  done in {0:N1} min  exit $code  $(LoadNow)" -f ((Get-Date) - $t).TotalMinutes)
    if ($code -ne 0) { $failed += "euler $eng (exit $code)" }
}
Say ("=== finished in {0:N2} hours ===" -f ((Get-Date) - $t0).TotalHours)
if ($failed.Count) { $failed | Set-Content "$Root/FAILED.txt" } else { New-Item -ItemType File "$Root/DONE.marker" -Force | Out-Null }
