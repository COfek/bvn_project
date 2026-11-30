# Euler splitting beyond depth 4 (SAND review of 2026-11-29, questions 1 and 8: "why stop at depth 4?"
# and "how does Euler splitting to full depth, the Euler-partition edge colouring, compare?").
# Everything as in the paper's uniform workload: n=256 k=256 max_weight=64 seed 42, 105 matrices
# (5 warm-up), split heuristic_ruined. Depths 5, 6, 7, 8, 10, 12, 14 for Hungarian and GW Dynamic
# (strong engines, C = S at every depth); depths 5-8 for GW Static and WWFA. At depth 14 every
# component has S <= 1 (S < 2^14 for every matrix), so each component is one permutation and the
# engine does nothing: this is full-depth Euler splitting. Depths 1-4 are in the main campaign.
#
# THE COMPUTER MUST BE FREE FOR THE WHOLE RUN (Ofek, 2026-11-29: "do any run you need to do now").
#
# Output: run/deep_euler_2026_11/<engine>/, campaign.log, environment.json, DONE.marker.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','agent_scripts\run_deep_euler.ps1' -WindowStyle Hidden
param([int]$Samples = 105, [string]$Root = 'run/deep_euler_2026_11')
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
        'dirty_files': [l for l in git('status', '--porcelain', '--', 'src', 'main.py', 'agent_scripts').splitlines()]}
for m in ('numpy', 'scipy', 'numba', 'pandas'):
    info[m] = __import__(m).__version__
print(json.dumps(info, indent=2))
"@ > "$Root/environment.json" 2>&1

$jobs = @(
    @{ Eng = 'maximum';      Depths = @(5, 6, 7, 8, 10, 12, 14) },
    @{ Eng = 'heavy';        Depths = @(5, 6, 7, 8, 10, 12, 14) },
    @{ Eng = 'heavy_static'; Depths = @(5, 6, 7, 8) },
    @{ Eng = 'wwfa';         Depths = @(5, 6, 7, 8) }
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
