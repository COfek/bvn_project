# GW Static with Euler splitting at every depth from 1 to 14, plus the unsplit baseline (Ofek,
# 2026-12-03: "run with only gw static until depth 14 and make the tcompute to permutations and the
# DCT of one parameter only the configurations because we dont care for cycle and draw the whole map
# of the DCT"). GW Static is strong, so C = S at every depth and the DCT reduces to
# T_parallel + N * T_config, one parameter.
# Same setup as run/deep_euler_2026_11: the paper's uniform workload, n=256 k=256 max_weight=64,
# seed 42, 105 matrices (5 warm-up), split heuristic_ruined; earlier results freed before every timed
# call (the runner's default, --free-between-runs).
#
# THE COMPUTER MUST BE FREE FOR THE WHOLE RUN. With -WaitFor <process name>, the script first waits
# until no process of that name is left; in every case it then waits until the CPU load has stayed
# low for five minutes before it starts, and logs the load at each step.
#
# Output: run/gw_static_full_depth_2026_12/, campaign.log, environment.json, DONE.marker or FAILED.txt.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','agent_scripts\run_gw_static_full_depth.ps1' -WindowStyle Hidden
param([int]$Samples = 105, [string]$Root = 'run/gw_static_full_depth_2026_12', [string]$WaitFor = '')
$ErrorActionPreference = 'Continue'
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001u) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$py = (Join-Path $Repo '.venv\Scripts\python.exe')
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$master = "$Root/campaign.log"

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Output $line
    Add-Content -Path $master -Value $line
}
function CpuNow {
    try { return [double](Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average }
    catch { return -1 }
}
function LoadNow { return "cpu_load=$(CpuNow)% processes=$((Get-Process).Count)" }
function Busy { return [bool]($WaitFor -and (Get-Process -Name $WaitFor -ErrorAction SilentlyContinue)) }

# 1. wait until the machine is free
Say "waiting for the machine to be free  $(LoadNow)"
while (Busy) { Start-Sleep -Seconds 60 }

# 2. wait until the CPU load has stayed below 15% for five consecutive minutes
$quiet = 0
while ($quiet -lt 5) {
    Start-Sleep -Seconds 60
    if (Busy) { $quiet = 0; continue }
    $c = CpuNow
    if ($c -ge 0 -and $c -lt 15) { $quiet++ } else { $quiet = 0 }
}
Say "machine quiet for five minutes, starting  $(LoadNow)"

& $py -c @"
import json, platform, sys, os, subprocess
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
info = {'python': sys.version.split()[0], 'platform': platform.platform(),
        'processor': platform.processor(), 'machine': platform.machine(),
        'cpu_count': os.cpu_count(), 'commit': git('rev-parse', '--short', 'HEAD'),
        'dirty_files': [l for l in git('status', '--porcelain', '--', 'src', 'main.py').splitlines()]}
for m in ('numpy', 'scipy', 'numba', 'pandas'):
    info[m] = __import__(m).__version__
print(json.dumps(info, indent=2))
"@ > "$Root/environment.json" 2>&1

$t = Get-Date
$depths = 1..14 | ForEach-Object { "$_" }
$args_ = @('main.py', '-n', '256', '-k', '256', '--max-weight', '64', '-s', "$Samples",
           '--engine', 'euler_bvn', '--euler-leaf-engine', 'heavy_static', '--euler-depths') + $depths +
         @('--euler-split-method', 'heuristic_ruined', '--random-seed', '42', '--no-plot',
           '-o', "$Root/heavy_static")
& $py @args_ *>> "$Root/euler_heavy_static.log"
$code = $LASTEXITCODE
Say ("euler heavy_static depths 1-14  done in {0:N1} min  exit $code  $(LoadNow)" -f ((Get-Date) - $t).TotalMinutes)
if ($code -ne 0) { "euler heavy_static (exit $code)" | Set-Content "$Root/FAILED.txt" }
else { New-Item -ItemType File "$Root/DONE.marker" -Force | Out-Null }
