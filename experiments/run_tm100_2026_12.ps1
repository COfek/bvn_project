# GW Static against WWFA at Radix B = 2 (1000 matrices, 5 repeats), then the three-workload campaign on
# 100 matrices instead of 10, every timed call on a collected heap (src/workloads/tm100_campaign.py).
# Ofek, 2026-12-23. About 2 hours. THE COMPUTER MUST BE FREE FOR THE WHOLE RUN. A relaunch resumes.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','experiments\run_tm100_2026_12.ps1' -WindowStyle Hidden
param([string]$Root = 'run/tm100_2026_12')
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001u) | Out-Null   # no sleep while this runs
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$env:BVN_RUN_ROOT = $Root
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$log = "$Root/campaign.log"
function Say($m) { Add-Content $log ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }
$v = & $py -c "import sys,numpy,scipy,numba,pandas;print('python',sys.version.split()[0],'numpy',numpy.__version__,'scipy',scipy.__version__,'numba',numba.__version__,'pandas',pandas.__version__)"
Say "commit $(git rev-parse --short HEAD)  $v"
$bad = 0
foreach ($part in 'b2', 'tm') {
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    Say "$part  starting  cpu_load=$cpu%"
    & $py -m src.workloads.tm100_campaign $part *>> "$Root/$part.log"
    Say "$part  done  exit $LASTEXITCODE"
    if ($LASTEXITCODE) { $bad++ }
}
if (-not $bad) { New-Item -ItemType File "$Root/DONE.marker" -Force | Out-Null }
[Win32.Power]::SetThreadExecutionState(0x80000000u) | Out-Null
