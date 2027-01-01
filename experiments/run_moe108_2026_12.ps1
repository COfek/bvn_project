# The MoE campaign at n = 256 with every timed call on a collected heap, nine matrices per trace (108)
# instead of three (src/workloads/moe256_clean_campaign.py).
# Ofek, 2026-12-27. About 40 minutes. THE COMPUTER MUST BE FREE FOR THE WHOLE RUN. A relaunch resumes.
# Launch: Start-Process pwsh -ArgumentList '-NoProfile','-File','experiments\run_moe108_2026_12.ps1' -WindowStyle Hidden
param([string]$Root = 'run/moe108_2026_12')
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
foreach ($part in 'moe256') {
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    Say "$part  starting  cpu_load=$cpu%"
    & $py -m src.workloads.moe256_clean_campaign *>> "$Root/$part.log"
    Say "$part  done  exit $LASTEXITCODE"
    if ($LASTEXITCODE) { $bad++ }
}
if (-not $bad) { New-Item -ItemType File "$Root/DONE.marker" -Force | Out-Null }
[Win32.Power]::SetThreadExecutionState(0x80000000u) | Out-Null
