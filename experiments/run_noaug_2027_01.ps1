# GW Static and GW Dynamic with and without Augment: the circuits (WSL, a few minutes), then the timed software run
# (src/workloads/noaug_campaign.py). Ofek, 2027-01-01. About 2 hours from -At. THE COMPUTER MUST BE FREE. A relaunch resumes.
param([string]$At = '')          # e.g. 01:00, the next time the clock shows it; empty: now
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState(0x80000001u) | Out-Null   # no sleep while this waits and runs
Set-Location (Split-Path -Parent $PSScriptRoot)
$root = 'run/noaug_2027_01'; New-Item -ItemType Directory -Force -Path $root | Out-Null
function Say($m) { $l = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m; Add-Content "$root/campaign.log" $l; $l }
if ($At) { $t = Get-Date $At; if ($t -lt (Get-Date)) { $t = $t.AddDays(1) }; Say "waiting until $t"; while ((Get-Date) -lt $t) { Start-Sleep 30 } }
$env:WSLENV = ''
Say 'circuits'; wsl -d Ubuntu --cd "$PWD/hls/rtl" -- bash run_noaug.sh *>> "$root/hardware.log"; $hw = $LASTEXITCODE; Say "circuits done, exit $hw"
Start-Sleep 60
Say "software, commit $(git rev-parse --short HEAD), cpu_load=$((Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average)%"
& .venv\Scripts\python.exe -m src.workloads.noaug_campaign *>> "$root/software.log"; $sw = $LASTEXITCODE; Say "software done, exit $sw"
if (-not ($hw + $sw)) { & .venv\Scripts\python.exe -m src.workloads.noaug_campaign summary *> "$root/summary.txt"; New-Item -ItemType File "$root/DONE.marker" -Force | Out-Null; Say 'DONE' }
[Win32.Power]::SetThreadExecutionState(0x80000000u) | Out-Null
exit ($hw + $sw)
