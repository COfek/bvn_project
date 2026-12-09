# Progress of run_fast_engines_2026_12.ps1. Reads campaign.log, current_step.txt and the tail of the
# running step's log every 20 s, nothing else, so it does not disturb the timing.
# Run: pwsh -NoProfile -File experiments\watch_fast_engines.ps1      (Ctrl+C to stop watching; the run goes on)
param([string]$Root = 'run/fast_engines_2026_12', [int]$Every = 20, [switch]$Once)
Set-Location (Split-Path -Parent $PSScriptRoot)
$steps = @('radix heavy', 'radix heavy_static', 'radix wwfa', 'baseline heavy', 'baseline heavy_static',
           'baseline wwfa', 'workload tm', 'workload moe', 'workload radix_scale')
foreach ($e in 'heavy', 'heavy_static', 'wwfa') { foreach ($a in 0, 200, 400, 600, 800) { $steps += "euler $e block $a" } }
$steps += 'euler merge'
function Bar([double]$f, [int]$w = 30) { '[' + ('#' * [int][Math]::Round($w * $f)).PadRight($w, '.') + ']' }
while ($true) {
    $log = if (Test-Path "$Root/campaign.log") { Get-Content "$Root/campaign.log" } else { @() }
    $done = 0
    $lines = foreach ($s in $steps) {
        $d = $log | Where-Object { $_ -match "\] $([regex]::Escape($s))  done in ([\d.]+) min  exit (\d+)" } | Select-Object -Last 1
        if ($d) { $done++; $null = $d -match 'done in ([\d.]+) min  exit (\d+)'
                  "  done     $($s.PadRight(24)) $($Matches[1]) min" + $(if ($Matches[2] -ne '0') { "  FAILED (exit $($Matches[2]))" } else { '' }) }
    }
    Clear-Host
    "Fast-engine run   $(Get-Date -Format 'HH:mm:ss')   steps done $done of $($steps.Count)  $(Bar ($done / $steps.Count))"
    ''
    $lines
    if (Test-Path "$Root/current_step.txt") {
        $label, $slog = (Get-Content "$Root/current_step.txt") -split '\|', 2
        if (-not ($log -match "\] $([regex]::Escape($label))  done in")) {
            $p = if (Test-Path $slog) { Get-Content $slog -Tail 40 | Select-String '(\d+)/(\d+) matrices processed' | Select-Object -Last 1 } else { $null }
            if ($p) { $k = [int]$p.Matches[0].Groups[1].Value; $n = [int]$p.Matches[0].Groups[2].Value
                      "  running  $($label.PadRight(24)) $k/$n matrices  $(Bar ($k / $n))" }
            else { "  running  $label" }
        }
    }
    if (Test-Path "$Root/DONE.marker") { ''; 'ALL DONE'; break }
    if (Test-Path "$Root/FAILED.txt") { ''; 'FINISHED WITH FAILURES, see FAILED.txt'; break }
    if ($Once) { break }
    Start-Sleep -Seconds $Every
}
