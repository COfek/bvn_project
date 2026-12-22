#!/bin/bash
# Bambu + Verilator co-simulation of gws.c. Usage: run_sim.sh CASES TAG [bambu options]
set -e
CASES=$1; TAG=$2; shift 2
S=$(cd "$(dirname "$0")" && pwd)
source ~/hls/squashfs-root/usr/settings.sh
mkdir -p ~/hls/gws && cd ~/hls/gws && cp "$S"/*.c "$S"/*.h .
D=sim_$TAG; rm -rf "$D"; mkdir -p "$D"; cd "$D"
start=$(date +%s)
bambu ../gws.c --top-fname=gws -O3 --compiler=I386_CLANG16 --clock-period=${CLK:-4} \
  --generate-tb=../tb.c --tb-arg="$S/${VEC:-comp_m5_d4.txt}" --tb-arg=$CASES \
  --simulate --simulator=VERILATOR --max-sim-cycles=2000000000 --print-dot "$@" > bambu.log 2>&1 || { grep -i error bambu.log | head; tail -15 bambu.log; exit 1; }
echo "elapsed $(( $(date +%s) - start )) s"
grep -E "Average execution|Total cycles|Number of states|Total estimated area|max frequency" bambu.log | tr -s ' '
grep "component " HLS_output/simulation/testbench.log
