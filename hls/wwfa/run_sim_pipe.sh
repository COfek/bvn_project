#!/bin/bash
# Bambu + Verilator co-simulation of the generated pipelined WWFA. Usage: run_sim_pipe.sh N CASES TAG [bambu options]
set -e
N=$1; CASES=$2; TAG=$3; shift 3
S=$(cd "$(dirname "$0")" && pwd)
source ~/hls/squashfs-root/usr/settings.sh
mkdir -p ~/hls/wwfa && cd ~/hls/wwfa && cp "$S"/*_pipe_*.c "$S"/*_bhavan_*.c .
D=${V:-pipe}_n${N}_$TAG; rm -rf "$D"; mkdir -p "$D"; cd "$D"
bambu ../wwfa_${V:-pipe}_$N.c --top-fname=wwfa_pipe -O3 --compiler=I386_CLANG16 --clock-period=${CLK:-4} \
  --generate-tb=../tb_${V:-pipe}_$N.c --tb-arg="$S/vectors/${VEC:-fixed_$N.txt}" --tb-arg=$CASES \
  --simulate --simulator=VERILATOR "$@" > bambu.log 2>&1 || { grep -i error bambu.log | head; tail -15 bambu.log; exit 1; }
grep -E "Average execution|Number of states|Total estimated area|max frequency" bambu.log | tr -s ' '
grep "case " HLS_output/simulation/testbench.log
