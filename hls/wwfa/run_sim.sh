#!/bin/bash
# Bambu HLS + Verilator co-simulation of wwfa_bin.c for one N. Usage: run_sim.sh N CASES [extra bambu options]
set -e
N=$1; CASES=$2; shift 2
S=$(cd "$(dirname "$0")" && pwd)
source ~/hls/squashfs-root/usr/settings.sh
mkdir -p ~/hls/wwfa && cd ~/hls/wwfa && cp "$S"/*.c "$S"/*.h .
D=sim_n${N}${TAG:+_$TAG}; rm -rf "$D"; mkdir -p "$D"; cd "$D"
bambu ../${SRC:-wwfa_bin.c} --top-fname=wwfa_bin -DNP=$N -O3 --compiler=I386_CLANG16 --clock-period=${CLK:-4} \
  --generate-tb=../tb.c --tb-extra-cc-options="-DNP=$N" --tb-arg="$S/vectors/vectors_$N.txt" --tb-arg=$CASES \
  --simulate --simulator=VERILATOR "$@" > bambu.log 2>&1 || { tail -30 bambu.log; exit 1; }
grep -i -E "cycles|states|frequency|area|executions|case " bambu.log | tail -30
