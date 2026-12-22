#!/bin/bash
# Bambu + Verilator co-simulation of BhaVaN's pipelined WWFA at N = 256 on the 27 planes of matrices 5-7.
H=$(cd "$(dirname "$0")" && pwd)
for clk in ${CLKS:-10 4}; do
  start=$(date +%s)
  out=$(VEC=campaign_256.txt CLK=$clk V=${V:-bhavan} bash $H/run_sim_pipe.sh 256 27 c$clk --generate-interface=INFER --print-dot 2>&1)
  d=~/hls/wwfa/${V:-bhavan}_n256_c$clk
  echo "=== ${V:-bhavan} N=256 clk=${clk}ns ($(( $(date +%s) - start )) s)"
  echo "$out" | grep -E "Average execution|Number of states|Total estimated area|max frequency|case |rror" | head -40
  [ -f $d/HLS_output/dot/wwfa_pipe/fsm-mini.dot ] && echo "loop states: $(python3 $H/loop_states.py $d/HLS_output/dot/wwfa_pipe/fsm-mini.dot)"
done
