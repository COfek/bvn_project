#!/bin/bash
# Co-simulate the pipelined WWFA (early stop) and BhaVaN's fixed 2N-1 variant, first 10 planes per N.
H=$(cd "$(dirname "$0")" && pwd)
for clk in ${CLKS:-4}; do
for n in ${NS:-16 32 64}; do
  for v in pipe bhavan; do
    out=$(CLK=$clk V=$v bash $H/run_sim_pipe.sh $n 10 c$clk --generate-interface=INFER --print-dot 2>&1)
    d=~/hls/wwfa/${v}_n${n}_c$clk
    if ! grep -q "Average execution" <<< "$out"; then echo "N=$n $v clk=$clk: FAILED $(grep -m1 -i error $d/bambu.log)"; continue; fi
    ok=$(grep -c " ok" $d/HLS_output/simulation/testbench.log)
    clocks=$(grep -o "clocks=[0-9]*" $d/HLS_output/simulation/testbench.log | cut -d= -f2 | awk '{s+=$1} END {printf "%.1f", s/NR}')
    ls=$(python3 $H/loop_states.py $d/HLS_output/dot/wwfa_pipe/fsm-mini.dot)
    echo "N=$n $v clk=${clk}ns: cycles/plane $(grep -o 'Average execution *: *[0-9]*' <<< "$out" | grep -o '[0-9]*$') | pipeline clocks $clocks | loop states $ls | total states $(grep -m1 'Number of states' $d/bambu.log | grep -o '[0-9]*$') | area $(grep -m1 'Total estimated area' $d/bambu.log | grep -o '[0-9.]*$') | fmax $(grep -m1 'max frequency' $d/bambu.log | grep -o '[0-9.]*$' | cut -c1-6) | ok $ok/10"
  done
done
done
