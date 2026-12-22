#!/bin/bash
# Co-simulate both C versions at N = 16, 32, 64 (first 10 planes each) and print cycles per plane.
H=$(cd "$(dirname "$0")" && pwd)
for n in 16 32 64; do
  for v in base reg; do
    if [ $v = base ]; then src=wwfa_bin.c; else src=wwfa_bin_reg.c; fi
    out=$(SRC=$src TAG=$v bash $H/run_sim.sh $n 10 2>&1)
    d=~/hls/wwfa/sim_n${n}_$v
    ok=$(grep -c " ok" $d/HLS_output/simulation/testbench.log)
    ks=$(grep -o "K=[0-9]*" $d/HLS_output/simulation/testbench.log | cut -d= -f2 | paste -sd+ | bc)
    echo "N=$n $v: $(echo "$out" | grep 'Average execution') | $(grep -m1 'Number of states' $d/bambu.log | tr -s ' ') | $(grep -m1 'Total estimated area' $d/bambu.log | tr -s ' ') | ok=$ok/10 sumK=$ks"
  done
done
