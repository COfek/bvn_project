#!/bin/bash
# gcc check of the generated pipelined WWFA against the Python fixed-start decomposition.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/hls/wwfa && cd ~/hls/wwfa && cp "$S"/*_pipe_*.c "$S"/*_bhavan_*.c .
for n in 16 32 64; do
  gcc -O2 -w tb_${V:-pipe}_$n.c wwfa_${V:-pipe}_$n.c -o pipe$n || exit 1
  ./pipe$n "$S/vectors/fixed_$n.txt" 200 > pipe$n.out
  echo "N=$n: $(grep -c ' ok' pipe$n.out) ok, $(grep -c DIFFERS pipe$n.out) differ; clocks: $(awk '{split($4,a,"="); s+=a[2]; if(a[2]>m)m=a[2]} END {printf "mean %.1f max %d", s/NR, m}' pipe$n.out); K: $(awk '{split($3,a,"="); s+=a[2]; if(a[2]>m)m=a[2]} END {printf "mean %.1f max %d", s/NR, m}' pipe$n.out)"
done
