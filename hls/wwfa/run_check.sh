#!/bin/bash
# Software check of wwfa_bin.c against the Python engine (vectors from gen_vectors.py). Run in WSL.
set -e
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/hls/wwfa && cd ~/hls/wwfa
cp "$S"/*.c "$S"/*.h .
for n in 16 32 64; do
  gcc -O2 -w -DNP=$n check.c ${SRC:-wwfa_bin.c} -o check$n
  ./check$n "$S/vectors/vectors_$n.txt"
done
