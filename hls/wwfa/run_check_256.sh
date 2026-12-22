#!/bin/bash
# gcc check of the N = 256 pipelined WWFA (both variants) on the paper's demand-matrix planes.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/hls/wwfa && cd ~/hls/wwfa && cp "$S"/*_256.c .
for v in bhavan pipe; do
  gcc -std=c23 -O1 -w tb_${v}_256.c wwfa_${v}_256.c -o ${v}256 || exit 1
  ./${v}256 "$S/vectors/campaign_256.txt" 27 > ${v}256.out
  echo "$v: $(grep -c ' ok' ${v}256.out) ok, $(grep -c DIFFERS ${v}256.out) differ"
  cat ${v}256.out
done
