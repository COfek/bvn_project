#!/bin/bash
# test.sh ENGINES MODES COUNT [FIRST]: build, then run the check on COUNT matrices
cd "$(dirname "$0")" && bash build.sh || exit 1; cp -u ../data/d100.bin ~/hls/rtl/; cd ~/hls/rtl
for e in $(echo $1 | fold -w1); do ( s=$(date +%s); ./sim d100.bin ${4:-0} $3 4 $e $2 t_$e.csv > t_$e.log; echo "$e: $(cat t_$e.log | head -4) ($(( $(date +%s)-s )) s)" ) & done; wait
cat t_[$1].csv | cut -d, -f1-10,12-
