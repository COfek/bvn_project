#!/bin/bash
# run_100.sh [ENGINES] [OUT]: 27 or fewer setups on the 100 matrices of ../data/d100.bin (ids 5..104), 20 simulators at once
E=${1:-wsd}; O=${2:-hw_100.csv}; S=$(cd "$(dirname "$0")" && pwd); cd ~/hls/rtl || exit 1; P=parts_$E; rm -rf $P; mkdir $P; s=$(date +%s)
export E P; seq 0 99 | xargs -P 20 -I{} sh -c './sim d100.bin {} 1 4 $E ure $P/$(printf %03d {}).csv > $P/{}.log 2>&1 || echo "FAILED {}: $(tail -2 $P/{}.log)"'
echo "ok: $(grep -l "^ok" $P/*.log | wc -l) of 100"; (head -1 $P/000.csv; tail -q -n +2 $P/*.csv) > "$S/$O"; wc -l "$S/$O"; echo "$(( $(date +%s)-s )) s"
