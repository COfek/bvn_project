#!/bin/bash
# All 36 setups on the paper's 995 matrices (ids 5..999), 20 simulators at once. Matrices 5..104 come from hw_100*.csv; three of
# them are run again as a check. Can be stopped and started again: finished matrices are kept in ~/hls/rtl/parts_995.
S=$(cd "$(dirname "$0")" && pwd); cd ~/hls/rtl || exit 1; cp -u "$S/../data/d995.bin" .; mkdir -p parts_995; s=$(date +%s)
one(){ f=parts_995/$(printf %03d $1); [ -s $f.csv ] || { ./sim d995.bin $1 1 4 wsdh ure $f.tmp > $f.log 2>&1 && mv $f.tmp $f.csv || echo "FAILED $1: $(tail -2 $f.log)"; }; }
export -f one; (echo 0; echo 50; echo 99; seq 100 994) | xargs -P 20 -I{} bash -c 'one {}'
echo "matrices done: $(ls parts_995/*.csv | wc -l) of 898, $(( $(date +%s)-s )) s"; head -1 parts_995/100.csv > "$S/hw_995_new.csv"; tail -q -n +2 parts_995/*.csv >> "$S/hw_995_new.csv"
