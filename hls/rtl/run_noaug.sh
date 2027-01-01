#!/bin/bash
# The circuits of GW Static and GW Dynamic without Augment, 9 setups, the thesis's 995 matrices (ids 5..999), 20 simulators at once.
# Every configuration is checked against ref.h. Can be stopped and started again. With Augment: hw_100.csv and hw_995_new.csv.
# run_noaug.sh [COUNT, default 995]   writes run/noaug_2027_01/hardware.csv (both variants)
S=$(cd "$(dirname "$0")" && pwd); export DIR=~/hls/rtl_noaug REP=0; bash "$S/build.sh" || exit 1
cd "$DIR" || exit 1; mkdir -p parts; D=~/hls/rtl/d995.bin; [ -s $D ] || cp "$S/../data/d995.bin" $D || exit 1; export D; s=$(date +%s); n=${1:-995}
one(){ f=parts/$(printf %03d $1); [ -s $f.csv ] || { ./sim $D $1 1 4 sd ure $f.tmp > $f.log 2>&1 && mv $f.tmp $f.csv || echo "FAILED $1: $(tail -2 $f.log)"; }; }
export -f one; seq 0 $((n-1)) | xargs -P 20 -I{} bash -c 'one {}'
k=$(ls parts/*.csv | wc -l); echo "matrices done: $k of $n, $(( $(date +%s)-s )) s"; [ "$k" -ge "$n" ] || exit 1
O="$S/../../run/noaug_2027_01"; mkdir -p "$O"
{ echo "$(head -1 parts/000.csv),augment"; tail -q -n +2 parts/*.csv | sed 's/$/,0/'
  cat "$S/hw_100.csv" "$S/hw_995_new.csv" | tr -d '\r' | grep -E ',heavy(_static)?,' | sort -u | sed 's/$/,1/'; } > "$O/hardware.csv"
wc -l "$O/hardware.csv"
