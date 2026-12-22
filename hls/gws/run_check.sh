#!/bin/bash
# gcc check of gws.c against the Python reference.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/hls/gws && cd ~/hls/gws && cp "$S"/*.c "$S"/*.h .
gcc -O2 -w tb.c gws.c -o check && ./check "$S/${VEC:-comp_m5_d4.txt}" ${CASES:-16}
