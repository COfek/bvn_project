#!/bin/bash
# Verilate the circuits and build the simulator: ~/hls/rtl/sim (REP=0 DIR=...: the greedy engines without Augment)
set -e
S=$(cd "$(dirname "$0")" && pwd); DIR=${DIR:-~/hls/rtl}; REP=${REP:-1}; mkdir -p "$DIR" && cd "$DIR" && cp "$S"/*.sv "$S"/*.cpp "$S"/*.h .
V="verilator --cc -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint -Wno-style -Wno-BLKSEQ -Wno-UNOPTFLAT -CFLAGS -O3 -CFLAGS -march=native"
$V --top-module wwfa wwfa.sv --Mdir o_w >/dev/null 2>v.log & $V --top-module wwfa_bin wwfa_bin.sv --Mdir o_b >/dev/null 2>>v.log &
$V --top-module gw -GDYN=0 -GREP=$REP gw.sv --prefix Vgws --Mdir o_s >/dev/null 2>v_gws.log & $V --top-module gw -GDYN=1 -GREP=$REP gw.sv --prefix Vgwd --Mdir o_d >/dev/null 2>>v.log &
$V --top-module euler euler.sv --Mdir o_e >/dev/null 2>v_eu.log & $V --top-module hung hung.sv --Mdir o_h >/dev/null 2>v_h.log & wait
if grep -q '%Error' v*.log; then grep -h -A4 '%Error' v*.log | head -40; exit 1; fi
for d in o_w:Vwwfa o_b:Vwwfa_bin o_s:Vgws o_d:Vgwd o_e:Veuler o_h:Vhung; do make -s -j6 -C ${d%%:*} -f ${d##*:}.mk OPT_FAST=-O3 > make_${d%%:*}.log 2>&1 || { tail -5 make_${d%%:*}.log; exit 1; } & done; wait
R=$(verilator --getenv VERILATOR_ROOT)
g++ -std=c++20 -DREPAIR=$REP -O3 -march=native -w -I$R/include -I$R/include/vltstd -Io_w -Io_b -Io_s -Io_d -Io_e -Io_h sim.cpp o_w/*__ALL.a o_b/*__ALL.a o_s/*__ALL.a o_d/*__ALL.a o_e/*__ALL.a o_h/*__ALL.a $R/include/verilated.cpp $R/include/verilated_threads.cpp -o sim -lpthread
echo built
