# Gain of the best setup over the earlier design (2026-12-09, for us, not the paper)

Chen's handwritten note at the bottom of p. 4 of `for_chen/fast_engines_2026_12.pdf`: a DCT graph that
compares, at each point of the map, the winner against Radix B = 2, "to see how much we gain over previous
work (maybe not much)". Ofek: baseline WWFA, both panels, for us only.

`agent_scripts/dct_gain_over_bhavan.py` (BVN_CAMPAIGN=2026_12, BVN_RUN_ROOT=run/fast_engines_2026_12):
the setups, data and grid of Figure 5, and DCT(PD(radix-split(D,2), WWFA)) / DCT(best setup) at each point,
(a) at the measured T_parallel, (b) at T_parallel/256. Numbers in `summary.txt`.

Result: the gain is at most 1.38x, which is C(WWFA B=2)/S = 11348/8211, the earlier design's longer cycle.
Where computation matters (fast switches, measured T_parallel) the earlier design is the best setup or
within 5% of it; elsewhere every setup with C = S gains the same 1.38x.
