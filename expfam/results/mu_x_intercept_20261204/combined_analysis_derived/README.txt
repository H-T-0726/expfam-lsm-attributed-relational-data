Derived by tools/research_audit/derive_mux_reading_corrected.py from the primary run CSVs.
Bootstrap: percentile, B=10000, seed 20261206 (dataset level; n=5 per K cell, 10 pooled, 20 for P1+P2).
t interval: two-sided 95%, df = n-1, dataset level.  With n=5 the percentile bootstrap is known to be
too narrow; K-specific cells should be read with the t interval.
Rows where the bootstrap and t readings disagree (6):
P1 PB K7 R-D rmse_c_mean: boot=R better t=no clear difference
P1 BB K3 D-B rmse_c_mean: boot=B better t=no clear difference
P1 BB K3 A-B rmse_c_mean: boot=B better t=no clear difference
P2 PB Kpooled C-A rmse_c_mean: boot=A better t=no clear difference
P1+P2 PB K7 R-D rmse_c_mean: boot=R better t=no clear difference
P1+P2 BB K3 A-B rmse_c_mean: boot=B better t=no clear difference
