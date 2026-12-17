"""Fit-free re-aggregation of existing CSVs for the P0-1 power review.

G(K*) = Cbar_Q(K*-1) - Cbar_Q(K*), Cbar_Q = mean over the 2 inits (positive favours K*).
Exp B (1ef9096): Z, F, Y shared across G01 / GM / P -> paired differences are the
closest existing analogue of the planned M-BGP vs G-INFO contrast.
Exp C (9d12dc4): adjacent_gaps.csv for the mixed G5/B5/P5 design.
Run from the repository root after `git fetch origin`. No fit, no data generation.
"""
import csv, io, statistics as st, subprocess, sys, math

def git_csv(spec):
    """Read a CSV from a fixed commit (git show <sha>:<path>); writes nothing."""
    out = subprocess.run(["git", "show", spec], capture_output=True, check=True).stdout
    return list(csv.DictReader(io.StringIO(out.decode("utf-8"))))

EXPB = "1ef9096:expfam/results/k_selection/two_gaps_20261127/expB/run/per_fit.csv"
ADJ = "9d12dc4:expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126/analysis/adjacent_gaps.csv"
from collections import defaultdict

rows = [r for r in git_csv(EXPB)
        if r["phase"] == "main" and r["status"] == "OK" and not r.get("repro_of")]
cq = defaultdict(list)
for r in rows:
    cq[(r["cond"], r["replicate_id"], int(r["k"]))].append(float(r["C_Q"]))
cbar = {k: st.mean(v) for k, v in cq.items() if len(v) == 2}
conds = sorted({k[0] for k in cbar}); reps = sorted({k[1] for k in cbar})
KS = 9
def G(c, r, ks=KS):
    return cbar[(c, r, ks - 1)] - cbar[(c, r, ks)]
def gmin(c, r, ks=KS):  # global margin: min_{K != ks} Cbar(K) - Cbar(ks)
    return min(cbar[(c, r, k)] for k in range(1, 11) if k != ks) - cbar[(c, r, ks)]
print("conds", conds, "n_rep", len(reps))
for c in conds:
    g = [G(c, r) for r in reps]
    print(f"G({c}) mean {st.mean(g):8.1f} sd {st.stdev(g):7.1f} min {min(g):8.1f} max {max(g):8.1f}  "
          f"global_margin>0: {sum(gmin(c, r) > 0 for r in reps)}/{len(reps)}  G>0: {sum(x > 0 for x in g)}")
t975, t80 = 2.262, 0.883  # df = 9
for a, b in [("GM", "P"), ("G01", "GM"), ("G01", "P")]:
    d = [G(a, r) - G(b, r) for r in reps]
    m, s = st.mean(d), st.stdev(d)
    half = t975 * s / math.sqrt(len(d))
    mde = (t975 + t80) * s / math.sqrt(len(d))
    print(f"paired G({a})-G({b}): mean {m:8.1f} sd {s:7.1f} 95%CI half-width {half:6.1f} MDE(80%,two-sided) {mde:6.1f}")
# TOST power approx for margin delta with true diff 0: need delta > (t_{0.95,9}+t_{0.9?})... report n needed
t95 = 1.833
for a, b in [("GM", "P")]:
    d = [G(a, r) - G(b, r) for r in reps]; s = st.stdev(d)
    for delta in (50, 100, 150, 235):
        # 80% power for TOST (true diff 0): delta >= (t95 + t_{0.9,df}) * s/sqrt(n); t_{0.9,9}=1.383
        need = ((t95 + 1.383) * s / delta) ** 2
        print(f"  TOST delta={delta}: approx n for 80% power (true diff 0) = {need:5.1f}")
print("--- Exp C adjacent gaps (mixed G5/B5/P5, C_Q) ---")
g = defaultdict(list)
for r in git_csv(ADJ):
    if r["criterion"] == "Q":
        g[int(r["k_true"])].append(float(r["gap_minus1"]))
for k, v in sorted(g.items()):
    print(f"K_TRUE={k}: G mean {st.mean(v):7.1f} sd {st.stdev(v):6.1f} min {min(v):7.1f} max {max(v):7.1f} G>0 {sum(x > 0 for x in v)}/{len(v)}")
