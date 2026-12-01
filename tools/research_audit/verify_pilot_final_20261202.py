"""Final check of the Laplace v2 technical pilot from its primary CSV (read-only), and the
resource projection for the main run. Writes laplace_v2_pilot_20261202/pilot_final_check.json."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
D = ROOT / "expfam/results/k_selection/laplace_v2_pilot_20261202"
DRY = ROOT / "expfam/results/k_selection/laplace_v2_design_20261202/pilot_dryrun/pilot_manifest.csv"
ABORT = ROOT / "expfam/results/k_selection/laplace_v2_pilot_20261202_aborted_attempt1"


def main():
    R = list(csv.DictReader(open(D / "pilot_results.csv", encoding="utf-8")))
    starts = [(r, s) for r in R for s in ("Z_last", "Z_mean")]
    man = [r["source"] + "|" + r["fit_id"] for r in csv.DictReader(open(D / "pilot_manifest.csv", encoding="utf-8"))]
    dry = [r["source"] + "|" + r["fit_id"] for r in csv.DictReader(open(DRY, encoding="utf-8"))]
    summ = json.loads((D / "pilot_summary.json").read_text(encoding="utf-8"))
    v1s = [float(r["v1_seconds"]) for r in R]
    v2s = [float(r["v2_seconds"]) for r in R]
    out = {
        "n_states": len(R), "n_starts": len(starts),
        "n_ok_starts": sum(r[s + "_status"] == "OK" for r, s in starts),
        "certificate_max_both_starts": max(float(r[s + "_certificate_abs_dC"]) for r, s in starts),
        "certificate_max_Z_last_only": max(float(r["Z_last_certificate_abs_dC"]) for r in R),
        "different_mode_vs_v1": sorted(r["fit_id"] for r in R
                                       if r["v1_status_repro"] == "OK" and r["same_mode_as_v1"] != "True"),
        "v1_fail_recovered": sorted((r["fit_id"], r["v1_status_repro"], r["v2_status"]) for r in R
                                    if r["v1_status_repro"] != "OK"),
        "manifest_equals_dry_run": man == dry,
        "results_set_equals_manifest": sorted(r["source"] + "|" + r["fit_id"] for r in R) == sorted(man),
        "manifest_sha256": hashlib.sha256((D / "pilot_manifest.csv").read_bytes()).hexdigest(),
        "gates": summ["gates"], "git_head_at_run": summ["environment"]["git_head"],
        "settings_at_run": summ["environment"]["v2_defaults"],
        "aborted_attempt1_kept": (ABORT / "README.md").is_file(),
        "resource_projection_main": {
            "pilot_mean_v1_s": sum(v1s) / len(v1s), "pilot_mean_v2_s_two_starts": sum(v2s) / len(v2s),
            "unique_states_main": 7200,
            "projected_cpu_h": (sum(v1s) + sum(v2s)) / len(R) * 7200 / 3600,
            "projected_wall_h_6_workers": (sum(v1s) + sum(v2s)) / len(R) * 7200 / 3600 / 6,
            "max_state_seconds_v1_plus_v2": max(a + b for a, b in zip(v1s, v2s)),
            "peak_traced_MB_per_worker": summ["max_peak_MB"],
            "note": "pilot sample is K-stratified, so the per-state mean approximates the main mix"}}
    (D / "pilot_final_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
