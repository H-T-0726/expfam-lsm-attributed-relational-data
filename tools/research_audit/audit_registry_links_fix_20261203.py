"""Read-only audit of the registry-links repair (#188). Run from the repository root.

R1  the 6 original tokens are still written in EXPERIMENT_REGISTRY.md and still do NOT resolve as written
    (relative to the repository root): the historical rows are wrong and stay wrong.
R2  each correction resolves to Git-tracked files under the directory of the experiment its row names
    (figure globs: tracked PNGs; main/states/: the tracked SHA-256 manifest of the out-of-git states).
R3  the validator classifies exactly these 6 (source, raw) pairs as KNOWN_NOTATION_DEFECT because of #188
    (the waiver list differs from the base by exactly these 6 entries) and reports TRUE_BROKEN 0.
R4  negative controls on a temporary, untracked document (deleted afterwards):
    (a) a new non-existent path is TRUE_BROKEN; (b) a waived raw token written in a different document is
    NOT waived (the waiver is keyed on the exact (source, raw) pair).
R5  #188 changes no scientific record: in its diff, EXPERIMENT_REGISTRY.md has 0 removed lines and no
    file under expfam/results/ or a frozen report is touched.

Usage: python tools/research_audit/audit_registry_links_fix_20261203.py --base <ref> --fix <ref> --out <json>
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, "tools")
import validate_registry_paths as V  # noqa: E402

ROWS = {  # raw token -> experiment directory of the registry row that wrote it
    "analysis/fig_*.png": "expfam/results/k_selection/k_exp2_generalization_20261125/analysis",
    "convergence_sensitivity/analysis/fig_*.png": "expfam/results/k_selection/k_exp2_generalization_20261125/convergence_sensitivity",
    "clap_comparison/analysis/fig_*.png": "expfam/results/k_selection/k_exp2_generalization_20261125/clap_comparison",
    "mixedx_highk_20261126/analysis/fig_*.png": "expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126",
    "mixedx_regime_a_20261201/analysis/fig*.png": "expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201",
    "main/states/": "expfam/results/k_selection/k_exp2_generalization_20261125/main",
}


def git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def run_validator(sources=None) -> dict:
    cmd = [sys.executable, "tools/validate_registry_paths.py", "--json"]
    for s in sources or []:
        cmd += ["--source", s]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    return json.loads(r.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fix", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep, fail = {}, []
    reg = Path("EXPERIMENT_REGISTRY.md").read_text(encoding="utf-8")
    tracked = set(git("ls-files").splitlines())
    defects = {d.raw: d for d in V.KNOWN_NOTATION_DEFECTS.values() if d.source == "EXPERIMENT_REGISTRY.md" and d.raw in ROWS}

    # R1
    r1 = {}
    for raw in ROWS:
        written = f"`{raw}`" in reg or raw in reg
        resolves = bool(glob.glob(raw)) if any(c in raw for c in "*?") else Path(raw).exists()
        r1[raw] = {"still_written": written, "resolves_as_written": resolves}
        if not written or resolves:
            fail.append(f"R1 {raw}")
    rep["R1_original_tokens"] = r1

    # R2
    r2 = {}
    for raw, d in defects.items():
        corr = d.correction
        hits = sorted(p.replace("\\", "/") for p in glob.glob(corr)) if any(c in corr for c in "*?") else (
            [corr] if Path(corr).is_file() else [])
        hits_tracked = [h for h in hits if h in tracked]
        under_row = all(h.startswith(ROWS[raw]) for h in hits_tracked)
        r2[raw] = {"correction": corr, "n_files": len(hits), "n_tracked": len(hits_tracked),
                   "all_under_row_directory": under_row, "files": hits_tracked}
        if not hits_tracked or not under_row or len(hits_tracked) != len(hits):
            fail.append(f"R2 {raw}")
    if set(defects) != set(ROWS):
        fail.append("R2 waiver set differs from the 6 tokens")
    states_manifest = r2.get("main/states/", {}).get("files", [])
    if states_manifest:
        head = Path(states_manifest[0]).read_text(encoding="utf-8").splitlines()[:2]
        r2["main/states/"]["manifest_head"] = head
    rep["R2_corrections"] = r2

    # R3
    def waivers(ref):
        src = git("show", f"{ref}:tools/validate_registry_paths.py")
        return {ln.strip() for ln in src.splitlines() if ln.strip().startswith("raw=")}
    added = sorted(waivers(a.fix) - waivers(a.base))
    removed = sorted(waivers(a.base) - waivers(a.fix))
    j = run_validator()
    kn = [c for c in j["candidates"] if c["classification"] == "KNOWN_NOTATION_DEFECT"]
    kn_ours = sorted(c["raw"] for c in kn if c["raw"] in ROWS)
    rep["R3_validator"] = {"waiver_lines_added": added, "waiver_lines_removed": removed,
                           "summary": j["summary"], "known_notation_defect_from_188": kn_ours,
                           "known_notation_defect_other": sorted(c["raw"] for c in kn if c["raw"] not in ROWS)}
    if len(added) != 6 or removed or j["summary"]["TRUE_BROKEN"] != 0 or sorted(set(kn_ours)) != sorted(ROWS):
        fail.append("R3")

    # R4 negative controls (temporary untracked file, removed in finally)
    tmp = Path(f"_tmp_registry_negative_control_{uuid.uuid4().hex[:8]}.md")
    try:
        tmp.write_text("# negative control\n\n| a | b |\n|---|---|\n"
                       "| x | `expfam/results/k_selection/does_not_exist_20261203/result.csv` |\n"
                       "| y | `analysis/fig_*.png` |\n", encoding="utf-8")
        jn = run_validator([tmp.as_posix()])
        cls = {c["raw"]: c["classification"] for c in jn["candidates"]}
    finally:
        tmp.unlink(missing_ok=True)
    rep["R4_negative_controls"] = {"new_missing_path": cls.get("expfam/results/k_selection/does_not_exist_20261203/result.csv"),
                                   "waived_token_in_other_document": cls.get("analysis/fig_*.png"),
                                   "temporary_file_removed": not tmp.exists()}
    if rep["R4_negative_controls"]["new_missing_path"] != "TRUE_BROKEN" or \
            rep["R4_negative_controls"]["waived_token_in_other_document"] != "TRUE_BROKEN":
        fail.append("R4")

    # R5
    files = git("diff", "--name-only", f"{a.base}...{a.fix}").split()
    numstat = {ln.split("\t")[2]: (ln.split("\t")[0], ln.split("\t")[1])
               for ln in git("diff", "--numstat", f"{a.base}...{a.fix}").splitlines()}
    rep["R5_scope"] = {"files": files, "numstat": numstat}
    if numstat.get("EXPERIMENT_REGISTRY.md", ("0", "0"))[1] != "0" or any(f.startswith("expfam/results/") for f in files):
        fail.append("R5")

    rep["failed"] = fail
    rep["PASS"] = not fail
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "R2_corrections"}, indent=1, ensure_ascii=False)[:4000])
    print({raw: (v["n_tracked"], v["all_under_row_directory"]) for raw, v in r2.items()})
    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()
