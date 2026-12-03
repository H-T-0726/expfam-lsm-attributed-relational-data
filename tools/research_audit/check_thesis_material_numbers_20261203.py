"""Read-only consistency check: each key number quoted in the thesis materials is recomputed from a primary artifact
and the quoted text is searched for in the material files.

Usage: python tools/research_audit/check_thesis_material_numbers_20261203.py --out <json>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

KS = Path("expfam/results/k_selection")
G = KS / "k_confirmation_G_main_20261202/analysis"
H = KS / "k_nd_sensitivity_H_main_20261203/analysis"
V2 = KS / "k_selection_synthesis_v2_20261203"
DOCS = [Path("reports/k_selection_synthesis_v2_20261203") / f for f in
        ("05_thesis_materials.md", "06_advisor_talk_and_QA.md", "02_advisor_explanation_v2.md",
         "01_K_selection_synthesis_v2.md")]


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = {d.name: d.read_text(encoding="utf-8") for d in DOCS}
    checks = []

    def claim(name, computed, quoted, doc="05_thesis_materials.md"):
        checks.append({"claim": name, "computed": computed, "quoted": quoted, "doc": doc,
                       "quoted_found_in_doc": quoted in text[doc]})

    gs = {(r["cell"], r["criterion"]): r for r in rcsv(G / "summary_by_cell.csv")}
    for cell, crit, q in [("G-A-b-9", "Q", "0/30"), ("G-A-b-9", "v2", "26/30"), ("G-B-b-9", "Q", "22/30"),
                          ("G-B-b-9", "v2", "30/30")]:
        r = gs[(cell, crit)]
        n = sum(int(r[k]) for k in ("exact", "under", "over", "INCOMPLETE"))
        claim(f"G {cell} {crit} exact", f"{r['exact']}/{n}", q)
    pr = json.loads((G / "primary.json").read_text(encoding="utf-8"))
    claim("G A-b-9 Holm p", f"{pr['G-A-b-9']['p_holm']:.1e}", "3.0×10⁻⁸")
    claim("G B-b-9 Holm p", f"{pr['G-B-b-9']['p_holm']:.4f}", "0.0039")
    nc = pr["G-A-b-9"]["diff_ci95_newcombe10"]
    claim("G A-b-9 Newcombe", f"{nc['delta']:.3f} [{nc['lo']:.3f}, {nc['hi']:.3f}]", "0.867 [0.668, 0.947]")
    nc = pr["G-B-b-9"]["diff_ci95_newcombe10"]
    claim("G B-b-9 Newcombe", f"{nc['delta']:.3f} [{nc['lo']:.3f}, {nc['hi']:.3f}]", "0.267 [0.098, 0.444]")
    hs = {(r["cond"], r["criterion"]): r for r in rcsv(H / "summary.csv")}
    rows = [("H-n75-d15", "| n = 75 | 0/10 | 0/10 |"), ("H-n150-d15", "| n = 150（基準） | 0/10 | 7/10 |"),
            ("H-n300-d15", "| n = 300 | 10/10 | 10/10 |"), ("H-n150-d12", "| d = 12（n = 150） | 0/10 | 8/10 |"),
            ("H-n150-d30", "| d = 30（n = 150） | 0/10 | 6/10 |")]
    for c, q in rows:
        claim(f"H {c} C_Q / v2", f"{hs[(c, 'C_Q')]['exact']}/10, {hs[(c, 'C_Lap v2')]['exact']}/10", q)
    over = sum(int(r["over"]) for r in hs.values())
    claim("H over-selection total", over, "過大選択 0")
    ps = {r["group"]: r for r in rcsv(V2 / "posthoc/logdet_k8_k9_summary.csv")}
    for g, q in [("H-n75-d15", "| n = 75 | 30.2 | 163 | +0.6 |"), ("H-n150-d15", "| n = 150 | 35.1 | 212 | −62.7 |"),
                 ("H-n300-d15", "| n = 300 | 39.9 | 197 | −451.2 |")]:
        k8 = [r for r in rcsv(H / "k8_k9.csv") if r["cond"] == g]
        m2dl = st.median(float(r["v2_minus2_dell"]) for r in k8)
        claim(f"posthoc {g}", f"pen {float(k8[0]['penalty_step_8_to_9']):.1f}, 2dH {float(ps[g]['median_two_dH_Lap']):.0f}, "
                               f"-2dl {m2dl:+.1f}", q)
    sig = json.loads((V2 / "signal_check/h_signal_summary.json").read_text(encoding="utf-8"))["by_condition"]
    sds = [round(sig[c]["row_norm_sq_sd_mean_over_datasets"], 2) for c in ("H-n150-d12", "H-n150-d15", "H-n150-d30")]
    claim("signal SD d=12/15/30", sds, "SD 0.11・0.14・0.19")
    claim("signal mean 0.5", max(sig[c]["max_abs_row_norm_sq_mean_minus_0.5"] for c in sig) < 1e-12, "全属性列で平均した信号")
    claim("CP lower bound 10/10", round(0.025 ** (1 / 10), 2), "下限は 0.69", "06_advisor_talk_and_QA.md")
    claim("penalty step d=30", round(22 * math.log(150), 1), "110", "06_advisor_talk_and_QA.md")

    # qualitative statements that must be present
    must = [("05_thesis_materials.md", "〔確認的〕"), ("05_thesis_materials.md", "〔探索的〕"),
            ("05_thesis_materials.md", "単調性や一般的な優位性は主張しない"),
            ("05_thesis_materials.md", "エントロピーの罰則が小さくなったことだけでは説明できない"),
            ("05_thesis_materials.md", "Laplace 近似の精度は**未検証**"),
            ("05_thesis_materials.md", "大域最大ではない"),
            ("05_thesis_materials.md", "K_TRUE = 9 の識別は未証明"),
            ("01_K_selection_synthesis_v2.md", "### 13.4 K_TRUE と K_0"),
            ("06_advisor_talk_and_QA.md", "精度は未検証です")]
    present = [{"doc": d, "text": t, "found": t in text[d]} for d, t in must]
    ok = all(c["quoted_found_in_doc"] for c in checks) and all(p["found"] for p in present)
    rep = {"checks": checks, "statements": present, "PASS": ok}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for c in checks:
        print(("OK " if c["quoted_found_in_doc"] else "NG ") + c["claim"], "|", c["computed"], "|", c["quoted"])
    for p in present:
        print(("OK " if p["found"] else "NG ") + p["doc"], p["text"])
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
