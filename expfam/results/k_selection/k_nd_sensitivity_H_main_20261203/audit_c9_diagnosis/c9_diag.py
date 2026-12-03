import os, sys, json, random
mode = sys.argv[1]
if mode == "single":
    for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
else:
    import numpy  # load BLAS before runner sets threads (as in audit C9)
sys.path.insert(0, "tools/research_audit")
import run_k_nd_h as H
A = "D:/tento/kennkyu_artifacts/k_nd_h_20261203"
proto = json.load(open("reports/k_nd_sensitivity_H_20261203/protocol_H_FROZEN_r1.1.json", encoding="utf-8"))
recs = {}
for l in open(A + "/main_run/fits.jsonl"):
    r = json.loads(l); recs[r["fit_id"]] = r
rows = {r["fit_id"]: r for r in H.build_manifest(proto, "main")}
pick = random.Random(20261203).sample(sorted(f for f, r in recs.items() if r.get("status") == "OK"), 10)
if len(sys.argv) > 2: pick = pick[: int(sys.argv[2])]
tmp = A + "/c9_diag_" + mode; os.makedirs(tmp, exist_ok=True)
out = []
for f in pick:
    x = H.real_job(dict(rows[f], _state_dir=tmp)); r = recs[f]
    out.append({"fit_id": f, "CQ": x["C_Q"] == r["C_Q"], "digest": x["digest"] == r["digest"], "npz": x["state_sha256"] == r["state_sha256"],
                "dC_Lap_v2": None if x.get("v2_C_Lap") is None else x["v2_C_Lap"] - r["v2_C_Lap"], "rel": abs(x["v2_C_Lap"] - r["v2_C_Lap"])/abs(r["v2_C_Lap"]), "dZl": x["Z_last_C_Lap"]-r["Z_last_C_Lap"], "dZm": x["Z_mean_C_Lap"]-r["Z_mean_C_Lap"],
                "keys_v2": [k for k in x if "v2" in k.lower() and "C_Lap" in k][:4]})
print(json.dumps(out, indent=0))
print("ALL", all(o["CQ"] and o["digest"] and o["npz"] for o in out))
