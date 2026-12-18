"""Read-only A/B/C comparison for #212. Run from repo root. No estimation."""
import csv
import json
from collections import defaultdict
from statistics import mean

import run_formal_y_misspec as ym


def require(ok, label):
    if not ok:
        raise ValueError(label)


def index(path):
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    result = {r["fit_id"]: r for r in rows}
    require(len(rows) == len(result), f"duplicate fit_id in {path}")
    return result


def main():
    protocol = json.loads((ym.PDIR / "protocol.json").read_text(encoding="utf-8"))
    errors = ym.verify_frozen(protocol)
    require(not errors, errors)
    sources = {}
    for sub, info in ym.CORRECT.items():
        path = ym.ROOT / info["per_fit"]
        require(ym.sha_lf(path) == protocol["reused_primary"][sub], sub)
        sources[sub] = index(path)
    c_rows = index(ym.RUN / "per_fit.csv")
    require(set(c_rows) == set(ym.Y.pair_map()), "C manifest mismatch")
    groups = defaultdict(dict)
    for j in ym.Y.manifest():
        sub, fid = j["sub"], j["fit_id"]
        c = c_rows[fid]
        aid = j["correct_fit_id"]
        require(c["correct_fit_id"] == aid and c["sub"] == sub, fid)
        bid = aid.replace("-P-COR-", "-P-FG-").replace("-F1-", "-FG-")
        a, b = sources[sub][aid], sources[sub][bid]
        data = ym.Y.data_for(j)
        for key in ("X", "Y"):
            require(ym.kd.array_hash(data[key]) == c[key.lower() + "_hash"], fid)
        for row, family in zip((a, b, c), ("poisson", "gaussian", "poisson")):
            require(row["status"] == "OK" and row["fit_family_x"] == family, fid)
            require(row["estimate_mu"] == "True" and row["fix_x"] == "False", fid)
            for key in ("k_true", "k", "rep", "t", "num_iter", "data_seed", "init_seed", "mc_seed"):
                require(row[key] == str(j[key]), (fid, key))
            for key in ("x_hash", "y_hash"):
                require(row[key] == c[key], (fid, key))
            if sub == "YM-P":
                count = int(ym.np.triu(ym.fd.test_mask(j["data_seed"]), 1).sum())
                require(row["masked"] == "True" and int(row["n_test_pairs"]) == count, fid)
                require(row["family_y"] == ("gaussian" if row is c else "poisson"), fid)
        require(c["family_y"] == "gaussian" and c["true_family_y"] == j["true_family_y"], fid)
        key = (sub, j["k_true"], j["rep"])
        require(j["t"] not in groups[key], fid)
        values = [float(r["rmse_c_mean"]) for r in (a, b, c)]
        require(ym.np.isfinite(values).all(), fid)
        groups[key][j["t"]] = values
    require(len(groups) == 40, "expected 40 datasets")
    print("series K datasets A B C B-A C-A")
    for sub in sorted(sources):
        for k in (3, 7):
            datasets = []
            for rep in range(10):
                pair = groups[sub, k, rep]
                require(set(pair) == {0, 1}, (sub, k, rep))
                datasets.append(list(map(mean, zip(pair[0], pair[1]))))
            a, b, c = map(mean, zip(*datasets))
            print(sub, k, len(datasets), *(f"{x:.6f}" for x in (a, b, c, b-a, c-a)))


if __name__ == "__main__":
    main()
