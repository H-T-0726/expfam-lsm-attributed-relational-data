"""Post-hoc diagnostic: why the Y-only arm (MUX-EXT YD, Y3) recorded M-step Q decreases.

Reads the saved final states (no MCEM, no new fit).  Re-implements, in plain numpy, the masked-model
w0 / w M-step exactly as written in `model_dual_expfam_masked.py` (Adam, alpha=0.01, 50 steps, state reset every
M-step) and compares the Y part of Q before / after one M-step started from
  (a) the saved final (w0, w)                       -- the situation of the recorded decreases
  (b) the exact Q_Y maximiser in (w0, w) given Z     -- Gaussian Y only (least squares)
Q_Y is evaluated on the training upper pairs with the masked model's normalisation (Gaussian: -(y-eta)^2/(2 s^2)
- log s ; Poisson: y eta - exp(eta)); constants drop out of differences.
usage: python diag_y_only_q_decrease.py MUX_EXT_RESULTS_ROOT OUT_DIR
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import fair_x_design as fd  # noqa: E402
import mu_x_ext_design as xd  # noqa: E402


def qy(fy, Y, M, Zs, w0, w, s):
    tot = 0.0
    for l in range(Zs.shape[2]):
        eta = w0 + w * (Zs[:, :, l] @ Zs[:, :, l].T)
        if fy == "gaussian":
            tot += np.sum((-(Y - eta) ** 2 / (2 * s * s))[M])
        else:
            tot += np.sum((Y * eta - np.exp(eta))[M])
    return tot / Zs.shape[2]


def adam(fy, Y, Mf, Zs, w0, w, phi, which, max_iter=50, alpha=0.01, b1=0.9, b2=0.999, eps=1e-8, tol=1e-8):
    """Same arithmetic as MaskedDualExpFamLSM.calc_w0 / calc_w."""
    x, m, v, path = (w0 if which == "w0" else w), 0.0, 0.0, []
    for t in range(1, max_iter + 1):
        prev, g = x, 0.0
        for l in range(Zs.shape[2]):
            ZZ = Zs[:, :, l] @ Zs[:, :, l].T
            eta = (x + w * ZZ) if which == "w0" else (w0 + x * ZZ)
            mu = eta if fy == "gaussian" else np.exp(eta)
            diff = (Y - mu) * Mf
            g += np.sum(diff) if which == "w0" else np.sum(diff * ZZ)
        g = -g / (2.0 * Zs.shape[2] * phi)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - alpha * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        path.append(x)
        if abs(x - prev) < tol:
            break
    return x, path


def ls_opt(Y, M, Zs):
    """argmax over (w0, w) of the Gaussian Q_Y for fixed Z samples (pooled least squares)."""
    a, b = [], []
    for l in range(Zs.shape[2]):
        ZZ = Zs[:, :, l] @ Zs[:, :, l].T
        a.append(ZZ[M])
        b.append(Y[M])
    a, b = np.concatenate(a), np.concatenate(b)
    A = np.column_stack([np.ones_like(a), a])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def main(res: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader(open(res / "yd" / "run" / "per_fit.csv", newline="")))
    rec = []
    cache = {}
    for r in rows:
        if r["status"] != "OK":
            continue
        fy, kt, rep = r["family_y"], int(r["k_true"]), int(r["rep"])
        key = (fy, kt, rep)
        if key not in cache:
            cache.clear()
            cache[key] = xd.yd_generate(fy, kt, rep)
        Y = cache[key]["Y"]
        test = fd.test_mask(int(r["data_seed"]))
        train = ~test & ~np.eye(Y.shape[0], dtype=bool)
        M = np.triu(train, 1)
        Mf = train.astype(float)
        s = np.load(res / "yd" / "run" / "states" / r["state_file"])
        Zs, w0, w = s["Z_samples"], float(s["w0"]), float(s["w"])
        sy = float(s["sigma_y"]) if fy == "gaussian" else 1.0
        phi = sy * sy if fy == "gaussian" else 1.0
        q0 = qy(fy, Y, M, Zs, w0, w, sy)
        w0n, p0 = adam(fy, Y, Mf, Zs, w0, w, phi, "w0")
        wn, p1 = adam(fy, Y, Mf, Zs, w0n, w, phi, "w")
        q1 = qy(fy, Y, M, Zs, w0n, wn, sy)
        x = dict(fit_id=r["fit_id"], arm=r["arm"], family_y=fy, k_true=kt, recorded_decreases=r["mstep_q_decreases"],
                 dQy_from_final=q1 - q0, w0_step=w0n - w0, w_step=wn - w, adam_steps_w0=len(p0), adam_steps_w=len(p1))
        if fy == "gaussian":
            o0, o1 = ls_opt(Y, M, Zs)
            qo = qy(fy, Y, M, Zs, o0, o1, sy)
            a0, _ = adam(fy, Y, Mf, Zs, o0, o1, phi, "w0")
            a1, _ = adam(fy, Y, Mf, Zs, a0, o1, phi, "w")
            qa = qy(fy, Y, M, Zs, a0, a1, sy)
            n_pairs = int(M.sum())
            x.update(dQy_from_optimum=qa - qo, w0_moved_from_opt=a0 - o0, w_moved_from_opt=a1 - o1,
                     final_w0_minus_opt=w0 - o0, final_w_minus_opt=w - o1,
                     curvature_w0=n_pairs / phi, predicted_dQ_w0=-0.5 * (n_pairs / phi) * (a0 - o0) ** 2)
        rec.append(x)
    keys = list(dict.fromkeys(k for x in rec for k in x))
    with open(out / "y_mstep_replay.csv", "x", newline="") as f:
        w_ = csv.DictWriter(f, keys, lineterminator="\n")
        w_.writeheader()
        w_.writerows(rec)
    summ = {}
    for arm in ("Y1", "Y2", "Y3"):
        for fy in ("gaussian", "poisson"):
            g = [x for x in rec if x["arm"] == arm and x["family_y"] == fy]
            d = np.array([x["dQy_from_final"] for x in g])
            e = {"n": len(g), "replay_dQy_negative": int((d < 0).sum()), "replay_dQy_min": float(d.min()),
                 "recorded_decreases_total": sum(int(x["recorded_decreases"] or 0) for x in g),
                 "max_abs_w0_step": float(max(abs(x["w0_step"]) for x in g))}
            if fy == "gaussian":
                o = np.array([x["dQy_from_optimum"] for x in g])
                e.update(from_optimum_dQy_median=float(np.median(o)), from_optimum_dQy_min=float(o.min()),
                         from_optimum_max_abs_w0_move=float(max(abs(x["w0_moved_from_opt"]) for x in g)),
                         final_w0_minus_opt_max_abs=float(max(abs(x["final_w0_minus_opt"]) for x in g)))
            summ[f"{arm} {fy}"] = e
    with open(out / "summary.json", "x") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
