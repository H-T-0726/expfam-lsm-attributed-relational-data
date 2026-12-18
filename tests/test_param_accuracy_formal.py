"""Unit tests of the metric functions of param_accuracy_formal (synthetic arrays; no fit, no data files)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "research_audit"))
import param_accuracy_formal as pa  # noqa: E402


class _Z(dict):
    @property
    def files(self):
        return list(self)


def _case(seed=0, n=40, k=3, d=6, L=4):
    g = np.random.default_rng(seed)
    Zt = g.standard_normal((n, k))
    Ft = g.standard_normal((d, k)) * 0.5
    mu = g.standard_normal(d) * 0.3
    data = {"Z": Zt, "F": Ft, "mu": mu, "X": np.zeros((n, d)), "Y": np.zeros((n, n))}
    ctx = {"cols": list(range(d)), "fit_f": ["poisson"] * d, "true_f": ["poisson"] * d, "fit_y": "bernoulli",
           "true_y": "bernoulli", "w": 1.0, "w0": -1.0, "sigma_y": None, "gauss_sd": 1.0, "test": None,
           "fix_x": False, "estimate_mu": True}
    return g, Zt, Ft, mu, data, ctx, L


def test_exact_recovery_is_zero_and_rotation_invariant():
    g, Zt, Ft, mu, data, ctx, L = _case()
    Q, _ = np.linalg.qr(g.standard_normal((3, 3)))
    Zr = Zt @ Q                      # rotated estimate, F rotated consistently: F z = (F Q) (Q^T z)
    z = _Z(Z_samples=np.repeat(Zr[:, :, None], L, axis=2), Z_est=Zr, F=Ft @ Q, mu=mu, sigma=np.eye(6),
           w0=np.array(-1.0), w=np.array(1.0))
    m = pa.metrics(z, data, ctx)
    for key in ("z_rmse_c_mean", "z_gram_relF", "f_rmse", "fft_relF", "mu_rmse", "mu_c_rmse", "ymean_rmse_mc",
                "xmean_rmse_mc_poisson", "w_err", "w0_err"):
        assert abs(m[key]) < 1e-10, (key, m[key])


def test_mismatched_family_skips_f_and_mu():
    g, Zt, Ft, mu, data, ctx, L = _case(1)
    ctx = dict(ctx, fit_f=["gaussian"] * 6, fit_y="gaussian")
    z = _Z(Z_samples=np.repeat(Zt[:, :, None], L, axis=2), Z_est=Zt, F=Ft, mu=mu, sigma=np.eye(6),
           w0=np.array(0.0), w=np.array(0.2))
    m = pa.metrics(z, data, ctx)
    assert m["x_matched_columns"] == 0 and "f_rmse" not in m and "mu_rmse" not in m and "w_err" not in m
    assert np.isfinite(m["xmean_rmse_mc_poisson"]) and np.isfinite(m["ymean_rmse_mc"])
