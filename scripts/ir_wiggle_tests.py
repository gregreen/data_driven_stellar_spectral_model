"""Why does the model spectrum ring in the infrared gaps between the bands?

Two tests on a trained run (see the discussion in the project notes):

``--test 1``  *Does the likelihood need the undulations?*  Replace the network's
    output above ``--lam0`` by a smoothed copy (a Gaussian in ln lambda of width
    ``sigma``) and re-evaluate every star's deviance at its fixed latents.  The
    smoothing is exact for the network: the output layer is linear in lambda, so
    ``out' = out S^T`` is the same as using ``W' = W S^T, b' = b S^T``.  Smoothing
    also moves the in-band fluxes, so a rise in the photometric deviance is an
    *upper* bound on what the undulations are worth.

``--test 2``  *Penalty too weak, or network / optimizer unable to get there?*  For a
    few stars, drop the network: optimize ``ln F`` on the 512-point grid directly
    under the star's actual likelihood and the training penalties (L-BFGS, double
    precision), from two starting points -- the network's own spectrum, and a
    heavily smoothed copy of it.  Compare the objective and the IR roughness:

    * both starts end smooth, objectives equal  -> the wiggle was never required,
      the network/optimizer just did not remove it;
    * the smooth start has a *lower* objective  -> the network is stuck above the
      penalized optimum (conditioning / representation);
    * both ring, objectives equal               -> the penalty is too weak to care;
    * the network start stays high only because the data demand it -> the data
      force the structure.

    python scripts/ir_wiggle_tests.py --run models/xp318k_v9_s2 \\
        --observations data/observations_xp318k.h5 --test both
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from ssm.config import ModelConfig, WavelengthGrid
from ssm.dataset import load_observations
from ssm.filters import load_band_set
from ssm.train import DUST_KEYS, OBS_KEYS, XP_KEYS, load_global

log = logging.getLogger("ir_wiggle_tests")

IR_LAM_UM = 1.5          # roughness is measured above this wavelength


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def smoothing_matrix(lam, lam0_um: float, sigma: float) -> np.ndarray:
    """``S`` with ``(S y)_i`` a Gaussian average of ``y`` in ln(lambda) for
    ``lambda_i >= lam0`` and ``y_i`` itself below it (blended over one sigma)."""
    x = np.log(lam)
    kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sigma) ** 2)
    kernel /= kernel.sum(axis=1, keepdims=True)
    # a smooth switch, so the join at lam0 is not itself a kink
    w = 1.0 / (1.0 + np.exp(-(x - np.log(lam0_um * 1.0e4)) / min(sigma, 0.1)))
    return (1.0 - w)[:, None] * np.eye(len(lam)) + w[:, None] * kernel


def ir_roughness(y, lam) -> tuple:
    """(rms, peak-to-peak) of ``y`` above 1.5 um after removing a straight line in ln lambda."""
    sel = lam >= IR_LAM_UM * 1.0e4
    x = np.log(lam[sel])
    out = []
    for row in np.atleast_2d(y):
        resid = row[sel] - np.polyval(np.polyfit(x, row[sel], 1), x)
        out.append((resid.std(), np.ptp(resid)))
    return tuple(np.mean(out, axis=0))


def host_arrays(obs):
    return {k: np.asarray(obs[k]) for k in (*OBS_KEYS, *XP_KEYS, *DUST_KEYS) if k in obs}


def per_band_deviance(spectrum, obs, bandset):
    """Per-band -2 ln L of the photometry (masked bands zero), shape ``(n_band,)``."""
    import jax.numpy as jnp

    from ssm.calibration import (
        effective_sigma, student_t_deviance, student_t_norm,
    )
    from ssm.observables.photometry import predicted_values

    calib = spectrum.gp.calib
    pred = predicted_values(spectrum, bandset)
    sigma = effective_sigma(obs["error"], calib)
    r = (obs["value"] - pred) / sigma
    d = jnp.ones_like(r)
    dev = student_t_deviance(r**2, d, calib.nu) + 2.0 * jnp.log(sigma) + student_t_norm(calib.nu, d)
    return jnp.where(obs["mask"], dev, 0.0)


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test1(gp, cfg, bandset, obs, latent, *, n_stars, sigmas, lam0, seed):
    import jax
    import jax.numpy as jnp

    from ssm.latent import evaluate_spectrum

    host = host_arrays(obs)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(latent), n_stars, replace=False))
    batch = {k: jnp.asarray(v[idx]) for k, v in host.items()}
    u = jnp.asarray(latent[idx])
    lam = np.asarray(bandset.lam)
    pivot = np.asarray(bandset.pivot) / 1.0e4
    names = list(bandset.names)
    ir_bands = [j for j in range(len(names)) if pivot[j] >= lam0]
    present = np.asarray(batch["mask"])

    def evaluate(gp_v):
        def one(uu, ob):
            sp = evaluate_spectrum(gp_v, uu, cfg, bandset.lam)
            return per_band_deviance(sp, ob, bandset), sp.ln_f

        dev, ln_f = jax.vmap(one)(u, batch)
        return np.asarray(dev), np.asarray(ln_f)

    base_dev, base_lnf = evaluate(gp)
    n_with = present.sum(axis=0).clip(1)
    base = base_dev.sum(axis=0) / n_with
    from ssm.model import intrinsic_ln_f

    def intrinsic(gp_v):
        return np.asarray(intrinsic_ln_f(gp_v, u[:, :4], cfg, jnp.asarray(bandset.lam)), dtype=float)

    rough0 = ir_roughness(intrinsic(gp), lam)
    print(f"\nTEST 1: smoothing the network output above {lam0} um   ({n_stars} stars, latents fixed)")
    print(f"  baseline: photometry deviance per star {base_dev.sum() / n_stars:.2f}; "
          f"IR undulations (detrended rms / peak-to-peak in ln F): {rough0[0]:.2f} / {rough0[1]:.2f}")
    print("  %-10s %10s %10s %10s | rms   ptp  | per-IR-band change in mean deviance" % ("sigma", "d(phot)", "d(IR bands)", "d(optical)"))
    for sigma in sigmas:
        S = smoothing_matrix(lam, lam0, sigma)
        w, b = np.asarray(gp.net["out"]["w"]), np.asarray(gp.net["out"]["b"])
        gp_s = replace(gp, net={**gp.net, "out": {**gp.net["out"], "w": jnp.asarray(w @ S.T), "b": jnp.asarray(b @ S.T)}})
        dev, _ = evaluate(gp_s)
        delta = dev.sum(axis=0) / n_with - base
        ir = delta[ir_bands].sum()
        opt = delta.sum() - ir
        rough = ir_roughness(intrinsic(gp_s), lam)
        detail = "  ".join(f"{names[j].split('_')[-1]}{delta[j]:+.1f}" for j in ir_bands if present[:, j].sum() > 20)
        print(f"  {sigma:<10.2f} {delta.sum():+10.2f} {ir:+10.2f} {opt:+10.2f} | {rough[0]:.2f} {rough[1]:.2f} | {detail}")
    print("  (deviance = -2 ln L, mean per star over the stars that have each band)")


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test2(gp, cfg, bandset, obs, latent, indices, *, run_dir, maxiter, smooth_sigma):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from ssm.extinction import extinction_ratio
    from ssm.latent import evaluate_spectrum
    from ssm.observables import gaia_xp, photometry
    from ssm.observables.base import Spectrum

    lam_np = np.asarray(bandset.lam)
    dln = np.diff(np.log(lam_np))
    extent = dln.sum()
    host = host_arrays(obs)
    projections = {k: gaia_xp.load_projection(k, config=cfg) for k in ("bp", "rp")}
    S_smooth = smoothing_matrix(lam_np, 1.0, smooth_sigma)
    results = []

    with jax.enable_x64(True):
        f64 = lambda t: jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float64) if np.issubdtype(np.asarray(a).dtype, np.floating) else jnp.asarray(a), t)
        gp64 = f64(gp)
        lam = jnp.asarray(lam_np, dtype=jnp.float64)
        dln_j = jnp.asarray(dln)
        bandset64 = bandset

        for star in indices:
            ob = f64({k: v[star] for k, v in host.items()})
            u = jnp.asarray(latent[star], dtype=jnp.float64)
            ratio = extinction_ratio(gp64.ln_r0, gp64.dln_r, u[6][None], lam)[0]
            shift = -2.0 * u[4] - jnp.exp(u[5]) * ratio

            def deviance(x):
                sp = Spectrum(ln_f=x + shift, lam=lam, latent=u, gp=gp64)
                return (
                    gaia_xp.block(sp, ob, projections["bp"]).deviance
                    + gaia_xp.block(sp, ob, projections["rp"]).deviance
                    + photometry.block(sp, ob, bandset64).deviance
                )

            def penalty(x):
                slope = jnp.diff(x) / dln_j
                curv = (x[2:] - 2 * x[1:-1] + x[:-2]) / dln_j[1:] ** 2
                p1 = jnp.sum(slope**2 * dln_j) / extent
                p2 = jnp.sum(curv**2 * dln_j[1:]) / extent
                return cfg.smooth_lambda_1 * p1 + cfg.smooth_lambda_2 * p2

            def objective(x):
                return 0.5 * deviance(x) + penalty(x)

            value_and_grad = jax.jit(jax.value_and_grad(objective))
            dev_fn, pen_fn = jax.jit(deviance), jax.jit(penalty)

            def optimize(x0):
                fun = lambda x: tuple(np.asarray(v, dtype=np.float64) for v in value_and_grad(jnp.asarray(x)))
                res = minimize(fun, np.asarray(x0, dtype=np.float64), jac=True, method="L-BFGS-B",
                               options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-13, gtol=1e-9, maxcor=30))
                return res.x, res.nit

            from ssm.model import intrinsic_ln_f

            x_net = np.asarray(intrinsic_ln_f(gp64, u[None, :4], cfg, lam)[0], dtype=np.float64)
            x_smooth0 = S_smooth @ x_net
            x_a, it_a = optimize(x_net)
            x_b, it_b = optimize(x_smooth0)
            row = {"star": int(star)}
            for name, x in (("network", x_net), ("oracle from network", x_a), ("oracle from smooth", x_b)):
                xj = jnp.asarray(x)
                row[name] = dict(x=x, J=float(objective(xj)), dev=float(dev_fn(xj)), pen=float(pen_fn(xj)),
                                 rough=ir_roughness(x[None], lam_np))
            row["iters"] = (it_a, it_b)
            results.append(row)
            print(f"  star {int(obs['source_id'][star])}: objective  network {row['network']['J']:.2f} | "
                  f"oracle<-network {row['oracle from network']['J']:.2f} ({it_a} it) | "
                  f"oracle<-smooth {row['oracle from smooth']['J']:.2f} ({it_b} it)", flush=True)

    print("\nTEST 2: free-form ln F per star under the real likelihood and the training penalties")
    print("  %-12s | %-22s | %-22s | %-22s" % ("", "network", "oracle from network", "oracle from smooth"))
    print("  %-12s | %-22s | %-22s | %-22s" % ("star", "J   dev   pen  rms ptp", "J   dev   pen  rms ptp", "J   dev   pen  rms ptp"))
    for r in results:
        cells = []
        for name in ("network", "oracle from network", "oracle from smooth"):
            c = r[name]
            cells.append(f"{c['J']:6.1f} {c['dev']:5.1f} {c['pen']:5.2f} {c['rough'][0]:.2f} {c['rough'][1]:.2f}")
        print("  %-12d | %s | %s | %s" % (r["star"], *cells))
    mean = lambda name, key: np.mean([r[name][key] for r in results])
    print("  mean J: network %.2f | oracle<-network %.2f | oracle<-smooth %.2f ; mean IR ptp: %.2f | %.2f | %.2f" % (
        mean("network", "J"), mean("oracle from network", "J"), mean("oracle from smooth", "J"),
        np.mean([r["network"]["rough"][1] for r in results]),
        np.mean([r["oracle from network"]["rough"][1] for r in results]),
        np.mean([r["oracle from smooth"]["rough"][1] for r in results])))
    return results


def plot_test2(results, obs, bandset, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ssm.starplot import photometry_points, star_data

    um = np.asarray(bandset.lam) / 1.0e4
    n = len(results)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), squeeze=False)
    for ax, r in zip(axes.ravel(), results):
        for name, colour, lw in (("network", "k", 1.5), ("oracle from network", "tab:red", 1.0),
                                 ("oracle from smooth", "tab:blue", 1.0)):
            ax.plot(um, np.exp(r[name]["x"]), color=colour, lw=lw, label=name)
        pts = photometry_points(star_data(obs, r["star"]), bandset)
        ir = pts["lam_um"] > 1.0
        ax.set_title(f"intrinsic F (1 kpc, unreddened)  star {int(obs['source_id'][r['star']])}", fontsize=7)
        ax.set_yscale("log")
        ax.set_xlim(1.0, um.max())
        ax.set_xlabel("wavelength [um]", fontsize=7)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--test", choices=["1", "2", "both"], default="both")
    parser.add_argument("--n-stars", type=int, default=3000, help="test 1 sample")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--lam0", type=float, default=1.2, help="um: smooth above this")
    parser.add_argument("--oracle-per-column", type=int, default=2, help="test 2 stars per column of the standard figure")
    parser.add_argument("--maxiter", type=int, default=3000)
    parser.add_argument("--smooth-sigma", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    run = Path(args.run)
    cfg = ModelConfig.load(run / "config.json")
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = load_global(run / "params.npz", cfg, bandset, grid)
    obs = load_observations(args.observations)
    latent = np.load(run / "latents.npz")["latent"]
    print(f"run {run.name}: smooth_lambda_1 {cfg.smooth_lambda_1:g}, smooth_lambda_2 {cfg.smooth_lambda_2:g}")

    if args.test in ("1", "both"):
        test1(gp, cfg, bandset, obs, latent, n_stars=args.n_stars, sigmas=args.sigmas, lam0=args.lam0, seed=args.seed)
    if args.test in ("2", "both"):
        from ssm.star_panels import select_columns

        columns = select_columns(obs, s_init=cfg.dust_s_init)
        indices = [int(i) for col in columns for i in col[: args.oracle_per_column]]
        print(f"\nTEST 2 stars (first {args.oracle_per_column} of each column): {[int(obs['source_id'][i]) for i in indices]}")
        results = test2(gp, cfg, bandset, obs, latent, indices, run_dir=run, maxiter=args.maxiter, smooth_sigma=args.smooth_sigma)
        path = run / "ir_oracle.png"
        plot_test2(results, obs, bandset, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
