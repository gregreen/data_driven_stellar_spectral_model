"""What constrains the learned extinction curve, and who supports its sharp features.

    python scripts/extinction_curve_diagnostics.py models/xp318k_v9_s2 \
        --observations data/observations_xp318k.h5

Part 1 (information): the Gauss-Newton information of every observable on
``(ln R0, dln R)``, the conditional uncertainty it implies per wavelength, and the
uncertainty on the amplitude of the curve's sharp features.
Part 2 (features): replace the sharp structure in the IR by a smoothed curve and
record, star by star and band by band, how the deviance moves, with the latents held
and after a refit.

The stars are a stratified sample in the fitted ``E`` (the heavily reddened stars
carry the leverage); every total below is weighted back to the full table.
Writes ``extinction_information.png``, ``extinction_features.png``,
``extinction_report.txt`` and ``extinction_diagnostics.npz`` into the run directory.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import numpy as np  # noqa: E402

E_EDGES = (0.0, 0.1, 0.3, 1.0, 3.0, np.inf)


def stratified_sample(e, n_per_bin, seed):
    """Indices and weights (stars of the full table each one stands for)."""
    rng = np.random.default_rng(seed)
    idx, weights = [], []
    for lo, hi in zip(E_EDGES[:-1], E_EDGES[1:]):
        pool = np.flatnonzero((e >= lo) & (e < hi))
        if len(pool) == 0:
            continue
        take = rng.choice(pool, min(n_per_bin, len(pool)), replace=False)
        idx.append(take)
        weights.append(np.full(len(take), len(pool) / len(take)))
    return np.concatenate(idx), np.concatenate(weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--n-per-bin", type=int, default=2048, help="stars per E stratum")
    parser.add_argument("--window", type=float, nargs=2, default=(2.5, 5.4), metavar=("LO_UM", "HI_UM"))
    parser.add_argument("--median-dex", type=float, default=0.12, help="median-filter width in ln(lambda)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ssm import extinction_diagnostics as ed
    from ssm.config import ModelConfig, WavelengthGrid
    from ssm.dataset import load_observations
    from ssm.extinction import initial_ln_r0
    from ssm.filters import load_band_set
    from ssm.train import load_global

    run = Path(args.run)
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    obs = load_observations(args.observations)
    cfg = ModelConfig.load(run / "config.json")
    if "dust_s_init" in obs:
        cfg.dust_s_init = obs["dust_s_init"]
    gp = load_global(run / "params.npz", cfg, bandset, grid)
    saved = np.load(run / "latents.npz")
    if not np.array_equal(saved["source_id"], obs["source_id"]):
        raise SystemExit("latents.npz is for a different set of stars than the observation file")
    latent = saved["latent"]
    lam = np.asarray(bandset.lam)
    um = lam / 1e4

    e_fit = np.exp(latent[:, 5])
    idx, weights = stratified_sample(e_fit, args.n_per_bin, args.seed)
    print(f"sample: {len(idx)} stars from {len(e_fit)} (strata in E: {E_EDGES})")

    # ----- the features and the smoothed curves ------------------------------------
    r0, dln = np.asarray(gp.ln_r0), np.asarray(gp.dln_r)
    f_r0, s_r0 = ed.feature_vector(r0, lam, args.window, args.median_dex)
    f_dl, s_dl = ed.feature_vector(dln, lam, args.window, args.median_dex)
    ccm = initial_ln_r0(grid)

    # ----- part 1 ------------------------------------------------------------------
    info = ed.information_map(gp, cfg, bandset, obs, latent, idx, weights)
    post = ed.posterior_sigma(info, cfg)
    amp_r0 = ed.amplitude_uncertainty(info, cfg, f_r0, which="ln_r0")
    amp_dl = ed.amplitude_uncertainty(info, cfg, f_dl, which="dln_r")
    n_wave = len(lam)
    diag = {k: np.diag(v) for k, v in info.info.items()}

    fig, ax = plt.subplots(4, 1, figsize=(11, 14), sharex=True)
    lo, hi = args.window
    for a in ax:
        a.axvspan(lo, hi, color="0.93", zorder=0)
        a.set_xscale("log")
        a.grid(alpha=0.2)
    s = post["sigma_ln_r0"]
    ax[0].plot(um, r0 - ccm, "k", lw=1, label=r"learned $\ln R_0$ $-$ CCM89")
    ax[0].fill_between(um, r0 - ccm - s, r0 - ccm + s, color="C0", alpha=0.35, label=r"$\pm 1\sigma$ (conditional)")
    ax[0].plot(um, s_r0 - ccm, "C3", lw=1, label="smoothed (features removed)")
    ax[0].set_ylabel(r"$\ln R_0$ offset")
    ax[0].legend(fontsize=8)
    s = post["sigma_dln_r"]
    ax[1].plot(um, dln, "k", lw=1, label=r"learned $d\ln R$")
    ax[1].fill_between(um, dln - s, dln + s, color="C0", alpha=0.35, label=r"$\pm 1\sigma$ (conditional)")
    ax[1].plot(um, s_dl, "C3", lw=1, label="smoothed")
    ax[1].set_ylabel(r"$d\ln R$")
    ax[1].legend(fontsize=8)
    for name, color in zip(ed.BLOCKS, ("C0", "C3", "C2")):
        ax[2].semilogy(um, diag[name][:n_wave] + 1e-30, color=color, lw=1, label=f"{name}: ln R0")
        ax[2].semilogy(um, diag[name][n_wave:] + 1e-30, color=color, lw=1, ls=":", label=f"{name}: dln R")
    ax[2].set_ylabel(r"mean $J^T W J$ per star")
    ax[2].set_ylim(max(diag["photometry"].max() * 1e-12, 1e-30), None)
    ax[2].legend(fontsize=7, ncol=3)
    for b in np.flatnonzero(np.asarray(bandset.pivot) > 1.0e4):
        ax[3].semilogy(um, info.band_diag[b] + 1e-30, lw=1, label=bandset.names[b])
    ax[3].set_ylabel(r"photometry: info on $\ln R_0$, by band")
    ax[3].set_ylim(max(info.band_diag.max() * 1e-8, 1e-30), None)
    ax[3].legend(fontsize=6, ncol=4)
    ax[3].set_xlabel(r"$\lambda$ [$\mu$m]")
    ax[3].set_xlim(0.3, um.max())
    ax[3].set_xticks([0.3, 0.5, 1, 2, 3, 4, 5])
    ax[3].set_xticklabels(["0.3", "0.5", "1", "2", "3", "4", "5"])
    fig.suptitle(f"{run.name}: information on the extinction curve ({info.n_used} stars)")
    fig.tight_layout()
    fig.savefig(run / "extinction_information.png", dpi=130)
    plt.close(fig)

    # ----- part 2 ------------------------------------------------------------------
    variants = {
        "ln_R0 only": replace(gp, ln_r0=jnp.asarray(s_r0)),
        "dln_R only": replace(gp, dln_r=jnp.asarray(s_dl)),
        "both": replace(gp, ln_r0=jnp.asarray(s_r0), dln_r=jnp.asarray(s_dl)),
    }
    results = {}
    for name, gp_s in variants.items():
        print("feature test:", name, flush=True)
        results[name] = ed.feature_test(gp, gp_s, cfg, bandset, obs, latent, idx)

    # ----- report ------------------------------------------------------------------
    lines = [f"{run.name}: extinction-curve diagnostics", f"sample {len(idx)} stars, weighted to {len(e_fit)}",
             f"feature window {lo}-{hi} um, median filter {args.median_dex} in ln(lambda)", ""]
    for label, vec, amp in (("ln R0", f_r0, amp_r0), ("dln R", f_dl, amp_dl)):
        lines.append(f"feature in {label}: peak |amplitude| {np.abs(vec).max():.3f} at "
                     f"{um[np.argmax(np.abs(vec))]:.2f} um; amplitude sigma (1 = feature as is): "
                     f"conditional {amp['conditional']:.3f}, marginal {amp['marginal']:.3f}")
    lines.append("")
    # does the fine structure of the learned curve sit where the data say nothing?
    hp_r0 = r0 - ed.feature_vector(r0, lam, (0.0, 1e3), args.median_dex)[1]
    hp_dl = dln - ed.feature_vector(dln, lam, (0.0, 1e3), args.median_dex)[1]
    data_info = sum(diag[k][:n_wave] for k in ed.BLOCKS)
    edges = (-np.inf, -8, -6, -4, -2, 0, 2, np.inf)
    lines.append("fine structure (curve minus its median-filtered self) against the data information on ln R0 per star:")
    lines.append(f"{'log10 info':>16}{'n bins':>8}{'rms ln R0':>11}{'rms dln R':>11}")
    li = np.log10(np.maximum(data_info, 1e-30))
    for lo_i, hi_i in zip(edges[:-1], edges[1:]):
        sel = (li >= lo_i) & (li < hi_i)
        if sel.any():
            lines.append(f"{lo_i:7.0f} .. {hi_i:<6.0f}{sel.sum():8d}{np.sqrt(np.mean(hp_r0[sel]**2)):11.3f}{np.sqrt(np.mean(hp_dl[sel]**2)):11.3f}")
    lines.append("")
    cond = post["sigma_ln_r0"]
    for l_um in (1.25, 1.65, 2.2, 3.4, 3.6, 4.0, 4.6, 5.0):
        i = int(np.argmin(np.abs(um - l_um)))
        lines.append(f"  {l_um:4.2f} um: ln R0 - CCM = {r0[i] - ccm[i]:+.3f}  sigma = {cond[i]:.3f}   "
                     f"dln R = {dln[i]:+.3f}  sigma = {post['sigma_dln_r'][i]:.3f}")
    lines.append("")
    lines.append("Total change in deviance when the curve is smoothed, weighted to the full table "
                 "(positive = smoothing fits worse):")
    header = f"{'variant':<12}{'':<7}" + "".join(f"{k:>12}" for k in (*ed.BLOCKS, "prior")) + f"{'total':>12}{'n_pos/n':>9}"
    lines.append(header)
    bands = np.asarray(bandset.names)
    for name, res in results.items():
        for mode in ("fixed", "refit"):
            parts = [np.sum(weights * res[mode][k]) for k in ed.BLOCKS] + [np.sum(weights * res[f"prior_{mode}"])]
            per_star = sum(res[mode][k] for k in ed.BLOCKS) + res[f"prior_{mode}"]
            lines.append(f"{name:<12}{mode:<7}" + "".join(f"{p:12.0f}" for p in parts)
                         + f"{sum(parts):12.0f}{np.mean(per_star > 0):9.2f}")
    lines.append("")
    res = results["both"]
    for mode in ("fixed", "refit"):
        band = np.sum(weights[:, None] * res[f"band_{mode}"], axis=0)
        order = np.argsort(-np.abs(band))[:10]
        lines.append(f"photometry bands moving most ({mode} latents, 'both'): " +
                     ", ".join(f"{bands[b]} {band[b]:+.0f}" for b in order))
    lines.append("")
    lines.append("by fitted E (stratum, stars in table, 'both', refit): total change in deviance, share of stars with change > 1")
    per_star = sum(res["refit"][k] for k in ed.BLOCKS) + res["prior_refit"]
    for lo_e, hi_e in zip(E_EDGES[:-1], E_EDGES[1:]):
        sel = (e_fit[idx] >= lo_e) & (e_fit[idx] < hi_e)
        if sel.any():
            lines.append(f"  E {lo_e:g}-{hi_e:g}: n={weights[sel].sum():8.0f}  sum={np.sum(weights[sel] * per_star[sel]):9.0f}  "
                         f"share>1: {np.mean(per_star[sel] > 1):.2f}")
    lines.append("")
    lines.append("top stars by weighted change ('both', refit): source_id  E  xi  Teff  d(dev)  by block")
    order = np.argsort(-per_star * weights)[:15]
    from ssm.extinction import xi_from_raw
    for k in order:
        i = idx[k]
        teff = 5000.0 * np.exp(latent[i, 0] / 5.0)
        xi_phys = float(xi_from_raw(latent[i, 6], cfg.xi_max))
        blocks = " ".join(f"{b}:{res['refit'][b][k]:+.1f}" for b in ed.BLOCKS)
        lines.append(f"  {obs['source_id'][i]}  E={e_fit[i]:.2f}  xi={xi_phys:+.2f}  T={teff:.0f}  "
                     f"{per_star[k]:+.1f}  {blocks}")
    text = "\n".join(lines)
    print("\n" + text)
    (run / "extinction_report.txt").write_text(text + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, r in results.items():
        tot = sum(r["refit"][k] for k in ed.BLOCKS) + r["prior_refit"]
        ax[0].hist(np.clip(tot, -20, 20), bins=80, weights=weights, histtype="step", label=name)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("per-star change in deviance (refit; clipped at +-20)")
    ax[0].set_ylabel("stars (weighted)")
    ax[0].legend(fontsize=8)
    order = np.argsort(e_fit[idx])
    for name, r in results.items():
        tot = sum(r["refit"][k] for k in ed.BLOCKS) + r["prior_refit"]
        ax[1].plot(e_fit[idx][order], np.cumsum(weights[order] * tot[order]), label=name)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("fitted E [nepers]")
    ax[1].set_ylabel("cumulative change in deviance")
    ax[1].legend(fontsize=8)
    band = np.sum(weights[:, None] * results["both"]["band_refit"], axis=0)
    top = np.argsort(-np.abs(band))[:12]
    ax[2].barh(range(len(top)), band[top])
    ax[2].set_yticks(range(len(top)))
    ax[2].set_yticklabels(bands[top], fontsize=7)
    ax[2].set_xlabel("photometry deviance change, 'both' (refit)")
    fig.tight_layout()
    fig.savefig(run / "extinction_features.png", dpi=130)
    plt.close(fig)

    np.savez(run / "extinction_diagnostics.npz", lam=lam, sigma_ln_r0=post["sigma_ln_r0"],
             sigma_dln_r=post["sigma_dln_r"], feature_ln_r0=f_r0, feature_dln_r=f_dl, sample=idx,
             weights=weights, **{f"diag_{k}": v for k, v in diag.items()}, band_diag=info.band_diag)
    print("wrote figures, report and npz in", run)


if __name__ == "__main__":
    main()
