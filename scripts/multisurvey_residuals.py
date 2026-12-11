"""Do two surveys agree about the same stars in the same infrared band?

For every star seen by both surveys of a group, fit the star at the fixed model and
compare, band by band, the observed AB magnitude with what the model predicts
through that band's own filter curve.  Two surveys with consistent calibrations
leave the *same* residual; the difference between the two surveys' median residuals
is their relative calibration offset as the model sees it (filter differences are
already in the prediction).  A flux scatter that depends on colour or on E points
at a filter-shape problem rather than a zero point.

    python scripts/multisurvey_residuals.py --run models/xp318k_s1 \\
        --observations data/observations_xp318k.h5
"""

from __future__ import annotations

import argparse

import numpy as np

from ssm.config import ModelConfig, WavelengthGrid
from ssm.dataset import load_observations
from ssm.filters import NANOMAGGIE_ZP, load_band_set
from ssm.star_panels import fit_latents, select_with_bands
from ssm.surveys.base import SPACE_FLUX, SPACE_VEGA
from ssm.train import load_global

PAIRS = {
    "JHKs: VVV - 2MASS": [("twomass_J", "vvv_J"), ("twomass_H", "vvv_H"), ("twomass_Ks", "vvv_Ks")],
    "3.6/4.5 um: GLIMPSE - unWISE": [("unwise_W1", "glimpse_3.6"), ("unwise_W2", "glimpse_4.5")],
}


def observed_ab(obs, bandset, j):
    value = np.asarray(obs["value"][:, j], dtype=float)
    space = int(bandset.space[j])
    if space == SPACE_FLUX:
        with np.errstate(divide="ignore", invalid="ignore"):
            return NANOMAGGIE_ZP - 2.5 * np.log10(value)
    if space == SPACE_VEGA:
        return value + float(bandset.ab_offset[j])
    return value


def robust(x):
    x = x[np.isfinite(x)]
    med = np.median(x)
    return med, 1.4826 * np.median(np.abs(x - med)), len(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--observations", default=None)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp
    from pathlib import Path

    from ssm.model import latent_ln_f

    run = Path(args.run)
    cfg = ModelConfig.load(run / "config.json")
    bandset = load_band_set()
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = load_global(run / "params.npz", cfg, bandset, grid)
    obs = load_observations(args.observations) if args.observations else load_observations()
    names = list(obs["band_names"])

    for title, pairs in PAIRS.items():
        groups = [[a for a, _ in pairs], [b for _, b in pairs]]
        idx = select_with_bands(obs, groups, n=10**9, require_xp=False)
        print(f"\n{title}: {len(idx)} stars seen by both")
        latent = fit_latents(gp, cfg, bandset, obs, idx, n_steps=args.steps)
        ln_f = jax.vmap(lambda u: latent_ln_f(gp, u, cfg, jnp.asarray(bandset.lam, dtype=jnp.float32)))(
            jnp.asarray(latent[idx])
        )
        pred = np.asarray(
            jax.vmap(lambda f: bandset.predicted_magnitudes(f, gp.shape_a, gp.shape_c, gp.zp))(ln_f)
        )
        resid = {}
        for band in {b for pair in pairs for b in pair}:
            j = names.index(band)
            resid[band] = observed_ab(obs, bandset, j)[idx] - pred[:, j]
            med, sig, n = robust(resid[band])
            err = np.median(np.asarray(obs["error"][idx, j]))
            print(f"  {band:12s} obs - model: median {med:+.3f} mag, scatter {sig:.3f} (n={n}, quoted sigma ~{err:.3g})")
        for a, b in pairs:
            med, sig, n = robust(resid[b] - resid[a])
            direct = observed_ab(obs, bandset, names.index(b))[idx] - observed_ab(obs, bandset, names.index(a))[idx]
            print(f"  {b} - {a}: relative offset {med:+.3f} mag (scatter {sig:.3f}); raw observed difference {np.nanmedian(direct):+.3f}")


if __name__ == "__main__":
    main()
