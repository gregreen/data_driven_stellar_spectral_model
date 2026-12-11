"""A handful of fixed bright stars, with the model's spectrum over their data.

This is the training-time sibling of ``progress_figure``: where that one asks
whether the *global* model looks like a star, this one asks whether it fits
*particular* stars.  The same stars are drawn every time, so successive figures
(``stars_000100.png``, ``stars_000200.png``, ...) can be flipped through as a
movie of the fit improving.

Each panel is :func:`ssm.starplot.plot_star`, which already knows how to draw the
observations: the Gaia BP and RP spectra (inverted on a coarse grid with the
curvature + slope regularisation, as in ``plots/xp_check/bright_*_smooth_m0.png``,
with a 1-sigma envelope) and every photometric band (a dot at the pivot
wavelength, a horizontal bar for the FWHM and a vertical one for the
uncertainty).  The model spectrum at the star's *current* latent values is drawn
over it in black.

The observations never change, so the XP inversions are solved once, when the
panels are built; a figure then costs only a model evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

#: "Bright": Gaia G between these, where XP has a high signal-to-noise and the
#: photometry is not saturated.
G_RANGE = (9.0, 13.0)
#: A star is only interesting if several surveys saw it.
MIN_BANDS = 10
N_STARS = 6


def gaia_g_magnitude(obs: dict, band_names) -> np.ndarray:
    """AB magnitude of Gaia G for every star (``nan`` where unmeasured)."""
    from .filters import NANOMAGGIE_ZP
    from .surveys.base import SPACE_FLUX, SPACE_VEGA

    names = list(band_names)
    if "gaia_G" not in names:
        return np.full(len(obs["mask"]), np.nan)
    j = names.index("gaia_G")
    value = np.asarray(obs["value"][:, j], dtype=float)
    measured = np.asarray(obs["mask"][:, j], dtype=bool)
    space = int(np.asarray(obs["space"])[j])
    if space == SPACE_FLUX:
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = NANOMAGGIE_ZP - 2.5 * np.log10(value)
    elif space == SPACE_VEGA:
        mag = value + float(np.asarray(obs["ab_offset"])[j])
    else:
        mag = value
    return np.where(measured, mag, np.nan)


def select_stars(
    obs: dict,
    *,
    n: int = N_STARS,
    seed: int = 0,
    g_range=G_RANGE,
    min_bands: int = MIN_BANDS,
) -> np.ndarray:
    """``n`` pseudorandom bright stars, sorted by G.  Deterministic for a table.

    Candidates have both XP spectra, a Gaia G in ``g_range``, at least
    ``min_bands`` measured bands and -- so that the same stars are drawn in every
    training stage -- pass the high-quality cuts when the table can evaluate
    them.  Each condition is relaxed, in that order of importance, if it leaves
    too few stars.
    """
    from .subset import high_quality

    g = gaia_g_magnitude(obs, obs["band_names"])
    n_bands = np.asarray(obs["mask"]).sum(axis=1)
    bright = np.isfinite(g) & (g >= g_range[0]) & (g <= g_range[1])
    xp = np.ones(len(g), dtype=bool)
    for kind in ("bp", "rp"):
        if f"has_xp_{kind}" in obs:
            xp &= np.asarray(obs[f"has_xp_{kind}"], dtype=bool)

    tiers = []
    try:
        hq = high_quality(obs)
        tiers.append(bright & xp & (n_bands >= min_bands) & hq)
    except KeyError:
        pass
    tiers += [bright & xp & (n_bands >= min_bands), bright & xp, bright]

    for mask in tiers:
        candidates = np.flatnonzero(mask)
        if len(candidates) >= n:
            break
    else:
        candidates = np.flatnonzero(bright) if bright.any() else np.arange(len(g))
    n = min(n, len(candidates))
    chosen = np.random.default_rng(seed).choice(candidates, n, replace=False)
    return chosen[np.argsort(g[chosen], kind="stable")]


def select_with_bands(
    obs: dict,
    groups,
    *,
    n: int = N_STARS,
    seed: int = 0,
    require_xp: bool = True,
) -> np.ndarray:
    """``n`` pseudorandom stars that have *every* band of *every* group.

    ``groups`` is a list of band-name lists, e.g. ``[["twomass_J", "twomass_H"],
    ["vvv_J", "vvv_H"]]`` for stars seen by both surveys.  Sorted by Gaia G.
    """
    names = list(obs["band_names"])
    mask = np.asarray(obs["mask"], dtype=bool)
    keep = np.ones(len(mask), dtype=bool)
    for group in groups:
        for band in group:
            keep &= mask[:, names.index(band)]
    if require_xp:
        for kind in ("bp", "rp"):
            keep &= np.asarray(obs[f"has_xp_{kind}"], dtype=bool)
    candidates = np.flatnonzero(keep)
    n = min(n, len(candidates))
    chosen = np.random.default_rng(seed).choice(candidates, n, replace=False)
    g = gaia_g_magnitude(obs, names)
    return chosen[np.argsort(g[chosen], kind="stable")]


def fit_latents(gp, cfg, bandset, obs: dict, indices, *, n_steps: int = 60) -> np.ndarray:
    """Per-star Gauss-Newton fits of the stars ``indices`` at the *fixed* model.

    A frozen-stage run never fits the stars outside its subset, so their stored
    latents are the starting guess.  For a plot that asks "how well can this model
    describe this star", they are solved here: ``n_steps`` GN sweeps from the
    catalog values, the global parameters untouched.  Returns an
    ``(n_star, 7)`` array whose rows ``indices`` are the fitted latents.
    """
    import jax
    import jax.numpy as jnp

    from .latent import solve_batch
    from .model import initial_latent
    from .train import DUST_KEYS, OBS_KEYS, XP_KEYS

    indices = np.asarray(indices, dtype=np.int64)
    latent = initial_latent(obs["prior_mean"], obs["parallax"])
    batch = {
        key: jnp.asarray(np.asarray(obs[key])[indices])
        for key in (*OBS_KEYS, *XP_KEYS, *DUST_KEYS)
        if key in obs
    }
    solve = jax.jit(lambda u: solve_batch(gp, u, batch, cfg, bandset))
    u = jnp.asarray(latent[indices])
    for _ in range(n_steps):
        u = solve(u)
    latent[indices] = np.asarray(u)
    return latent


class StarPanels:
    """The fixed stars, their observations and their XP inversions."""

    def __init__(
        self, obs: dict, bandset, cfg, indices, *, solve_xp: bool = True,
        survey_styles=None,
    ):
        from .starplot import load_operator, reconstruct, star_data

        self.bandset = bandset
        self.cfg = cfg
        self.survey_styles = survey_styles
        self.indices = np.asarray(indices, dtype=np.int64)
        self.source_id = np.asarray(obs["source_id"])[self.indices]
        self.g = gaia_g_magnitude(obs, obs["band_names"])[self.indices]
        self.data: List[Dict[str, np.ndarray]] = [
            star_data(obs, int(i)) for i in self.indices
        ]
        self.reconstructions: List[dict] = [{} for _ in self.data]
        if not solve_xp:
            return
        for k, data in enumerate(self.data):
            for kind in ("bp", "rp"):
                if not bool(data.get(f"has_xp_{kind}", False)):
                    continue
                try:
                    self.reconstructions[k][kind] = reconstruct(
                        data[f"c_{kind}"], data[f"chol_{kind}"],
                        load_operator(kind), label=kind,
                    )
                except Exception as exc:  # noqa: BLE001 - panels are optional
                    log.warning("star panel %d: no %s inversion (%s)", k, kind, exc)

    def draw(self, gp, u_all, path: Path, *, title: str = "") -> Optional[Path]:
        """Draw and save the six-panel figure.  Never raises."""
        try:
            return self._draw(gp, u_all, Path(path), title)
        except Exception as exc:  # noqa: BLE001 - a figure must never fail a run
            log.warning("could not draw the star panels: %s", exc)
            return None

    # ------------------------------------------------------------------
    def _model_fluxes(self, gp, u_all) -> np.ndarray:
        import jax
        import jax.numpy as jnp

        from .model import latent_ln_f

        u = jnp.asarray(np.asarray(u_all)[self.indices], dtype=jnp.float32)
        lam = jnp.asarray(self.bandset.lam, dtype=jnp.float32)
        ln_f = jax.vmap(lambda uu: latent_ln_f(gp, uu, self.cfg, lam))(u)
        return np.exp(np.asarray(ln_f, dtype=float)), np.asarray(u, dtype=float)

    def _draw(self, gp, u_all, path: Path, title: str) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .diagnostics import _wavelength_axis
        from .starplot import plot_star, photometry_points

        flux, latent = self._model_fluxes(gp, u_all)
        lam_um = np.asarray(self.bandset.lam, dtype=float) / 1.0e4
        n = len(self.data)
        n_cols = 3
        n_rows = int(np.ceil(n / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.8 * n_rows))
        axes = np.atleast_1d(axes).ravel()

        for k, (data, f, u) in enumerate(zip(self.data, flux, latent)):
            ax = axes[k]

            # An instrument whose inversion failed (or was not asked for) is left
            # out; ``plot_star`` would otherwise try to solve it again, every time.
            data = dict(data)
            for kind in ("bp", "rp"):
                if kind not in self.reconstructions[k]:
                    data[f"has_xp_{kind}"] = False

            def model(ax_, _lam, f=f):
                ax_.plot(lam_um, f, color="k", lw=1.3, zorder=5, label="model")

            plot_star(
                data, ax=ax, model=model, bandset=self.bandset,
                reconstructions=self.reconstructions[k],
                survey_styles=self.survey_styles,
                title=f"Gaia DR4 {int(self.source_id[k])}   G = {self.g[k]:.2f}",
            )
            _wavelength_axis(ax, float(lam_um.min()), float(lam_um.max()))
            self._set_ylim(ax, data, k, photometry_points)
            teff = 5000.0 * np.exp(u[0] / 5.0)
            ax.text(
                0.015, 0.97,
                rf"model: $T_\mathrm{{eff}}={teff:.0f}$ K, [Fe/H]$={u[1]:+.2f}$, "
                rf"$\log g={u[2]:.2f}$"
                "\n"
                rf"$d={np.exp(u[4]):.2f}$ kpc, $E={np.exp(u[5]):.3f}$, $\xi={u[6]:+.2f}$",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
            )
            if k == 0:
                ax.legend(fontsize=6, loc="lower left")
            elif self.survey_styles:
                ax.legend(fontsize=6, loc="lower left")
        for ax in axes[n:]:
            ax.axis("off")

        if title:
            fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path

    def _set_ylim(self, ax, data, k, photometry_points) -> None:
        """Frame the data, not the model: the model's red tail can fall by decades."""
        values = []
        points = photometry_points(data, self.bandset)
        values += list(points["f"])
        for rec in self.reconstructions[k].values():
            flux = np.asarray(rec.flux, dtype=float)
            flux = flux[np.isfinite(flux) & (flux > 0)]
            if flux.size:
                values += [np.percentile(flux, 2), np.percentile(flux, 98)]
        values = [v for v in values if np.isfinite(v) and v > 0]
        if values:
            ax.set_ylim(min(values) / 3.0, max(values) * 3.0)
