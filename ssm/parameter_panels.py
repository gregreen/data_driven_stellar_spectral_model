"""Training diagnostics for the per-star latent parameters.

This is the third training-time figure, alongside ``progress_*.png`` (global
model) and ``stars_*.png`` (individual stars).  It asks how the per-star latent
vector ``u = (theta, ln r, ln E, xi)`` is distributed and how it moves away from
the catalog prior:

* the four stellar parameters ``theta`` in physical units, including a Kiel
  diagram with the prior density overlaid as contours;
* the distance, extinction and physical ``xi`` distributions, with the smooth
  saturation limits made visible;
* the per-parameter scores ``(theta_i - prior_mean_i) / sigma_i``, where
  ``sigma_i`` is the square root of the diagonal of ``prior_cov``;
* two-dimensional diagnostics ``(xi, E)`` and ``(s_logg, s_parallax)``, the
  latter useful for finding unresolved binaries;
* the dust-prior residual of ``E`` and the fraction of the active pool sitting
  on each hard latent bound.

Nothing here evaluates the spectral model: the figure is cheap compared with
``progress_figure`` and can be drawn at the same cadence.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from .extinction import xi_from_raw

log = logging.getLogger(__name__)

#: Physical labels for the four stellar parameters (the order of ``theta``).
THETA_LABELS = (
    r"$\log_{10} T_\mathrm{eff}$",
    r"$[\mathrm{Fe/H}]$",
    r"$\log g$",
    r"$[\alpha/\mathrm{Fe}]$",
)

#: Labels for the four marginal prior scores.
SCORE_LABELS = (
    r"$s_{\log T_\mathrm{eff}}$",
    r"$s_{[\mathrm{Fe/H}]}$",
    r"$s_{\log g}$",
    r"$s_{[\alpha/\mathrm{Fe}]}$",
)

#: Labels for the six hard-bound coordinates plus the xi saturation fraction.
BOUND_LABELS = (
    r"$\theta_0$",
    r"$\theta_1$",
    r"$\theta_2$",
    r"$\theta_3$",
    r"$\ln r$",
    r"$\ln E$",
    r"$\xi$ sat.",
)
#: Fraction of the saturation scale above which xi is reported as saturated.
XI_SATURATION_FRACTION = 0.99

#: ``10^(1/5)`` conversion from ``theta_0 = 5 ln(T / 5000 K)`` to log10 Teff.
_LOG10_5000 = float(np.log10(5000.0))
_INV_FIVE_LN10 = 1.0 / (5.0 * float(np.log(10.0)))


def theta_prior_sigma(prior_cov) -> np.ndarray:
    """Marginal prior standard deviations from the 4x4 catalog covariances."""
    cov = np.asarray(prior_cov, dtype=float)
    return np.sqrt(np.maximum(np.einsum("...ii->...i", cov), 1e-30))


def theta_scores(theta, prior_mean, prior_cov, measured=None) -> np.ndarray:
    """``(theta - prior_mean) / sigma``, with unmeasured axes set to NaN."""
    theta = np.asarray(theta, dtype=float)
    mean = np.asarray(prior_mean, dtype=float)
    sigma = theta_prior_sigma(prior_cov)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = (theta - mean) / sigma
    if measured is not None:
        scores = np.where(np.asarray(measured, dtype=bool), scores, np.nan)
    return scores


def parallax_scores(
    latent, parallax, parallax_error, use_parallax, parallax_zp=0.0
) -> np.ndarray:
    """Signed whitened parallax residual ``(varpi_obs - varpi_pred) / sigma``.

    Matches the residual used by :mod:`ssm.observables.parallax`; stars with no
    usable parallax get NaN so they do not enter the diagnostic plots.
    """
    u = np.asarray(latent, dtype=float)
    parallax = np.asarray(parallax, dtype=float)
    error = np.asarray(parallax_error, dtype=float)
    use = np.asarray(use_parallax, dtype=bool)
    pred = float(np.asarray(parallax_zp)) + np.exp(-u[:, 4])
    valid = use & np.isfinite(parallax) & np.isfinite(error) & (error > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = (parallax - pred) / error
    return np.where(valid, residual, np.nan)


def latent_bounds(cfg) -> tuple[np.ndarray, np.ndarray]:
    """The lower/upper hard bounds used by :func:`ssm.latent.clip_latent`.

    ``xi_raw`` is unbounded, so only the six bounded coordinates are returned.
    """
    from .latent import DISTANCE_BOUNDS, EXTINCTION_BOUNDS

    mean = np.asarray(cfg.theta_mean, dtype=float)
    width = np.asarray(cfg.theta_scale, dtype=float) * cfg.theta_bound_sigmas
    lo = np.concatenate([mean - width, [DISTANCE_BOUNDS[0], EXTINCTION_BOUNDS[0]]])
    hi = np.concatenate([mean + width, [DISTANCE_BOUNDS[1], EXTINCTION_BOUNDS[1]]])
    return lo, hi


def bound_fractions(u, cfg) -> np.ndarray:
    """Fractions at the six hard bounds and of stars near xi saturation."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[0] == 0:
        return np.zeros(7, dtype=float)
    lo, hi = latent_bounds(cfg)
    at = np.isclose(u[:, :6], lo, rtol=0.0, atol=1.0e-5) | np.isclose(
        u[:, :6], hi, rtol=0.0, atol=1.0e-5
    )
    hard = at.mean(axis=0)
    xi = np.asarray(xi_from_raw(u[:, 6], cfg.xi_max), dtype=float)
    saturated = np.mean(np.abs(xi) >= XI_SATURATION_FRACTION * float(cfg.xi_max))
    return np.concatenate([hard, [saturated]])


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _normal_pdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / np.sqrt(2.0 * np.pi)


class ParameterPanels:
    """The 4 x 4 diagnostic figure of the per-star latent parameters."""

    def __init__(self, obs: dict, cfg, pool):
        self.cfg = cfg
        self.pool = np.asarray(pool, dtype=np.int64)
        if "source_id" in obs:
            n_all = len(obs["source_id"])
        elif "prior_mean" in obs:
            n_all = len(obs["prior_mean"])
        else:
            n_all = 0
        self._n_all = n_all

        self.prior_mean = self._pooled(obs, "prior_mean", np.zeros((n_all, 4)))
        self.prior_cov = self._pooled(
            obs, "prior_cov", np.tile(np.eye(4), (n_all, 1, 1))
        )
        self.measured = self._pooled(obs, "measured", np.ones((n_all, 4), dtype=bool))
        self.parallax = self._pooled(obs, "parallax", np.zeros(n_all))
        self.parallax_error = self._pooled(obs, "parallax_error", np.ones(n_all))
        self.use_parallax = self._pooled(
            obs, "use_parallax", np.zeros(n_all, dtype=bool)
        )
        self.source_id = self._pooled(
            obs, "source_id", np.arange(n_all, dtype=np.int64)
        )
        self.has_dust = all(k in obs for k in ("E_tier", "E_hat", "E_sigma"))
        if self.has_dust:
            self.E_tier = self._pooled(obs, "E_tier", np.zeros(n_all, dtype=np.int64))
            self.E_hat = self._pooled(obs, "E_hat", np.zeros(n_all))
            self.E_sigma = self._pooled(obs, "E_sigma", np.ones(n_all))
        else:
            self.E_tier = np.zeros(len(self.pool), dtype=np.int64)
            self.E_hat = np.zeros(len(self.pool))
            self.E_sigma = np.ones(len(self.pool))
        self.sigma = theta_prior_sigma(self.prior_cov)

    def _pooled(self, obs: dict, key: str, default) -> np.ndarray:
        value = np.asarray(obs.get(key, default))
        if value.ndim > 0 and value.shape[0] == self._n_all:
            return value[self.pool]
        return value

    @classmethod
    def for_stage(cls, obs: dict, cfg, pool) -> "ParameterPanels":
        return cls(obs, cfg, pool)

    def draw(self, gp, u_all, path: Path, *, title: str = "") -> Optional[Path]:
        """Draw and save the 4 x 4 parameter figure.  Never raises."""
        try:
            return self._draw(gp, u_all, Path(path), title)
        except Exception as exc:  # noqa: BLE001 - a figure must never fail a run
            log.warning("could not draw the parameter panels: %s", exc)
            return None

    # ------------------------------------------------------------------
    def _draw(self, gp, u_all, path: Path, title: str) -> Path:
        plt = _plt()
        u = np.asarray(u_all, dtype=float)[self.pool]
        if u.ndim != 2 or u.shape[1] < 7:
            raise ValueError(f"expected (n, 7) latents, got {u.shape}")

        fig, grid = plt.subplots(4, 4, figsize=(18, 18))
        axes = grid.ravel()

        self._kiel(axes[0], u)

        # Row 1: 1D histograms of the four stellar parameters.
        log_teff = _LOG10_5000 + u[:, 0] * _INV_FIVE_LN10
        prior_log_teff = _LOG10_5000 + self.prior_mean[:, 0] * _INV_FIVE_LN10
        self._hist(
            axes[1],
            log_teff,
            prior_log_teff,
            self.measured[:, 0],
            r"$\log_{10} T_\mathrm{eff}$",
            "Teff",
        )
        self._hist(
            axes[2],
            u[:, 2],
            self.prior_mean[:, 2],
            self.measured[:, 2],
            r"$\log g$",
            "log g",
        )
        self._hist(
            axes[3],
            u[:, 1],
            self.prior_mean[:, 1],
            self.measured[:, 1],
            r"$[\mathrm{Fe/H}]$",
            "[Fe/H]",
        )

        # Row 2: remaining stellar parameter and the other latents.
        self._hist(
            axes[4],
            u[:, 3],
            self.prior_mean[:, 3],
            self.measured[:, 3],
            r"$[\alpha/\mathrm{Fe}]$",
            "[alpha/Fe]",
        )
        log_d = u[:, 4] / np.log(10.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_d_prior = -np.log10(self.parallax)
        log_d_prior = np.where(
            self.use_parallax & np.isfinite(log_d_prior) & (self.parallax > 0.0),
            log_d_prior,
            np.nan,
        )
        self._hist(
            axes[5],
            log_d,
            log_d_prior,
            None,
            r"$\log_{10} d$ [kpc]",
            "distance",
            prior_label="parallax distance",
        )
        log_e = u[:, 5] / np.log(10.0)
        e_prior = self._dust_prior_E(gp)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_e_prior = np.where(
                np.isfinite(e_prior) & (e_prior > 0.0),
                np.log10(e_prior),
                np.nan,
            )
        self._hist(
            axes[6],
            log_e,
            log_e_prior,
            None,
            r"$\log_{10} E$ [nepers]",
            "extinction",
            prior_label="dust prior",
        )
        xi = np.asarray(xi_from_raw(u[:, 6], self.cfg.xi_max), dtype=float)
        self._xi_hist(axes[7], xi)

        # Row 3: the four marginal prior scores.
        scores = theta_scores(
            u[:, :4], self.prior_mean, self.prior_cov, self.measured
        )
        for j in range(4):
            self._score_hist(
                axes[8 + j],
                scores[:, j],
                SCORE_LABELS[j],
                f"score: {THETA_LABELS[j]}",
            )

        # Row 4: 2D diagnostics and boundary/E prior summaries.
        self._density2d(
            axes[12],
            log_e,
            xi,
            r"$\log_{10} E$ [nepers]",
            r"$\xi$",
            r"$(\xi,\ E)$",
            hlines=(-self.cfg.xi_max, self.cfg.xi_max),
        )
        s_parallax = parallax_scores(
            u,
            self.parallax,
            self.parallax_error,
            self.use_parallax,
            parallax_zp=float(np.asarray(gp.parallax_zp)),
        )
        self._density2d(
            axes[13],
            scores[:, 2],
            s_parallax,
            r"$s_{\log g}$",
            r"$s_{\rm parallax}$",
            r"$(s_{\log g},\ s_{\rm parallax})$",
            hlines=(0.0,),
            vlines=(0.0,),
        )
        self._e_prior_score_hist(axes[14], gp, u)
        self._bound_fraction_bars(axes[15], u)

        if title:
            fig.suptitle(title, fontsize=10)
        for ax in axes:
            ax.grid(alpha=0.1)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    def _kiel(self, ax, u: np.ndarray) -> None:
        """Kiel diagram: fitted density filled, prior density as contours."""
        x = _LOG10_5000 + u[:, 0] * _INV_FIVE_LN10
        y = u[:, 2]
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if x.size == 0:
            ax.text(0.5, 0.5, "no fitted parameters", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            return

        px = _LOG10_5000 + self.prior_mean[:, 0] * _INV_FIVE_LN10
        py = self.prior_mean[:, 2]
        pvalid = (
            self.measured[:, 0]
            & self.measured[:, 2]
            & np.isfinite(px)
            & np.isfinite(py)
        )
        px, py = px[pvalid], py[pvalid]

        # Show essentially all of the training data (and prior points), with a
        # small margin, then apply the astronomical convention: hotter to the
        # left and higher surface gravity downwards.
        x_all = np.concatenate([x, px]) if px.size else x
        y_all = np.concatenate([y, py]) if py.size else y
        xlo, xhi = float(np.min(x_all)), float(np.max(x_all))
        ylo, yhi = float(np.min(y_all)), float(np.max(y_all))
        if not np.isfinite(xlo) or xhi <= xlo:
            xlo, xhi = float(np.min(x)), float(np.max(x) + 1e-3)
        if not np.isfinite(ylo) or yhi <= ylo:
            ylo, yhi = float(np.min(y)), float(np.max(y) + 1e-3)
        pad_x = max(0.01 * (xhi - xlo), 1.0e-3)
        pad_y = max(0.01 * (yhi - ylo), 1.0e-3)
        xlo, xhi = xlo - pad_x, xhi + pad_x
        ylo, yhi = ylo - pad_y, yhi + pad_y

        ax.hexbin(
            x, y, gridsize=40, bins="log", mincnt=1, cmap="viridis",
            extent=(xlo, xhi, ylo, yhi),
        )
        if px.size:
            bx = np.linspace(xlo, xhi, 45)
            by = np.linspace(ylo, yhi, 45)
            Hp, _, _ = np.histogram2d(px, py, bins=[bx, by])
            maxp = float(Hp.max())
            if maxp > 0.0:
                levels = sorted({maxp * frac for frac in (0.1, 0.3, 0.6) if maxp * frac > 0.0})
                if levels:
                    ax.contour(
                        0.5 * (bx[:-1] + bx[1:]),
                        0.5 * (by[:-1] + by[1:]),
                        Hp.T,
                        levels=levels,
                        colors="0.75",
                        linewidths=0.9,
                    )
                    ax.plot([], [], color="0.75", lw=1.0, label="prior density")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_xlabel(r"$\log_{10} T_\mathrm{eff}$", fontsize=8)
        ax.set_ylabel(r"$\log g$", fontsize=8)
        ax.set_title("Kiel diagram (fitted density; prior contours)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1)
        if px.size:
            ax.legend(fontsize=6, loc="best")

    def _hist(
        self,
        ax,
        values,
        prior,
        measured,
        xlabel: str,
        name: str,
        *,
        prior_label: str = "prior mean",
    ) -> None:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        prior = np.asarray(prior, dtype=float)
        if measured is not None:
            prior = prior[np.asarray(measured, dtype=bool)]
        prior = prior[np.isfinite(prior)]
        if values.size == 0:
            ax.text(0.5, 0.5, f"no {name} values", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            return
        allv = np.concatenate([values, prior]) if prior.size else values
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 50)
        ax.hist(
            values, bins=bins, histtype="stepfilled", alpha=0.55, color="tab:blue",
            label="fitted",
        )
        if prior.size:
            ax.hist(
                prior, bins=bins, histtype="step", lw=1.1, color="k", ls="--",
                label=prior_label,
            )
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("stars", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1, which="both", lw=0.4)
        ax.legend(fontsize=6, loc="best")

    def _xi_prior_pdf(self, xi) -> np.ndarray:
        """Induced physical prior for Gaussian ``xi_raw`` through tanh."""
        xi = np.asarray(xi, dtype=float)
        bound = float(self.cfg.xi_max)
        ratio = np.clip(xi / bound, -1.0 + 1.0e-9, 1.0 - 1.0e-9)
        raw = bound * np.arctanh(ratio)
        scale = float(self.cfg.xi_scale)
        jacobian = 1.0 / (1.0 - ratio**2)
        return _normal_pdf(raw / scale) / scale * jacobian

    def _xi_hist(self, ax, xi) -> None:
        xi = np.asarray(xi, dtype=float)
        xi = xi[np.isfinite(xi)]
        bound = float(self.cfg.xi_max)
        if xi.size == 0:
            ax.text(0.5, 0.5, "no xi values", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            return
        bins = np.linspace(-bound, bound, 61)
        ax.hist(
            xi, bins=bins, density=True, histtype="stepfilled", alpha=0.55,
            color="tab:blue", label="fitted",
        )
        density, _ = np.histogram(xi, bins=bins, density=True)
        positive = density[density > 0.0]
        if positive.size:
            peak = float(positive.max())
            floor = max(float(positive.min()) * 0.5, peak * 1.0e-6)
            ax.set_ylim(floor, peak * 1.5)
        grid = np.linspace(-0.999 * bound, 0.999 * bound, 400)
        ax.plot(grid, self._xi_prior_pdf(grid), color="k", lw=1.0,
                ls="--", label="prior")
        for v in (-bound, bound):
            ax.axvline(v, color="tab:red", lw=0.9, ls=":")
        near = np.abs(xi) >= XI_SATURATION_FRACTION * bound
        ax.text(
            0.02, 0.97,
            f"n={xi.size}\nnear sat.={near.mean():.1%} ({int(near.sum())})",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
        )
        ax.set_xlabel(r"$\xi$", fontsize=8)
        ax.set_ylabel("density", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(r"$\xi$ distribution (saturation limit dotted)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1, which="both", lw=0.4)
        ax.legend(fontsize=6, loc="best")

    def _score_hist(self, ax, values, xlabel: str, title: str) -> None:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            ax.text(0.5, 0.5, "no measured values", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)
            return
        qlo, qhi = np.percentile(values, [0.5, 99.5])
        lo = min(-4.0, float(qlo))
        hi = max(4.0, float(qhi))
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 61)
        ax.hist(
            values, bins=bins, density=True, histtype="stepfilled",
            alpha=0.55, color="tab:blue", label="fitted",
        )
        grid = np.linspace(lo, hi, 300)
        ax.plot(grid, _normal_pdf(grid), color="k", lw=1.0, ls="--", label=r"$N(0,1)$")
        med = float(np.median(values))
        q16, q84 = np.percentile(values, [16.0, 84.0])
        frac3 = float(np.mean(np.abs(values) > 3.0))
        ax.text(
            0.02, 0.97,
            f"n={values.size}\nmed={med:+.2f}\n16/84={q16:+.2f}/{q84:+.2f}\n"
            f"|s|>3: {frac3:.1%}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.7", alpha=0.85),
        )
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("density", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1, which="both", lw=0.4)
        ax.legend(fontsize=6, loc="best")

    def _density2d(
        self,
        ax,
        x,
        y,
        xlabel: str,
        ylabel: str,
        title: str,
        *,
        hlines=(),
        vlines=(),
    ) -> None:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        if x.size == 0:
            ax.text(0.5, 0.5, "no values", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_title(title, fontsize=9)
            return
        if x.size < 5000:
            ax.scatter(x, y, s=4, alpha=0.35, color="tab:blue", linewidths=0)
        else:
            ax.hexbin(x, y, gridsize=45, bins="log", mincnt=1, cmap="viridis")
        for value in hlines:
            ax.axhline(value, color="0.4", lw=0.7, ls="--")
        for value in vlines:
            ax.axvline(value, color="0.4", lw=0.7, ls="--")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1)

    def _dust_prior_E(self, gp) -> np.ndarray:
        """Dust-prior mean E in nepers, or NaN without a tier."""
        if not self.has_dust:
            return np.full(len(self.pool), np.nan)
        ln_s = np.asarray(gp.ln_s_dust, dtype=float)
        tier = np.clip(np.asarray(self.E_tier, dtype=np.int64), 0, len(ln_s) - 1)
        e_prior = self.E_hat * np.exp(ln_s[tier])
        valid = (
            (self.E_tier > 0)
            & np.isfinite(self.E_hat)
            & np.isfinite(e_prior)
            & (self.E_sigma > 0.0)
        )
        return np.where(valid, e_prior, np.nan)

    def _e_prior_score_hist(self, ax, gp, u: np.ndarray) -> None:
        """Histogram of the dust-prior residual ``(E/s - E_hat)/sigma_E``."""
        if not self.has_dust:
            ax.text(0.5, 0.5, "no dust prior", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            ax.set_title("dust-prior E score", fontsize=9)
            return
        ln_s = np.asarray(gp.ln_s_dust, dtype=float)
        tier = np.clip(np.asarray(self.E_tier, dtype=np.int64), 0, len(ln_s) - 1)
        scale = np.exp(ln_s[tier])
        valid = (
            (self.E_tier > 0)
            & np.isfinite(self.E_hat)
            & np.isfinite(self.E_sigma)
            & (self.E_sigma > 0.0)
        )
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            score = (np.exp(u[:, 5]) / scale - self.E_hat) / self.E_sigma
        self._score_hist(
            ax, score[valid], r"$(E/s-\hat E)/\sigma_E$", "dust-prior E score"
        )

    def _bound_fraction_bars(self, ax, u: np.ndarray) -> None:
        frac = bound_fractions(u, self.cfg)
        x = np.arange(len(frac))
        ax.bar(x, frac, color="tab:red", alpha=0.75)
        ax.set_xticks(x)
        ax.set_xticklabels(BOUND_LABELS, fontsize=7, rotation=35, ha="right")
        top = max(0.01, float(frac.max()) * 1.15) if frac.size else 1.0
        ax.set_ylim(0.0, min(1.0, top))
        for i, value in enumerate(frac):
            if value > 0.0:
                ax.text(i, value, f"{value:.1%}", ha="center", va="bottom", fontsize=5.5)
        ax.set_ylabel("fraction", fontsize=8)
        ax.set_title("latent bounds and xi saturation", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.1, axis="y")
