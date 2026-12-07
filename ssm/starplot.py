"""Plot one star's measured SED: photometry, Gaia XP, and optionally a model.

The point of this panel is that it contains **only observations** unless a
forward model is supplied.  The XP reconstruction and the photometric points are
independent measurements of the same star, so if they do not agree the problem is
in the conversions or in one of the datasets -- not in the fit.  That is the first
thing to look at, and it is why the model curve is optional.

Conversions
-----------
Photometry arrives in whatever space its catalogue reports (flux in nanomaggies,
AB magnitudes, or Vega magnitudes).  Every band is normalised to ``f_nu`` and then
converted to ``f_lambda`` **at the pivot wavelength, assuming constant f_nu across
the band**, which is the convention the AB system defines and the one that makes
the horizontal FWHM bar meaningful:

    f_lambda(lambda_p) = c f_nu / lambda_p^2 .

XP coefficients are inverted on a coarse grid -- about 1.5-2 samples per
coefficient -- with a second-difference smoothness penalty and no shape prior.
No blackbody prior is used because its amplitude depends on the star's radius and
distance, which are exactly what the plot is meant to show; with a coarse grid and
a smoothing penalty the inverse is well determined and its *scale* comes from the
data.  The penalty weight is chosen by the discrepancy principle, so the
reconstruction fits the coefficients as well as their covariance justifies and no
better.  The envelope around the curve is the linear propagation of the
coefficient covariance into wavelength space.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .config import PLOT_DIR, ModelConfig
from .filters import AB_ZERO_JY, BandSet, load_band_set
from .observables.gaia_xp import load_projection
from .surveys.base import SPACE_FLUX, SPACE_VEGA
from .xp_data import unpack_lower

log = logging.getLogger(__name__)

#: Model flux unit: 1e-16 erg s^-1 cm^-2 A^-1 == 1e-18 W m^-2 nm^-1.
FLUX_UNIT_ERG_S_CM2_AA = 1.0e-16
FLUX_UNIT_W_M2_NM = 1.0e-18

#: Bands too wide to be worth drawing as points next to XP.
SKIP_BANDS = ("gaia_G", "gaia_BP", "gaia_RP")

#: Samples per coefficient for the coarse reconstruction grid.
COARSE_PER_COEFFICIENT = 1.8

#: The wavelengths where the XP operator actually carries information, in
#: Angstrom (330-1055 nm).  Outside it the columns of ``P`` are essentially zero
#: and the inverse problem has nothing to say: a smoothing-only prior leaves the
#: flux free there, and it runs away.  The reconstruction is therefore restricted
#: to this window rather than merely penalised outside it.
XP_VALID_RANGE_ANGSTROM = (3300.0, 10550.0)


# ---------------------------------------------------------------------------
# Photometry -> f_lambda
# ---------------------------------------------------------------------------
def band_fwhm(transmission: np.ndarray, lam_angstrom: np.ndarray) -> float:
    """FWHM of a filter curve, in Angstrom (``nan`` if it never reaches half max)."""
    curve = np.asarray(transmission, dtype=float)
    if not np.any(curve > 0):
        return np.nan
    half = 0.5 * curve.max()
    above = curve >= half
    if not above.any():
        return np.nan
    idx = np.flatnonzero(above)
    return float(lam_angstrom[idx[-1]] - lam_angstrom[idx[0]])


def band_to_flambda(
    value: float,
    error: float,
    space: int,
    ab_offset: float,
    pivot_angstrom: float,
) -> Tuple[float, float]:
    """``(f_lambda, sigma)`` in the model unit, from a band's native value.

    The band is assumed to have constant ``f_nu`` across its width, so the
    conversion happens at the pivot wavelength; for a Vega catalogue the AB
    magnitude is recovered first through the band's ``ab_offset``.
    """
    import astropy.units as u

    pivot = float(pivot_angstrom) * u.AA

    if space == SPACE_FLUX:
        f_nu = float(value) * 1.0e-9 * u.Jy  # nanomaggies
        sigma_f_nu = float(error) * 1.0e-9 * u.Jy
    else:
        magnitude = float(value) + (float(ab_offset) if space == SPACE_VEGA else 0.0)
        f_nu = AB_ZERO_JY * u.Jy * 10.0 ** (-0.4 * magnitude)
        # A magnitude error is multiplicative: sigma_f/f = 0.4 ln(10) sigma_m.
        sigma_f_nu = f_nu * 0.4 * np.log(10.0) * float(error)

    flam = f_nu.to(
        u.erg / u.s / u.cm**2 / u.AA, equivalencies=u.spectral_density(pivot)
    )
    sigma = sigma_f_nu.to(
        u.erg / u.s / u.cm**2 / u.AA, equivalencies=u.spectral_density(pivot)
    )
    return float(flam.value) / FLUX_UNIT_ERG_S_CM2_AA, float(sigma.value) / FLUX_UNIT_ERG_S_CM2_AA


def photometry_points(data: Dict[str, np.ndarray], bandset: BandSet):
    """Drawable band summaries: wavelength, f_lambda, sigma, FWHM, name."""
    lam_grid = np.asarray(bandset.lam, dtype=float)
    pivot = np.asarray(bandset.pivot, dtype=float)
    space = np.asarray(bandset.space)
    ab_offset = np.asarray(bandset.ab_offset, dtype=float)
    names = list(bandset.names)
    mask = np.asarray(data["mask"], dtype=bool)

    out = {"lam_um": [], "f": [], "sigma": [], "fwhm_um": [], "name": []}
    for j in range(len(names)):
        if not mask[j] or names[j] in SKIP_BANDS:
            continue
        f, s = band_to_flambda(
            data["value"][j], data["error"][j], space[j], ab_offset[j], pivot[j]
        )
        if not np.isfinite(f) or not np.isfinite(s) or f <= 0:
            continue
        out["lam_um"].append(pivot[j] / 1.0e4)
        out["f"].append(f)
        out["sigma"].append(s)
        out["fwhm_um"].append(
            band_fwhm(np.asarray(bandset.transmission[j]), lam_grid) / 1.0e4
        )
        out["name"].append(names[j])
    return {key: np.asarray(val) for key, val in out.items()}


# ---------------------------------------------------------------------------
# XP coefficients -> coarse spectrum
# ---------------------------------------------------------------------------
@dataclass
class Reconstruction:
    lam_um: np.ndarray
    flux: np.ndarray        # model unit
    sigma: np.ndarray
    n_eff: float            # effective number of well-determined samples
    chi2: float             # whitened, per coefficient


def _resample_matrix(n_from: int, n_to: int) -> np.ndarray:
    """Linear interpolation from ``n_from`` grid points onto ``n_to``."""
    x_from = np.linspace(0.0, 1.0, n_from)
    x_to = np.linspace(0.0, 1.0, n_to)
    matrix = np.zeros((n_from, n_to))
    idx = np.clip(np.searchsorted(x_from, x_to) - 1, 0, n_from - 2)
    for k, (lo, hi) in enumerate(zip(idx, idx + 1)):
        span = x_from[hi] - x_from[lo]
        w = 0.0 if span == 0 else (x_to[k] - x_from[lo]) / span
        matrix[lo, k] = 1.0 - w
        matrix[hi, k] = w
    return matrix


def _second_difference(n: int) -> np.ndarray:
    if n < 3:
        return np.zeros((1, n))
    d = np.zeros((n - 2, n))
    rows = np.arange(n - 2)
    d[rows, rows] = 1.0
    d[rows, rows + 1] = -2.0
    d[rows, rows + 2] = 1.0
    return d


def reconstruct(
    coefficients: np.ndarray,
    packed_cholesky: np.ndarray,
    kind: str,
    *,
    coarse_per_coefficient: float = COARSE_PER_COEFFICIENT,
) -> Reconstruction:
    """Invert the coefficients to a coarse ``f_lambda`` with a smoothness prior.

    The weight is fixed by the discrepancy principle: the smallest smoothing that
    brings ``chi^2`` down to the number of coefficients, i.e. the reconstruction
    is allowed to fit exactly as well as the quoted covariance justifies.
    """
    projection = load_projection(kind)
    n_coeff = projection.n_coeff
    n_coarse = max(n_coeff + 2, int(round(coarse_per_coefficient * n_coeff)))

    factor = unpack_lower(np.asarray(packed_cholesky)[None, :], n_coeff)[0]
    # Fold the model flux unit into the operator, so the unknown is the quantity
    # the axis shows (1e-18 W m^-2 nm^-1).  Otherwise P has entries of order
    # 1e17 and every normal equation is numerically meaningless.
    lam_angstrom = np.asarray(projection.wavelength_angstrom, dtype=float)
    valid = (lam_angstrom >= XP_VALID_RANGE_ANGSTROM[0]) & (
        lam_angstrom <= XP_VALID_RANGE_ANGSTROM[1]
    )
    design = (projection.matrix[:, valid] * FLUX_UNIT_W_M2_NM) @ _resample_matrix(
        int(valid.sum()), n_coarse
    )
    whitened = np.linalg.solve(factor, design)          # L^-1 P_red
    target = np.linalg.solve(factor, np.asarray(coefficients, dtype=float))

    gram = whitened.T @ whitened
    rhs = whitened.T @ target
    smooth = _second_difference(n_coarse)
    penalty = smooth.T @ smooth

    # Condition the normal equations before anything else: ``P`` has entries of
    # order 1e17 (it maps ~1e-17 W m^-2 nm^-1 to coefficients of order one), so
    # ``gram`` spans an enormous range of magnitude and a fixed search interval
    # for mu is meaningless.  Dividing through by the mean diagonal makes mu a
    # fraction of the data's own stiffness.
    scale = float(np.mean(np.diag(gram)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    def solve(mu: float):
        system = (gram + mu * penalty) / scale
        flux = np.linalg.solve(system, rhs / scale)
        residual = target - whitened @ flux
        return flux, system, float(residual @ residual)

    # Discrepancy principle: the *least* smoothing for which the reconstruction
    # still fits no better than the quoted covariance allows.  A scan brackets the
    # crossing, then a bisection refines it; scanning first matters because chi^2
    # jumps from ~0 to very large over a narrow range of mu, and a bisection
    # started from an arbitrary interval can end on the wrong side of the jump.
    target_chi2 = float(n_coeff)
    grid = np.logspace(-12.0, 2.0, 120)
    previous = None
    bracket = None
    for mu in grid:
        flux, system, chi2 = solve(mu)
        if chi2 >= target_chi2:
            bracket = (previous, (mu, flux, system, chi2)) if previous else None
            break
        previous = (mu, flux, system, chi2)

    if bracket is None:
        fallback = solve(1e-8)
        best = previous if previous else (1e-8, *fallback)
    else:
        (lo_mu, _, _, lo_chi2), (hi_mu, hi_flux, hi_system, hi_chi2) = bracket
        best = (hi_mu, hi_flux, hi_system, hi_chi2)
        for _ in range(40):
            mid = 0.5 * (lo_mu + hi_mu)
            flux, system, chi2 = solve(mid)
            if chi2 < target_chi2:
                lo_mu, lo_chi2 = mid, chi2
                best = (mid, flux, system, chi2)
            else:
                hi_mu, hi_chi2 = mid, chi2
                best = (mid, flux, system, chi2)
            if hi_mu / lo_mu < 1.01:
                break

    mu, flux, system, chi2 = best
    # ``system`` is built on the scaled normal equations: (A/s)^-1 = s A^-1,
    # so the true inverse is the divided one.  Getting this the wrong way round
    # inflates n_eff past the number of grid points, which is how it shows up.
    inverse = np.linalg.inv(system) / scale
    covariance = inverse @ gram @ inverse            # G C G^T, linearly
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    n_eff = float(np.trace(inverse @ gram))

    lam_angstrom = np.asarray(projection.wavelength_angstrom, dtype=float)
    valid = (lam_angstrom >= XP_VALID_RANGE_ANGSTROM[0]) & (
        lam_angstrom <= XP_VALID_RANGE_ANGSTROM[1]
    )
    lam_valid = lam_angstrom[valid]
    lam_coarse = np.interp(
        np.linspace(0.0, 1.0, n_coarse),
        np.linspace(0.0, 1.0, len(lam_valid)),
        lam_valid,
    )
    return Reconstruction(
        lam_um=lam_coarse / 1.0e4,
        flux=np.maximum(flux, 1e-30),
        sigma=np.maximum(sigma, 1e-30),
        n_eff=n_eff,
        chi2=chi2 / n_coeff,
    )


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------
def _parameter_label(data: Dict[str, np.ndarray]) -> str:
    mean = np.asarray(data["prior_mean"], dtype=float)
    teff = 5000.0 * np.exp(mean[0] / 5.0)
    text = (
        rf"$T_{{\mathrm{{eff}}}} = {teff:.0f}\,\mathrm{{K}}$"
        "\n"
        rf"$\left[\mathrm{{Fe/H}}\right] = {mean[1]:+.2f}\,\mathrm{{dex}}$"
        "\n"
        rf"$\log g = {mean[2]:.2f}\,\mathrm{{dex}}$"
        "\n"
        rf"$\left[\alpha/\mathrm{{Fe}}\right] = {mean[3]:+.2f}\,\mathrm{{dex}}$"
    )
    parallax = data.get("parallax")
    error = data.get("parallax_error")
    if parallax is not None and np.isfinite(parallax):
        if error is not None and np.isfinite(error):
            text += rf"$\varpi = {parallax:.3f} \pm {error:.3f}\,\mathrm{{mas}}$"
        else:
            text += rf"$\varpi = {parallax:.3f}\,\mathrm{{mas}}$"
    return text


def plot_star(
    data: Dict[str, np.ndarray],
    *,
    ax=None,
    model: Optional[Callable] = None,
    bandset: Optional[BandSet] = None,
    title: str = "",
    show_xp: bool = True,
):
    """Draw one star's measured SED; returns ``(figure, axis)``.

    ``data`` is a per-star dict: ``value``, ``error``, ``mask``, ``parallax``,
    ``parallax_error``, ``prior_mean`` and, for XP, ``c_bp``/``chol_bp``/
    ``has_xp_bp`` and the RP equivalents.  ``model`` is optional and is called as
    ``model(ax, lam_um)`` to draw whatever forward model the caller has.
    """
    import matplotlib.pyplot as plt

    from .diagnostics import _wavelength_axis

    bandset = bandset or load_band_set()
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(7.0, 4.8))
    else:
        fig = ax.figure

    points = photometry_points(data, bandset)
    lo = hi = None
    if points["lam_um"].size:
        lo, hi = points["lam_um"].min(), points["lam_um"].max()

    single_colour = "#2166ac"
    xp_drawn = False
    for kind in ("bp", "rp"):
        if not show_xp or not bool(data.get(f"has_xp_{kind}", False)):
            continue
        rec = reconstruct(data[f"c_{kind}"], data[f"chol_{kind}"], kind)
        # One curve for the whole XP spectrum: BP and RP are two halves of the
        # same measurement, so they share a colour and a single legend entry.
        label = None if xp_drawn else r"XP ($\pm1\sigma$)"
        ax.fill_between(
            rec.lam_um,
            rec.flux - rec.sigma,
            rec.flux + rec.sigma,
            color=single_colour, alpha=0.25, lw=0, zorder=1,
        )
        ax.plot(
            rec.lam_um, rec.flux, color=single_colour, lw=1.3, zorder=2,
            label=label,
        )
        xp_drawn = True
        lo = rec.lam_um.min() if lo is None else min(lo, rec.lam_um.min())
        hi = rec.lam_um.max() if hi is None else max(hi, rec.lam_um.max())

    if points["lam_um"].size:
        ax.errorbar(
            points["lam_um"], points["f"], yerr=points["sigma"],
            fmt="o", ms=3.5, color="k", ecolor="k", elinewidth=1.3,
            capsize=2.5, capthick=1.3, zorder=4, label="photometry",
        )
        for x, f, width in zip(points["lam_um"], points["f"], points["fwhm_um"]):
            if not np.isfinite(width):
                continue
            ax.plot([x - 0.5 * width, x + 0.5 * width], [f, f],
                    color="0.25", lw=1.0, zorder=3)

    if model is not None:
        lam_model_um = np.linspace(lo, hi, 800) if lo else None
        if lam_model_um is not None:
            model(ax, lam_model_um)

    if lo is not None and hi is not None:
        _wavelength_axis(ax, max(lo / 1.02, 0.28), min(hi * 1.02, 12.0))
    ax.set_yscale("log")
    ax.set_ylim(bottom=None)
    ax.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    ax.set_ylabel(
        r"$f_\lambda$ [$10^{-18}$ W m$^{-2}$ nm$^{-1}$]", fontsize=8
    )
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2, which="both", lw=0.4)
    ax.text(
        0.03, 0.97, _parameter_label(data), transform=ax.transAxes,
        va="top", ha="left", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
    )
    if title:
        ax.set_title(title, fontsize=8)
    if own_figure:
        fig.tight_layout()
    return fig, ax


def star_data(obs: Dict[str, np.ndarray], index: int) -> Dict[str, np.ndarray]:
    """The per-star slice of the observation table that :func:`plot_star` wants."""
    out = {}
    for key in (
        "value", "error", "mask", "parallax", "parallax_error", "prior_mean",
        "c_bp", "chol_bp", "has_xp_bp", "c_rp", "chol_rp", "has_xp_rp",
    ):
        if key in obs:
            out[key] = np.asarray(obs[key][index])
    return out
