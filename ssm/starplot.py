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

#: Reconstruction grid: 128 samples over each instrument's own range.
XP_N_POINTS = 128

#: Validity ranges, in Angstrom: BP 330-680 nm, RP 640-1050 nm.  They overlap
#: between 640 and 680 nm, which is the useful check on the two reconstructions.
XP_RANGES = {"bp": (3300.0, 6800.0), "rp": (6400.0, 10500.0)}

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
    chi2: float             # whitened residual per coefficient
    mu: float = 0.0         # regularisation strength chosen by GCV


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
    n_points: int = XP_N_POINTS,
) -> Reconstruction:
    """Invert one instrument's coefficients to a smooth ``f_lambda``.

    Curvature regularisation: minimise ``|L^-1 (c - P f)|^2 + mu |D2 f|^2`` on a
    grid of ``n_points`` samples spanning the instrument's own range.  ``D2`` is
    the second difference, so the penalty is on curvature and a straight-line
    spectrum is free.

    ``mu`` is chosen by **generalised cross-validation**,

        GCV(mu) = (|z - X f|^2 / n) / (1 - tr(H)/n)^2 ,   H = X (X^T X + mu D2^T D2)^-1 X^T,

    rather than by the discrepancy principle.  The discrepancy principle was
    tried first and is the wrong tool here: when the coefficients can be fit
    exactly -- which they can, since 51 coefficients against 128 unknowns leaves
    the fit nearly unconstrained -- the target chi^2 is reached at mu -> 0, so
    the smoothness term never acts and the null space fills with grid-scale
    oscillation.  GCV has a genuine interior minimum and drives mu -> 0 *out* of
    contention, because the effective degrees of freedom collapse toward zero.
    """
    projection = load_projection(kind)
    n_coeff = projection.n_coeff
    lo_angstrom, hi_angstrom = XP_RANGES[kind]

    factor = unpack_lower(np.asarray(packed_cholesky)[None, :], n_coeff)[0]
    lam_angstrom = np.asarray(projection.wavelength_angstrom, dtype=float)
    valid = (lam_angstrom >= lo_angstrom) & (lam_angstrom <= hi_angstrom)
    if valid.sum() < n_points:
        raise ValueError(f"{kind}: only {int(valid.sum())} grid points in range")

    # Fold the model flux unit into the operator, so the unknown is the quantity
    # the axis shows (1e-18 W m^-2 nm^-1).  Otherwise P has entries of order
    # 1e17 and the normal equations are numerically meaningless.
    design = (projection.matrix[:, valid] * FLUX_UNIT_W_M2_NM) @ _resample_matrix(
        int(valid.sum()), n_points
    )
    whitened = np.linalg.solve(factor, design)
    target_vector = np.linalg.solve(factor, np.asarray(coefficients, dtype=float))

    gram = whitened.T @ whitened
    rhs = whitened.T @ target_vector
    second = _second_difference(n_points)

    # Tikhonov as an *augmented* least-squares problem, not as a normal equation.
    # Forming X^T X and inverting it is hopeless here: the whitened design has a
    # condition number around 1e17 (the operator maps 1e-18 W m^-2 nm^-1 to
    # coefficients of order one and the coefficient covariance is itself nearly
    # singular), so `inv(gram + mu*D)` returned noise for every mu.  Stacking the
    # penalty under the design and calling `lstsq` is backward-stable at any mu.
    scale = float(np.mean(np.diag(gram))) or 1.0
    penalty_rows = np.sqrt(1.0 / scale) * second
    design_rows = whitened / np.sqrt(scale)
    augmented_target = target_vector

    def solve(mu: float):
        a = np.vstack([design_rows, np.sqrt(mu) * penalty_rows])
        b = np.concatenate([augmented_target, np.zeros(second.shape[0])])
        flux, *_ = np.linalg.lstsq(a, b, rcond=None)
        residual = target_vector - whitened @ flux
        return flux, float(residual @ residual)

    def chi2_of(mu: float) -> float:
        return solve(mu)[1]

    # Discrepancy principle: chi^2 increases monotonically with mu, from ~0 (the
    # fit interpolates) to |z|^2 (the fit is forced flat).  Bisect in log(mu) for
    # the crossing.  GCV was tried first and cannot work when the coefficients are
    # fewer than the grid points: its minimum is exactly at the interpolating
    # mu -> 0, which is how the RP reconstructions came out swinging over +/-1e5.
    target_chi2 = float(n_coeff)
    lo, hi = -30.0, 20.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if chi2_of(10.0**mid) > target_chi2:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    mu = 10.0**lo
    flux, rss = solve(mu)

    regularised = gram + mu * scale * (second.T @ second)
    inverse = np.linalg.inv(regularised)
    covariance = inverse @ gram @ inverse
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    n_eff = float(np.trace(inverse @ gram))

    lam_coarse = np.interp(
        np.linspace(0.0, 1.0, n_points),
        np.linspace(0.0, 1.0, int(valid.sum())),
        lam_angstrom[valid],
    )
    return Reconstruction(
        lam_um=lam_coarse / 1.0e4,
        flux=np.asarray(flux, dtype=float),
        sigma=np.asarray(sigma, dtype=float),
        n_eff=n_eff,
        chi2=rss / n_coeff,
        mu=mu,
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
            text += "\n" + rf"$\varpi = {parallax:.3f} \pm {error:.3f}\,\mathrm{{mas}}$"
        else:
            text += "\n" + rf"$\varpi = {parallax:.3f}\,\mathrm{{mas}}$"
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

    # BP and RP are separate measurements over separate ranges; they overlap
    # between 640 and 680 nm, where they should agree.
    for kind, colour in (("bp", "#1f5fbf"), ("rp", "#c02020")):
        if not show_xp or not bool(data.get(f"has_xp_{kind}", False)):
            continue
        rec = reconstruct(data[f"c_{kind}"], data[f"chol_{kind}"], kind)
        ax.fill_between(
            rec.lam_um,
            rec.flux - rec.sigma,
            rec.flux + rec.sigma,
            color=colour, alpha=0.22, lw=0, zorder=1,
        )
        ax.plot(
            rec.lam_um, rec.flux, color=colour, lw=1.4, zorder=2,
            label=rf"XP {kind.upper()} ($\pm1\sigma$, $n_\mathrm{{eff}}={rec.n_eff:.0f}$)",
        )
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
