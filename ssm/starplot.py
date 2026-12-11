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

#: Default curvature damping on ``ln f``, per instrument.  Scale-free by
#: construction: the penalty is a squared fractional change, so the same value
#: means the same thing for a bright and a faint star and at every wavelength.
#: Provisional -- to be calibrated by measurement, not by the discrepancy
#: principle (on real stars that target is only reachable by a spectrum that
#: oscillates through zero, because the archive covariance is optimistic about
#: shape).
XP_EPS_DEFAULT = {"bp": 1.0, "rp": 10.0}

#: Default slope damping on ``ln f``, per instrument, same units.
#: Curvature alone cannot suppress every mode we dislike: a straight line has
#: zero curvature, so directions the coefficients barely constrain are free to
#: slide, and the two endpoints each appear in only one second difference.  A
#: first difference touches every point, so a small slope weight pins those modes
#: without competing with the curvature term where curvature applies.
XP_SLOPE_DEFAULT = {"bp": 1.0e-2, "rp": 1.0e-2}

#: The affine constant is switched by ``ModelConfig.xp_use_offset``, shared with
#: the training likelihood so that the fit and the panels use the same forward
#: model.  It defaults to False: the constant belongs to simulated coefficient
#: space, but the archive's coefficients never received that correction (see
#: ``scripts/xp_correction_coverage.py``), so subtracting it would insert a
#: spurious constant into every coefficient.

#: Tikhonov weight of the Gaia DR4 external-calibration pseudo-inverse, per
#: instrument, exactly as published.  **Not interchangeable with
#: ``XP_EPS_DEFAULT``**: that weight multiplies a second difference of ``ln f``
#: and so is scale-free, whereas this one multiplies ``|f|^2`` and therefore has
#: units of inverse flux squared.  It is only meaningful because the model flux
#: unit is fixed (1e-18 W m^-2 nm^-1); in that unit the two weights happen to be
#: of the same order, which is what makes the comparison informative.
TIKHONOV_EPS_DEFAULT = {"bp": 0.017, "rp": 0.042}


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
        # A nanomaggy is 1e-9 maggies and a maggy is 3631 Jy (AB zero point).
        f_nu = float(value) * 1.0e-9 * AB_ZERO_JY * u.Jy
        sigma_f_nu = float(error) * 1.0e-9 * AB_ZERO_JY * u.Jy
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
    mu: float = 0.0         # curvature weight actually used
    nu: float = 0.0         # slope weight actually used
    iterations: int = 0     # Gauss-Newton steps taken


def _second_difference(n: int) -> np.ndarray:
    if n < 3:
        return np.zeros((1, n))
    d = np.zeros((n - 2, n))
    rows = np.arange(n - 2)
    d[rows, rows] = 1.0
    d[rows, rows + 1] = -2.0
    d[rows, rows + 2] = 1.0
    return d


def _first_difference(n: int) -> np.ndarray:
    """Forward differences, ``(n-1, n)``.

    Every grid point appears in at least one row, including both endpoints --
    unlike a second difference, where the first and last value each appear only
    once and are therefore barely constrained.
    """
    if n < 2:
        return np.zeros((1, n))
    d = np.zeros((n - 1, n))
    rows = np.arange(n - 1)
    d[rows, rows] = -1.0
    d[rows, rows + 1] = 1.0
    return d


def covariance_whitening(packed_cholesky: np.ndarray, n_coeff: int) -> np.ndarray:
    """``W`` with ``W^T W = C^-1``, from the packed per-star factor.

    ``C`` is whitened through a floored eigendecomposition rather than through
    ``L^-1`` directly: the published correlations are strongly degenerate (the
    covariance condition number reaches ~1e17), so ``L^-1`` amplifies the near-null
    directions by orders of magnitude and turns round-off into signal.  The floor
    is relative, at ``1e-8`` of the largest eigenvalue.
    """
    factor = unpack_lower(np.asarray(packed_cholesky)[None, :], n_coeff)[0]
    covariance_matrix = factor @ factor.T
    values, vectors = np.linalg.eigh(covariance_matrix)
    floor = max(float(values.max()), 1e-300) * 1e-8
    return (vectors / np.sqrt(np.maximum(values, floor))).T


_OPERATOR_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_operator(kind: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """This instrument's operator: ``(matrix, offset, wavelength_angstrom)``.

    A thin wrapper over :func:`ssm.xp_projection.build_or_load_operator`, which
    keeps a disk cache keyed on the request and verifies the stored arrays
    against it before they are used.  Also memoised in-process, because a panel
    asks for each instrument once per star.
    """
    if kind in _OPERATOR_CACHE:
        return _OPERATOR_CACHE[kind]

    from .xp_projection import build_or_load_operator

    operator = build_or_load_operator(kind)
    _OPERATOR_CACHE[kind] = operator
    return operator


_SOLVER = None

#: Relative diagonal inflation applied to the covariance before whitening.  The
#: published correlations are degenerate enough that a floored eigendecomposition
#: is not always enough, and a covariance that collapses to zero along a
#: direction makes the design matrix so badly scaled that the SVD grinds.  Adding
#: ``1e-6 c_i^2`` to the diagonal leaves a well-determined covariance untouched
#: while keeping a degenerate one invertible.
_JITTER = 1.0e-6

#: Absolute diagonal floor, added alongside the relative term.  A coefficient that
#: is exactly zero gets no relative inflation, so its variance would stay zero and
#: the whitening would still blow up along that direction.
_JITTER_ABS = 1.0e-12

#: Fixed Gauss-Newton budget.  A fixed count keeps the whole solve inside one
#: compiled kernel; the step is safeguarded by a backtracking line search.
#:
#: Both numbers used to be far too small (12 steps, 6 halvings), and the failure
#: was silent: on a bright star the loop ran out of halvings after two iterations
#: at the lowest smoothing weight and returned that point as if it were the
#: answer, so ``chi2/n`` *rose* as the damping was weakened (0.008 -> 0.016).
#: Measured on real stars, a cold start needs 23 to 126 steps to converge, and the
#: first step is rejected at every iteration, so a 1/32 step ceiling is not enough
#: reduction either.  The count is now generous and the loop exits as soon as the
#: step stops moving, reporting how many steps it actually used.  Because the
#: exit is a ``while_loop`` test rather than an unrolled count, the ceiling costs
#: nothing when a solve converges early -- the median is 16 steps, and the worst
#: case seen on the plotted stars is 195.
_GN_ITERATIONS = 400
_GN_HALVINGS = 12

#: Stop when a step moves ``ln f`` by less than this, or when it buys less than
#: ``_GN_GAIN`` of the objective: near a flat ridge the step can stay larger than
#: any sane distance tolerance while improving the objective by no more than
#: round-off, and crawling for the rest of the budget is not convergence.
_GN_TOLERANCE = 1.0e-9
_GN_GAIN = 1.0e-12


def _unpack_factor(packed, n_coeff: int):
    """``(n_coeff, n_coeff)`` lower Cholesky factor, in JAX."""
    import jax.numpy as jnp

    rows, cols = np.tril_indices(n_coeff)
    zeros = jnp.zeros((n_coeff, n_coeff), dtype=jnp.float64)
    return zeros.at[jnp.asarray(rows), jnp.asarray(cols)].set(jnp.asarray(packed))


def _x64():
    """Context manager: double precision **inside the block only**.

    The matrices are tiny so the GPU cost is nil, and float32 would give up most
    of the dynamic range that the whitening needs.  It must not be a global
    switch: this module is also called from inside the training loop (the star
    panels), and flipping ``jax_enable_x64`` there would silently turn the whole
    run into float64.
    """
    import jax

    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64  # older JAX

    return enable_x64()


def _jitted_solver():
    """The reconstruction kernel, compiled once and reused.

    It is traced and called under :func:`_x64`, so it is a double-precision
    kernel whatever the rest of the process is doing.
    """
    global _SOLVER
    if _SOLVER is not None:
        return _SOLVER

    import jax
    import jax.numpy as jnp

    @jax.jit
    def solve(coefficients, packed, matrix, offset, curvature, slope_op, eps, nu,
              jitter, jitter_abs):
        n_coeff, n_points = matrix.shape

        # Covariance, inflated on the diagonal, and its whitening.
        factor = _unpack_factor(packed, n_coeff)
        covariance = factor @ factor.T
        inflation = jitter * coefficients ** 2 + jitter_abs
        covariance = covariance + inflation[:, None] * jnp.eye(n_coeff)
        values, vectors = jnp.linalg.eigh(covariance)
        floor = jnp.maximum(jnp.max(values), 1e-300) * 1e-8
        whitening = (vectors / jnp.sqrt(jnp.maximum(values, floor))).T

        design = whitening @ (matrix * FLUX_UNIT_W_M2_NM)
        target = whitening @ (coefficients - offset)
        scale = jnp.linalg.norm(design)
        a_matrix = design / scale
        b_vector = target / scale
        weight_c = jnp.sqrt(eps)
        weight_s = jnp.sqrt(nu)

        # Start from the least-squares straight line, as before.
        basis = jnp.stack(
            [jnp.ones(n_points), jnp.linspace(-1.0, 1.0, n_points)], axis=1
        )
        projected = a_matrix @ basis
        gram = projected.T @ projected + 1e-12 * jnp.eye(2)
        line = jnp.linalg.solve(gram, projected.T @ b_vector)
        fitted_line = basis @ line
        amplitude = 1e-2 * jnp.max(jnp.abs(fitted_line), initial=0.0)
        state = jnp.log(jnp.maximum(fitted_line, jnp.maximum(amplitude, 1e-300)))

        def objective(x):
            flux = jnp.exp(x)
            residual = a_matrix @ flux - b_vector
            d2 = curvature @ x
            d1 = slope_op @ x
            return residual @ residual + eps * (d2 @ d2) + nu * (d1 @ d1)

        def augmented_at(flux, x):
            return jnp.concatenate(
                [
                    a_matrix * flux,
                    weight_c * curvature,
                    weight_s * slope_op,
                ],
                axis=0,
            ), jnp.concatenate(
                [
                    b_vector - a_matrix @ flux,
                    -weight_c * (curvature @ x),
                    -weight_s * (slope_op @ x),
                ]
            )

        def truncated_solve(augmented, rhs):
            u, s, vt = jnp.linalg.svd(augmented, full_matrices=False)
            tolerance = s[0] * max(augmented.shape) * jnp.finfo(jnp.float64).eps
            inv_s = jnp.where(s > tolerance, 1.0 / jnp.maximum(s, tolerance), 0.0)
            return u, s, vt, vt.T @ (inv_s * (u.T @ rhs))

        current = objective(state)
        # The outer loop is a ``while_loop``, not an unrolled ``range``: the row
        # count grows with the budget, and unrolling 200 steps x 12 halvings makes
        # a graph that costs minutes to compile for a problem this small.  A
        # ``while_loop`` traces the body once and genuinely stops when the step no
        # longer moves, so the budget is a ceiling rather than a cost.
        carry = (
            state,                                    # ln f
            current,                                  # objective there
            jnp.zeros(n_points, dtype=jnp.float64),    # last step direction
            jnp.zeros((), dtype=jnp.int32),            # steps used
            jnp.asarray(False),                        # converged
            jnp.zeros((), dtype=jnp.int32),            # steps attempted
        )

        def keep_going(loop):
            return jnp.logical_and(
                loop[5] < _GN_ITERATIONS, jnp.logical_not(loop[4])
            )

        def advance(loop):
            state, current, _, used, _, attempted = loop
            augmented, rhs = augmented_at(jnp.exp(state), state)
            _, _, _, delta = truncated_solve(augmented, rhs)

            previous = state
            before = current
            step = jnp.asarray(1.0)
            accepted = jnp.asarray(False)
            for _ in range(_GN_HALVINGS):
                candidate = state + step * delta
                value = objective(candidate)
                better = (value < current) & jnp.logical_not(accepted)
                state = jnp.where(better, candidate, state)
                current = jnp.where(better, value, current)
                accepted = jnp.logical_or(accepted, better)
                step = jnp.where(better, step, 0.5 * step)

            # No descent anywhere along the ladder means a stationary point to
            # within the halvings available, which is as converged as this gets;
            # a gain at the level of round-off means the same thing more slowly.
            gain = before - current
            settled = jnp.logical_or(
                jnp.logical_not(accepted),
                jnp.logical_or(
                    jnp.linalg.norm(state - previous) < _GN_TOLERANCE,
                    gain <= _GN_GAIN * jnp.maximum(jnp.abs(current), 1e-300),
                ),
            )
            return (state, current, delta, used + 1, settled, attempted + 1)

        state, current, _, used, _, _ = jax.lax.while_loop(
            keep_going, advance, carry
        )

        flux = jnp.exp(state)

        # Statistics at the solution, from the linearised system.
        augmented, _ = augmented_at(flux, state)
        u, s, vt, _ = truncated_solve(augmented, jnp.zeros(augmented.shape[0]))
        data_rows = u[:n_coeff, :]
        n_eff = jnp.sum(data_rows * data_rows)
        sensitivity = (vt.T * jnp.where(
            s > s[0] * max(augmented.shape) * jnp.finfo(jnp.float64).eps,
            1.0 / jnp.maximum(s, s[0] * max(augmented.shape) * jnp.finfo(jnp.float64).eps),
            0.0,
        )) @ data_rows.T / scale
        sigma = flux * jnp.sqrt(
            jnp.maximum(jnp.einsum("ij,ij->i", sensitivity, sensitivity), 0.0)
        )

        residual = a_matrix @ flux - b_vector
        rss = (residual @ residual) * scale * scale
        return flux, sigma, n_eff, rss / n_coeff, used

    _SOLVER = solve
    return solve


def reconstruct(
    coefficients: np.ndarray,
    packed_cholesky: np.ndarray,
    operator: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    eps: Optional[float] = None,
    slope: Optional[float] = None,
    use_offset: Optional[bool] = None,
    label: str = "xp",
) -> Reconstruction:
    """Invert one instrument's coefficients on its operator grid.

    ``operator`` is ``(matrix, offset, wavelength_angstrom)``, from
    :func:`ssm.xp_projection.build_operator` or :func:`load_operator`.

    The fitted parameter is ``x = ln f`` and the objective is

        | L_C^-1 (P e^x - c + c0) |^2  +  mu | D2 x |^2  +  nu | D1 x |^2 ,

    solved by Gauss-Newton in JAX (see :func:`_jitted_solver`), with each step an
    augmented least-squares problem solved through a truncated SVD -- ``A^T A`` is
    never formed, because ``A`` has condition number ~3e9 and its normal equations
    in double precision are round-off.  Steps are halved until the true objective
    decreases.  The covariance is inflated by ``1e-6 c_i^2`` on the diagonal
    before whitening (see ``_JITTER``).

    ``use_offset`` selects whether the operator's affine constant is subtracted.
    It defaults to ``ModelConfig().xp_use_offset``, which is ``False``: the
    constant belongs to simulated coefficient space, and the archive's
    coefficients do not carry it.
    """
    matrix, offset, lam_angstrom = operator
    n_coeff, n_points = matrix.shape

    if use_offset is None:
        use_offset = ModelConfig().xp_use_offset
    if not use_offset:
        offset = np.zeros_like(offset)
    if eps is None:
        eps = XP_EPS_DEFAULT.get(label, 1.0)
    if slope is None:
        slope = XP_SLOPE_DEFAULT.get(label, 1.0e-2)

    import jax.numpy as jnp

    solve = _jitted_solver()
    with _x64():
        flux, sigma, n_eff, chi2, used = solve(
            jnp.asarray(coefficients, dtype=jnp.float64),
            jnp.asarray(packed_cholesky, dtype=jnp.float64),
            jnp.asarray(matrix, dtype=jnp.float64),
            jnp.asarray(offset, dtype=jnp.float64),
            jnp.asarray(_second_difference(n_points), dtype=jnp.float64),
            jnp.asarray(_first_difference(n_points), dtype=jnp.float64),
            jnp.asarray(float(eps), dtype=jnp.float64),
            jnp.asarray(float(slope), dtype=jnp.float64),
            jnp.asarray(_JITTER, dtype=jnp.float64),
            jnp.asarray(_JITTER_ABS, dtype=jnp.float64),
        )
        flux = np.asarray(flux)
        sigma = np.asarray(sigma)
        chi2 = float(chi2)
        n_eff = float(n_eff)
        iterations = int(used)

    failed = not np.all(np.isfinite(flux)) or chi2 > 1.0e4
    if failed:
        log.warning("%s: reconstruction failed (chi2/n = %.3g)", label, chi2)
    elif iterations >= _GN_ITERATIONS:
        # The step never settled: this answer is one iteration short, not a
        # converged one.  Worth saying out loud -- the panels once showed a
        # chi2 that rose with weaker damping precisely because nobody noticed.
        log.warning(
            "%s: Gauss-Newton used the whole budget (%d steps); not converged",
            label, iterations,
        )
    return Reconstruction(
        lam_um=lam_angstrom / 1.0e4,
        flux=np.full(n_points, np.nan) if failed else flux,
        sigma=np.full(n_points, np.nan) if failed else sigma,
        n_eff=n_eff,
        chi2=chi2,
        mu=float(eps),
        nu=float(slope),
        iterations=iterations,
    )


#: Instrument -> (digest of P, H).  ``H`` depends only on the operator and the
#: weight, so it is built once per process and reused for every star.
_TIKHONOV_CACHE: Dict[Tuple[float, bytes], np.ndarray] = {}


def tikhonov_inverse(operator, eps) -> np.ndarray:
    """``H`` such that ``f = H c`` minimises ``|P f - c|^2 + eps |f|^2``.

    One matrix per instrument, identical for every star and independent of the
    per-star covariance: this is the DR4 external-calibration construction, and
    the reason its bias is the same for a bright and a faint star rather than
    following each star's own uncertainties.

    Computed through the SVD of ``P``, not as ``(P^T P + eps I)^-1 P^T``.  The two
    agree exactly for ``eps > 0``, but forming ``P^T P`` squares a condition
    number of ~1e9, which costs half of the available double-precision digits.
    With ``P = U S V^T`` the solution is ``V diag(s / (s^2 + eps)) U^T``, which is
    also the minimum-norm member of the solution set.

    The cache is keyed on the operator's own bytes rather than on ``label``: the
    label is a convenience, and two operators that differ but share a shape must
    not share an inverse.
    """
    import hashlib

    matrix = np.ascontiguousarray(np.asarray(operator[0], dtype=float))
    digest = hashlib.blake2b(matrix.tobytes(), digest_size=8).digest()
    key = (float(eps), digest)
    cached = _TIKHONOV_CACHE.get(key)
    if cached is not None:
        return cached

    u, s, vt = np.linalg.svd(matrix * FLUX_UNIT_W_M2_NM, full_matrices=False)
    inverse = (vt.T * (s / (s * s + float(eps)))) @ u.T
    _TIKHONOV_CACHE[key] = inverse
    return inverse


def tikhonov_reconstruct(
    coefficients: np.ndarray,
    packed_cholesky: np.ndarray,
    operator: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    eps: Optional[float] = None,
    use_offset: Optional[bool] = None,
    label: str = "xp",
) -> Reconstruction:
    """The DR4 pseudo-inverse spectrum, and the ``chi2/n`` it achieves.

    No error estimate is propagated (``sigma`` is ``nan``) and there is no
    effective-sample count: this solution has neither, which is one of its
    drawbacks.  ``chi2/n`` is computed the same way as for
    :func:`reconstruct` -- through the star's covariance -- so the two numbers are
    directly comparable, even though the covariance plays no part in producing
    this curve.
    """
    matrix, offset, lam_angstrom = operator
    n_coeff, n_points = matrix.shape

    if use_offset is None:
        use_offset = ModelConfig().xp_use_offset
    if not use_offset:
        offset = np.zeros_like(offset)
    if eps is None:
        eps = TIKHONOV_EPS_DEFAULT.get(label, 0.0)

    target = np.asarray(coefficients, dtype=float) - offset
    flux = tikhonov_inverse(operator, eps) @ target

    residual = (np.asarray(matrix, dtype=float) * FLUX_UNIT_W_M2_NM) @ flux - target
    whitened = covariance_whitening(packed_cholesky, n_coeff) @ residual
    return Reconstruction(
        lam_um=lam_angstrom / 1.0e4,
        flux=flux,
        sigma=np.full(n_points, np.nan),
        n_eff=float("nan"),
        chi2=float(whitened @ whitened / n_coeff),
        mu=float(eps),
        nu=0.0,
        iterations=0,
    )


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------

def band_ab_magnitude(data: Dict[str, np.ndarray], bandset: BandSet, name: str):
    """``(mag, error)`` of a band in AB magnitudes, or ``None`` if unmeasured.

    The catalogue may report the band as a flux (nanomaggies), an AB magnitude or
    a Vega magnitude; all three are normalised to AB here so the panel can quote
    a single, well-defined number.
    """
    names = list(bandset.names)
    if name not in names:
        return None
    j = names.index(name)
    if not bool(np.asarray(data["mask"])[j]):
        return None
    space = int(np.asarray(bandset.space)[j])
    offset = float(np.asarray(bandset.ab_offset)[j])
    value = float(np.asarray(data["value"])[j])
    error = float(np.asarray(data["error"])[j])
    if space == SPACE_FLUX:
        if value <= 0 or not np.isfinite(value):
            return None
        f_nu = value * 1.0e-9            # nanomaggies -> Jy
        magnitude = -2.5 * np.log10(f_nu / AB_ZERO_JY)
        return magnitude, 0.4 * np.log(10.0) * error / value
    if space == SPACE_VEGA:
        return value + offset, error
    return value, error

def _parameter_label(data: Dict[str, np.ndarray], bandset: BandSet) -> str:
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
    usable = bool(data.get("use_parallax", True))
    if parallax is not None and np.isfinite(parallax) and usable and parallax != 0.0:
        if error is not None and np.isfinite(error):
            text += "\n" + rf"$\varpi = {parallax:.3f} \pm {error:.3f}\,\mathrm{{mas}}$"
        else:
            text += "\n" + rf"$\varpi = {parallax:.3f}\,\mathrm{{mas}}$"
    g_band = band_ab_magnitude(data, bandset, "gaia_G")
    if g_band is not None:
        # Gaia quotes its internal precision for G, which is a few tenths of a
        # millimagnitude; show enough digits that the error is not printed as 0.00.
        decimals = 3 if g_band[1] < 0.01 else 2
        text += (
            "\n"
            + rf"$G = {g_band[0]:.{decimals}f} \pm {g_band[1]:.{decimals}f}\,\mathrm{{mag}}$"
        )
    return text


def coefficient_zscores(data: Dict[str, np.ndarray], kind: str, rec: "Reconstruction") -> np.ndarray:
    """``z_i = (c_i - (P f)_i) / sigma_i`` for one instrument.

    The recovered spectrum is projected back into coefficient space, the residual
    is taken against the measured coefficients, and each is divided by the
    standard deviation the archive claims for it.  With no regularisation every
    z-score would be zero; whatever is left is what the prior is pulling on.

    ``sigma_i`` is the diagonal of the published covariance, rebuilt from its
    packed Cholesky factor, so it is the uncertainty the data actually quote --
    not the inflated one the solver uses.
    """
    coefficients = np.asarray(data[f"c_{kind}"], dtype=float)
    factor = unpack_lower(
        np.asarray(data[f"chol_{kind}"], dtype=float)[None, :], coefficients.size
    )[0]
    sigma = np.sqrt(np.maximum(np.einsum("ij,ij->i", factor, factor), 1e-300))

    matrix, offset, _ = load_operator(kind)
    if not ModelConfig().xp_use_offset:
        offset = np.zeros_like(offset)
    predicted = matrix @ (np.asarray(rec.flux, dtype=float) * FLUX_UNIT_W_M2_NM) + offset
    return (coefficients - predicted) / sigma


def _draw_zscores(axis, series) -> None:
    """Stems from zero for each instrument, stacked along one index axis."""
    start = 0
    boundaries = []
    for colour, label, z in series:
        index = np.arange(start, start + z.size)
        finite = np.isfinite(z)
        axis.vlines(index[finite], 0.0, z[finite], color=colour, lw=0.8, alpha=0.9)
        axis.plot(index[finite], z[finite], ".", ms=2.6, color=colour, label=label)
        start += z.size
        boundaries.append(start - 0.5)

    axis.axhline(0.0, color="k", lw=0.8, ls=":")
    for boundary in boundaries[:-1]:
        axis.axvline(boundary, color="0.6", lw=0.7, ls="--")
    axis.set_xlim(-1.0, start)
    axis.set_xlabel("coefficient index  (BP then RP)", fontsize=7)
    axis.set_ylabel(r"$(c_i - (P\hat f)_i)/\sigma_i$", fontsize=7)
    axis.tick_params(labelsize=6.5)
    axis.grid(alpha=0.2, lw=0.4)


def plot_star(
    data: Dict[str, np.ndarray],
    *,
    ax=None,
    model: Optional[Callable] = None,
    bandset: Optional[BandSet] = None,
    title: str = "",
    show_xp: bool = True,
    show_z: bool = True,
    reconstructions: Optional[Dict[str, "Reconstruction"]] = None,
    tikhonov: Optional[Dict[str, "Reconstruction"]] = None,
    survey_styles: Optional[Dict[str, Tuple[str, str]]] = None,
):
    """Draw one star's measured SED; returns ``(figure, axis)``.

    ``data`` is a per-star dict: ``value``, ``error``, ``mask``, ``parallax``,
    ``parallax_error``, ``prior_mean`` and, for XP, ``c_bp``/``chol_bp``/
    ``has_xp_bp`` and the RP equivalents.  ``model`` is optional and is called as
    ``model(ax, lam_um)`` to draw whatever forward model the caller has.

    ``reconstructions`` optionally supplies already-solved curves keyed by
    instrument (``"bp"``, ``"rp"``); pass them to guarantee that what the panel
    shows is exactly what the caller measured, and to solve each star once.

    ``tikhonov`` optionally supplies the DR4 pseudo-inverse curve for the same
    instruments, drawn in a neighbouring hue at 70% opacity: no error band (that
    solution has none) and no band fill, so only the line is compared. Where that
    curve goes negative it simply disappears from the logarithmic axis, which is
    itself worth seeing.

    ``survey_styles`` optionally maps a survey key (the part of a band name before
    the underscore, e.g. ``"twomass"``) to ``(colour, marker)``; the photometry is
    then drawn one survey at a time, so that two surveys' measurements of the same
    band can be told apart.  Surveys not in the mapping are drawn in black.

    When the figure is created here, a lower panel one third of the main height
    shows the coefficient z-scores -- how hard the regularisation is pulling on
    each coefficient.  ``show_z=False`` suppresses it.
    """
    import matplotlib.pyplot as plt

    from .diagnostics import _wavelength_axis

    bandset = bandset or load_band_set()
    own_figure = ax is None
    zaxis = None
    if own_figure:
        if show_z:
            fig, (ax, zaxis) = plt.subplots(
                2, 1, figsize=(7.0, 6.4),
                gridspec_kw={"height_ratios": [3, 1], "hspace": 0.38},
            )
        else:
            fig, ax = plt.subplots(figsize=(7.0, 4.8))
    else:
        fig = ax.figure

    points = photometry_points(data, bandset)
    lo = hi = None
    if points["lam_um"].size:
        lo, hi = points["lam_um"].min(), points["lam_um"].max()

    # BP and RP are separate measurements over separate ranges; they overlap
    # between 640 and 680 nm, where they should agree.
    solved: Dict[str, "Reconstruction"] = {}
    for kind, colour in (("bp", "#1f5fbf"), ("rp", "#c02020")):
        if not show_xp or not bool(data.get(f"has_xp_{kind}", False)):
            continue
        supplied = (reconstructions or {}).get(kind)
        rec = (
            supplied
            if supplied is not None
            else reconstruct(
                data[f"c_{kind}"], data[f"chol_{kind}"], load_operator(kind), label=kind
            )
        )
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
        solved[kind] = rec

    for kind, shade in (("bp", "#7a4fc0"), ("rp", "#d9791f")):
        alternative = (tikhonov or {}).get(kind)
        if alternative is None:
            continue
        ax.plot(
            alternative.lam_um, alternative.flux, color=shade, lw=1.2,
            alpha=0.7, zorder=2,
            label=rf"Tikhonov {kind.upper()} ($\epsilon={alternative.mu:g}$)",
        )

    if points["lam_um"].size:
        surveys = np.array([str(n).split("_")[0] for n in points["name"]])
        groups = (
            [("", np.ones(len(surveys), dtype=bool))]
            if survey_styles is None
            else [(key, surveys == key) for key in dict.fromkeys(surveys)]
        )
        for key, sel in groups:
            colour, marker = (survey_styles or {}).get(key, ("k", "o"))
            ax.errorbar(
                points["lam_um"][sel], points["f"][sel], yerr=points["sigma"][sel],
                fmt=marker, ms=3.8, color=colour, ecolor=colour, elinewidth=1.3,
                capsize=2.5, capthick=1.3, zorder=4,
                label=(key or "photometry") if survey_styles else "photometry",
            )
            for x, f, width in zip(
                points["lam_um"][sel], points["f"][sel], points["fwhm_um"][sel]
            ):
                if not np.isfinite(width):
                    continue
                ax.plot([x - 0.5 * width, x + 0.5 * width], [f, f],
                        color=colour if survey_styles else "0.25",
                        alpha=0.8 if survey_styles else 1.0, lw=1.0, zorder=3)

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
        0.50, 0.02, _parameter_label(data, bandset), transform=ax.transAxes,
        va="bottom", ha="center", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
    )
    if title:
        ax.set_title(title, fontsize=8)

    if zaxis is not None:
        series = []
        for kind, colour in (("bp", "#1f5fbf"), ("rp", "#c02020")):
            rec = solved.get(kind)
            if rec is None or not np.all(np.isfinite(rec.flux)):
                continue
            series.append((colour, kind.upper(), coefficient_zscores(data, kind, rec)))
        if series:
            _draw_zscores(zaxis, series)
        else:
            zaxis.axis("off")

    if own_figure:
        fig.tight_layout()
    return fig, ax


def star_data(obs: Dict[str, np.ndarray], index: int) -> Dict[str, np.ndarray]:
    """The per-star slice of the observation table that :func:`plot_star` wants."""
    out = {}
    for key in (
        "value", "error", "mask", "parallax", "parallax_error", "prior_mean",
        "use_parallax", "c_bp", "chol_bp", "has_xp_bp", "c_rp", "chol_rp", "has_xp_rp",
    ):
        if key in obs:
            out[key] = np.asarray(obs[key][index])
    return out
