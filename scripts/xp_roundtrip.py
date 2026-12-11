#!/usr/bin/env python
"""Round-trip test of the Gaia XP operators and their inversion.

The panels in ``plots/xp_check/`` are drawn by
:func:`ssm.starplot.plot_star`, which inverts a star's published XP
coefficients back into a spectrum.  Before any of that can be believed, the
inversion has to recover a spectrum that is known in advance -- otherwise a
wrong panel is indistinguishable from a wrong star.

The test runs in five stages, and the point of the script is that it prints the
numbers that say *why* a curve is wrong, not merely that it is.  Every stage
obtains the operator on the instrument's own wavelength range through
:func:`ssm.xp_projection.build_or_load_operator`, whose disk cache is keyed on
the full request and whose stored arrays are verified against it on load;
``--rebuild-operators`` forces a fresh probe.

``operator``
    Geometry of each instrument's operator ``P``: shape, wavelength range,
    singular values and effective rank.  ``P`` has one row per coefficient (51
    for BP, 55 for RP) and 128 columns, so the spectra it can produce occupy at
    most an ``n_coeff``-dimensional subspace of coefficient space.  The
    **effective rank** says how many of those directions a smooth spectrum
    actually reaches; the data's component along every other direction is an
    irreducible residual, whatever the spectrum.

``closure``
    Blackbody -> coefficients -> reconstruction.  ``c = P f + c0`` is formed from
    a spectrum known exactly and then inverted with the same code the panels use.
    Reports ``f_hat / f``, its 16-84 percentile spread, the whitened residual per
    coefficient and the number of effective fitted parameters.  With a merely
    *plausible* covariance (diagonal, 1% of the coefficient amplitude) this must
    return 1.000.  If it does not, one of the operator, the affine constant
    ``c0``, the whitening or the eps scaling is wrong -- and the panel is
    meaningless no matter how plausible it looks.

``solver``
    Condition number of the design matrix each instrument produces, and what it
    costs.  The reconstruction solves normal equations, which squares the
    condition number: a design matrix beyond ~1e8 is already past the ~1e16 that
    double precision can represent, and the "inverse" it returns is round-off.
    Compares the residual floor measured stably (``lstsq``) with the one the
    normal equations report; a gap between them is numerical, not physical.

``spectra``
    The same round trip, drawn: one figure per temperature with the input
    blackbody in black, BP in blue and RP in red, in the model flux unit and on
    the usual 1/sqrt(lambda) wavelength axis.  Each instrument is drawn over its
    own range, so the two curves must agree over their 640-680 nm overlap and
    both must sit on the black line.

``stars``
    Real stars, with the archive's own per-star covariance.  Four numbers,
    because "the curve looks wrong" has at least three distinct causes:

    ``chi2_min/n``
        The smallest whitened residual *any* spectrum can achieve, obtained by
        forcing ``eps -> 0``.  If the covariance is honest this is ~1.  If it is
        enormous, the published coefficients are inconsistent with every
        spectrum the operator can produce: no choice of smoothing, grid or
        prior will fix it, and the errors would have to be inflated by
        ``sqrt(chi2_min/n)`` to make the data acceptable.
    ``chi2/n``, ``n_eff``
        What the reconstruction achieves at the ``eps`` chosen by the
        discrepancy principle, and how many degrees of freedom that costs.
    ``sigma_rel``
        Median relative 1-sigma uncertainty claimed by the archive covariance.
        When that is much smaller than the operator's own accuracy,
        ``chi2_min`` is bound to be enormous.
    ``dm``
        Median ``-2.5 log10(f_xp / f_phot)`` over the photometric bands inside
        the instrument's range: agreement in *absolute* flux between two
        independent measurements of the same star.  A few hundredths of a
        magnitude is the calibration the fit's ``xp_zp`` exists to absorb; a
        factor of two is a bug.

Use the project venv::

    python scripts/xp_roundtrip.py                     # all five stages
    python scripts/xp_roundtrip.py closure             # just the round trip
    python scripts/xp_roundtrip.py spectra             # draw the round trip
    python scripts/xp_roundtrip.py operator --kind rp
    python scripts/xp_roundtrip.py stars --stars 8 --mag-max 15 --seed 7
    python scripts/xp_roundtrip.py --rebuild-operators  # ignore the operator cache

Exit status is 0 when every closure test passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ssm.config import OBSERVATIONS_PATH
from ssm.filters import load_band_set
from ssm.network import planck_ln_f_lambda_jax
from ssm.starplot import (
    FLUX_UNIT_W_M2_NM,
    XP_EPS_DEFAULT,
    XP_SLOPE_DEFAULT,
    Reconstruction,
    band_ab_magnitude,
    covariance_whitening,
    photometry_points,
    plot_star,
    reconstruct,
    star_data,
    tikhonov_reconstruct,
)
from ssm.xp_data import pack_lower_indices, unpack_lower
from ssm.xp_projection import build_or_load_operator

#: A closure ratio this far from unity is a failure, not a rounding error.
CLOSURE_TOL = 0.02

#: ``eps`` small enough to be the unregularised least-squares solution.  Used
#: only to measure ``chi2_min``; never for drawing.
EPS_MIN = 1.0e-12

#: Operators obtained in this process, one per instrument.
_OPERATORS: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

#: Set by ``--rebuild-operators``; ignores the verified disk cache.
REBUILD = False


def generated_operator(kind: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """This instrument's operator, on its own range, once per process.

    The disk cache is keyed on the full request -- instrument, grid size, grid
    range, coefficient count, simulator version -- and its contents are checked
    against that request on load (``xp_projection._cache_matches``), so a hit is
    the operator this run would have built, not merely a file with a matching
    name.  ``--rebuild-operators`` probes the simulator regardless.
    """
    if kind not in _OPERATORS:
        _OPERATORS[kind] = build_or_load_operator(kind, force=REBUILD)
    return _OPERATORS[kind]


# ---------------------------------------------------------------------------
# Covariance helpers
# ---------------------------------------------------------------------------
def packed_diagonal(sigma: np.ndarray) -> np.ndarray:
    """Pack a **diagonal** covariance as the lower factor the code expects.

    ``reconstruct`` wants the lower Cholesky factor of ``C`` packed into a
    vector, so a diagonal ``C = diag(sigma^2)`` packs to exactly ``sigma`` on the
    diagonal and zeros elsewhere.
    """
    sigma = np.asarray(sigma, dtype=float)
    rows, cols = pack_lower_indices(sigma.size)
    return np.where(rows == cols, sigma[rows], 0.0)


def covariance_stats(packed: np.ndarray, n_coeff: int) -> Dict[str, float]:
    """Eigenvalue summary of one star's covariance, rebuilt from its factor."""
    factor = unpack_lower(np.asarray(packed, dtype=float)[None, :], n_coeff)[0]
    cov = factor @ factor.T
    values = np.linalg.eigvalsh(cov)
    sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))
    top = max(float(values[-1]), 1e-300)
    return {
        "sigma_med": float(np.median(sigma)),
        "cond": top / max(float(values[0]), 1e-300),
        "n_null": int(np.sum(values < 1e-10 * top)),
        "log10_eig_min": float(np.log10(max(float(values[0]), 1e-300))),
    }


def minimum_chi2(
    coefficients: np.ndarray,
    packed: np.ndarray,
    operator: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    use_offset: bool = False,
) -> float:
    """Whitened residual per coefficient at ``eps -> 0``, solved stably.

    This is the floor: the best any spectrum can do with smoothness switched off
    entirely.  ``1`` means the model explains the measurement as well as its
    stated errors allow.  A large value means the measurement is many sigma away
    from the closest spectrum the operator can produce.

    Computed with ``lstsq`` rather than through the normal equations: squaring a
    design matrix whose columns span many orders of magnitude costs about half
    the available double-precision digits, and for BP that is enough to turn a
    residual of 0 into 1e6.  The measurement has to be stable even when the
    solver under test is not.

    ``use_offset`` must match how the coefficients were made: simulated ones
    carry the operator's affine constant, archive ones do not.
    """
    matrix, offset, lam_angstrom = operator
    if not use_offset:
        offset = np.zeros_like(offset)
    n_coeff = matrix.shape[0]
    whitening = covariance_whitening(packed, n_coeff)
    design = whitening @ (matrix * FLUX_UNIT_W_M2_NM)
    target = whitening @ (np.asarray(coefficients, dtype=float) - offset)
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ solution
    return float(residual @ residual / n_coeff)


def minimum_chi2_normal(
    coefficients: np.ndarray,
    packed: np.ndarray,
    operator: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    use_offset: bool = False,
) -> float:
    """The same floor, measured through the route ``reconstruct`` uses.

    Reported next to :func:`minimum_chi2` on purpose.  Both penalties are
    switched off here, so this is the model's own ability to reproduce the
    coefficients and nothing else.
    """
    try:
        rec = reconstruct(
            coefficients, packed, operator, eps=EPS_MIN, slope=0.0,
            use_offset=use_offset,
        )
        return float(rec.chi2)
    except np.linalg.LinAlgError:
        return float("nan")


# ---------------------------------------------------------------------------
# Stage 1: geometry of the operator
# ---------------------------------------------------------------------------
def stage_operator(kinds: Sequence[str]) -> None:
    for kind in kinds:
        matrix, offset, lam_angstrom = generated_operator(kind)
        n_coeff, n_points = matrix.shape
        singular = np.linalg.svd(matrix, compute_uv=False)

        ranks = {
            tol: int(np.sum(singular > tol * singular[0]))
            for tol in (1e-3, 1e-6, 1e-9)
        }
        print(f"\n{kind.upper()} operator")
        print(f"  shape            {n_coeff} coefficients x {n_points} grid points")
        print(
            f"  grid             {lam_angstrom[0]:.0f}-{lam_angstrom[-1]:.0f} A "
            f"({lam_angstrom[-1] - lam_angstrom[0]:.0f} A, "
            f"{n_points} samples, {(lam_angstrom[-1] - lam_angstrom[0]) / (n_points - 1):.2f} A step)"
        )
        print(
            "  rank             "
            + "  ".join(f"@1e{tol:.0e}: {r}" for tol, r in ranks.items())
            + f"  (max {n_coeff})"
        )
        print(
            f"  singular values  {singular[0]:.3e} ... {singular[-1]:.3e}  "
            f"(ratio {singular[0] / max(singular[-1], 1e-300):.1e})"
        )
        print(
            f"  |c0|             {np.linalg.norm(offset):.3e} "
            f"(median |c0_i| = {np.median(np.abs(offset)):.3e})"
        )
        if ranks[1e-6] < n_coeff:
            print(
                f"  NOTE: rank {ranks[1e-6]} < {n_coeff} coefficients, so c can never be "
                "reproduced exactly;\n"
                "        the residual along the missing directions is irreducible."
            )


# ---------------------------------------------------------------------------
# Stage 2: blackbody -> c -> f_hat
# ---------------------------------------------------------------------------
def _closure_covariance(
    spec: str, coefficients: np.ndarray, kind: str, obs: Optional[Dict]
) -> np.ndarray:
    """Build the covariance used by the closure test.

    ``rel:X``  diagonal with standard deviation ``X * |c|`` -- a plain, honest
               covariance that makes no claim the operator cannot meet.
    ``star:N`` the archive covariance of star index ``N`` -- exercises the real
               whitening, at the price of importing the archive's own
               (possibly over-confident) errors.
    """
    if spec.startswith("rel:"):
        return packed_diagonal(float(spec[4:]) * np.abs(coefficients))
    if spec.startswith("star:"):
        if obs is None:
            raise SystemExit(f"'--closure-cov {spec}' needs the observation table")
        index = int(spec[5:])
        return np.asarray(obs[f"chol_{kind}"][index], dtype=float)
    raise SystemExit(f"unrecognised --closure-cov {spec!r}; use rel:X or star:N")


def stage_closure(
    kinds: Sequence[str],
    teffs: Sequence[float],
    cov_spec: str,
    obs: Optional[Dict] = None,
) -> bool:
    print(f"\nclosure test, covariance = {cov_spec}")
    operators = {kind: generated_operator(kind) for kind in kinds}
    for kind in kinds:
        matrix, offset, lam_angstrom = operators[kind]
        print(
            f"  {kind.upper()} operator, probed now: {matrix.shape[0]} coefficients x "
            f"{matrix.shape[1]} points, {lam_angstrom[0]:.0f}-{lam_angstrom[-1]:.0f} A, "
            f"|c0| = {np.linalg.norm(offset):.3e}"
        )
    print(
        "  ratio f_hat/f is the reconstruction compared with the spectrum that "
        "was projected;\n  1.000 is the only acceptable answer."
    )
    header = (
        f"  {'kind':4s} {'Teff':>6s} {'ratio':>7s} {'16-84%':>13s} "
        f"{'chi2_min/n':>11s} {'chi2/n':>8s} {'n_eff':>6s}  verdict"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    all_ok = True
    for kind in kinds:
        matrix, offset, lam_angstrom = operators[kind]
        operator = operators[kind]
        n_coeff = matrix.shape[0]
        for teff in teffs:
            # The axis unit is 1e-18 W m^-2 nm^-1 and planck_ln_f_lambda_jax
            # already returns ln(flux / FLUX_UNIT), so exp() is in axis units.
            f_axis = np.exp(
                np.asarray(planck_ln_f_lambda_jax(lam_angstrom, float(teff)), dtype=float)
            )
            coefficients = matrix @ (f_axis * FLUX_UNIT_W_M2_NM) + offset
            packed = _closure_covariance(cov_spec, coefficients, kind, obs)

            rec = reconstruct(coefficients, packed, operator, label=kind,
                              use_offset=True)
            ratio = rec.flux / f_axis
            good = np.isfinite(ratio)
            median = float(np.nanmedian(ratio)) if good.any() else np.nan
            spread = (
                float(np.nanpercentile(ratio[good], 84) - np.nanpercentile(ratio[good], 16))
                if good.any()
                else np.nan
            )
            chi2_min = minimum_chi2(coefficients, packed, operator, use_offset=True)

            passed = bool(np.isfinite(median) and abs(median - 1.0) <= CLOSURE_TOL)
            all_ok = all_ok and passed
            print(
                f"  {kind:4s} {teff:6.0f} {median:7.4f} "
                f"{median - 0.5 * spread:6.3f}-{median + 0.5 * spread:6.3f} "
                f"{chi2_min:11.3g} {rec.chi2:8.2f} {rec.n_eff:6.1f}  "
                f"{'PASS' if passed else 'FAIL'}"
            )
    return all_ok


# ---------------------------------------------------------------------------
# Stage 3: the round trip, drawn
# ---------------------------------------------------------------------------
#: Instrument colours, matching ``ssm.starplot.plot_star``.
XP_COLOURS = {"bp": "#1f5fbf", "rp": "#c02020"}


def stage_spectra(
    kinds: Sequence[str],
    teffs: Sequence[float],
    cov_spec: str,
    outdir: Path,
    obs: Optional[Dict] = None,
) -> None:
    """Draw the input blackbody against what the round trip returns.

    One figure per temperature, styled like the panels in ``plots/xp_check/``:
    the same axis, the same log flux scale, the same fill-plus-line treatment per
    instrument.  The input is black, BP blue and RP red, and each instrument is
    drawn over its own range, so the two curves should agree where they overlap
    (640-680 nm) and both should lie on the black line everywhere.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ssm.diagnostics import _wavelength_axis

    operators = {kind: generated_operator(kind) for kind in kinds}
    outdir.mkdir(parents=True, exist_ok=True)

    print("\nround trip drawn")
    for teff in teffs:
        # Main panel plus a residual panel one third of its height, sharing the
        # wavelength axis so the two panels line up column for column.
        fig, (ax, axr) = plt.subplots(
            2, 1, figsize=(7.0, 6.2), sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        )
        ratios = []
        lo, hi = np.inf, -np.inf

        for kind in kinds:
            matrix, offset, lam_angstrom = operators[kind]
            operator = operators[kind]
            f_axis = np.exp(
                np.asarray(planck_ln_f_lambda_jax(lam_angstrom, float(teff)), dtype=float)
            )
            coefficients = matrix @ (f_axis * FLUX_UNIT_W_M2_NM) + offset
            packed = _closure_covariance(cov_spec, coefficients, kind, obs)
            rec = reconstruct(coefficients, packed, operator, label=kind,
                              use_offset=True)

            ratio = rec.flux / f_axis
            if np.isfinite(ratio).any():
                ratios.append(float(np.nanmedian(ratio)))
            else:
                ratios.append(float("nan"))

            ax.fill_between(
                rec.lam_um,
                rec.flux - rec.sigma,
                rec.flux + rec.sigma,
                color=XP_COLOURS[kind], alpha=0.22, lw=0, zorder=1,
            )
            ax.plot(
                rec.lam_um, rec.flux, color=XP_COLOURS[kind], lw=1.4, zorder=2,
                label=(
                    rf"XP {kind.upper()} round trip "
                    rf"($\pm1\sigma$, $n_\mathrm{{eff}}={rec.n_eff:.0f}$)"
                ),
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                axr.plot(
                    rec.lam_um, np.log(ratio), color=XP_COLOURS[kind], lw=1.2, zorder=3,
                )
            lo = min(lo, rec.lam_um.min())
            hi = max(hi, rec.lam_um.max())

        # The input, on a dense grid spanning both instruments, so it is one
        # continuous line rather than two short segments.
        dense_angstrom = np.linspace(lo * 1.0e4, hi * 1.0e4, 1200)
        ax.plot(
            dense_angstrom / 1.0e4,
            np.exp(np.asarray(planck_ln_f_lambda_jax(dense_angstrom, float(teff)), dtype=float)),
            color="k", lw=1.0, ls=(0, (6, 4)), zorder=6, label="input blackbody",
        )

        # The wavelength scale goes on the lower panel, which carries the labels;
        # sharing propagates it to the upper one.
        _wavelength_axis(axr, max(lo / 1.02, 0.28), min(hi * 1.02, 12.0))
        ax.tick_params(labelbottom=False)

        ax.set_yscale("log")
        ax.set_ylabel(r"$f_\lambda$ [$10^{-18}$ W m$^{-2}$ nm$^{-1}$]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2, which="both", lw=0.4)
        ax.legend(fontsize=7, framealpha=0.9, loc="upper right")
        ax.set_title(rf"input blackbody, $T = {teff:.0f}$ K", fontsize=8)

        axr.axhline(0.0, color="k", lw=0.8, ls=":", zorder=1)
        axr.set_ylabel(r"$\ln(f_\mathrm{round\ trip}/f)$", fontsize=8)
        axr.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
        axr.tick_params(labelsize=7)
        axr.grid(alpha=0.2, which="both", lw=0.4)

        fig.tight_layout()

        path = outdir / f"closure_T{teff:05.0f}K.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)

        detail = "  ".join(
            f"{kind}: f_hat/f = {ratio:.4f}" for kind, ratio in zip(kinds, ratios)
        )
        print(f"  T = {teff:5.0f} K  {detail}  -> {path}")


# ---------------------------------------------------------------------------
# Stage 4: conditioning of the linear system
# ---------------------------------------------------------------------------
def stage_solver(kinds: Sequence[str], teff: float = 5000.0) -> None:
    """Condition number of the design matrix, and what it costs.

    ``cond(A^T A) = cond(A)^2``, and double precision has only ~1e16 of headroom,
    so a design beyond ~1e8 is already unsafe for a normal-equation solve.  Both
    instruments are past that, which is why ``reconstruct`` solves the augmented
    system ``[A; sqrt(mu) L] f = [b; 0]`` with ``lstsq`` and never forms
    ``A^T A``.  This stage states the margin and checks that the two routes now
    agree on the residual floor, using a blackbody with a deliberately honest 1%
    covariance so that any difficulty is attributable to the operator rather than
    to the archive's own errors.
    """
    print("\nconditioning of the linear system (blackbody at {:.0f} K, 1% covariance)".format(teff))
    for kind in kinds:
        operator = generated_operator(kind)
        matrix, offset, lam_angstrom = operator
        n_coeff = matrix.shape[0]
        flux = np.exp(
            np.asarray(planck_ln_f_lambda_jax(lam_angstrom, float(teff)), dtype=float)
        )
        coefficients = matrix @ (flux * FLUX_UNIT_W_M2_NM) + offset
        packed = packed_diagonal(0.01 * np.abs(coefficients))
        whitening = covariance_whitening(packed, n_coeff)
        design = whitening @ (matrix * FLUX_UNIT_W_M2_NM)
        target = whitening @ (coefficients - offset)

        cond_raw = float(np.linalg.cond(design))
        col = np.maximum(np.linalg.norm(design, axis=0), 1e-300)
        equilibrated = design / col
        cond_eq = float(np.linalg.cond(equilibrated))

        solution, *_ = np.linalg.lstsq(equilibrated, target, rcond=None)
        stable = float(np.sum((target - equilibrated @ solution) ** 2) / n_coeff)
        normal = minimum_chi2_normal(coefficients, packed, operator, use_offset=True)

        print(f"\n  {kind.upper()}  ({n_coeff} coefficients, {matrix.shape[1]} grid points)")
        print(f"    cond(design)                {cond_raw:.2e}  -> cond(normal eq) {cond_raw**2:.1e}")
        print(f"    cond(equilibrated)          {cond_eq:.2e}  -> cond(normal eq) {cond_eq**2:.1e}")
        print(f"    chi2_min via lstsq          {stable:.3e}  (this is the honest floor)")
        print(f"    chi2_min via reconstruct    {normal:.3e}  (must agree with it)")
        if cond_eq**2 > 1e16:
            print(
                "    VERDICT  A^T A would be past double precision "
                f"(cond^2 = {cond_eq**2:.0e}), so the augmented form is used."
            )
        elif cond_eq**2 > 1e12:
            print(
                "    VERDICT  A^T A is at the edge of double precision "
                f"(cond^2 = {cond_eq**2:.0e}); the augmented solve avoids it."
            )
        else:
            print("    VERDICT  A^T A is numerically safe for this instrument")


# ---------------------------------------------------------------------------
# Stage 5: real stars
# ---------------------------------------------------------------------------
def _g_magnitude(obs: Dict, bandset, index: int) -> float:
    band = band_ab_magnitude(
        {
            "value": obs["value"][index],
            "error": obs["error"][index],
            "mask": obs["mask"][index],
        },
        bandset,
        "gaia_G",
    )
    return float("nan") if band is None else float(band[0])


def select_stars(
    obs: Dict,
    bandset,
    *,
    n: int,
    mag_min: float,
    mag_max: float,
    seed: int,
) -> List[int]:
    """Indices of stars with both instruments, drawn from a magnitude slice."""
    pool = np.flatnonzero(obs["has_xp_bp"] & obs["has_xp_rp"])
    if mag_min > -np.inf or mag_max < np.inf:
        g = np.array([_g_magnitude(obs, bandset, int(i)) for i in pool])
        keep = np.isfinite(g) & (g >= mag_min) & (g <= mag_max)
        pool = pool[keep]
    rng = np.random.default_rng(seed)
    return [int(i) for i in pool[rng.permutation(pool.size)][:n]]


def magnitude_offset(rec: Reconstruction, points: Dict[str, np.ndarray]) -> tuple:
    """``(median, 16-84 width)`` of ``-2.5 log10(f_xp / f_phot)`` over the bands.

    Only bands whose pivot lies inside the reconstruction's own range are used:
    comparing a curve with a band it does not cover is meaningless.  The
    quantity is an absolute-flux difference, so a well-behaved pair of
    measurements gives a few hundredths of a magnitude and a unit error gives
    ~1 mag.
    """
    usable = np.isfinite(rec.flux) & (rec.flux > 0)
    if not usable.any() or not points["lam_um"].size:
        return np.nan, np.nan
    inside = (points["lam_um"] >= rec.lam_um[0]) & (points["lam_um"] <= rec.lam_um[-1])
    if not inside.any():
        return np.nan, np.nan
    log_flux = np.log(rec.flux[usable])
    predicted = np.exp(np.interp(points["lam_um"][inside], rec.lam_um[usable], log_flux))
    dm = -2.5 * np.log10(predicted / points["f"][inside])
    dm = dm[np.isfinite(dm)]
    if not dm.size:
        return np.nan, np.nan
    return float(np.median(dm)), float(np.percentile(dm, 84) - np.percentile(dm, 16))


def stage_stars(
    obs: Dict,
    bandset,
    indices: Sequence[int],
    kinds: Sequence[str],
    outdir: Path,
    make_plots: bool,
    prefix: str = "xp",
    smoothing_levels: int = 1,
    smoothing_factor: float = 5.0,
) -> None:
    print("\nreal stars")
    if make_plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    header = (
        f"  {'idx':>7s} {'G':>6s} {'kind':4s} {'chi2_min':>10s} {'chi2/n':>10s} "
        f"{'n_eff':>13s} {'sig/c':>9s} {'condC':>9s} {'dm':>6s} {'chi2_tikh':>10s} "
        f"{'it':>4s}  state"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    summary: List[Dict[str, float]] = []
    operators = {kind: generated_operator(kind) for kind in kinds}
    levels = max(1, int(smoothing_levels))
    scales = [float(smoothing_factor) ** (-level) for level in range(levels)]

    for position, index in enumerate(indices):
        data = star_data(obs, index)
        g = _g_magnitude(obs, bandset, index)
        points = photometry_points(data, bandset)

        for level, scale in enumerate(scales):
            solved: Dict[str, Reconstruction] = {}
            alternative: Dict[str, Reconstruction] = {}
            failed: List[str] = []

            for kind in kinds:
                if not bool(data.get(f"has_xp_{kind}", False)):
                    continue
                coefficients = data[f"c_{kind}"]
                packed = data[f"chol_{kind}"]
                operator = operators[kind]
                n_coeff = operator[0].shape[0]
                stats = covariance_stats(packed, n_coeff)

                rec = reconstruct(
                    coefficients, packed, operator,
                    eps=XP_EPS_DEFAULT.get(kind, 1.0) * scale,
                    slope=XP_SLOPE_DEFAULT.get(kind, 1.0e-2) * scale,
                    label=kind,
                )
                chi2_min = minimum_chi2(coefficients, packed, operator)
                dm, _ = magnitude_offset(rec, points)
                solved[kind] = rec
                # The DR4 pseudo-inverse is one fixed matrix per instrument, so
                # its curve does not depend on the smoothing level; recomputing
                # it here is a matrix product and keeps the two lives separate.
                alternative[kind] = tikhonov_reconstruct(
                    coefficients, packed, operator, label=kind
                )

                converged = bool(np.isfinite(rec.flux).all())
                if not converged:
                    failed.append(kind)
                rel_sigma = stats["sigma_med"] / max(
                    float(np.median(np.abs(coefficients))), 1e-300
                )
                # tr(H) cannot exceed the number of parameters; if it does, the
                # object called "inverse" is not one, and the curve is noise.
                impossible = rec.n_eff > 1.01 * n_coeff
                state = "FAILED" if not converged else "ok"
                if impossible:
                    state += "  n_eff>{0}".format(n_coeff)
                print(
                    f"  {index:7d} {g:6.2f} m{level} {kind:4s} {chi2_min:9.3g} "
                    f"{rec.chi2:10.3g} {rec.n_eff:7.1f}/{n_coeff:<5d} "
                    f"{rel_sigma:9.2e} {stats['cond']:9.2e} {dm:6.2f} "
                    f"{alternative[kind].chi2:10.3g} {rec.iterations:4d}  {state}"
                )
                summary.append(
                    {
                        "level": float(level),
                        "chi2_min": chi2_min,
                        "chi2": rec.chi2,
                        "chi2_tikhonov": alternative[kind].chi2,
                        "n_eff": rec.n_eff,
                        "dm": dm,
                        "ok": float(converged),
                    }
                )

            if not make_plots:
                continue
            note = f"  [{', '.join(k.upper() for k in failed)} FAILED]" if failed else ""
            title = f"star {index}  G={g:.2f}"
            if levels > 1:
                title += f"   m{level}, weights x{scale:.3g}"
            fig, ax = plot_star(
                data, title=title + note, reconstructions=solved,
                tikhonov=alternative,
            )

            lines = []
            for kind in kinds:
                rec = solved.get(kind)
                if rec is None:
                    continue
                alt = alternative.get(kind)
                line = (
                    rf"XP {kind.upper()}:  $\chi^2/n = {rec.chi2:.3g}$"
                    rf"  ($n_\mathrm{{eff}}={rec.n_eff:.0f}$)"
                )
                if alt is not None:
                    line += rf"   Tikhonov: ${alt.chi2:.3g}$"
                lines.append(line)
            if lines:
                ax.text(
                    0.015, 0.97, "\n".join(lines), transform=ax.transAxes,
                    va="top", ha="left", fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7",
                              alpha=0.85),
                )

            outdir.mkdir(parents=True, exist_ok=True)
            suffix = f"_smooth_m{level}" if levels > 1 else ""
            path = outdir / f"{prefix}_{position}{suffix}.png"
            # No tight bbox: it crops to the drawn content, so a frame whose tick
            # labels are a few pixels wider comes out a different size, and an
            # image sequence then encodes at the first frame's dimensions.
            fig.savefig(path, dpi=130)
            plt.close(fig)
            print(f"           -> {path}")

    if summary:
        for level in range(levels):
            rows = [row for row in summary if row["level"] == level]
            if not rows:
                continue
            finite_dm = [row["dm"] for row in rows if np.isfinite(row["dm"])]
            print(f"\n  summary, m{level} (weights x{scales[level]:.3g}), "
                  f"{len(rows)} reconstructions")
            print("    converged    {:.0f}/{:.0f}   median chi2/n {:.3g}".format(
                sum(row["ok"] for row in rows), float(len(rows)),
                float(np.median([row["chi2"] for row in rows])),
            ))
            print("    Tikhonov     median chi2/n {:.3g}".format(
                float(np.median([row["chi2_tikhonov"] for row in rows])),
            ))
            if finite_dm:
                print("    median dm    {:+.2f} mag (16-84 {:.1f} to {:.1f})".format(
                    float(np.median(finite_dm)),
                    float(np.percentile(finite_dm, 16)),
                    float(np.percentile(finite_dm, 84)),
                ))
        print(
            "    chi2/n of a few with n_eff well below n_coeff is a healthy fit;\n"
            "    chi2/n >> 100 means the damping is too strong for that instrument."
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Stages are independent; 'all' runs operator, closure, then stars.",
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=("all", "operator", "solver", "closure", "spectra", "stars"),
        help="which stage to run (default: all)",
    )
    parser.add_argument(
        "--kind", nargs="+", default=["bp", "rp"], choices=("bp", "rp"),
        help="instruments to test (default: both)",
    )
    parser.add_argument(
        "--teff", nargs="+", type=float, default=[4000.0, 5000.0, 6500.0, 8000.0, 10000.0],
        help="blackbody temperatures for the closure test, K",
    )
    parser.add_argument(
        "--closure-cov", default="rel:0.01",
        help="covariance for the closure test: 'rel:X' (diagonal, X|c|) or 'star:N'",
    )
    parser.add_argument(
        "--stars", type=int, default=6, help="number of real stars to test (default: 6)",
    )
    parser.add_argument(
        "--index", nargs="+", type=int, default=None,
        help="explicit star indices, overriding --stars/--mag-min/--mag-max",
    )
    parser.add_argument("--mag-min", type=float, default=0.0, help="faint-bright cut, mag")
    parser.add_argument("--mag-max", type=float, default=15.0, help="bright-faint cut, mag")
    parser.add_argument("--seed", type=int, default=7, help="sampling seed")
    parser.add_argument(
        "--outdir", type=Path, default=Path("plots/xp_check"), help="where to write panels",
    )
    parser.add_argument("--no-plots", action="store_true", help="skip drawing panels")
    parser.add_argument(
        "--prefix", default="xp",
        help="filename stem for the panels, e.g. bright -> bright_0.png",
    )
    parser.add_argument(
        "--smooth-levels", type=int, default=1,
        help="draw this many smoothing levels (1 = the default weights)",
    )
    parser.add_argument(
        "--smooth-factor", type=float, default=5.0,
        help="divide both weights by this at each successive level",
    )
    parser.add_argument(
        "--rebuild-operators", action="store_true",
        help="ignore the operator cache and probe the simulator again",
    )
    parser.add_argument(
        "--data", type=Path, default=OBSERVATIONS_PATH, help="observation table to read",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    global REBUILD
    REBUILD = args.rebuild_operators

    if args.stage in ("all", "operator"):
        stage_operator(args.kind)

    if args.stage in ("all", "solver"):
        stage_solver(args.kind)

    needs_obs = args.stage in ("all", "stars") or args.closure_cov.startswith("star:")
    obs = None
    bandset = None
    if needs_obs:
        from ssm.dataset import load_observations

        print(f"\nreading {args.data}")
        obs = load_observations(args.data)
        bandset = load_band_set()

    status = 0
    if args.stage in ("all", "closure"):
        if not stage_closure(args.kind, args.teff, args.closure_cov, obs):
            status = 1

    if args.stage in ("all", "spectra"):
        stage_spectra(args.kind, args.teff, args.closure_cov, args.outdir, obs)

    if args.stage in ("all", "stars"):
        indices = args.index or select_stars(
            obs, bandset, n=args.stars, mag_min=args.mag_min, mag_max=args.mag_max,
            seed=args.seed,
        )
        stage_stars(
            obs, bandset, indices, args.kind, args.outdir, not args.no_plots,
            prefix=args.prefix,
            smoothing_levels=args.smooth_levels,
            smoothing_factor=args.smooth_factor,
        )

    return status


if __name__ == "__main__":
    sys.exit(main())
