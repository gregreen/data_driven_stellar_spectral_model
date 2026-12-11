#!/usr/bin/env python
"""Is the affine offset ``c0`` really constant, or does it depend on flux?

:mod:`ssm.xp_projection` models the simulator as affine, ``S(f) = P f + c0``,
and measures ``c0 = S(0)`` **once**, from the zero spectrum.  Everything
downstream -- the likelihood, the reconstruction, the panels -- then treats
``c0`` as a single constant shared by every star.

That is only valid if the simulator is affine *with the same offset at every
flux level*.  ``scripts/check_simulator_linearity.py`` already documents a
complication: on the way out, GaiaXPy subtracts a bundled DR4 coefficient
correction chosen by the source's **magnitude bin**.  If that correction is what
shows up in ``c0``, then ``c0`` is a step function of magnitude, and the constant
we subtract is wrong for every star outside the bin it was measured in -- most
visibly for the bright, high signal-to-noise stars.

This script measures the *effective* offset at each magnitude directly, without
assuming anything about where it comes from:

    c0(G) = S(s_G * f_ref) - P (s_G * f_ref) ,

where ``f_ref`` is a reference spectrum and ``s_G`` scales it to magnitude ``G``.
The curves plotted against coefficient index are therefore the offset actually
in force at each magnitude.  If they coincide, ``c0`` is a constant and our model
is right.  If they separate, the model is subtracting the wrong constant.

The reported diagnostics distinguish an **additive** variation from a
**multiplicative** one: regressing the residual on ``P f`` across magnitudes
gives a slope (a fractional error in ``P``) and an intercept (a varying offset).

Use the project venv::

    python scripts/xp_offset_vs_magnitude.py
    python scripts/xp_offset_vs_magnitude.py --teff 4000 6000 --mag-min 6 --mag-max 18
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ssm.filters import load_band_set
from ssm.network import planck_ln_f_lambda_jax
from ssm.starplot import FLUX_UNIT_W_M2_NM
from ssm.xp_projection import _simulate, build_or_load_operator, operator_grid


def reference_g_magnitude(teff: float, bandset) -> float:
    """Band-averaged AB magnitude in Gaia G for the reference spectrum."""
    ln_f = np.asarray(planck_ln_f_lambda_jax(bandset.lam, float(teff)), dtype=float)
    zeros = np.zeros(len(bandset.names))
    magnitudes = np.asarray(
        bandset.predicted_magnitudes(ln_f, zeros, zeros, 0.0), dtype=float
    )
    names = list(bandset.names)
    if "gaia_G" not in names:
        raise SystemExit("the band set has no gaia_G band to reference against")
    return float(magnitudes[names.index("gaia_G")])


def measure(
    teff: float, magnitudes: Sequence[float], bandset
) -> tuple:
    """Effective offset ``c0(G)`` for both instruments, at each magnitude."""
    reference = reference_g_magnitude(teff, bandset)
    print(f"reference spectrum: blackbody T = {teff:.0f} K, G = {reference:.2f}")

    out: Dict[str, dict] = {}
    for kind in ("bp", "rp"):
        sampling_nm = operator_grid(kind)
        lam_angstrom = sampling_nm * 10.0
        flux_axis = np.exp(
            np.asarray(planck_ln_f_lambda_jax(lam_angstrom, float(teff)), dtype=float)
        )
        flux_physical = flux_axis * FLUX_UNIT_W_M2_NM          # W m^-2 nm^-1
        scales = 10.0 ** (-0.4 * (np.asarray(magnitudes, float) - reference))
        fluxes = [flux_physical * s for s in scales]

        simulated = _simulate(fluxes, sampling_nm)[kind]       # (n_coeff, n_mag)
        matrix, offset, _ = build_or_load_operator(kind)
        predicted = matrix @ np.column_stack(fluxes)           # (n_coeff, n_mag)
        out[kind] = {
            "matrix": matrix,
            "offset": offset,
            "lam_angstrom": lam_angstrom,
            "simulated": simulated,
            "predicted": predicted,
            "residual": simulated - predicted,
            "scales": scales,
            "flux": np.column_stack(fluxes),
        }
    return reference, out


def report(kind: str, result: dict, magnitudes: Sequence[float]) -> None:
    """Numerical summary: how far the offset moves, and of what kind."""
    residual = result["residual"]
    predicted = result["predicted"]
    nominal = result["offset"]
    magnitudes = np.asarray(magnitudes, float)

    print(f"\n{kind.upper()}")
    print(f"  {'G':>5s} {'rms(c0 - P f)':>14s} {'max|c0_i|':>10s} "
          f"{'rms vs G_max':>13s} {'rms vs S(0)':>12s}")
    reference_column = residual[:, -1]
    for column, mag in enumerate(magnitudes):
        rms = float(np.sqrt(np.mean(residual[:, column] ** 2)))
        print(
            f"  {mag:5.1f} {rms:14.3e} {np.max(np.abs(residual[:, column])):10.3e} "
            f"{np.sqrt(np.mean((residual[:, column] - reference_column) ** 2)):13.3e} "
            f"{np.sqrt(np.mean((residual[:, column] - nominal) ** 2)):12.3e}"
        )

    # Additive or multiplicative?  residual_i(G) = c0_i + eps * (P f)_i(G).
    slopes = []
    for i in range(residual.shape[0]):
        design = np.column_stack([np.ones_like(magnitudes), predicted[i, :]])
        coefficients, *_ = np.linalg.lstsq(design, residual[i, :], rcond=None)
        slopes.append(coefficients[1])
    slopes = np.asarray(slopes)
    print(
        f"  multiplicative part: median|eps| = {np.median(np.abs(slopes)):.2e} "
        f"(0 means a pure additive offset error)"
    )
    print(
        f"  the nominal S(0) we subtract is off by rms "
        f"{np.sqrt(np.mean((nominal - residual[:, len(magnitudes)//2]) ** 2)):.3e} "
        "at the middle magnitude"
    )


def draw(reference: float, results: Dict[str, dict], magnitudes: Sequence[float],
         teff: float, out_path: Path) -> Path:
    """Two rows: the offsets themselves, and their difference from ``S(0)``.

    The lower row is the point of the figure.  A flux-independent ``c0`` would
    put every magnitude on one curve up top, but at that scale a systematic
    difference of a few hundredths is invisible; subtracting ``S(0)`` makes both
    effects -- the spread between magnitudes and the offset from the constant we
    actually use -- legible.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    magnitudes = np.asarray(magnitudes, float)
    figure, axes = plt.subplots(
        2, 2, figsize=(11.0, 7.6), sharex="col",
        gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True,
    )
    cmap = plt.get_cmap("viridis")
    normaliser = plt.Normalize(magnitudes.min(), magnitudes.max())

    for column, kind in enumerate(("bp", "rp")):
        result = results[kind]
        residual = result["residual"]
        nominal = result["offset"]
        indices = np.arange(residual.shape[0])
        top, bottom = axes[0, column], axes[1, column]

        for index, mag in enumerate(magnitudes):
            colour = cmap(normaliser(mag))
            top.plot(indices, residual[:, index], color=colour, lw=1.2)
            bottom.plot(indices, residual[:, index] - nominal, color=colour, lw=1.2)

        top.plot(
            indices, nominal, color="k", lw=1.1, ls="--",
            label=r"$S(0)$, the constant we subtract",
        )
        top.set_ylabel(r"$c_{0,i}$  at that magnitude", fontsize=8)
        top.set_title(f"{kind.upper()}  ({residual.shape[0]} coefficients)", fontsize=9)
        top.tick_params(labelbottom=False)
        top.legend(fontsize=7, framealpha=0.9)

        bottom.axhline(0.0, color="k", lw=1.1, ls=":")
        bottom.set_xlabel("coefficient index $i$", fontsize=8)
        bottom.set_ylabel(r"$c_{0,i} - S(0)_i$", fontsize=8)
        spread = float(np.max(np.ptp(residual, axis=1)))
        bottom.text(
            0.99, 0.03,
            f"max spread across G: {spread:.3f}",
            transform=bottom.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.85),
        )

        for axis in (top, bottom):
            axis.tick_params(labelsize=7)
            axis.grid(alpha=0.25, lw=0.4)

    scalar_map = plt.cm.ScalarMappable(cmap=cmap, norm=normaliser)
    scalar_map.set_array(magnitudes)
    bar = figure.colorbar(scalar_map, ax=axes, fraction=0.03, pad=0.02)
    bar.set_label("Gaia G magnitude", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    figure.suptitle(
        rf"Affine offset vs magnitude  (blackbody $T={teff:.0f}$ K, "
        rf"reference $G={reference:.1f}$)",
        fontsize=9,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return out_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teff", nargs="+", type=float, default=[5000.0],
                        help="reference blackbody temperature(s), K")
    parser.add_argument("--mag-min", type=float, default=8.0, help="brightest G")
    parser.add_argument("--mag-max", type=float, default=16.0, help="faintest G")
    parser.add_argument("--step", type=float, default=1.0, help="magnitude step")
    parser.add_argument("--outdir", type=Path, default=Path("plots/xp_check"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    bandset = load_band_set()
    magnitudes = np.arange(args.mag_min, args.mag_max + 0.5 * args.step, args.step)

    for teff in args.teff:
        reference, results = measure(teff, magnitudes, bandset)
        for kind in ("bp", "rp"):
            report(kind, results[kind], magnitudes)
        out_path = args.outdir / f"offset_vs_magnitude_T{teff:.0f}K.png"
        print(f"\nwrote {draw(reference, results, magnitudes, teff, out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
