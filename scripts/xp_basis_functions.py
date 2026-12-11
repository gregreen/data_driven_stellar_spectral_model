#!/usr/bin/env python
"""What do the inverse operator's basis functions look like in wavelength space?

The likelihood prefers spectra that ring, so it is worth seeing which
coefficient directions produce that ringing.  Each column of the pseudo-inverse
is the spectrum that one coefficient alone would call for, so this script probes
them directly: build the coefficient vector

    c = (1, 0, ..., 0.1 at index i, ..., 0)

and run it through the same regularised inversion the panels use.  The leading
1 is deliberate -- many of the higher coefficients drive negative excursions, and
a positive baseline keeps the resulting spectrum mostly positive, which the log
parametrisation requires.

Because the inversion is nonlinear (it fits ``ln f``), these are not basis
functions in the linear-algebra sense; they are the *response* to a fixed 0.1
perturbation of each coefficient on top of the baseline.  That is the quantity
that actually matters when asking which directions the fit can use.

The covariance is a diagonal at 1% of each coefficient, matching the closure test
in ``scripts/xp_roundtrip.py``; a per-star covariance would change the shapes,
since the weights decide which directions the inversion is allowed to trust.

One figure per group of four indices.  Colour encodes the index and is the same
for BP and RP; line style distinguishes the instruments.  Files are written to
``plots/xp_check/basis_functions_NN.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ssm.diagnostics import _wavelength_axis
from ssm.starplot import reconstruct
from ssm.xp_data import pack_lower_indices
from ssm.xp_projection import XP_N_COEFFICIENTS, build_or_load_operator

#: Size of the perturbation applied to one coefficient, on top of the baseline.
PERTURBATION = 0.1

#: Relative 1-sigma of the assumed diagonal covariance.
RELATIVE_SIGMA = 0.01

#: Colours for the four indices in a figure, reused in every figure so that the
#: same basis index always has the same colour.
COLOURS = ("#1f5fbf", "#c02020", "#2ca02c", "#ff7f0e")


def diagonal_covariance(coefficients: np.ndarray) -> np.ndarray:
    """Pack a **uniform** diagonal covariance.

    Uniform, not proportional to ``|c|``: the probe vectors are zero in almost
    every entry, and a covariance that vanishes there weights those rows by
    ``1/sigma`` ~ 1e12, which swamps the two coefficients actually being probed
    and flattens the response into a wavelength-independent constant.  With a
    uniform scale the whitening is a single scalar, so it cancels between the
    design and the target and the response depends only on ``P``, ``mu`` and
    ``nu``.
    """
    sigma = np.full(coefficients.size, RELATIVE_SIGMA * abs(coefficients[0]))
    rows, cols = pack_lower_indices(sigma.size)
    return np.where(rows == cols, sigma[rows], 0.0)


def response(kind: str, operator, index: int) -> Tuple[np.ndarray, np.ndarray]:
    """Spectrum from ``(1, 0.1 at ``index``)`` and the wavelength axis."""
    matrix, offset, wavelength_angstrom = operator
    coefficients = np.zeros(matrix.shape[0])
    coefficients[0] = 1.0
    if index > 0:
        coefficients[index] = PERTURBATION
    packed = diagonal_covariance(coefficients)
    reconstruction = reconstruct(coefficients, packed, operator, label=kind)
    return reconstruction.flux, wavelength_angstrom / 1.0e4


def draw(group: int, indices: Sequence[int], responses: Dict[str, dict], outdir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.6, 4.6))
    low, high = np.inf, -np.inf

    for position, index in enumerate(indices):
        colour = COLOURS[position % len(COLOURS)]
        for kind in ("bp", "rp"):
            entry = responses[kind].get(index)
            if entry is None:
                continue
            flux, wavelength_um = entry
            axis.plot(
                wavelength_um, flux, color=colour, lw=1.3, ls="-",
                label=f"basis {index}" if kind == "bp" else None,
            )
            low = min(low, float(wavelength_um.min()))
            high = max(high, float(wavelength_um.max()))

    axis.axhline(0.0, color="k", lw=0.9, ls=":")
    _wavelength_axis(axis, max(low / 1.02, 0.28), min(high * 1.02, 1.10))
    axis.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    axis.set_ylabel(
        r"$(f_i - f_\mathrm{baseline})\,/\,f_\mathrm{baseline}$", fontsize=8
    )
    axis.tick_params(labelsize=7)
    axis.grid(alpha=0.2, which="both", lw=0.4)
    axis.legend(fontsize=7, framealpha=0.9, loc="upper right",
                title="colour = index", title_fontsize=6.5)
    axis.set_title(
        f"inverse-operator responses, coefficients {indices[0]}–{indices[-1]} "
        rf"(baseline $c_0=1$, perturbation ${PERTURBATION}$)",
        fontsize=8,
    )
    figure.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"basis_functions_{group:02d}.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def draw_baseline(baselines: Dict[str, tuple], outdir: Path) -> Path:
    """The ``(1, 0, 0, ...)`` spectra themselves, in absolute flux.

    These are the reference the fractional responses are measured against, so
    they cannot appear in those figures -- their own curve would be identically
    zero.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.0, 4.4))
    low, high = np.inf, -np.inf
    for kind, colour in (("bp", "#1f5fbf"), ("rp", "#c02020")):
        flux, wavelength_um = baselines[kind]
        axis.plot(
            wavelength_um, flux / flux.max(), color=colour, lw=1.4, ls="-",
            label=kind.upper(),
        )
        low = min(low, float(wavelength_um.min()))
        high = max(high, float(wavelength_um.max()))
        print(
            f"  {kind.upper()} baseline: median {np.median(flux):.4e}  "
            f"min {flux.min():.4e}  max {flux.max():.4e}  "
            f"max/min {flux.max() / flux.min():.2f}"
        )

    _wavelength_axis(axis, max(low / 1.02, 0.28), min(high * 1.02, 1.10))
    axis.set_xlabel(r"wavelength [$\mathrm{\mu}$m]", fontsize=8)
    axis.set_ylabel(
        r"$f_\lambda / \max(f_\lambda)$  (each curve normalised)", fontsize=8
    )
    axis.tick_params(labelsize=7)
    axis.grid(alpha=0.2, which="both", lw=0.4)
    axis.legend(fontsize=7, framealpha=0.9)
    axis.set_title(r"baseline spectrum, $c=(1, 0, 0, \ldots)$, peak-normalised", fontsize=9)
    figure.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "basis_functions_baseline.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=Path("plots/xp_check"))
    parser.add_argument("--per-figure", type=int, default=4)
    parser.add_argument(
        "--max-index", type=int, default=None,
        help="stop after this coefficient (for a quick - or timed - partial run)",
    )
    args = parser.parse_args(argv)

    import time

    started = time.time()
    operators = {kind: build_or_load_operator(kind) for kind in ("bp", "rp")}
    print(f"operators ready in {time.time() - started:.1f} s")
    highest = max(XP_N_COEFFICIENTS[kind] - 1 for kind in operators)
    if args.max_index is not None:
        highest = min(highest, args.max_index)
    print(f"probing coefficients 1-{highest}")

    responses: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {
        kind: {} for kind in operators
    }
    baselines: Dict[str, tuple] = {}
    for kind, operator in operators.items():
        count = min(XP_N_COEFFICIENTS[kind] - 1, highest)
        started = time.time()
        # Plot the response as a fraction of the unperturbed spectrum: in absolute
        # flux the higher coefficients shift the level by well under a percent,
        # which collapses every curve above index ~5 onto the baseline.
        baseline, wavelength_um = response(kind, operator, 0)
        baselines[kind] = (baseline, wavelength_um)
        responses[kind] = {}
        for index in range(1, count + 1):
            flux, _ = response(kind, operator, index)
            responses[kind][index] = ((flux - baseline) / baseline, wavelength_um)
        print(f"  {kind.upper()}: {count} responses in {time.time() - started:.1f} s")

    written: List[Path] = []
    print("baseline spectra:")
    written.append(draw_baseline(baselines, args.outdir))
    for group in range(0, (highest + args.per_figure - 1) // args.per_figure):
        first = group * args.per_figure + 1
        indices = list(range(first, first + args.per_figure))
        written.append(draw(group, indices, responses, args.outdir))

    print(f"\nwrote {len(written)} figures:")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
