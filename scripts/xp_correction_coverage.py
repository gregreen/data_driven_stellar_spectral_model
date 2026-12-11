#!/usr/bin/env python
"""Do the published coefficients fall in the correction's forbidden gaps?

The correction images a pre-correction bin ``[l, h]`` onto ``[l + d, h + d]``.
Because ``d`` changes from bin to bin, consecutive images overlap where ``d``
falls and leave a **gap** where it rises.  A gap is an interval of published
first-coefficient values that the forward map cannot produce.

That gives a clean empirical test of which space the archive serves:

* **pre-corrected** -- ``c[0]`` is a raw value, uniformly spread over the whole
  range, so stars land in the gaps in proportion to their width.  Expect
  roughly (gap measure / range) x N stars.
* **corrected** -- ``c[0]`` is always inside some bin's image, so a gap can only
  be reached by measurement noise.  Expect far fewer, and in particular the
  density in the gaps should be far *below* the density in the neighbouring
  intervals.

The script compares the observed gap count against the count predicted from the
density of the intervals immediately on either side, which removes the need to
assume a distribution.

It reads the observation table and the extracted correction table; it changes
nothing.  Run with the project venv::

    python scripts/xp_correction_coverage.py
    python scripts/xp_correction_coverage.py --data data/observations_xp318k.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ssm.config import OBSERVATIONS_PATH
from ssm.xp_correction import XP_KINDS, anti_correct, bin_index, load_correction


def scan(table, c0: np.ndarray) -> dict:
    """Count the stars in each coverage class and predict the gap occupancy."""
    interval = bin_index(table, c0)
    coverage = table.coverage[interval]
    widths = np.diff(table.breaks)

    counts = np.bincount(interval, minlength=table.n_interval).astype(float)
    gaps = table.coverage == 0
    observed_gap = float(counts[gaps].sum())

    # Predicted occupancy of each gap from the density of its two neighbours, so
    # that a smooth but non-uniform c0 distribution does not masquerade as an
    # excess or a deficit.
    predicted = 0.0
    for index in np.flatnonzero(table.coverage == 0):
        neighbours = [index - 1, index + 1]
        neighbours = [j for j in neighbours if 0 <= j < table.n_interval]
        neighbour_counts = sum(counts[j] for j in neighbours)
        neighbour_widths = sum(widths[j] for j in neighbours)
        if neighbour_widths > 0.0:
            predicted += widths[index] * neighbour_counts / neighbour_widths

    applied = table.applied[interval]
    change = np.abs(applied - table.corr[0][None, :])
    return {
        "n": int(c0.size),
        "normal": int(np.sum(coverage == 1)),
        "overlap": int(np.sum(coverage == 2)),
        "gap": int(observed_gap),
        "gap_predicted": float(predicted),
        "gap_width": float(widths[gaps].sum()),
        "span": float(table.breaks[-1] - table.breaks[0]),
        "max_change_vs_bin0": float(change.max()),
        "median_change_vs_bin0": float(np.median(change)),
    }


def report(kind: str, result: dict) -> None:
    fraction = result["gap_width"] / result["span"]
    observed, predicted = result["gap"], result["gap_predicted"]
    print(f"\n{kind.upper()}  ({result['n']} stars with coefficients)")
    print(f"  in normal intervals   {result['normal']:9d}")
    print(f"  in overlap intervals  {result['overlap']:9d}")
    print(f"  in gap intervals      {observed:9d}")
    print(f"  gaps occupy {result['gap_width']:.3f} of a {result['span']:.1f} span "
          f"= {fraction:.2e}")
    print(f"  predicted from neighbouring density: {predicted:.1f} stars")
    if predicted > 0:
        ratio = observed / predicted
        print(f"  observed / predicted  {ratio:.3f}")
        print(
            "  VERDICT  "
            + (
                "coefficients look PRE-CORRECTED (gaps are populated as expected)"
                if ratio > 0.5
                else "coefficients look CORRECTED (gaps are avoided)"
            )
        )
    print(f"  largest change vs always using bin 0: {result['max_change_vs_bin0']:.4f} "
          f"(median {result['median_change_vs_bin0']:.4f})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=OBSERVATIONS_PATH)
    args = parser.parse_args(argv)

    from ssm.dataset import load_observations

    print(f"reading {args.data}")
    observations = load_observations(args.data)

    for kind in XP_KINDS:
        flag = f"has_xp_{kind}"
        if flag not in observations:
            print(f"\n{kind.upper()}: the table carries no XP coefficients")
            continue
        present = np.asarray(observations[flag], dtype=bool)
        coefficients = np.asarray(observations[f"c_{kind}"])[present]
        table = load_correction(kind)

        c0 = coefficients[:, 0]
        print(f"\n{kind.upper()}: c[0] ranges {c0.min():.4f} to {c0.max():.4f} "
              f"(median {np.median(c0):.4f}); the table spans "
              f"{table.raw_edges[0]:.4f} to {table.raw_edges[-1]:.4f}")
        percentiles = np.percentile(c0, [0.1, 1, 25, 50, 75, 99, 99.9])
        print("  percentiles 0.1/1/25/50/75/99/99.9: "
              + "  ".join(f"{value:.1f}" for value in percentiles))
        outside = int(np.sum((c0 < table.breaks[0]) | (c0 > table.breaks[-1])))
        print(f"  stars outside the table range (clipped): {outside} "
              f"({100.0 * outside / c0.size:.1f}%)")

        report(kind, scan(table, c0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
