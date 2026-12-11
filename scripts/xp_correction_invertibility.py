#!/usr/bin/env python
"""Is the input correction invertible?

GaiaXPy selects a correction bin from the **pre-correction** first coefficient,
so the published (corrected) coefficient is

    c0_corr = c0_pre + d(k),        k = bin(c0_pre),

with ``d(k)`` the first component of bin ``k``'s correction and the bins a set of
intervals of ``c0_pre``.  Recovering ``c0_pre`` from a published ``c0_corr``
therefore requires inverting that map.

The map is piecewise linear with slope 1, so it is invertible **iff it is
strictly increasing**, i.e. iff at every bin edge no value is skipped.  Writing
the edge between bins ``k-1`` and ``k`` as ``e_k``:

    left limit   = e_k + d(k-1)
    right limit  = e_k + d(k)
    invertible at that edge  <=>  d(k) > d(k-1)

If ``d`` ever *decreases* going up the bins, the two branches overlap by
``d(k-1) - d(k)`` and the published coefficient is consistent with two different
pre-correction values: the inverse is multi-valued and the space cannot be
recovered without extra information.

This script measures that and draws the transformation.  Exit status is 0 when
both bands are strictly monotone, 1 otherwise.
"""

from __future__ import annotations

import sys

import numpy as np

BANDS = ("bp", "rp")


def load_table():
    """Extract the bin edges and corrections from GaiaXPy (no caching needed here)."""
    from gaiaxpy.input_reader import input_correction as ic

    return ic.prepare_corrections(ic.read_correction_file())


def band_edges(entry) -> tuple:
    """``(raw_edges, delta0)`` -- bin boundaries on ``c0_pre`` and the offsets."""
    raw_edges = np.concatenate([entry["mag_min"], entry["mag_max"][-1:]])
    return raw_edges, np.asarray(entry["corr"])[:, 0]


def forward(c0_pre: np.ndarray, raw_edges: np.ndarray, delta0: np.ndarray) -> np.ndarray:
    """Apply the piecewise-constant correction to a pre-correction coefficient."""
    inner = np.clip(raw_edges[1:-1], raw_edges[0], raw_edges[-1])
    bins = np.searchsorted(inner, c0_pre, side="right")
    return c0_pre + delta0[bins]


def check(kind: str, entry) -> dict:
    raw_edges, delta0 = band_edges(entry)
    steps = np.diff(delta0)
    decreasing = np.flatnonzero(steps < 0.0)

    # Where the map turns over, the interval [left limit, right limit] is
    # traversed backwards, so that range of c0_corr has two pre-images.
    edge_positions = raw_edges[1:-1]
    left = edge_positions + delta0[:-1]
    right = edge_positions + delta0[1:]
    overlaps = np.maximum(left - right, 0.0)

    print(f"\n{kind.upper()}: {len(delta0)} bins, c0_pre from {raw_edges[0]:.3f} "
          f"to {raw_edges[-1]:.3f}")
    print(f"  delta0 spans [{delta0.min():+.6f}, {delta0.max():+.6f}], "
          f"strictly increasing: {bool(np.all(steps > 0))}")
    print(f"  edges where delta0 decreases: {decreasing.size} of {steps.size}")
    if decreasing.size:
        worst = int(np.argmax(overlaps))
        print(f"  largest backwards step: {steps.min():+.6f} "
              f"at c0_pre = {edge_positions[worst]:.3f}")
        print(f"  total non-invertible measure in c0_corr: {overlaps.sum():.6f} "
              f"({100.0 * overlaps.sum() / (raw_edges[-1] - raw_edges[0]):.4f}% of the range)")
        # At a backwards edge both branches are self-consistent, so the bin cannot
        # be decided from c0_corr alone.  What does picking wrong cost?
        corr = np.asarray(entry["corr"])
        ambiguity = np.array([
            np.linalg.norm(corr[k + 1] - corr[k]) for k in decreasing
        ])
        print(f"  cost of guessing the wrong branch: |delta corr| up to "
              f"{ambiguity.max():.6f} (median {np.median(ambiguity):.6f}), "
              f"and c0 in error by up to {overlaps.max():.6f}")
        print(f"  affected fraction of c0_corr values: "
              f"{overlaps.sum() / (raw_edges[-1] - raw_edges[0]):.2e}")

    # An independent check that needs no reasoning about edges: sweep the map and
    # look for any place the output fails to increase.
    probe = np.linspace(raw_edges[0], raw_edges[-1], 2_000_001)
    mapped = forward(probe, raw_edges, delta0)
    if np.any(np.diff(mapped) <= 0.0):
        bad = np.flatnonzero(np.diff(mapped) <= 0.0)
        print(f"  SWEEP: map fails to increase at {bad.size} of {probe.size - 1} "
              f"sample intervals (first at c0_pre = {probe[bad[0]]:.3f})")
    else:
        print(f"  SWEEP: map increases everywhere over {probe.size - 1} intervals")
    return {
        "raw_edges": raw_edges, "delta0": delta0, "overlaps": overlaps,
        "invertible": bool(np.all(steps > 0.0)),
    }


def draw(results: dict, out_path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.4), constrained_layout=True)
    for row, kind in enumerate(BANDS):
        raw_edges, delta0 = results[kind]["raw_edges"], results[kind]["delta0"]

        # Sample densely, and include the edges themselves doubled so the jump
        # is drawn as a step rather than a slanted line.
        interior = np.linspace(raw_edges[0], raw_edges[-1], 4000)
        probe = np.unique(np.concatenate([interior, raw_edges]))
        mapped = forward(probe, raw_edges, delta0)

        linear, loglog = axes[row, 0], axes[row, 1]
        linear.plot(probe, mapped, color="#1f5fbf", lw=1.4,
                    label=r"$c_0^\mathrm{corr}=c_0^\mathrm{pre}+\Delta c_0$")
        linear.plot(raw_edges[[0, -1]], raw_edges[[0, -1]], color="k", lw=1.0,
                    ls="--", label="no correction")
        for edge in raw_edges[1:-1]:
            linear.axvline(edge, color="0.8", lw=0.4, zorder=0)
        linear.set_title(f"{kind.upper()}: linear scale", fontsize=9)
        linear.set_xlabel(r"$c_0^\mathrm{pre-corr}$", fontsize=8)
        linear.set_ylabel(r"$c_0^\mathrm{corr}$", fontsize=8)
        linear.legend(fontsize=7, loc="upper left")
        linear.grid(alpha=0.25, lw=0.4)
        linear.tick_params(labelsize=7)
        if not results[kind]["invertible"]:
            linear.text(
                0.98, 0.04,
                "NOT strictly invertible\n(%d overlapping edges, "
                "%.1e of the range)" % (
                    int(results[kind]["overlaps"].astype(bool).sum()),
                    results[kind]["overlaps"].sum()
                    / (raw_edges[-1] - raw_edges[0]),
                ),
                transform=linear.transAxes, ha="right", va="bottom", fontsize=7,
                color="#c02020", weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c02020"),
            )

        positive = (probe > 0) & (mapped > 0)
        loglog.loglog(probe[positive], mapped[positive], color="#1f5fbf", lw=1.4,
                      label="corrected")
        loglog.plot(probe[positive], probe[positive], color="k", lw=1.0, ls="--",
                    label="identity")
        loglog.set_title(f"{kind.upper()}: log-log (positive values only)", fontsize=9)
        loglog.set_xlabel(r"$c_0^\mathrm{pre-corr}$", fontsize=8)
        loglog.set_ylabel(r"$c_0^\mathrm{corr}$", fontsize=8)
        loglog.legend(fontsize=7, loc="upper left")
        loglog.grid(alpha=0.25, lw=0.4, which="both")
        loglog.tick_params(labelsize=7)

    figure.suptitle("Gaia XP input correction on the first coefficient", fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    from pathlib import Path

    table = load_table()
    results = {kind: check(kind, table[kind]) for kind in BANDS}
    out_path = Path("plots/xp_check/correction_invertibility.png")
    draw(results, out_path)
    print(f"\nwrote {out_path}")
    verdict = all(results[k]["invertible"] for k in BANDS)
    print(f"\nverdict: the correction is {'INVERTIBLE' if verdict else 'NOT invertible'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
