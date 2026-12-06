"""Which per-band SDSS flags are enriched in the spurious colour-colour stripes.

The figure ``plots/sdss/overview.png`` carries a ``g-r`` (x) versus ``r-i`` (y)
panel with three artefacts:

* a **horizontal** stripe (``r-i`` nearly constant, near zero),
* a **vertical** stripe (``g-r`` nearly constant, near zero),
* a **diagonal** stripe (``g-i`` nearly constant, i.e. ``x + y`` fixed).

A wrong *g* moves a star in ``g-r`` only, a wrong *i* moves it in ``r-i`` only,
and a wrong *r* moves it along ``x + y``.  So the horizontal stripe is the *g*
diagnostic, the vertical one the *i* diagnostic, and the diagonal one the *r*
diagnostic -- which is why the ``flags`` column has to be read **per band**
(``flags[:, 1]`` for ``g`` and so on) rather than as the object-level
``photo_flags``.

This script joins the per-band flags fetched by ``scripts/sdss_flags.py`` to the
prepared photometry and, for each artefact, ranks every flag bit by how much
more often it is set in that artefact than in a control sample drawn from the
bulk of the stellar locus.  It then scores candidate veto masks by how much of
each stripe they remove and how much of the control they cost.

    .venv/bin/python scripts/sdss_stripe_flags.py
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

#: SDSS ``flags`` bits this script reports by name (the ones worth vetoing).
NAMES = {
    7: "NOPROFILE",
    8: "NOPETRO",
    9: "MANYPETRO",
    10: "NOPETRO_BIG",
    11: "DEBLEND_TOO_MANY_PEAKS",
    12: "COSMIC_RAY",
    16: "INCOMPLETE_PROFILE",
    17: "INTERP",
    18: "SATURATED",
    19: "NOTCHECKED",
    20: "SUBTRACTED",
    22: "BADSKY",
    24: "TOO_LARGE",
    25: "DEBLENDED_AS_MOVING",
    35: "BAD_COUNTS_ERROR",
    36: "INTERP_CENTER",
    37: "COSMIC_RAY_CENTER",
    38: "DEBLENDED_AS_PSF",
    47: "PSF_FLUX_INTERP",
    48: "BAD_COUNTS_ERROR",
}

#: Bits that disqualify a single band's measurement.  This mirrors
#: ``ssm.surveys.sdss.BAD_FLAGS``; Petrosian and radial-profile bits are left
#: out because we use the PSF flux, not the Petrosian one.
BAD_BITS = (18, 22, 47)  # SATURATED, BADSKY, PSF_FLUX_INTERP


def load_flags(pattern: str, star_index: np.ndarray) -> np.ndarray:
    """``(n_star, 5)`` flags aligned to ``star_index``, -1 where unmatched."""
    sid, flags = [], []
    for path in sorted(glob.glob(pattern)):
        import h5py

        with h5py.File(path, "r") as handle:
            sid.append(np.asarray(handle["sid"][:], dtype=np.int64))
            flags.append(np.asarray(handle["flags"][:], dtype=np.int64))
    sid = np.concatenate(sid)
    flags = np.vstack(flags)
    order = np.argsort(sid)
    sid, flags = sid[order], flags[order]

    out = np.full((len(star_index), 5), -1, dtype=np.int64)
    pos = np.searchsorted(sid, star_index)
    hit = (pos < len(sid)) & (sid[np.clip(pos, 0, len(sid) - 1)] == star_index)
    out[hit] = flags[pos[hit]]
    return out


def bit_word(bits) -> np.ndarray:
    word = np.zeros(1, dtype=np.int64)
    for bit in bits:
        word |= np.int64(1) << np.int64(bit)
    return word


def rank_bits(flags, band, stripe, control):
    """Bits most over-represented in ``stripe`` relative to ``control``."""
    rows = []
    for bit in range(64):
        mask = np.int64(1) << np.int64(bit)
        in_stripe = float(np.mean((flags[stripe, band] & mask) != 0))
        in_control = float(np.mean((flags[control, band] & mask) != 0))
        if in_stripe > 0.005 or in_control > 0.005:
            rows.append((in_stripe - in_control, bit, in_stripe, in_control))
    rows.sort(reverse=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="data/training_xp232k/sdss/sdss.h5")
    parser.add_argument("--flags", default="data/interim/sdss_flags/xp232k/*.h5")
    args = parser.parse_args()

    import h5py

    with h5py.File(args.table, "r") as handle:
        star_index = np.asarray(handle["star_index"][:], dtype=np.int64)
        mags = {b: np.asarray(handle[f"value_{b}"][:], dtype=float) for b in "ugriz"}

    flags = load_flags(args.flags, star_index)
    have = flags[:, 0] >= 0
    print(f"{have.sum():,} of {len(star_index):,} stars carry flags")

    u, g, r, i, z = (mags[b] for b in "ugriz")
    gr, ri, gi = g - r, r - i, g - i
    finite = have & np.isfinite(gr) & np.isfinite(ri)

    # The artefact is a cloud of stars *below* the stellar locus, in the gap
    # between the locus and the white-dwarf sequence.  Defining the stripes as
    # ``|r-i| < 0.06`` instead would mostly count real A stars, because the
    # locus runs through ``r-i = 0``; this region does not.
    cloud = finite & (gr > 0.4) & (gr < 1.2) & (ri < -0.15)
    locus = finite & (gr > 0.4) & (gr < 1.2) & (ri > -0.15) & (ri < 0.45)
    print(
        f"off-locus cloud {cloud.sum():,} | on-locus {locus.sum():,}"
    )

    for label, stripe, band, bname in (
        ("off-locus cloud", cloud, 3, "i"),
        ("off-locus cloud", cloud, 1, "g"),
        ("off-locus cloud", cloud, 2, "r"),
    ):
        print(f"\n=== {label}: {bname} band (flags[:, {band}]) ===")
        for excess, bit, a, c in rank_bits(flags, band, stripe, locus)[:8]:
            print(
                f"  bit {bit:2d} 0x{1 << bit:<14x} {NAMES.get(bit, ''):<24}"
                f" cloud {a:7.2%}  locus {c:7.2%}  {excess:+7.2%}"
            )

    # --- candidate vetoes -------------------------------------------------
    word = int(bit_word(BAD_BITS)[0])
    good = (flags & word) == 0  # (n, 5): band clean by flags alone

    def show(name, keep_g, keep_r, keep_i):
        """Score a candidate by how much of the artefact it removes."""
        clear = keep_g & keep_r & keep_i
        print(
            f"  {name:<38} cloud left {np.sum(cloud & clear):5d}"
            f" ({np.sum(cloud & clear) / max(cloud.sum(), 1):6.2%} of"
            f" {cloud.sum():,}), locus left {np.sum(locus & clear):6,}"
            f" ({np.sum(locus & clear) / max(locus.sum(), 1):6.2%})"
        )

    print("\n=== candidate vetoes (band vetoed -> NaN, star kept) ===")
    for name, bits in (
        ("SATURATED", (18,)),
        ("SATURATED|BADSKY", (18, 22)),
        ("SATURATED|BADSKY|PSF_FLUX_INTERP", (18, 22, 47)),
        ("+ COSMIC_RAY|INTERP", (12, 17, 18, 22, 47)),
        ("+ INTERP_CENTER|SATUR_CENTER", (17, 18, 22, 43, 44, 47)),
    ):
        inner = int(sum(1 << b for b in bits))
        ok = (flags & inner) == 0
        show(name, ok[:, 1], ok[:, 2], ok[:, 3])

    print(f"\n  cloud g magnitudes:   median {np.median(g[cloud]):.2f}")
    print(f"  locus g magnitudes:   median {np.median(g[locus]):.2f}")

    # The cloud is bright and precise, which is why an SNR cut cannot touch it.
    import h5py

    with h5py.File(args.table, "r") as handle:
        err_r = np.asarray(handle["error_r"][:], dtype=float)
        err_i = np.asarray(handle["error_i"][:], dtype=float)
    print(f"\n  cloud SNR(r) median {1.0857 / np.median(err_r[cloud]):.0f},"
          f"  SNR(i) median {1.0857 / np.median(err_i[cloud]):.0f}")
    for threshold in (3.0, 10.0):
        passes = (1.0857 / err_r > threshold) & (1.0857 / err_i > threshold)
        print(f"  requiring SNR > {threshold:.0f} in r and i keeps"
              f" {np.sum(cloud & passes):,} of the {cloud.sum():,} cloud stars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
