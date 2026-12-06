#!/usr/bin/env python
"""Colour-colour analysis of VVV DR4.2 (VizieR II/376) against 2MASS.

Two questions:

1. How much of the VVV *J-H* vs *H-Ks* plane is junk, and what does that junk
   look like?  The 2MASS diagram from the same stars is much cleaner, so VVV is
   either noisier or contaminated.
2. Which of the DR4.2 quality columns (`ppErrBits`, `pStar`, `pGal`, `pNoise`,
   `Clst`, `Cl`, `Prim`) actually remove that junk, and at what cost in
   retained sources?

Sources are sampled by cone search at a grid of Galactic coordinates rather
than through our own crossmatched stars, so that the sample is not biased by
the association step: spurious VVV detections are exactly what we want to see.

    python scripts/vvv_cc_analysis.py fetch      # sample -> data/interim/vvv_cc
    python scripts/vvv_cc_analysis.py report     # statistics to stdout
    python scripts/vvv_cc_analysis.py plot       # plots/vvv/*.png

VVV DR4.2 has two independent photometric passes per band, suffixed ``1`` and
``2`` (e.g. ``J1ap3``/``J2ap3``, from MJD ~55250-55900 and ~56750-57300
respectively).  Both are analysed: the survey module currently uses pass 1.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("vvv_cc")

ASU_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
TABLE = "II/376/vvv4"
CACHE = Path("data/interim/vvv_cc/vvv_sample.fits")
TWOMASS = Path("data/training_xp318k/twomass/twomass.h5")
PLOT_DIR = Path("plots/vvv")

#: (l, b) sampling centres, degrees.  Bulge (|l|<10) and a few disk fields; the
#: spread matters more than the exact positions.
CENTRES = [
    (0.0, 0.0), (0.0, -1.5), (0.0, 1.5), (2.0, -0.5), (-2.0, -0.5),
    (5.0, -0.5), (-5.0, -0.5), (8.0, 0.5), (-8.0, 0.5),
    (-15.0, -1.0), (-20.0, 0.0), (-25.0, -1.0), (-30.0, -0.5),
    (-35.0, -1.0), (-40.0, 0.0), (-45.0, -1.0), (-50.0, 0.5),
    (-55.0, -1.0), (-60.0, 1.0), (-62.0, -1.0),
]

COLS = [
    "RAJ2000", "DEJ2000",
    "J1ap3", "e_J1ap3", "J1perrb", "J2ap3", "e_J2ap3", "J2perrb",
    "H1ap3", "e_H1ap3", "H1perrb", "H2ap3", "e_H2ap3", "H2perrb",
    "Ks1ap3", "e_Ks1ap3", "Ks1perrb", "Ks2ap3", "e_Ks2ap3", "Ks2perrb",
    "pStar", "pGal", "pNoise", "Clst", "Cl", "Prim", "PriOrSec",
]


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
def _parse_tsv(text: str) -> dict[str, np.ndarray]:
    """Rows of an ASU/TSV answer, keyed by the requested column names.

    The query asks for ``-out=**`` because several II/376 columns cannot be
    named individually: ``J1perrb`` (``ppErrBits``) and ``PriOrSec`` silently
    return *zero rows* when listed in ``-out``, while ``**`` returns them.
    Columns are therefore located through the header line of the answer rather
    than by position.
    """
    lines = text.splitlines()
    sep = next((i for i, l in enumerate(lines) if l.startswith("---")), None)
    if sep is None:
        return {}
    # The header is the last non-comment line above the separator; the units
    # line sits between the two.
    header = None
    for i in range(sep - 1, -1, -1):
        if lines[i].startswith("#"):
            continue
        if "RAJ2000" in lines[i]:
            header = [h.strip() for h in lines[i].split("\t")]
            break
    if header is None:
        return {}
    index = {name: j for j, name in enumerate(header)}
    rows = [l.split("\t") for l in lines[sep + 1:] if l.strip()]
    if not rows:
        return {}
    out: dict[str, np.ndarray] = {}
    n = len(rows)
    for name in COLS:
        j = index.get(name)
        if j is None or any(len(r) <= j for r in rows):
            out[name] = np.full(n, np.nan)
            continue
        vals = [r[j].strip() for r in rows]
        try:
            out[name] = np.array(
                [np.nan if v in ("", "--", "null") else v for v in vals], dtype=float
            )
        except ValueError:
            out[name] = np.full(n, np.nan)
    return out


def fetch(force: bool = False, radius_arcmin: float = 5.0, max_rows: int = 10000) -> Path:
    import requests
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.table import Table

    if CACHE.exists() and not force:
        log.info("sample already cached: %s", CACHE)
        return CACHE

    coords = SkyCoord(l=[c[0] for c in CENTRES] * u.deg, b=[c[1] for c in CENTRES] * u.deg,
                      frame="galactic").icrs
    chunks: list[dict] = []
    for k, (ra, dec) in enumerate(zip(coords.ra.deg, coords.dec.deg), 1):
        params = {
            "-source": TABLE,
            "-c": f"{ra:.4f}{dec:+.4f}",
            "-c.rm": f"{radius_arcmin}",
            # See _parse_tsv: naming perrb/PriOrSec in -out empties the answer.
            "-out": "**",
            "-out.max": str(max_rows),
        }
        try:
            r = requests.get(ASU_URL, params=params, timeout=300)
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            log.warning("cone %d/%d at %.3f %+.3f failed: %s", k, len(coords), ra, dec, exc)
            continue
        data = _parse_tsv(r.text)
        if not data:
            log.warning("cone %d/%d returned no rows", k, len(coords))
            continue
        chunks.append(data)
        log.info("cone %d/%d %8d rows (l=%+.1f b=%+.1f)", k, len(coords),
                 len(data["RAJ2000"]), CENTRES[k - 1][0], CENTRES[k - 1][1])

    if not chunks:
        raise SystemExit("no data retrieved")
    merged = {k: np.concatenate([c[k] for c in chunks]) for k in COLS}
    table = Table(merged)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.write(CACHE, format="fits", overwrite=True)
    log.info("wrote %s (%d rows)", CACHE, len(table))
    return CACHE


# ---------------------------------------------------------------------------
# cuts under test
# ---------------------------------------------------------------------------
def colors(sample: dict, pass_: int = 1):
    j = sample[f"J{pass_}ap3"]
    h = sample[f"H{pass_}ap3"]
    k = sample[f"Ks{pass_}ap3"]
    ej = sample[f"e_J{pass_}ap3"]
    eh = sample[f"e_H{pass_}ap3"]
    ek = sample[f"e_Ks{pass_}ap3"]
    return j - h, h - k, np.hypot(ej, eh), np.hypot(eh, ek)


#: Brightest usable magnitude per band, identical to
#: ``ssm.surveys.vvv.BRIGHT_LIMIT`` (kept in step by the report below).
BRIGHT_LIMIT = {"J": 12.0, "H": 13.0, "Ks": 12.5}


def unsaturated(sample: dict, pass_: int = 1) -> np.ndarray:
    """Row-level version of the module's brightness test (all three bands)."""
    return (
        np.isfinite(sample[f"J{pass_}ap3"])
        & np.isfinite(sample[f"H{pass_}ap3"])
        & np.isfinite(sample[f"Ks{pass_}ap3"])
        & (sample[f"J{pass_}ap3"] > BRIGHT_LIMIT["J"])
        & (sample[f"H{pass_}ap3"] > BRIGHT_LIMIT["H"])
        & (sample[f"Ks{pass_}ap3"] > BRIGHT_LIMIT["Ks"])
    )


def candidates(sample: dict, pass_: int = 1) -> dict[str, np.ndarray]:
    """Boolean masks for the cuts we are considering, on one photometric pass."""
    ej = sample[f"e_J{pass_}ap3"]
    eh = sample[f"e_H{pass_}ap3"]
    ek = sample[f"e_Ks{pass_}ap3"]
    ok = np.isfinite(ej) & np.isfinite(eh) & np.isfinite(ek) & (ej < 50) & (eh < 50) & (ek < 50)
    current = (sample["pStar"] > 0.5) & (sample["Prim"] == 1)
    precise = ok & (ej < 0.15) & (eh < 0.15) & (ek < 0.15)
    return {
        "all": np.ones(len(ej), bool),
        "prim": sample["Prim"] == 1,
        "pstar>0.5": sample["pStar"] > 0.5,
        "pstar>0.9": sample["pStar"] > 0.9,
        "pstar>0.99": sample["pStar"] > 0.99,
        "pnoise<0.5": sample["pNoise"] < 0.5,
        "unsaturated": unsaturated(sample, pass_),
        "err<0.15": precise,
        "err<0.05": ok & (ej < 0.05) & (eh < 0.05) & (ek < 0.05),
        "current": current,
        "current+err<0.15": current & precise,
        "current+unsat+err": current & unsaturated(sample, pass_) & precise,
    }


# ---------------------------------------------------------------------------
# the empirical stellar locus
# ---------------------------------------------------------------------------
def ridge(c1: np.ndarray, c2: np.ndarray, w: np.ndarray, nbins: int = 40) -> np.poly1d:
    """Polynomial fit to the ridge line of a colour-colour diagram.

    The locus is traced by the *median* ``c2`` in bins of ``c1``, using only
    the trusted subset ``w`` (small errors, high stellar probability).  A cubic
    is enough for the near-vertical stellar locus and is stable where the
    surface density is high.
    """
    xs, ys = [], []
    edges = np.quantile(c1[w], np.linspace(0.01, 0.99, nbins + 1))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = w & (c1 >= lo) & (c1 < hi)
        if sel.sum() < 200:
            continue
        xs.append(np.median(c1[sel]))
        ys.append(np.median(c2[sel]))
    return np.poly1d(np.polyfit(xs, ys, 3, w=np.ones(len(xs))))


def off_locus(sample: dict, pass_: int = 1, tol: float = 0.15):
    """Return ``(c1, c2, residual, off)`` for one pass.

    ``off`` marks sources that are far from the VVV locus *or* have unphysical
    colours (blue-ward of anything a star can be).
    """
    c1, c2, e1, e2 = colors(sample, pass_)
    trusted = (
        (sample["pStar"] > 0.99)
        & (sample["Prim"] == 1)
        & (sample[f"e_J{pass_}ap3"] < 0.05)
        & (sample[f"e_H{pass_}ap3"] < 0.05)
        & (sample[f"e_Ks{pass_}ap3"] < 0.05)
        & np.isfinite(c1) & np.isfinite(c2)
        & (c1 > -0.3) & (c1 < 4.0)
    )
    fit = ridge(c1, c2, trusted)
    resid = c2 - fit(c1)
    unphysical = (c1 < -0.1) | (c1 > 4.0) | (c2 < -0.4) | (c2 > 3.0)
    off = ~np.isfinite(resid) | unphysical | (np.abs(resid) > tol)
    return c1, c2, resid, off


def report() -> None:
    from astropy.table import Table

    tab = Table.read(CACHE)
    sample = {c: np.asarray(tab[c], dtype=float) for c in tab.colnames}

    print(f"VVV DR4.2 sample: {len(tab):,} rows from {len(CENTRES)} cones")
    print("Fractions are always taken with respect to colour-complete rows "
          "(finite J-H and H-Ks), never the raw row count.\n")

    for pass_ in (1, 2):
        c1, c2, resid, off = off_locus(sample, pass_)
        valid = np.isfinite(c1) & np.isfinite(c2)
        print(f"--- pass {pass_} (J{pass_}ap3 ...) ---")
        print(f"  colour-complete rows: {valid.sum():,} / {len(valid):,}")
        print(f"  off-locus fraction (tol 0.15 mag): {off[valid].mean():.3%}")
        print(f"  locus scatter (trusted subset): {np.nanstd(resid[valid & ~off]):.4f} mag")
        for name, mask in candidates(sample, pass_).items():
            keep = mask & valid
            if keep.sum() == 0:
                continue
            print(f"    {name:18s} keeps {keep.sum() / valid.sum():6.2%}  "
                  f"off-locus {off[keep].mean():6.2%}")
        print()

    c1, c2, _, off = off_locus(sample, 1)
    valid = np.isfinite(c1) & np.isfinite(c2)

    # Where does the junk live?  The answer decides whether an error cut is
    # enough or a magnitude cut is needed too.
    print("--- off-locus fraction versus brightness (pass 1) ---")
    ks = sample["Ks1ap3"]
    for lo, hi in [(0, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 20)]:
        sel = valid & (ks >= lo) & (ks < hi)
        if sel.sum() > 200:
            print(f"  Ks {lo:2d}-{hi:2d}: {sel.sum():7,d} rows, off-locus {off[sel].mean():6.2%}")

    # ppErrBits: single-bit contrast.  A useful bit removes junk; a useless one
    # only costs sources.
    print("\n--- ppErrBits single-bit contrast (pass 1) ---")
    print("  bit   value   band  set     off-locus(set)  off-locus(unset)  excess")
    for band in ("J", "H", "Ks"):
        bits = np.nan_to_num(sample[f"{band}1perrb"], nan=0).astype(np.int64)
        for b in range(0, 24):
            bit = 1 << b
            sel = valid & ((bits & bit) != 0)
            unsel = valid & ((bits & bit) == 0)
            if sel.sum() < 500 or unsel.sum() < 500:
                continue
            a, c = off[sel].mean(), off[unsel].mean()
            print(f"  {b:3d} {bit:8d}   {band:3s}  {sel.sum() / valid.sum():6.2%}  "
                  f"{a:12.2%}  {c:14.2%}  {a - c:+7.2%}")

    # 2MASS reference, measured the same way.
    if TWOMASS.exists():
        import h5py

        with h5py.File(TWOMASS, "r") as f:
            j, h, k = (np.asarray(f[f"value_{b}"][:], float) for b in ("J", "H", "Ks"))
        m = np.isfinite(j) & np.isfinite(h) & np.isfinite(k)
        t1, t2 = j[m] - h[m], h[m] - k[m]
        q = (t1 > -0.3) & (t1 < 4.0) & (t2 > -0.4) & (t2 < 3.0)
        fit = ridge(t1, t2, q)
        tres = t2 - fit(t1)
        print(f"\n--- 2MASS reference ({m.sum():,} stars) ---")
        print(f"  off-locus fraction (tol 0.15 mag): {np.mean(np.abs(tres[q]) > 0.15):.3%}")
        print(f"  locus scatter: {np.std(tres[q]):.4f} mag")
        print(f"  J-H spread (16-84%): {np.percentile(t1[q], 84) - np.percentile(t1[q], 16):.3f} mag")
        print(f"  H-Ks spread (16-84%): {np.percentile(t2[q], 84) - np.percentile(t2[q], 16):.3f} mag")


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.table import Table

    tab = Table.read(CACHE)
    sample = {c: np.asarray(tab[c], dtype=float) for c in tab.colnames}
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    c1, c2, _, off = off_locus(sample, 1)
    good = np.isfinite(c1) & np.isfinite(c2)

    panels = [
        ("VVV DR4.2, everything", good),
        ("VVV DR4.2, Prim=1 & pStar>0.5 (previous)", good & candidates(sample)["current"]),
        ("+ unsaturated + err < 0.15 (now)", good & candidates(sample)["current+unsat+err"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharex=True, sharey=True)
    for ax, (title, sel) in zip(axes, panels):
        ax.hexbin(c1[sel], c2[sel], gridsize=160, bins="log", cmap="viridis", mincnt=1)
        ax.set_title(f"{title}\n{sel.sum():,}", fontsize=9)
        ax.set_xlabel("J - H")
        ax.set_xlim(-0.5, 3.0)
        ax.set_ylim(-0.6, 2.2)
    axes[0].set_ylabel("H - K$_s$")

    if TWOMASS.exists():
        import h5py

        with h5py.File(TWOMASS, "r") as f:
            j, h, k = (np.asarray(f[f"value_{b}"][:], float) for b in ("J", "H", "Ks"))
        m = np.isfinite(j) & np.isfinite(h) & np.isfinite(k)
        axes[3].hexbin(j[m] - h[m], h[m] - k[m], gridsize=160, bins="log",
                       cmap="magma", mincnt=1)
        axes[3].set_title(f"2MASS, same stars\n{m.sum():,}", fontsize=9)
        axes[3].set_xlabel("J - H")
    fig.suptitle("VVV DR4.2 versus 2MASS in J-H / H-Ks", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cc_vvv_vs_2mass.png", dpi=130, bbox_inches="tight")

    # where the off-locus sources live
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].hexbin(c1[good & off], c2[good & off], gridsize=160, bins="log",
                   cmap="inferno", mincnt=1)
    axes[0].set_title(f"off-locus ({off.mean():.1%} of sample)", fontsize=9)
    axes[0].set_xlabel("J - H"); axes[0].set_ylabel("H - K$_s$")
    axes[0].set_xlim(-0.5, 3.0); axes[0].set_ylim(-0.6, 2.2)
    for band in ("J", "H", "Ks"):
        axes[1].hist(np.log10(np.clip(sample[f"e_{band}1ap3"], 1e-3, None)),
                     bins=120, histtype="step", label=band, density=True)
    axes[1].set_xlabel("log10 error (mag)"); axes[1].legend()
    axes[1].set_title("magnitude error distributions", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cc_vvv_offlocus.png", dpi=130, bbox_inches="tight")
    print(f"wrote {PLOT_DIR}/cc_vvv_vs_2mass.png, cc_vvv_offlocus.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("fetch", "report", "plot"))
    ap.add_argument("--force", action="store_true", help="re-fetch even if cached")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.action == "fetch":
        fetch(force=args.force)
    elif args.action == "report":
        report()
    else:
        plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
