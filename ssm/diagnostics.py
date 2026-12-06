"""Diagnostic overview figure for one prepared survey.

Called at the end of ``ssm prepare <survey>``.  One figure per survey with:

* sky distribution/density on a Mollweide projection;
* the number of detected sources per band;
* the filter profiles on the model grid;
* one or two color-color diagrams;
* a color-absolute-magnitude diagram for stars with a well-measured Gaia
  parallax.

Magnitudes are derived from the stored nanomaggie fluxes
(``m_AB = 22.5 - 2.5 log10(f / nJy)``).  Plotting must never fail a data
preparation run: every failure is logged and swallowed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from . import io, registry
from .config import PLOT_DIR, survey_path
from .surveys.base import SPACE_FLUX, SPACE_VEGA, band_space

log = logging.getLogger(__name__)

NANOMAGGIE_ZP = 22.5

#: Exponent of the wavelength axis transform, ``x = a - b / lambda**c``.
#: c = 1 is pure inverse wavelength (frequency), c = 0 is linear in lambda;
#: 0.5 is the compromise used for the overview figures.
WAVELENGTH_POWER = 0.5

#: Wavelengths (um) that make good tick marks under the wavelength transform.
_NICE_WAVELENGTHS = (
    0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5,
    2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0,
)


def wavelength_scale(
    lam_min: float, lam_max: float, power: float = WAVELENGTH_POWER
):
    """Forward/inverse functions for ``x = a - b / lambda**c``.

    A log x axis stretches the blue end, but not the way a spectroscopist reads
    a plot: the interesting structure (Balmer break, the J-PLUS narrow bands,
    the 4000 A break) sits between 0.3 and 0.6 um, which a log axis still
    compresses.  ``c = 1`` would make equal x intervals equal frequency
    intervals; ``c = 0`` is linear in wavelength.  The default ``c = 0.5``
    (proportional to ``1/sqrt(lambda)``) is the midpoint between the two: it
    spreads the blue end out without collapsing the near-infrared.

    ``a`` and ``b`` are fixed by the axis limits: ``x(lam_min) = 0`` and
    ``x(lam_max) = 1``.
    """
    lam_min = float(lam_min)
    lam_max = float(lam_max)
    if not (0.0 < lam_min < lam_max):
        lam_min, lam_max = 0.3, 10.5
    c = float(power)
    if abs(c) < 1e-6:
        # The family degenerates at c = 0; fall back to a plain linear axis.
        def forward(lam):
            return (np.asarray(lam, dtype=float) - lam_min) / (lam_max - lam_min)

        def inverse(x):
            return lam_min + np.asarray(x, dtype=float) * (lam_max - lam_min)

        return forward, inverse

    b = 1.0 / (lam_min**-c - lam_max**-c)
    a = b * lam_min**-c

    def forward(lam):
        return a - b * np.asarray(lam, dtype=float) ** -c

    def inverse(x):
        return (b / (a - np.asarray(x, dtype=float))) ** (1.0 / c)

    return forward, inverse


def _wavelength_axis(ax, lam_min: float, lam_max: float) -> None:
    """Set the wavelength scale, the limits and the tick marks (um)."""
    import matplotlib.ticker as mticker

    forward, inverse = wavelength_scale(lam_min, lam_max)
    ax.set_xscale("function", functions=(forward, inverse))
    ax.set_xlim(lam_min, lam_max)
    # Under 1/lambda the red end packs ticks together, so keep a candidate only
    # if it is at least 5% of the axis away from the previous one.
    ticks = [v for v in _NICE_WAVELENGTHS if lam_min <= v <= lam_max]
    if len(ticks) < 3:
        ticks = list(np.linspace(lam_min, lam_max, 5))
    kept = [ticks[0]]
    last = float(forward(ticks[0]))
    for value in ticks[1:]:
        x = float(forward(value))
        if x - last >= 0.05:
            kept.append(value)
            last = x
    ax.xaxis.set_major_locator(mticker.FixedLocator(kept))
    ax.set_xticklabels([f"{v:g}" for v in kept], fontsize=7)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    return plt, LogNorm


def _ab_magnitudes(values: np.ndarray, band) -> np.ndarray:
    """AB magnitudes from a band's native values (flux, AB, or Vega)."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    space = band_space(band)
    if space == SPACE_FLUX:
        good = np.isfinite(values) & (values > 0.0)
        out[good] = NANOMAGGIE_ZP - 2.5 * np.log10(values[good])
    elif space == SPACE_VEGA:
        good = np.isfinite(values)
        out[good] = values[good] + band.ab_offset
    else:
        good = np.isfinite(values)
        out[good] = values[good]
    return out


def _gaia_parallax(n_star: int):
    """``(parallax, usable)`` per star, from the prepared Gaia survey.

    Gaia is a survey like any other, so the figure takes its parallaxes from
    the same table the fit does rather than from the priors.  Returns zeros and
    an all-False mask when Gaia has not been prepared.
    """
    parallax = np.zeros(n_star, dtype=float)
    usable = np.zeros(n_star, dtype=bool)
    path = survey_path("gaia")
    if not path.exists():
        return parallax, usable
    from .surveys import gaia_phot_astrometry

    table = io.read_h5(path)
    table.pop("__attrs__", None)
    try:
        plx, err, ok = gaia_phot_astrometry.parallax(table)
    except KeyError:
        return parallax, usable
    index = np.asarray(table["star_index"], dtype=np.int64)
    parallax[index] = plx
    usable[index] = ok & np.isfinite(plx) & (err > 0)
    return parallax, usable


def _galactic_xy(ra, dec):
    """Galactic longitude/latitude plus the Mollweide x coordinate.

    Surveys probe very different parts of the sky (DECaPS2 the southern
    Galactic plane, J-PLUS the northern extragalactic sky), so the panel is
    drawn in Galactic coordinates, where the plane is a horizontal line and the
    bulge sits at the centre.  ``x = -l`` puts l = 0 in the middle and lets l
    increase to the left, the usual orientation of a Galactic map.
    """
    from astropy.coordinates import SkyCoord

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    lon = np.full(ra.shape, np.nan)
    lat = np.full(ra.shape, np.nan)
    good = np.isfinite(ra) & np.isfinite(dec)
    if good.any():
        gal = SkyCoord(
            ra[good], dec[good], unit="deg", frame="icrs"
        ).galactic
        lon[good] = gal.l.deg
        lat[good] = gal.b.deg
    # Galactic longitude runs 0-360; wrap it to [-180, 180) before flipping, or
    # half the sky falls outside the Mollweide disk and is silently clipped.
    lon = ((lon + 180.0) % 360.0) - 180.0
    return -lon, lat


def _sky_panel(ax, ra, dec, LogNorm) -> None:
    x, y = _galactic_xy(ra, dec)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]

    if len(x) < 500:
        # A sparse pilot sample reads better as points than as a checkerboard
        # of one-count bins.
        ax.scatter(
            np.radians(x), np.radians(y), s=12, alpha=0.7,
            color="tab:blue", lw=0,
        )
        ax.set_title(f"Galactic sky distribution ({len(x)} stars)", fontsize=10)
    else:
        counts, x_edges, y_edges = np.histogram2d(
            x, y, bins=(72, 36), range=[[-180.0, 180.0], [-90.0, 90.0]]
        )
        # hist2d returns (n_x, n_y); pcolormesh with 1-D edges wants
        # (n_y, n_x).
        c = counts.T
        vmax = max(2.0, float(c.max()))
        mesh = ax.pcolormesh(
            np.radians(x_edges),
            np.radians(y_edges),
            np.ma.masked_where(c == 0, c),
            shading="flat",
            cmap="magma",
            norm=LogNorm(vmin=1.0, vmax=vmax),
        )
        ax.set_title(f"Galactic sky density ({len(x)} stars)", fontsize=10)
        cb = ax.get_figure().colorbar(
            mesh, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02
        )
        cb.set_label("stars per bin", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        import matplotlib.ticker as mticker

        cb.ax.xaxis.set_major_locator(mticker.LogLocator(numticks=4))

    # l = 0 at the centre, increasing to the left, as on any Galactic map.  The
    # edges are left unlabelled: l = 180 is the same meridian on both sides and
    # the label would collide with the latitude ticks.
    ticks = np.radians(np.array([-180.0, -90.0, 0.0, 90.0, 180.0]))
    ax.set_xticks(ticks)
    ax.set_xticklabels(["", "90\u00b0", "0\u00b0", "270\u00b0", ""], fontsize=7)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)


def _counts_panel(ax, bands, counts_per_band) -> None:
    ax.bar(np.arange(len(bands)), counts_per_band, color="0.35")
    ax.set_xticks(np.arange(len(bands)))
    # Twelve J-PLUS bands on a third of the figure need rotated labels.
    rotate = len(bands) > 6 or max(len(b) for b in bands) > 4
    ax.set_xticklabels(
        bands,
        rotation=60 if rotate else 0,
        ha="right" if rotate else "center",
        fontsize=8 if rotate else 9,
    )
    ax.set_ylabel("sources with a detection", fontsize=9)
    ax.set_title("Sources per band", fontsize=10)
    for i, n in enumerate(counts_per_band):
        ax.text(i, n, str(n), ha="center", va="bottom", fontsize=7, rotation=90 if rotate else 0)
    ax.margins(y=0.15)


def _filter_panel(ax, key: str, bands, bandset) -> None:
    if bandset is None:
        ax.text(0.5, 0.5, "filter bank not available\n(run ssm download-filters)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return

    import matplotlib
    import matplotlib.ticker as mticker

    names = list(bandset.names)
    cmap = matplotlib.colormaps["viridis"]
    lam_um = np.asarray(bandset.lam) * 1e-4
    n = max(len(bands), 1)
    lo, hi = np.inf, -np.inf
    for i, band in enumerate(bands):
        full = f"{key}_{band}"
        if full not in names:
            continue
        j = names.index(full)
        t = np.asarray(bandset.transmission[j])
        peak = t.max()
        if peak <= 0:
            continue
        ax.plot(lam_um, t / peak, lw=1.2, color=cmap(i / n))
        pivot = float(bandset.pivot[j])
        pivot_um = pivot * 1e-4
        ax.axvline(pivot_um, color=cmap(i / n), lw=0.6, ls=":")
        # Stagger the labels vertically: with twelve J-PLUS bands the narrow
        # filters crowd into a few hundred Angstrom of x axis.  A handful of
        # wide bands sits on one row.
        ax.text(
            pivot_um,
            1.03 + (0.08 * (i % 3) if n > 6 else 0.0),
            band,
            color=cmap(i / n),
            fontsize=7,
            ha="center",
            va="bottom",
            rotation=90 if n > 6 else 0,
            fontweight="bold",
        )
        # Restrict the axis to the region where this response is non-negligible.
        above = lam_um[t > 0.01 * peak]
        if len(above):
            lo = min(lo, float(above.min()))
            hi = max(hi, float(above.max()))
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        _wavelength_axis(ax, lo / 1.03, hi * 1.03)
    ax.set_ylim(0.0, 1.45 if n > 6 else 1.25)
    ax.set_xlabel(r"$\lambda$ [$\mu$m]", fontsize=9)
    ax.set_ylabel(r"$T(\lambda)$ / max", fontsize=9)
    ax.set_title("Filter profiles", fontsize=10)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=8)


def _scatter_panel(ax, x, y, xlabel, ylabel, title, LogNorm, invert_y=False) -> None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) == 0:
        ax.text(0.5, 0.5, "no sources", ha="center", va="center",
                transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return

    lo, hi = np.percentile(x, [0.5, 99.5])
    lo_y, hi_y = np.percentile(y, [0.5, 99.5])
    pad_x = max(0.05, 0.05 * (hi - lo))
    pad_y = max(0.05, 0.05 * (hi_y - lo_y))

    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)

    if len(x) < 100:
        # A handful of stars reads better as points than as an almost empty
        # hexbin (VVV, DECaPS2 and GLIMPSE all match only a few dozen stars).
        ax.scatter(x, y, s=20, color="tab:blue", alpha=0.85, lw=0)
    else:
        hb = ax.hexbin(
            x, y, gridsize=35, mincnt=1, bins="log", cmap="Blues",
            extent=(lo - pad_x, hi + pad_x, lo_y - pad_y, hi_y + pad_y),
        )
        cb = ax.get_figure().colorbar(hb, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("sources", fontsize=7, labelpad=2)
        cb.ax.tick_params(labelsize=6)
        import matplotlib.ticker as mticker

        cb.ax.yaxis.set_major_locator(mticker.LogLocator(numticks=3))

    if invert_y:
        # Set the limits first: set_ylim() would otherwise re-sort them and
        # silently undo the inversion, leaving bright (negative) magnitudes at
        # the bottom.
        ax.set_ylim(lo_y - pad_y, hi_y + pad_y)
        ax.set_xlim(lo - pad_x, hi + pad_x)
        ax.invert_yaxis()
    else:
        ax.set_xlim(lo - pad_x, hi + pad_x)
        ax.set_ylim(lo_y - pad_y, hi_y + pad_y)
    ax.grid(alpha=0.2)


def survey_overview(
    key: str,
    table: Mapping[str, np.ndarray],
    priors: Mapping[str, np.ndarray],
    bandset=None,
    path: Optional[Path] = None,
    label: Optional[str] = None,
) -> Optional[Path]:
    """Render the overview figure for one prepared survey.

    Parameters
    ----------
    table
        The prepared table (``star_index``, ``ra``, ``dec``, ``flux_*``).
    priors
        The prior table (for Gaia parallaxes).
    bandset
        The filter bank, if it has been built.
    """
    try:
        plt, LogNorm = _plt()
    except Exception as exc:  # noqa: BLE001
        log.warning("matplotlib unavailable, skipping plots: %s", exc)
        return None

    spec = registry.survey(key)
    label = label or spec.label
    band_specs = {b.name: b for b in spec.bands}
    bands = [b.name for b in spec.bands]
    star_index = np.asarray(table["star_index"], dtype=np.int64)
    n_star = len(np.unique(star_index))

    values = {b: np.asarray(table[f"value_{b}"], dtype=float) for b in bands}
    counts_per_band = [int(np.isfinite(v).sum()) for v in values.values()]
    mags = {b: _ab_magnitudes(values[b], band_specs[b]) for b in bands}

    fig = plt.figure(figsize=(15.0, 9.8))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.15, 1.0, 1.0], hspace=0.34, wspace=0.30
    )
    ax_sky = fig.add_subplot(gs[0, 0], projection="mollweide")
    ax_n = fig.add_subplot(gs[0, 1])
    ax_f = fig.add_subplot(gs[0, 2])
    ax_cc = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax_cmd = fig.add_subplot(gs[1, 2])

    _sky_panel(ax_sky, table["ra"], table["dec"], LogNorm)
    _counts_panel(ax_n, bands, counts_per_band)
    _filter_panel(ax_f, key, bands, bandset)

    # --- color-color diagrams --------------------------------------------
    colors = []
    for b0, b1 in zip(bands[:-1], bands[1:]):
        color = mags[b0] - mags[b1]
        # Adjacent bands whose overlap is empty (GLIMPSE 5.8/8.0 in this
        # sample, for instance) would only produce empty panels.
        if np.any(np.isfinite(color)):
            colors.append((f"{b0}-{b1}", color))

    if len(colors) >= 2:
        pairs = [(0, 1)]
        if len(colors) >= 3:
            pairs.append((1, 2))
        for ax, (i, j) in zip(ax_cc, pairs):
            name_x, c_x = colors[i]
            name_y, c_y = colors[j]
            _scatter_panel(
                ax, c_x, c_y, name_x, name_y, f"{name_x} vs {name_y}", LogNorm
            )
        for ax in ax_cc[len(pairs):]:
            ax.set_axis_off()
    elif len(colors) == 1:
        name, values = colors[0]
        values = np.asarray(values)
        ax_cc[0].hist(values[np.isfinite(values)], bins=40, color="0.4")
        ax_cc[0].set_xlabel(name, fontsize=9)
        ax_cc[0].set_ylabel("sources", fontsize=9)
        ax_cc[0].set_title(f"{name} distribution", fontsize=10)
        ax_cc[1].set_axis_off()
    else:
        for ax in ax_cc:
            ax.set_axis_off()

    # --- color-absolute-magnitude diagram --------------------------------
    if len(bands) >= 2:
        parallax_all, use_all = _gaia_parallax(len(np.asarray(priors["source_id"])))
        parallax = parallax_all[star_index]
        use = use_all[star_index]
        good = use & np.isfinite(parallax) & (parallax > 0)
        distance_modulus = 10.0 - 5.0 * np.log10(np.where(good, parallax, 1.0))
        absmag = mags[bands[0]] - distance_modulus
        color = mags[bands[0]] - mags[bands[1]]
        absmag = np.where(good, absmag, np.nan)
        _scatter_panel(
            ax_cmd,
            color,
            absmag,
            f"{bands[0]}-{bands[1]}",
            # Mathtext needs the dollars; a bare "M_{J}" is drawn literally.
            # \mathrm keeps multi-character band names (Ks, 3.6) upright.
            rf"$M_{{\mathrm{{{bands[0]}}}}}$",
            f"Color-magnitude ({int(good.sum())} with parallax)",
            LogNorm,
            invert_y=True,
        )
    else:
        ax_cmd.set_axis_off()

    fig.suptitle(
        f"{label}: {n_star} matched stars, "
        f"{int(sum(counts_per_band))} band measurements",
        fontsize=14,
        y=0.98,
    )

    path = Path(path) if path is not None else PLOT_DIR / key / "overview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", path)
    return path


def filters_overview(bandset, path: Optional[Path] = None) -> Optional[Path]:
    """One panel showing every band of every survey on the model grid.

    How the filter bank covers wavelength space at a glance: the optical block
    (SDSS/PS1/Gaia), the J-PLUS narrow bands, the JHKs groups (2MASS, VVV,
    DECam Y), WISE W1/W2 and the four IRAC bands.  Individual filters are not
    labelled -- the curves are coloured by survey and a compact legend maps the
    colours.
    """
    try:
        plt, _ = _plt()
    except Exception as exc:  # noqa: BLE001 - plotting must never fail a run
        log.warning("matplotlib unavailable, skipping the filter overview: %s", exc)
        return None

    lam_um = np.asarray(bandset.lam, dtype=float) * 1e-4
    surveys = list(bandset.surveys)
    order = []
    for s in surveys:
        if s not in order:
            order.append(s)

    cmap = plt.get_cmap("tab10")
    colors = {s: cmap(i % 10) for i, s in enumerate(order)}

    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    for j, _name in enumerate(bandset.names):
        t = np.asarray(bandset.transmission[j], dtype=float)
        peak = t.max()
        if peak <= 0:
            continue
        ax.plot(lam_um, t / peak, lw=0.9, alpha=0.85, color=colors[surveys[j]])

    grid_lo = float(lam_um.min())
    grid_hi = float(lam_um.max())
    for edge in (grid_lo, grid_hi):
        ax.axvline(edge, color="0.4", lw=1.0, ls="--", zorder=0)

    _wavelength_axis(ax, grid_lo, grid_hi)
    ax.set_ylim(0.0, 1.10)
    ax.set_xlabel(r"$\lambda$ [$\mu$m]", fontsize=10)
    ax.set_ylabel(r"$T(\lambda)$ / max", fontsize=10)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=8)

    handles = [plt.Line2D([], [], color=colors[s], lw=1.6, label=s) for s in order]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.005, 0.5),
        fontsize=8,
        frameon=False,
        title="survey",
        title_fontsize=8,
    )
    ax.set_title(
        f"{len(bandset.names)} bands from {len(order)} surveys, "
        f"{grid_lo:.1f}-{grid_hi:.1f} \u00b5m (dashed: model grid limits)",
        fontsize=11,
    )

    path = Path(path) if path is not None else PLOT_DIR / "filters" / "overview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", path)
    return path
