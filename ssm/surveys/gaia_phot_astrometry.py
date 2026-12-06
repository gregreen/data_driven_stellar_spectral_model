"""Gaia DR4 astrometry and integrated G/BP/RP photometry.

Reference: Gaia Collaboration, *Gaia Data Release 4* (ESA/Gaia DPAC).

Gaia is a survey like any other here: this module is the single owner of its
astrometry (parallax, positions) and of its three broad-band magnitudes.  It
replaces the arrangement in which ``ssm/priors.py`` queried GAVO's
``gaia.dr3lite`` for positions, photometry **and parallaxes** -- i.e. the one
dataset built on DR4 XP spectra took its distances from DR3.

**Fetched by id, not by position.**  The survey table carries the ``source_id``
of the star itself, so ``SurveySpec.gaia_id_col`` makes the generic driver
query ``WHERE source_id IN (...)` and associate on the id (separation 0).  DR4
reuses Gaia's source ids, so the ids in the priors table need no translation;
``data/raw/gaia_xp/dr3_to_dr4.npz`` remains for the exceptions.

**Two kinds of measurement, two kinds of cut.**

*Parallax* is used as measured whenever it is a measurement at all.  There is
deliberately **no signal-to-noise cut and no positivity test**: the model works
in likelihood space, so a noisy or slightly negative parallax is legitimate and
the Gaussian likelihood already weighs it by its own error.  Discarding those
would bias the distance distribution of the faint half of the sample.  Only a
*failed astrometric solution* is dropped, identified by ``ruwe > 1.4``: above
that the single-star model does not describe the source (an unseen companion,
or confusion in a crowded field), so the number is not a parallax of this star.
``astrometric_excess_noise`` is fetched alongside for diagnostics but is not
used in the cut.

*BP and RP are built from slitless spectra*, so in a crowded field they are the
first thing to go wrong: overlapping windows blend the two dispersers and the
colour is simply not the star's.  The ``ipd_frac_multi_peak`` column is the
fraction of windows flagged with more than one peak, and the BP/RP bands are
vetoed above :data:`MAX_IPD_FRAC_MULTI_PEAK`.  This is applied to BP and RP
only: G is integrated from the same windows but over a much narrower band and
survives blending far better, so it is judged only on its own S/N.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .base import BandSpec, SurveySpec

TAP_URL = "https://gea.esac.esa.int/tap-server/tap"
TAP_TABLE = "gaiadr4.gaia_source"

#: 2.5/ln(10): magnitude sigma from a flux signal-to-noise ratio.
MAG_SNR = 2.5 / np.log(10.0)

#: Largest credible renormalised unit-weight error.  Above this the 5-parameter
#: astrometric solution has failed, so the parallax is not a measurement of the
#: star.  1.4 is the threshold recommended with RUWE itself (Lindegren et al.
#: 2018, A&A 616, A2; Gaia DR3/DR4 documentation).
MAX_RUWE = 1.4

#: Largest acceptable fraction of windows flagged with multiple peaks, in
#: percent, for the slitless BP/RP bands.  Deliberately aggressive: a blended
#: BP-RP is a *wrong* colour rather than a noisy one, and a wrong colour pulls
#: on the extinction fit much harder than a missing band costs.
MAX_IPD_FRAC_MULTI_PEAK = 10.0

#: Filter name -> the ``phot_<x>_mean_*`` stem.
_STEMS = {"G": "g", "BP": "bp", "RP": "rp"}

SPEC = SurveySpec(
    key="gaia",
    label="Gaia DR4 (astrometry + G/BP/RP)",
    module="gaia_phot_astrometry",
    tap_url=TAP_URL,
    tap_table=TAP_TABLE,
    # The table carries the star's own id: associate on it, not on position.
    # The id is DR4's, which is not the DR3 id the harmonized catalogue is keyed
    # on -- hence ``gaia_id_field``.
    gaia_id_col="source_id",
    gaia_id_field="source_id_dr4",
    bands=(
        # DR4 passbands exist at SVO and are used; Gaia's G/BP/RP are the same
        # physical bands, but the DR4 calibration is what these magnitudes mean.
        #
        # ``mag_col`` is the reported magnitude; there is no magnitude-error
        # column in the catalogue, so ``err_col`` is left unset and
        # :func:`band_values` derives sigma from the flux signal-to-noise.
        BandSpec("G", "GAIA/GAIA4.G", mag_col="phot_g_mean_mag"),
        BandSpec("BP", "GAIA/GAIA4.Gbp", mag_col="phot_bp_mean_mag"),
        BandSpec("RP", "GAIA/GAIA4.Grp", mag_col="phot_rp_mean_mag"),
    ),
    max_separation_arcsec=1.0,
    extra_columns=(
        "parallax",
        "parallax_error",
        "ruwe",
        "astrometric_excess_noise",
        "visibility_periods_used",
        "ipd_frac_multi_peak",
        # The magnitude columns are band columns, so ``select_columns`` already
        # names them; repeating them here makes them *stored*, which is what
        # lets ``band_masks`` be re-derived from the prepared table (the
        # overview figure, a later re-cut).
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
        "phot_g_mean_flux_over_error",
        "phot_bp_mean_flux_over_error",
        "phot_rp_mean_flux_over_error",
    ),
    reference="Gaia Collaboration, Gaia DR4 (ESA/Gaia/DPAC)",
    notes=(
        "DR4 parallaxes and G/BP/RP via the ESA archive, keyed on source_id. "
        "No parallax S/N cut; only RUWE > 1.4 is rejected. BP/RP are vetoed "
        "above 10 % multi-peak windows (slitless blending)."
    ),
)


# ---------------------------------------------------------------------------
# Values and cuts
# ---------------------------------------------------------------------------
def _mag_error(raw, stem: str) -> np.ndarray:
    """Magnitude uncertainty from the catalogue's flux signal-to-noise ratio."""
    snr = np.asarray(raw[f"phot_{stem}_mean_flux_over_error"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(snr > 0.0, MAG_SNR / snr, np.nan)


def band_masks(raw, spec: SurveySpec = SPEC) -> Dict[str, np.ndarray]:
    """Per-band: measurable S/N, finite magnitude, and unblended for BP/RP."""
    ipd = np.asarray(raw["ipd_frac_multi_peak"], dtype=float)
    blended = ipd > MAX_IPD_FRAC_MULTI_PEAK  # NaN means "no windows flagged"

    masks: Dict[str, np.ndarray] = {}
    for band in spec.bands:
        stem = _STEMS[band.name]
        mag = np.asarray(raw[f"phot_{stem}_mean_mag"], dtype=float)
        err = _mag_error(raw, stem)
        keep = np.isfinite(mag) & np.isfinite(err) & (err > 0.0)
        if band.name in ("BP", "RP"):
            keep = keep & ~blended
        masks[band.name] = keep
    return masks


def band_values(raw, spec: SurveySpec = SPEC) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """``{band: (magnitude, sigma)}`` in AB magnitudes, cut applied."""
    masks = band_masks(raw, spec)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for band in spec.bands:
        stem = _STEMS[band.name]
        mag = np.asarray(raw[f"phot_{stem}_mean_mag"], dtype=float)
        err = _mag_error(raw, stem)
        bad = ~masks[band.name]
        out[band.name] = (np.where(bad, np.nan, mag), np.where(bad, np.nan, err))
    return out


def parallax(raw, spec: SurveySpec = SPEC):
    """``(parallax, parallax_error, usable)`` for a prepared table.

    ``usable`` is the astrometric-quality decision only -- see the module
    docstring for why no S/N or positivity cut is applied.
    """
    plx = np.asarray(raw["parallax"], dtype=float)
    err = np.asarray(raw["parallax_error"], dtype=float)
    ruwe = np.asarray(raw["ruwe"], dtype=float)

    measured = np.isfinite(plx) & np.isfinite(err) & (err > 0.0)
    # Only reject on evidence: a missing RUWE must not veto a finite parallax.
    failed = np.isfinite(ruwe) & (ruwe > MAX_RUWE)
    return plx, err, measured & ~failed
