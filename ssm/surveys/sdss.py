"""SDSS DR16 photometry (ugriz) from GAVO's TAP service.

Reference: Ahumada et al. (2020), ApJS 249, 3.

The GAVO table ``sdssdr16.main`` carries PSF, Petrosian and model magnitudes.
We select the scalar ``u, g, r, i, z`` model magnitudes: for the point sources
that make up the training set, model and PSF magnitudes agree to well below the
photometric error.  (The table also carries the five-element ``psfmags`` array,
but ADQL cannot index arrays, so selecting it would only force a client-side
reshape.)

SDSS magnitudes are already on the AB system (the asinh magnitudes are defined
to coincide with AB in the limit of high signal-to-noise), so no offset is
applied.

Quality is judged per band, from the ``flags`` column.  That column is **five
words wide, one per filter** -- it is not ``photo_flags``, which is a single
object-level word.  Asking for ``photo_flags`` here would silently throw away
the only information that says *which* band is broken.

The bit list in :data:`BAD_FLAGS` keeps to the PSF measurement.  Petrosian and
radial-profile bits are left out on purpose: the Petrosian radius being awkward
says nothing against the PSF flux we actually use.

The three bits were chosen against Pan-STARRS1 photometry of the same stars
(73,093 in common).  Where SDSS and PS1 disagree on ``r-i`` by more than 0.3
mag, the offending band's word carries ``SATURATED`` 96.5% of the time,
``PSF_FLUX_INTERP`` 97.1% and ``SATUR_CENTER`` 96.3%, against 0.3%, 1.6% and
0.0% for stars that agree.  It is saturation, not noise: the stars in the
artefact cloud have median signal-to-noise above 200, so no SNR cut reaches
them.

Cutting these three bits moves 1,871 stars out of the off-locus cloud in the
``g-r`` versus ``r-i`` diagram (2.90% of the usable sample) down to 7 (0.01%),
while the stellar locus itself loses 5%.  The cost is per band -- ``i`` gives
up 7.5% of its measurements, ``r`` none -- and the surviving bands of those
stars are kept.
"""

from __future__ import annotations

import numpy as np

from ..tap import GAVO
from .base import BandSpec, SurveySpec, to_band_values

SPEC = SurveySpec(
    key="sdss",
    label="SDSS (DR16)",
    tap_url=GAVO,
    tap_table="sdssdr16.main",
    bands=(
        BandSpec("u", "SLOAN/SDSS.u", "u", "err_u"),
        BandSpec("g", "SLOAN/SDSS.g", "g", "err_g"),
        BandSpec("r", "SLOAN/SDSS.r", "r", "err_r"),
        BandSpec("i", "SLOAN/SDSS.i", "i", "err_i"),
        BandSpec("z", "SLOAN/SDSS.z", "z", "err_z"),
    ),
    ra_col="ra",
    dec_col="dec",
    max_separation_arcsec=1.0,
    # No server-side WHERE: on GAVO an extra constraint turns the indexed
    # geometric join into a full scan and times out.  The same cut is applied
    # client-side by cuts().
    where="",
    # ``flags`` is array-valued (one word per band) and is read by band_masks();
    # it must be requested here or the per-band vetoes have nothing to act on.
    extra_columns=("mode", "class", "clean", "flags"),
    reference="Ahumada et al. 2020, ApJS 249, 3",
    notes="Model magnitudes; GAVO serves DR16 as sdssdr16.main.",
)

#: SDSS ``flags`` bits that disqualify a *single band's* PSF measurement.
#: Bit numbers follow the SDSS ``PhotoFlags`` enum as listed in GAVO's note on
#: the ``flags`` column (https://dc.g-vo.org/tableinfo/sdssdr16.main, note 3);
#: the numbering is confirmed by ``CANONICAL_BAND`` (bit 52), which this table
#: sets in the ``r`` word only.
#:
#: Kept deliberately minimal.  Saturation alone accounts for almost all of the
#: off-locus scatter, and every extra bit costs real photometry.
#:
#: Deliberately **excluded** are every Petrosian/profile bit -- ``NOPROFILE``
#: (7), ``NOPETRO`` (8), ``MANYPETRO`` (9), ``NOPETRO_BIG`` (10), ``MANYR50``
#: (13), ``MANYR90`` (14), ``BAD_RADIAL`` (15), ``INCOMPLETE_PROFILE`` (16),
#: ``PETROFAINT`` (23) and ``TOO_LARGE`` (24).  They describe the radial-profile
#: fit, which is not what we use; vetoing them would throw away good PSF
#: photometry because the Petrosian radius was awkward.
#:
#: Object-level bits (``BRIGHT``, ``EDGE``, ``BLENDED``, ``CHILD``, ``NOSTOKES``,
#: ``BAD_COUNTS_ERROR``, ...) are excluded too: this table stores them
#: identically in all five words, so they cannot discriminate between bands.
#: They are covered by the row-level ``clean`` cut in :func:`cuts`.
BAD_FLAGS = (
    (18, "SATURATED"),          # saturated pixel(s)
    (22, "BADSKY"),             # sky so bad the highest pixel is below zero
    (47, "PSF_FLUX_INTERP"),    # PSF flux from interpolated pixels > 20%
)

#: Union of :data:`BAD_FLAGS`, as one int64 word.
BAD_WORD = int(sum(1 << bit for bit, _ in BAD_FLAGS))


def cuts(raw, spec=SPEC):
    """Row-level vetoes: the object is not a star, or not cleanly measured."""
    return (
        (np.asarray(raw["mode"]) == 1)   # Primary photo mode
      & (np.asarray(raw["class"]) == 6)  # Classified as star
      & (np.asarray(raw["clean"]) == 1)  # Clean photometry (object level)
    )


def band_masks(raw, spec=SPEC):
    """Per-band vetoes from the per-band ``flags`` words.

    ``flags`` is ``(n_rows, 5)``: column *k* belongs to ``spec.bands[k]``.  A
    band whose word carries any of :data:`BAD_FLAGS` is dropped on its own, and
    the star keeps whatever other bands survived -- losing ``i`` does not cost
    ``g``, ``r`` or ``z``.
    """
    flags = np.asarray(raw["flags"], dtype=np.int64)
    if flags.ndim != 2 or flags.shape[1] != len(spec.bands):
        raise ValueError(
            f"sdss: expected flags with {len(spec.bands)} per-band words, "
            f"got shape {flags.shape}; query 'flags' (per band), not 'photo_flags'"
        )
    return {band.name: (flags[:, index] & BAD_WORD) == 0
            for index, band in enumerate(spec.bands)}


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))

