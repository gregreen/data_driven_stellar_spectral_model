"""unWISE W1/W2 photometry from IRSA's TAP service.

Reference: Schlafly, Meisner & Green (2019), ApJ 886, 100.

The unWISE catalog reports fluxes in **Vega** nanomaggies:
``m_Vega = 22.5 - 2.5 log10(flux)``.  The AB system is 2.699 mag (W1) and
3.339 mag (W2) brighter, so each flux is rescaled by
``10 ** (-0.4 * offset)`` before it is stored.  Without that factor every W1/W2
magnitude would be labelled AB while actually being Vega.

Quality follows Green et al. (2021, ApJ 907, 57, arXiv:2006.16258), section
3.2, which is the cut used for the training set of the data-driven stellar
model.  Per band it keeps a measurement when

* ``flags_unwise`` is zero -- none of the bright-star mask bits (core and
  wings, diffraction spike, ghost, first and second latent, circular halo,
  saturated) are set.  This is the bit that matters in the plane, and the old
  cut did not test it at all;
* ``fracflux > 0.5`` -- at least half of the PSF flux belongs to the object,
  not to a neighbour;
* ``rchi2 < 5`` -- the single-epoch measurements agree with the mean.

``nm`` is also required to be non-zero: it counts the exposures that went into
the coadd, and zero means the pixel has no coverage at all.

The ``qf`` quality factor is deliberately **not** used.  It is a continuous
PSF-weighted pixel fraction in [0, 1] ("good detections close to one"), not a
categorical flag; testing ``qf == 1.0`` is an exact float comparison that
silently discards the many perfectly good detections at 0.99.

Quality is judged **per band** (see :func:`band_masks`): a clean W1 measurement
is kept even when W2 has no usable measurement, and vice versa.  The flux is not
required to be positive -- near the detection limit WISE fluxes scatter around
zero, and a mildly negative flux is still a measurement of a faint source.

AllWISE is deliberately not used: its PSF is shallower in the Galactic plane
and its source deblending is worse, which matters for the crowded training
fields.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..tap import IRSA
from .base import BandSpec, SurveySpec, to_band_values

#: Vega -> AB magnitude offsets from Schlafly, Meisner & Green (2019).
AB_OFFSET = {"W1": 2.699, "W2": 3.339}

#: Largest acceptable reduced chi-squared of the single-epoch measurements
#: about the coadded mean (Green et al. 2021, sec. 3.2).
MAX_RCHI2 = 5.0


def _band(name: str, index: int) -> BandSpec:
    return BandSpec(
        name,
        f"WISE/WISE.{name}",
        nanomaggie=True,
        flux_col=f"flux_{index}",
        flux_err_col=f"dflux_{index}",
        # Vega nMgy -> AB nMgy.
        flux_scale=10.0 ** (-0.4 * AB_OFFSET[name]),
    )


SPEC = SurveySpec(
    key="unwise",
    label="unWISE (2019)",
    tap_url=IRSA,
    tap_table="unwise_2019",
    bands=(_band("W1", 1), _band("W2", 2)),
    ra_col="ra",
    dec_col="dec",
    max_separation_arcsec=1.0,
    # Nothing is cut server-side or per row: every criterion is per band, so it
    # lives in band_masks(); see the note in sdss.py.
    where="",
    # `primary` is a reserved word in IRSA's ADQL parser and cannot be
    # selected.  The bright-star mask (`flags_unwise`) is the cut that replaces
    # it: a source outside the primary region of its coadd is already flagged.
    extra_columns=(
        "flags_unwise_1", "flags_unwise_2",
        "fracflux_1", "fracflux_2",
        "rchi2_1", "rchi2_2",
        "nm_1", "nm_2",
    ),
    reference="Schlafly, Meisner & Green 2019, ApJ 886, 100",
    notes=(
        "unWISE 2019 coadd catalog, converted from Vega to AB nanomaggies.  "
        "Cuts follow Green et al. 2021 (arXiv:2006.16258) sec. 3.2, applied "
        "per band."
    ),
)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality: each W1/W2 measurement is judged on its own flags."""
    masks: Dict[str, np.ndarray] = {}
    for i, band in enumerate(spec.bands, start=1):
        flags = np.asarray(raw[f"flags_unwise_{i}"], dtype=float)
        fracflux = np.asarray(raw[f"fracflux_{i}"], dtype=float)
        rchi2 = np.asarray(raw[f"rchi2_{i}"], dtype=float)
        nm = np.asarray(raw[f"nm_{i}"], dtype=float)
        masks[band.name] = (
            (flags == 0.0)          # no bright-star mask bit set
            & (fracflux > 0.5)      # PSF flux is the object's own
            & (rchi2 < MAX_RCHI2)   # single epochs agree with the mean
            & (nm > 0)              # the pixel has coverage
        )
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
