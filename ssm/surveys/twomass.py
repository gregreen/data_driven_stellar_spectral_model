"""2MASS JHKs photometry from IRSA's TAP service.

Reference: Skrutskie et al. (2006), AJ 131, 1163.

2MASS reports Vega magnitudes.  The AB-Vega offsets used here (J 0.91, H 1.39,
Ks 1.85) are the ones used in Zhang, Green & Rix (2023), which in turn follow
Blanton & Roweis (2007).  They are accurate to a few hundredths of a magnitude
for the stellar colors in the training set, and the per-band zero point that
the model learns absorbs the residual.

Quality is judged **per band** (see :func:`band_masks`): the 3-character
``ph_qual`` string is read position by position, so a solid J detection is kept
even when H or Ks were not measured above the survey's signal-to-noise limit.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..tap import IRSA
from .base import BandSpec, SurveySpec, to_band_values

SPEC = SurveySpec(
    key="twomass",
    label="2MASS",
    tap_url=IRSA,
    tap_table="fp_psc",
    bands=(
        BandSpec("J", "2MASS/2MASS.J", "j_m", "j_cmsig", ab_offset=0.91),
        BandSpec("H", "2MASS/2MASS.H", "h_m", "h_cmsig", ab_offset=1.39),
        BandSpec("Ks", "2MASS/2MASS.Ks", "k_m", "k_cmsig", ab_offset=1.85),
    ),
    ra_col="ra",
    dec_col="dec",
    max_separation_arcsec=1.0,
    extra_columns=("ph_qual", "gal_contam"),
    reference="Skrutskie et al. 2006, AJ 131, 1163",
    notes=(
        "Vega -> AB offsets from Blanton & Roweis (2007), as in Zhang+2023.  "
        "High-reliability subset (ph_qual A/B/C, not a known extended source), "
        "judged per band."
    ),
)

#: 2MASS ``ph_qual`` letters we accept.  The survey's "high-reliability"
#: catalog is A/B/C, i.e. S/N >= 5; ``D`` means "S/N >= 3 *or* confused", and
#: ``U``/``X`` are upper limits and non-detections, ``E``/``F`` a poor or
#: contaminated measurement, ``Z`` an unusable one.  Green et al. (2021,
#: arXiv:2006.16258, sec. 3.2) make the same restriction.
_GOOD_QUALITY = frozenset("ABC")


def cuts(raw, spec=SPEC) -> np.ndarray:
    """Row-level: 2MASS must not report the source as an extended object.

    ``gal_contam`` is set when the point source falls inside the boundary of an
    extended source, so its photometry is likely contaminated by structured
    emission.  Green et al. (2021) remove such sources outright.
    """
    gal_contam = np.asarray(raw["gal_contam"], dtype=float)
    return np.isfinite(gal_contam) & (gal_contam == 0.0)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality from ``ph_qual``.

    ``ph_qual`` holds one letter per band in JHK order, so it has to be indexed
    by band rather than tested as a whole.  The S/N limit is carried by the
    letter itself (A > 10, B > 7, C > 5), so no separate cut is needed.
    """
    ph_qual = np.asarray(raw["ph_qual"])
    if ph_qual.dtype.kind == "S":
        ph_qual = np.char.decode(ph_qual)
    masks: Dict[str, np.ndarray] = {}
    for i, band in enumerate(spec.bands):
        letter = np.array([q[i] if len(q) > i else "U" for q in ph_qual])
        masks[band.name] = np.isin(letter, list(_GOOD_QUALITY))
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
