"""2MASS JHKs photometry from IRSA's TAP service.

Reference: Skrutskie et al. (2006), AJ 131, 1163.

2MASS reports Vega magnitudes.  The AB-Vega offsets used here (J 0.91, H 1.39,
Ks 1.85) are the ones used in Zhang, Green & Rix (2023), which in turn follow
Blanton & Roweis (2007).  They are accurate to a few hundredths of a magnitude
for the stellar colours in the training set, and the per-band zero point that
the model learns absorbs the residual.
"""

from __future__ import annotations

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
    extra_columns=("ph_qual", "j_snr", "h_snr", "k_snr"),
    reference="Skrutskie et al. 2006, AJ 131, 1163",
    notes="Vega -> AB offsets from Blanton & Roweis (2007), as in Zhang+2023.",
)

_BAD_QUALITY = set("U X E F Z".split())


def cuts(raw, spec=SPEC):
    ph_qual = np.asarray(raw["ph_qual"])
    if ph_qual.dtype.kind == "S":
        ph_qual = np.char.decode(ph_qual)
    ok = np.ones(len(ph_qual), dtype=bool)
    for i in range(3):
        for bad in _BAD_QUALITY:
            ok &= np.array([ch[i] != bad for ch in ph_qual])
    snr = np.vstack(
        [np.asarray(raw["j_snr"], float), np.asarray(raw["h_snr"], float),
         np.asarray(raw["k_snr"], float)]
    )
    return ok & np.all(snr > 3.0, axis=0)


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec)
