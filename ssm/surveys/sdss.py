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
    extra_columns=("mode", "class", "clean"),
    reference="Ahumada et al. 2020, ApJS 249, 3",
    notes="Model magnitudes; GAVO serves DR16 as sdssdr16.main.",
)


def cuts(raw, spec=SPEC):
    return (np.asarray(raw["mode"]) == 1) & (np.asarray(raw["class"]) == 6)


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec)
