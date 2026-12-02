"""unWISE W1/W2 photometry from IRSA's TAP service.

Reference: Schlafly, Meisner & Green (2019), ApJ 886, 100.

The unWISE catalogue reports fluxes in nanomaggies (AB), so the conversion is
``m = 22.5 - 2.5 log10(flux)`` with no Vega offset.  We use the coadded
(``flux_1``, ``flux_2``) measurements and keep sources that are primary
detections with good quality flags and a small model fraction.

AllWISE is deliberately not used: its PSF is shallower in the Galactic plane
and its source deblending is worse, which matters for the crowded training
fields.
"""

from __future__ import annotations

import numpy as np

from ..tap import IRSA
from .base import BandSpec, SurveySpec, to_band_values

SPEC = SurveySpec(
    key="unwise",
    label="unWISE (2019)",
    tap_url=IRSA,
    tap_table="unwise_2019",
    bands=(
        BandSpec("W1", "WISE/WISE.W1", nanomaggie=True, flux_col="flux_1",
                 flux_err_col="dflux_1"),
        BandSpec("W2", "WISE/WISE.W2", nanomaggie=True, flux_col="flux_2",
                 flux_err_col="dflux_2"),
    ),
    ra_col="ra",
    dec_col="dec",
    max_separation_arcsec=1.0,
    # Applied client-side in cuts(); see the note in sdss.py.
    where="",
    # `primary` is a reserved word in IRSA's ADQL parser and cannot be
    # selected; qf/nm/fracflux already select clean primary detections.
    extra_columns=("qf_1", "qf_2", "nm_1", "nm_2", "fracflux_1", "fracflux_2",
                   "flux_1", "flux_2"),
    reference="Schlafly, Meisner & Green 2019, ApJ 886, 100",
    notes="unWISE 2019 coadd catalogue; fluxes in nanomaggies (AB).",
)


def cuts(raw, spec=SPEC):
    qf1 = np.asarray(raw["qf_1"], dtype=float)
    qf2 = np.asarray(raw["qf_2"], dtype=float)
    nm1 = np.asarray(raw["nm_1"], dtype=float)
    nm2 = np.asarray(raw["nm_2"], dtype=float)
    ff1 = np.asarray(raw["fracflux_1"], dtype=float)
    ff2 = np.asarray(raw["fracflux_2"], dtype=float)
    f1 = np.asarray(raw["flux_1"], dtype=float)
    f2 = np.asarray(raw["flux_2"], dtype=float)
    return (
        (qf1 == 1.0)
        & (qf2 == 1.0)
        & (nm1 > 1)
        & (nm2 > 1)
        & (ff1 > 0.5)
        & (ff2 > 0.5)
        & (f1 > 0)
        & (f2 > 0)
    )


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec)
