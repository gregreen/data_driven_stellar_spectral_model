"""unWISE W1/W2 photometry from IRSA's TAP service.

Reference: Schlafly, Meisner & Green (2019), ApJ 886, 100.

The unWISE catalog reports fluxes in nanomaggies (AB), so the conversion is
``m = 22.5 - 2.5 log10(flux)`` with no Vega offset.  We use the coadded
(``flux_1``, ``flux_2``) measurements and keep sources that are primary
detections with good quality flags and a small model fraction.

Quality is judged **per band** (see :func:`band_masks`): a clean W1 measurement
is kept even when W2 has no usable measurement, and vice versa.  The flux is not
required to be positive -- near the detection limit WISE fluxes scatter around
zero, and a mildly negative flux is still a measurement of a faint source.  What
we reject is a measurement the catalog itself does not trust (``qf != 1``), a
single-epoch detection (``nm <= 1``), or a source whose model flux is mostly the
wings of a neighbour (``fracflux <= 0.5``).

AllWISE is deliberately not used: its PSF is shallower in the Galactic plane
and its source deblending is worse, which matters for the crowded training
fields.
"""

from __future__ import annotations

from typing import Dict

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
    # Nothing is cut server-side or per row: every criterion is per band, so it
    # lives in band_masks(); see the note in sdss.py.
    where="",
    # `primary` is a reserved word in IRSA's ADQL parser and cannot be
    # selected; qf/nm/fracflux already select clean primary detections.
    extra_columns=("qf_1", "qf_2", "nm_1", "nm_2", "fracflux_1", "fracflux_2"),
    reference="Schlafly, Meisner & Green 2019, ApJ 886, 100",
    notes=(
        "unWISE 2019 coadd catalog; fluxes in nanomaggies (AB).  "
        "Quality flags are applied per band, not per row."
    ),
)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality: each W1/W2 measurement is judged on its own flags."""
    masks: Dict[str, np.ndarray] = {}
    for i, band in enumerate(spec.bands, start=1):
        qf = np.asarray(raw[f"qf_{i}"], dtype=float)
        nm = np.asarray(raw[f"nm_{i}"], dtype=float)
        fracflux = np.asarray(raw[f"fracflux_{i}"], dtype=float)
        masks[band.name] = (qf == 1.0) & (nm > 1) & (fracflux > 0.5)
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
