"""DECaPS2 *grizY* photometry from NOIRLab's Data Lab TAP service.

Reference: Saydjari et al. (2023), ApJS 264, 28 (DECaPS2).

DECaPS2 is a DECam survey of the southern Galactic plane (|b| < 10 deg, plus
the South Pole and a few calibration fields) reaching ~23.5 mag in *g*.  The
Data Lab view ``decaps_dr2.object`` aggregates the individual-epoch detections
into one row per object, with per-band mean flux, its uncertainty, the number
of usable detections, the PSF-weighted fraction of flux that comes from the
object itself (``fracflux_avg_*``) and the usual SExtractor flags.

Fluxes are in **maggies** (1 maggy = 3631 Jy), verified against the catalogue's
own ``mean_mag_*`` columns; ``BandSpec.flux_scale = 1e9`` converts them to the
nanomaggies the model predicts.  Working in flux (rather than in the AB
magnitudes derived from it) means a faint, noise-dominated detection with a
negative flux is still a measurement.

**No TAP uploads.**  Data Lab advertises no upload method, and every inline
upload it accepts in principle is rejected with
``failed to read table ... Content is not allowed in prolog`` -- including an
empty file and a file of plain text, i.e. the content is never parsed.  The
survey therefore uses the Gaia crossmatch table
``gaia_dr3.x1p5__gaia_source__decaps_dr2__object`` (a 1.5 arcsec nearest
neighbour match) filtered by ``id1 IN (...)`` and joined to the photometry on
``obj_id``.  That is the same block-of-ids query the Gaia-id route uses
everywhere else, and it returns a handful of rows.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .base import BandSpec, SurveySpec, to_band_values

TAP_URL = "https://datalab.noirlab.edu/tap"

#: Filter name -> the suffix of DECaPS' per-band columns.
_BANDS = ("g", "r", "i", "z", "Y")

#: Largest acceptable magnitude error, in mag (arXiv:2503.02657).
MAX_MAGERR = 0.1
#: Flux S/N equivalent to :data:`MAX_MAGERR`: 1.0857 / 0.1.
MIN_SNR = 1.0857 / MAX_MAGERR
#: Least acceptable PSF-weighted flux fraction from the object itself.
MIN_FRACFLUX = 0.75


def _band(name: str) -> BandSpec:
    k = name.lower()
    return BandSpec(
        name,
        f"CTIO/DECam.{name}",
        nanomaggie=True,
        # CloudCovErr-"corrected" crowdsource fluxes, which model the full
        # background covariance and so need better error estimates where the
        # background is structured.  The plain ``mean_*`` fluxes are not used.
        flux_col=f"mean_cflux_{k}",
        flux_err_col=f"err_cflux_{k}",
        flux_scale=1e9,  # maggies -> nanomaggies
    )


SPEC = SurveySpec(
    key="decaps",
    label="DECaPS2 (DR2)",
    tap_url=TAP_URL,
    tap_table="decaps_dr2.object",
    bands=tuple(_band(name) for name in _BANDS),
    ra_col="ra",
    dec_col="dec",
    # Gaia DR3 id via the pre-computed 1.5 arcsec nearest-neighbour crossmatch.
    gaia_id_col="id1",
    gaia_id_alias="x",
    gaia_id_from=(
        "gaia_dr3.x1p5__gaia_source__decaps_dr2__object AS x, "
        "decaps_dr2.object AS t"
    ),
    gaia_id_link="x.id2 = t.obj_id",
    max_separation_arcsec=1.0,
    extra_columns=(
        "fracflux_avg_g",
        "fracflux_avg_r",
        "fracflux_avg_i",
        "fracflux_avg_z",
        "fracflux_avg_y",
        "nmag_cflux_ok_g",
        "nmag_cflux_ok_r",
        "nmag_cflux_ok_i",
        "nmag_cflux_ok_z",
        "nmag_cflux_ok_y",
    ),
    reference="Saydjari et al. 2023, ApJS 264, 28",
    notes=(
        "CloudCovErr-corrected DECam grizY mean fluxes in maggies "
        "(x1e9 -> nanomaggies), so the likelihood is Gaussian in flux and faint "
        "negative detections count.  Cuts follow arXiv:2503.02657."
    ),
)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality, following arXiv:2503.02657.

    A band is kept when the object has an "OK" detection in at least one epoch
    (``nmag_cflux_ok > 0``), its error is below 0.1 mag, and ``fracflux > 0.75``
    -- i.e. at least 75% of the PSF-weighted flux at the star's position comes
    from the star rather than from its neighbours.

    The detection count is deliberately **not** cut hard: much of DECaPS was
    observed only once per band, so requiring several epochs would throw away
    most of the survey.  ``nmag_cflux_ok > 0`` is the paper's one-epoch rule.
    """
    masks: Dict[str, np.ndarray] = {}
    for band in spec.bands:
        k = band.name.lower()
        flux = np.asarray(raw[f"mean_cflux_{k}"], dtype=float)
        err = np.asarray(raw[f"err_cflux_{k}"], dtype=float)
        fracflux = np.asarray(raw[f"fracflux_avg_{k}"], dtype=float)
        n_ok = np.asarray(raw[f"nmag_cflux_ok_{k}"], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = flux / err
        masks[band.name] = (
            (n_ok > 0)
            & (fracflux > MIN_FRACFLUX)
            & np.isfinite(snr)
            & (snr > MIN_SNR)
        )
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
