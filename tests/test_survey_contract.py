"""Contract details that the new surveys rely on.

These cover the three mechanisms added for J-PLUS, DECaPS2, VVV and GLIMPSE:
array-valued photometry sliced by ``BandSpec.mag_index``, flux units converted
with ``BandSpec.flux_scale``, and the inverse-variance merge used to combine the
three GLIMPSE catalogues.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from ssm.surveys import glimpse, vvv
from ssm.surveys.base import BandSpec, SurveySpec, to_band_values


def _spec(bands, **kw):
    return SurveySpec(
        key="test", label="test", tap_url="", tap_table="t", bands=tuple(bands), **kw
    )


def test_flux_scale_converts_maggies_to_nanomaggies():
    spec = _spec(
        [BandSpec("g", "CTIO/DECam.g", nanomaggie=True,
                  flux_col="flux_g", flux_err_col="err_g", flux_scale=1e9)]
    )
    raw = {"flux_g": np.array([1e-6, -2e-6]), "err_g": np.array([1e-8, 3e-8])}
    value, sigma = to_band_values(raw, spec)["g"]
    assert np.allclose(value, [1e3, -2e3])
    assert np.allclose(sigma, [1e1, 3e1])


def test_mag_index_slices_array_columns():
    spec = _spec(
        [BandSpec("J0395", "OAJ/JPLUS.J0395", "mag_auto", "mag_err_auto", mag_index=2)]
    )
    raw = {
        "mag_auto": np.array([[20.0, 19.0, 18.0], [21.0, 20.0, 19.0]]),
        "mag_err_auto": np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]),
    }
    value, sigma = to_band_values(raw, spec)["J0395"]
    assert np.allclose(value, [18.0, 19.0])
    assert np.allclose(sigma, [0.1, 0.2])


# ---------------------------------------------------------------------------
# GLIMPSE merge
# ---------------------------------------------------------------------------
def _glimpse_table(sid, ra, dec, mags, errs, sn=20.0, nd=3.0):
    cols = {"sid": np.array([sid]), "ra": np.array([ra]), "dec": np.array([dec])}
    for band, s in glimpse._SUFFIX.items():
        cols[f"mag{s}"] = np.array([mags.get(band, np.nan)])
        cols[f"d{s}m"] = np.array([errs.get(band, np.nan)])
        cols[f"sn_{s}"] = np.array([sn])
        cols[f"m{s}"] = np.array([nd])
    return Table(cols)


def test_glimpse_merge_is_inverse_variance_weighted():
    star_index = np.array([0])
    ra, dec = np.array([10.0]), np.array([-20.0])
    bands = list(glimpse._SUFFIX)
    a = _glimpse_table(0, ra[0], dec[0], {"3.6": 10.0}, {"3.6": 1.0})
    b = _glimpse_table(0, ra[0], dec[0], {"3.6": 12.0}, {"3.6": 1.0})
    merged = glimpse._merge([a, b], star_index, ra, dec, bands)
    assert np.isclose(merged["mag3_6"][0], 11.0)  # equal weights -> mean
    # Disagreement inflates the error by the Birge ratio sqrt(chi2/(n-1)).
    chi2 = ((10.0 - 11.0) ** 2 + (12.0 - 11.0) ** 2) / 1.0**2
    assert np.isclose(merged["d3_6m"][0], np.sqrt(chi2 / 1.0) / np.sqrt(2.0))


def test_glimpse_merge_prefers_the_precise_measurement():
    star_index = np.array([0])
    ra, dec = np.array([10.0]), np.array([-20.0])
    bands = list(glimpse._SUFFIX)
    a = _glimpse_table(0, ra[0], dec[0], {"3.6": 10.0}, {"3.6": 0.10})
    b = _glimpse_table(0, ra[0], dec[0], {"3.6": 10.2}, {"3.6": 0.50})
    merged = glimpse._merge([a, b], star_index, ra, dec, bands)
    assert 10.0 < merged["mag3_6"][0] < 10.1
    assert merged["d3_6m"][0] < 0.10


def test_glimpse_merge_keeps_bands_measured_once():
    star_index = np.array([0])
    ra, dec = np.array([10.0]), np.array([-20.0])
    bands = list(glimpse._SUFFIX)
    a = _glimpse_table(0, ra[0], dec[0], {"3.6": 10.0}, {"3.6": 0.2})
    b = _glimpse_table(0, ra[0], dec[0], {"4.5": 9.5}, {"4.5": 0.3})
    merged = glimpse._merge([a, b], star_index, ra, dec, bands)
    assert np.isclose(merged["mag3_6"][0], 10.0)
    assert np.isclose(merged["mag4_5"][0], 9.5)


def test_glimpse_has_only_the_two_useful_bands():
    assert [b.name for b in glimpse.SPEC.bands] == ["3.6", "4.5"]


# ---------------------------------------------------------------------------
# VVV ASU parsing
# ---------------------------------------------------------------------------
ASU_ANSWER = """#   VizieR Astronomical Server
#Column RAJ2000 (F10.6) ...
#Column DEJ2000 (F10.6) ...

RAJ2000\tDEJ2000\tJ1ap3\te_J1ap3
deg\tdeg\tmag\tmag
---------\t---------\t-------\t-------
180.644836\t-60.377096\t11.6435\t0.0231
180.650000\t-60.380000\t--\t--
"""


def test_vvv_tsv_parsing_maps_requested_columns():
    columns = ["RAJ2000", "DEJ2000", "J1ap3", "e_J1ap3"]
    table = vvv._parse_tsv(ASU_ANSWER, columns)
    assert table.colnames == ["ra", "dec", "j_mag", "j_err"]
    assert np.isclose(table["ra"][0], 180.644836)
    assert np.isclose(table["j_mag"][0], 11.6435)
    assert np.isnan(table["j_mag"][1])  # '--' means no measurement


def test_vvv_footprint_excludes_high_latitudes():
    # A bulge field is inside, the north Galactic pole is not.
    inside = vvv.in_footprint(np.array([266.4, 192.86]), np.array([-29.0, 27.13]))
    assert list(inside) == [True, False]
