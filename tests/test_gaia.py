"""Gaia DR4 module: the parallax decision and the BP/RP blending cut."""

import numpy as np

from ssm.surveys import gaia_phot_astrometry as gaia
from ssm.surveys.gaia_phot_astrometry import MAX_RUWE


def _parallax_mask(plx, err, ruwe):
    """``usable`` from the module's ``parallax`` for a column dict."""
    return gaia.parallax(
        {
            "parallax": np.asarray(plx, float),
            "parallax_error": np.asarray(err, float),
            "ruwe": np.asarray(ruwe, float),
        }
    )[2]


# ---------------------------------------------------------------------------
# parallax: a measurement, judged only on the astrometric solution
# ---------------------------------------------------------------------------
def test_low_signal_to_noise_parallaxes_are_kept():
    """The model is a likelihood, so a noisy parallax is still a measurement.

    A S/N cut would bias the faint half of the sample: the Gaussian likelihood
    already weights each star by its own error.
    """
    mask = _parallax_mask([5.0, 0.25, 0.02, 1.0], [0.1, 0.5, 0.4, 10.0],
                          np.full(4, 1.0))
    assert mask.all(), "S/N below 5 must not disqualify a measurement"


def test_negative_parallaxes_are_kept():
    """A slightly negative parallax is a legitimate noisy measurement."""
    mask = _parallax_mask([-0.8, 0.0, 3.0], [0.2, 0.3, 0.1], np.full(3, 1.0))
    assert mask.all(), "a positivity test is a prior, not a measurement cut"


def test_failed_astrometric_solutions_are_dropped():
    """RUWE > 1.4 means the single-star fit failed, so the parallax is junk."""
    ruwe = np.array([1.0, MAX_RUWE, np.nextafter(MAX_RUWE, 10.0), 12.0])
    mask = _parallax_mask(np.full(4, 2.0), np.full(4, 0.1), ruwe)
    assert list(mask) == [True, True, False, False]


def test_missing_ruwe_does_not_veto_a_good_parallax():
    """Reject only on evidence: NaN RUWE stays usable."""
    assert _parallax_mask([2.0], [0.1], [np.nan]).all()


def test_non_finite_or_non_positive_errors_are_dropped():
    mask = _parallax_mask([2.0, np.nan, 2.0, 2.0], [0.1, 0.1, np.nan, 0.0],
                          np.full(4, 1.0))
    assert list(mask) == [True, False, False, False], \
        "a missing or zero error cannot form a likelihood"


# ---------------------------------------------------------------------------
# BP/RP: slitless, so blending has to be cut
# ---------------------------------------------------------------------------
def _gaia_table(ipd, g=15.0, snr=(20.0, 20.0, 20.0)):
    return {
        "phot_g_mean_mag": np.array([g]),
        "phot_bp_mean_mag": np.array([g + 0.5]),
        "phot_rp_mean_mag": np.array([g - 0.4]),
        "phot_g_mean_flux_over_error": np.array([snr[0]]),
        "phot_bp_mean_flux_over_error": np.array([snr[1]]),
        "phot_rp_mean_flux_over_error": np.array([snr[2]]),
        "ipd_frac_multi_peak": np.array([ipd], dtype=float),
    }


def test_blended_windows_veto_bp_and_rp_but_not_g():
    """G is narrow-band and survives blending; BP/RP do not."""
    masks = gaia.band_masks(_gaia_table(ipd=50.0))
    assert masks["G"][0], "G must survive a blended window"
    assert not masks["BP"][0]
    assert not masks["RP"][0]


def test_clean_windows_keep_all_three_bands():
    masks = gaia.band_masks(_gaia_table(ipd=0.0))
    assert all(masks[b][0] for b in ("G", "BP", "RP"))


def test_blending_threshold_is_aggressive():
    """A 15 % multi-peak fraction is already rejected."""
    assert not gaia.band_masks(_gaia_table(ipd=15.0))["BP"][0]
    assert gaia.MAX_IPD_FRAC_MULTI_PEAK <= 20.0


def test_missing_ipd_does_not_veto():
    """NaN means no windows were flagged, not 'unknown'."""
    masks = gaia.band_masks(_gaia_table(ipd=np.nan))
    assert masks["BP"][0] and masks["RP"][0]


def test_magnitude_errors_come_from_the_flux_signal_to_noise():
    """Gaia quotes flux errors; a magnitude band needs mag = 2.5/ln10 / S/N."""
    values = gaia.band_values(_gaia_table(ipd=0.0, snr=(20.0, 10.0, 5.0)))
    assert np.isclose(values["G"][1][0], gaia.MAG_SNR / 20.0)
    assert np.isclose(values["RP"][1][0], gaia.MAG_SNR / 5.0)


def test_band_values_nan_out_the_cut_bands():
    values = gaia.band_values(_gaia_table(ipd=50.0))
    assert np.isfinite(values["G"][0][0])
    assert not np.isfinite(values["BP"][0][0])
