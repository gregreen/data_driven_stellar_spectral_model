"""The high-quality training subset (the first phase of Zhang, Green & Rix 2023).

Stars whose inputs are well enough known that the stellar parameters, the
parallax distance and the extinction can be held at their measured values while
the *global* model (the spectrum network and the extinction curve) is learned.
"""

from __future__ import annotations

import numpy as np

#: Temperature-uncertainty cut: ``100 K + 0.05 Teff``.  A flat 200 K cut
#: excludes nearly every hot star because their fractional Teff uncertainty is
#: larger; the temperature-dependent limit still rejects the loose-prior tail.
SIGMA_TEFF_FLOOR = 100.0   # K
SIGMA_TEFF_FRACTION = 0.05

#: Baseline cuts, and the looser limits reached at the hot-star end (8000-15000 K).
MAX_SIGMA_FEH = 0.2        # dex
MAX_SIGMA_FEH_HOT = 0.5    # dex
MAX_SIGMA_LOGG = 0.2       # dex
MIN_PARALLAX_SNR = 10.0
MIN_PARALLAX_SNR_FLOOR = 5.0
HOT_TEFF_START = 8000.0    # K
HOT_TEFF_FULL = 15000.0    # K

#: The parallax S/N cut loosens toward the red-giant branch (logg decreases).
GIANT_LOGG_START = 3.0
GIANT_LOGG_FULL = 2.0

#: The dust-map prior's own uncertainty, in the map's native units.
MAX_SIGMA_E = 0.1


def _smoothstep(x):
    """Clamped C1 ramp from 0 to 1 on the unit interval."""
    t = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hot_weight(teff):
    return _smoothstep((np.asarray(teff, dtype=float) - HOT_TEFF_START) / (HOT_TEFF_FULL - HOT_TEFF_START))


def sigma_teff_limit(teff):
    """Largest allowed Teff uncertainty (K) at the given Teff."""
    return SIGMA_TEFF_FLOOR + SIGMA_TEFF_FRACTION * np.asarray(teff, dtype=float)


def sigma_feh_limit(teff):
    """[Fe/H] uncertainty limit: 0.2 dex, rising to 0.5 dex for hot stars."""
    return MAX_SIGMA_FEH + (MAX_SIGMA_FEH_HOT - MAX_SIGMA_FEH) * _hot_weight(teff)


def hot_parallax_snr_limit(teff):
    """Hot-star parallax S/N limit: 10, falling to 5 above 15 kK."""
    return MIN_PARALLAX_SNR - (MIN_PARALLAX_SNR - MIN_PARALLAX_SNR_FLOOR) * _hot_weight(teff)


def giant_parallax_snr_limit(logg):
    """Giant parallax S/N limit: 10 at logg >= 3, falling to 5 at logg <= 2."""
    weight = _smoothstep(
        (GIANT_LOGG_START - np.asarray(logg, dtype=float)) / (GIANT_LOGG_START - GIANT_LOGG_FULL)
    )
    return MIN_PARALLAX_SNR - (MIN_PARALLAX_SNR - MIN_PARALLAX_SNR_FLOOR) * weight


def parallax_snr_limit(teff, logg):
    """Effective parallax S/N limit: the less restrictive of hot and giant ramps."""
    return np.minimum(hot_parallax_snr_limit(teff), giant_parallax_snr_limit(logg))


def high_quality(obs: dict, *, max_sigma_e: float = MAX_SIGMA_E) -> np.ndarray:
    """Boolean mask over the observation table.

    theta is ``(5 ln(Teff / 5000 K), [Fe/H], log g, [alpha/Fe])``, so the Teff
    uncertainty is ``Teff * sigma_theta0 / 5`` (to first order); the unmeasured
    axes carry sigma ~ 1e9 and fail their cut automatically.  A star
    also needs a trustworthy parallax (``use_parallax`` already carries the RUWE
    veto) and a dust-map tier -- without an extinction measurement ``E`` could
    not be held fixed.

    The Teff cut rises with temperature, the [Fe/H] cut relaxes for hot stars,
    and the parallax S/N cut relaxes smoothly for hot stars and giants while
    never going below 5.
    """
    sigma = np.sqrt(np.einsum("nii->ni", np.asarray(obs["prior_cov"], dtype=np.float64)))
    measured = np.asarray(obs["measured"], dtype=bool)
    parallax = np.asarray(obs["parallax"], dtype=float)
    error = np.asarray(obs["parallax_error"], dtype=float)
    prior_mean = np.asarray(obs["prior_mean"], dtype=float)

    teff = 5000.0 * np.exp(prior_mean[:, 0] / 5.0)
    logg = prior_mean[:, 2]
    sigma_teff = sigma[:, 0] * teff / 5.0
    parallax_snr = parallax / np.where(error > 0, error, 1.0)
    keep = (
        measured[:, 0] & measured[:, 1] & measured[:, 2]
        & (sigma_teff < sigma_teff_limit(teff))
        & (sigma[:, 1] < sigma_feh_limit(teff))
        & (sigma[:, 2] < MAX_SIGMA_LOGG)
        & np.asarray(obs["use_parallax"], dtype=bool)
        & (error > 0)
        & (parallax_snr > parallax_snr_limit(teff, logg))
    )
    if "E_tier" in obs:
        keep &= (np.asarray(obs["E_tier"]) > 0) & (np.asarray(obs["E_sigma"]) < max_sigma_e)
    return keep
