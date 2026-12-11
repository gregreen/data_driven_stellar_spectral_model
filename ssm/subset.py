"""The high-quality training subset (the first phase of Zhang, Green & Rix 2023).

Stars whose inputs are well enough known that the stellar parameters, the
parallax distance and the extinction can be held at their measured values while
the *global* model (the spectrum network and the extinction curve) is learned.
"""

from __future__ import annotations

import numpy as np

#: Cuts, on the harmonized-catalog uncertainties and the parallax.
MAX_SIGMA_TEFF = 200.0     # K
MAX_SIGMA_FEH = 0.2        # dex
MAX_SIGMA_LOGG = 0.2       # dex
MIN_PARALLAX_SNR = 10.0
#: The dust-map prior's own uncertainty, in the map's native units.
MAX_SIGMA_E = 0.1


def high_quality(obs: dict, *, max_sigma_e: float = MAX_SIGMA_E) -> np.ndarray:
    """Boolean mask over the observation table.

    theta is ``(5 ln(Teff / 5000 K), [Fe/H], log g, [alpha/Fe])``, so the Teff
    uncertainty is ``Teff * sigma_theta0 / 5`` (to first order); the unmeasured
    axes carry sigma ~ 1e9 and fail their cut automatically.  A star
    also needs a trustworthy parallax (``use_parallax`` already carries the RUWE
    veto) and a dust-map tier -- without an extinction measurement ``E`` could
    not be held fixed.
    """
    sigma = np.sqrt(np.einsum("nii->ni", np.asarray(obs["prior_cov"], dtype=np.float64)))
    measured = np.asarray(obs["measured"], dtype=bool)
    parallax = np.asarray(obs["parallax"], dtype=float)
    error = np.asarray(obs["parallax_error"], dtype=float)

    teff = 5000.0 * np.exp(np.asarray(obs["prior_mean"], dtype=np.float64)[:, 0] / 5.0)
    sigma_teff = sigma[:, 0] * teff / 5.0
    keep = (
        measured[:, 0] & measured[:, 1] & measured[:, 2]
        & (sigma_teff < MAX_SIGMA_TEFF)
        & (sigma[:, 1] < MAX_SIGMA_FEH)
        & (sigma[:, 2] < MAX_SIGMA_LOGG)
        & np.asarray(obs["use_parallax"], dtype=bool)
        & (error > 0)
        & (parallax / np.where(error > 0, error, 1.0) > MIN_PARALLAX_SNR)
    )
    if "E_tier" in obs:
        keep &= (np.asarray(obs["E_tier"]) > 0) & (np.asarray(obs["E_sigma"]) < max_sigma_e)
    return keep
