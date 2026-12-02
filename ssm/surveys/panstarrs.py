"""Pan-STARRS1 grizy photometry.

There is no public PS1 DR2 TAP service that is reachable from this machine, so
we use GAVO's ``gps1.main`` table, a value-added catalogue that combines PS1
3-pi photometry with Gaia astrometry.  Its ``d_ps1`` column is the PS1-Gaia
separation of the blind crossmatch; we keep only well-matched rows.

The table carries no Gaia id, so the driver does a positional crossmatch
against the training stars.  When a PS1 DR2 TAP service becomes available
(MAST), swapping it in means changing :data:`SPEC` and nothing else.

PS1 grizy magnitudes are on the AB system.
"""

from __future__ import annotations

import numpy as np

from ..tap import GAVO
from .base import BandSpec, SurveySpec, to_band_values

SPEC = SurveySpec(
    key="panstarrs",
    label="Pan-STARRS1 (3pi, via GPS1)",
    tap_url=GAVO,
    tap_table="gps1.main",
    bands=(
        BandSpec("g", "PAN-STARRS/PS1.g", "magg", "e_magg"),
        BandSpec("r", "PAN-STARRS/PS1.r", "magr", "e_magr"),
        BandSpec("i", "PAN-STARRS/PS1.i", "magi", "e_magi"),
        BandSpec("z", "PAN-STARRS/PS1.z", "magz", "e_magz"),
        BandSpec("y", "PAN-STARRS/PS1.y", "magy", "e_magy"),
    ),
    # The table is spatially indexed on its Gaia positions, not on ra_ps1/
    # dec_ps1; the PS1-Gaia offset is in d_ps1 and is cut in cuts().
    ra_col="ra",
    dec_col="dec",
    max_separation_arcsec=1.0,
    # Applied client-side in cuts(); see the note in sdss.py.
    where="",
    extra_columns=("d_ps1", "n_obsps1"),
    reference="Flewelling et al. 2020 (PS1 DR2); GPS1 value-added table at GAVO",
    notes=(
        "gps1.main is a blind Gaia x PS1 crossmatch, not the PS1 DR2 catalogue "
        "itself.  Verify photometry against MAST before publication."
    ),
)


def cuts(raw, spec=SPEC):
    d_ps1 = np.asarray(raw["d_ps1"], dtype=float)
    n_obs = np.asarray(raw["n_obsps1"], dtype=float)
    return np.isfinite(d_ps1) & (d_ps1 < 0.5) & (n_obs > 1)


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec)
